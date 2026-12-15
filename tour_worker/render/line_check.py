"""Every long straight line of a photo shot stays straight (client review 2026-12, item 1: "line detection on the
first, middle and last frame of every shot against the source photo; any long line that bends fails the render,
reported per shot like the continuity report").

The depth effect bends a line where the photo's depth moves part of it more than the rest: a window mullion that
doubles, a baluster that kinks. This measures it for a shot's first, middle and last frame:
  - the reference is the same framing with no depth effect (a plain warp of the photo): long line segments are
    detected on it (LSD);
  - along each segment, at samples a few px apart, the point is moved the way the depth effect moves it - by its own
    depth, x' = (x - rho Kt_xy) / (1 - rho tz), the map the renderer inverts (parallax/depthwarp.py);
  - a straight line stays straight (its points' inverse depth is linear along it on a flat surface, and a linear
    shift keeps it a line), so what is left after the best straight line through the moved points is the bend; the
    worst point of a line is its bend.
Matching the drawn frame's pixels was tried first and found unreliable (a curtain fold or a cord matches the next
one); the geometry has no such ambiguity. Frames are checked at CHECK_W px wide; bends are in output px.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

CHECK_W = 960                  # the frames are judged at this width
LONG_FRAC = 0.12               # a line is long at this share of the frame width
SAMPLE_PX = 4                  # px between a line's samples (check px)
BEND_PX = float(os.environ.get("TOUR_LINE_BEND_PX", "6.0"))       # (output px at 2160 p) a line bending more fails: about
                                                                  # the width of a baluster or a mullion at 4K
FAIL = os.environ.get("TOUR_LINE_CHECK_FAIL", "1") != "0"
ENABLED = os.environ.get("TOUR_LINE_CHECK", "1") != "0"


def detect_lines(gray: np.ndarray, min_len: float) -> list[tuple[float, float, float, float]]:
    """Long straight segments (x0, y0, x1, y1) of an 8-bit image."""
    def rows(a):                  # OpenCV 4 returns (N, 1, 4), OpenCV 5 (N, 4): one row of four a segment, either way
        return [] if a is None else [tuple(float(v) for v in r) for r in np.asarray(a, dtype=np.float64).reshape(-1, 4)]
    try:
        out = rows(cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0])
    except Exception:  # noqa: BLE001 - a build without LSD: probabilistic Hough on the edges
        edges = cv2.Canny(gray, 60, 160)
        out = rows(cv2.HoughLinesP(edges, 1, np.pi / 180, 80, minLineLength=int(min_len), maxLineGap=4))
    return [s for s in out if np.hypot(s[2] - s[0], s[3] - s[1]) >= min_len]


REFINE_REACH = 4               # px either side of a detected segment searched for the line itself
REFINE_STEP = 3                # px between the refinement's samples


def refine_segment(gray: np.ndarray, seg: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    """The segment snapped onto the line it is the detector's estimate of: LSD's endpoints are right to a few px, which
    is more than a cord or a mullion is wide. At samples along the segment the position across it is the centre of
    the gradient's mass (a thin line has an edge either side: their middle; a step edge: the edge), and a weighted
    straight line through those positions replaces the segment. None when the segment has no line to snap to."""
    x0, y0, x1, y1 = seg
    length = float(np.hypot(x1 - x0, y1 - y0))
    t = np.array([(x1 - x0) / length, (y1 - y0) / length], np.float32)
    n = np.array([-t[1], t[0]], np.float32)
    s = np.arange(0.0, length, REFINE_STEP, dtype=np.float32)
    if len(s) < 6:
        return None
    pts = np.stack([x0 + t[0] * s, y0 + t[1] * s], 1).astype(np.float32)
    offs = np.arange(-REFINE_REACH, REFINE_REACH + 1, dtype=np.float32)
    xs = (pts[:, 0:1] + n[0] * offs[None, :]).astype(np.float32)
    ys = (pts[:, 1:2] + n[1] * offs[None, :]).astype(np.float32)
    prof = cv2.remap(cv2.GaussianBlur(gray, (0, 0), 1.0).astype(np.float32), xs, ys, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    g = np.abs(np.gradient(prof, axis=1))
    wsum = g.sum(axis=1)
    ok = wsum > 6.0 * len(offs) * 0.5                                           # some contrast to snap to
    if ok.sum() < 6:
        return None
    pos = (g * offs[None, :]).sum(axis=1) / np.maximum(wsum, 1e-6)              # centre of the gradient's mass
    a = np.polyfit(s[ok], pos[ok], 1, w=np.sqrt(wsum[ok]))
    o0, o1 = np.polyval(a, 0.0), np.polyval(a, length)
    return (float(x0 + n[0] * o0), float(y0 + n[1] * o0), float(x1 + n[0] * o1), float(y1 + n[1] * o1))


def detect_refined(gray: np.ndarray, min_len: float) -> list[tuple[float, float, float, float]]:
    """detect_lines, each segment snapped to its line (refine_segment), the segments of one line merged: longest
    first, one that lies on a kept one (its samples within 2 px of it) is dropped."""
    out: list[tuple[float, float, float, float]] = []
    for sg in sorted(detect_lines(gray, min_len), key=lambda g: -np.hypot(g[2] - g[0], g[3] - g[1])):
        r = refine_segment(gray, sg)
        if r is None:
            continue
        L = float(np.hypot(r[2] - r[0], r[3] - r[1]))
        if L < min_len:
            continue
        ts = np.linspace(0, 1, max(4, int(L // 6)))
        px, py = r[0] + (r[2] - r[0]) * ts, r[1] + (r[3] - r[1]) * ts
        dup = False
        for k in out:
            kl = float(np.hypot(k[2] - k[0], k[3] - k[1]))
            d = np.abs((k[3] - k[1]) * (px - k[0]) - (k[2] - k[0]) * (py - k[1])) / kl            # distance to its line
            along = ((px - k[0]) * (k[2] - k[0]) + (py - k[1]) * (k[3] - k[1])) / kl            # position along it
            if (np.mean((d < 2.0) & (along > -2) & (along < kl + 2))) > 0.5:
                dup = True
                break
        if not dup:
            out.append(r)
    return _merge_collinear(out)


MERGE_DEG = 2.0                # segments this close in direction, ...
MERGE_OFF_PX = 3.0             # ... this close across, ...
MERGE_GAP_PX = 12.0            # ... and touching or this far apart along, are one line


def _merge_collinear(segs: list) -> list:
    """Segments that are one straight line detected in pieces (a cord crossing another surface, a lamp hung on it)
    joined into one: its depth is then fitted, and its bend judged, as a whole."""
    segs = [tuple(g) for g in segs]
    merged = True
    while merged:
        merged = False
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                a, b = segs[i], segs[j]
                la, lb = np.hypot(a[2] - a[0], a[3] - a[1]), np.hypot(b[2] - b[0], b[3] - b[1])
                ta, tb = np.array([a[2] - a[0], a[3] - a[1]]) / la, np.array([b[2] - b[0], b[3] - b[1]]) / lb
                if abs(float(ta @ tb)) < np.cos(np.radians(MERGE_DEG)):
                    continue
                base = a if la >= lb else b                                          # the longer one sets the line
                t = ta if la >= lb else tb
                n = np.array([-t[1], t[0]])
                pts = np.array([[a[0], a[1]], [a[2], a[3]], [b[0], b[1]], [b[2], b[3]]], float)
                off = (pts - np.array(base[:2])) @ n
                if np.abs(off).max() > MERGE_OFF_PX:
                    continue
                pos = (pts - np.array(base[:2])) @ t
                a0, a1 = sorted(pos[:2])
                b0, b1 = sorted(pos[2:])
                if max(a0, b0) - min(a1, b1) > MERGE_GAP_PX:                         # a gap between them
                    continue
                lo, hi = pos.min(), pos.max()
                p0, p1 = np.array(base[:2]) + t * lo, np.array(base[:2]) + t * hi
                segs[i] = (float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))
                del segs[j]
                merged = True
                break
            if merged:
                break
    return segs


def _bend(q: np.ndarray) -> float:
    """The largest distance of the points q (n, 2) from their best straight line (total least squares)."""
    c = q.mean(axis=0)
    u, sv, vt = np.linalg.svd(q - c, full_matrices=False)
    return float(np.abs((q - c) @ vt[1]).max())


def moved_line_bends(par, m: np.ndarray, fr: float, segs, size: tuple[int, int]) -> list[float]:
    """The bend (check px) of each segment (check px of the reference frame; m: check px -> photo px) once the depth
    effect of par (parallax/depthwarp.ShotDepthWarp) at fractional frame fr moves its points."""
    kt = par.K @ (par.T * par.progress(fr))
    inv = par.inv
    h, w = inv.shape
    minv = np.linalg.inv(m)
    out = []
    for x0, y0, x1, y1 in segs:
        length = float(np.hypot(x1 - x0, y1 - y0))
        s = np.arange(0.0, length, SAMPLE_PX)
        if len(s) < 6:
            continue
        pts = np.stack([x0 + (x1 - x0) * s / length, y0 + (y1 - y0) * s / length, np.ones_like(s)])
        ph = m @ pts
        px, py = ph[0] / ph[2] * par.s, ph[1] / ph[2] * par.s                  # depth px
        rho = cv2.remap(inv, px.astype(np.float32)[None], py.astype(np.float32)[None], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)[0]
        den = 1.0 - rho * kt[2]
        qx, qy = (px - rho * kt[0]) / den, (py - rho * kt[1]) / den
        back = minv @ np.stack([qx / par.s, qy / par.s, np.ones_like(qx)])      # moved point, check px
        out.append(_bend(np.stack([back[0] / back[2], back[1] / back[2]], 1)))
    return out


def shot_lines(sw) -> dict | None:
    """The report for one ShotWarp (render/frames.ShotWarp) drawn with the per-pixel depth effect, else None:
    {"lines", "bend_px" (the worst, output px at 2160 p), "bent" (lines over BEND_PX), "frames": [...]}.
    The first frame carries no displacement: its bend is 0 (the control)."""
    par = getattr(sw, "par", None)
    if par is None or hasattr(par, "homographies") or not hasattr(par, "T") or not np.any(par.T):
        return None
    ow, oh = sw.ow, sw.oh
    k = CHECK_W / ow
    sow, soh = CHECK_W, max(2, int(round(oh * k)))
    to_out = (1.0 / k) * (2160.0 / min(ow, oh))                                  # check px -> output px at 2160 p
    down = np.diag([1 / k, 1 / k, 1.0])
    rows = []
    for f in sorted({0, sw.n // 2, sw.n - 1}):
        m = sw.homography(f) @ down                                             # check px -> photo px
        ref = cv2.warpPerspective(sw.src, m, (sow, soh), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
        segs = detect_refined(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), LONG_FRAC * sow)
        bends = [b * to_out for b in moved_line_bends(par, m, float(f), segs, (sow, soh))]
        rows.append({"frame": f, "lines": len(bends), "bend_px": round(max(bends, default=0.0), 2),
                     "bent": sum(1 for b in bends if b > BEND_PX)})
    return {"frames": rows, "lines": max(r["lines"] for r in rows), "bend_px": max(r["bend_px"] for r in rows),
            "bent": max(r["bent"] for r in rows)}

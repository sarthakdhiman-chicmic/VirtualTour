"""Per-pixel depth parallax (client review item 10, option B - user 2026-11-30): a photo shot drawn from
the photo's own depth, pixel by pixel, the way 3D Ken Burns moves a still - in place of the rigid
layers (parallax/shot.py), whose seams tore where the segmentation split one surface in two.

Prepared once per photo (prepare.prepare_depth, at WORK_W): the photo's depth and its background - the
photo with the near side of every depth edge inpainted with what is behind it (the far side's colour
and depth), the strip the move uncovers.

Each frame, every output pixel q (in the moved view) is traced back to the photo pixel x it shows: for
a camera translation t, x = q + rho(x) ((Kt)xy - q tz), rho the inverse depth at x - solved by a few
fixed-point steps on the depth map. Started from the nearest depth around q, the solve lands on a near
surface that slides over q before the far one behind it (the near object covers, as it should). A
solve that does not land (its pixel does not project back onto q: the move uncovered something the
photo never saw) is not the photo's - the background is drawn there, solved the same way.

The live photo (moving sky, motion regions) is what the solved maps sample, so dynamic content moves
with the surface it is on."""
from __future__ import annotations

import os

import cv2
import numpy as np

from tour_worker.parallax import layers as L
from tour_worker.parallax.prepare import DIRNAME, WORK_W

EDGE_JUMP = 0.08          # relative inverse-depth jump per px (Sobel) that is an occlusion edge
SOLVE_STEPS = 3           # fixed-point steps (the shift is at most cap_px: it settles in 2-3)
RESIDUAL_PX = 0.6         # (layer px) a solve whose pixel projects back further from q has not landed
NEAR_START_R = 1.25       # the near start: the nearest depth within this x the slide's largest shift
FEATHER = 3               # (solve-grid px) box the photo's edge with the background is softened over
SOLVE_STEP = 2            # output px between the depth solve's samples
MAX_W = 3840              # the depth is used at most this wide (a 4K tour's photo can be ~7000 px)
THIN_FRAC = 0.006         # (of the width) a structure narrower than this is thin: a railing, baluster, mullion, frond
THIN_MIN_PX = 5           # (WORK_W px) ... at least this wide kernel, so the opening bites on a small photo too
THIN_DROP = 0.04          # relative inverse-depth drop to the surround that makes it a thin near structure
LINE_FRAC = 0.12          # a line is long at this share of the width: its depth is made straight (straighten_lines)
LINE_HALF = 3             # (WORK_W px) the band either side of a line that takes its straight depth
LINE_STEP = 1             # (WORK_W px) between a line's depth samples
THIN_GAP_2160 = 24        # (output px at 2160 p) a gap narrower than this between landed pixels is a rim parting, not a reveal
SRC_CLEAR = 4             # (WORK_W px) the fill's colour comes from this far from the strip's edge, never the edge's own lip
FILL_SIGMA = 1.5          # (WORK_W px) the far-side fill is smoothed this much, no more: it is seen beside edges
FAR_SHARE = 0.85          # a background fill's source pixels are at least this x the far side's depth
FWD_R = 0.35              # (of the width) the radius a forward move's parallax is measured at


DEPTH_VERSION = "d6"       # the prepared depth's format (d6: glass panes in the wall plane, wires against the sky flattened, fabrics smoothed; d5: fill colour from clear of the edge; d4: fill kept sharp; d3: thin structures flattened, long lines straightened, far-side-only background)


def depth_path(images: str, name: str) -> str:
    return os.path.join(images, DIRNAME, f"{name}.{DEPTH_VERSION}.depth.npz")


def depth_edges(inv: np.ndarray) -> np.ndarray:
    """Occlusion edges of an inverse-depth map: where it jumps by EDGE_JUMP of itself per px."""
    gx = np.abs(cv2.Sobel(inv, cv2.CV_32F, 1, 0, ksize=3)) / 8
    gy = np.abs(cv2.Sobel(inv, cv2.CV_32F, 0, 1, ksize=3)) / 8
    return (np.maximum(gx, gy) / np.maximum(inv, 1e-6)) > EDGE_JUMP


def flatten_thin(z: np.ndarray) -> np.ndarray:
    """Depth z with its thin near structures given the depth of what surrounds them (client review 2026-12, item 1:
    railings, balusters, mullions, frame edges and fronds are one piece with the surface they are on). A grey
    opening of the inverse depth removes every near feature narrower than THIN_FRAC of the width; a pixel it
    lowers by THIN_DROP or more takes the opened value, so the structure and the gaps between it move alike and
    nothing doubles or tears. Broad objects (furniture, walls, a tree trunk's mass) are untouched."""
    h, w = z.shape
    k = max(THIN_MIN_PX, int(round(THIN_FRAC * w))) | 1
    inv = (1.0 / np.maximum(z, 1e-6)).astype(np.float32)
    opened = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    thin = (inv - opened) > THIN_DROP * np.maximum(inv, 1e-6)
    thin = cv2.dilate(thin.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0       # (the structure's antialiased rim)
    inv = np.where(thin, np.minimum(inv, np.maximum(opened, 1e-6)), inv)
    return (1.0 / np.maximum(inv, 1e-6)).astype(np.float32)


def straighten_lines(img: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Depth z with the depth along every long straight line of the photo made straight (client review 2026-12,
    item 1: a line must stay a line under the depth effect). The monocular depth wobbles along a cord, a baluster,
    a mullion or a wall edge - where it crosses a depth step the line kinks. On a flat surface the inverse depth is
    linear along a straight line, so the line's samples are fitted by one straight line (a few reweighting steps
    against the outliers, e.g. where it crosses another surface) and a band of LINE_HALF px either side of the line
    takes the fitted depth. Only the band moves; the surfaces beside it keep their own."""
    from tour_worker.render.line_check import detect_refined
    h, w = z.shape
    inv = (1.0 / np.maximum(z, 1e-6)).astype(np.float32)
    out = inv.copy()
    segs = detect_refined(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), LINE_FRAC * w)         # (each line once, snapped)
    for x0, y0, x1, y1 in reversed(segs):                      # (the longest last: it wins where lines cross)
        length = float(np.hypot(x1 - x0, y1 - y0))
        s = np.arange(0.0, length, LINE_STEP)
        if len(s) < 8:
            continue
        tx, ty = (x1 - x0) / length, (y1 - y0) / length
        xs, ys = x0 + tx * s, y0 + ty * s
        v = cv2.remap(inv, xs.astype(np.float32)[None], ys.astype(np.float32)[None], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)[0]
        wgt = np.ones_like(v)
        for _ in range(4):                                          # a straight fit, outliers weighed down
            a = np.polyfit(s, v, 1, w=wgt)
            r = np.abs(v - np.polyval(a, s))
            wgt = 1.0 / (1.0 + (r / max(0.02 * float(np.median(v)), 1e-6)) ** 2)
        fit = np.polyval(a, s).astype(np.float32)
        if (fit <= 0).any():
            continue
        for d in range(-LINE_HALF, LINE_HALF + 1):
            px = np.clip(np.round(xs - ty * d).astype(int), 0, w - 1)
            py = np.clip(np.round(ys + tx * d).astype(int), 0, h - 1)
            out[py, px] = fit
    return (1.0 / np.maximum(out, 1e-6)).astype(np.float32)


PANE_FRAME = 8            # (WORK_W px) around a pane, its frame: in the wall's plane with it (its lines stay one depth)
PANE_RING = 9             # (WORK_W px) the ring beyond the frame whose depth plane the pane takes
PANE_FIT_TOL = 0.03       # a pane's surround fitting its plane worse than this (median, of its inverse depth) is no wall
PANE_FRAME_TOL = 0.05     # a pane's frame off its wall's fitted plane by more than this (median, relative) is not set in it
PANE_MAX = 0.4            # a pane region over this share of the photo is a mis-segmentation: left alone
PANE_LABELS = ("windowpane", "mirror")        # the segmenter's common names for glass that shows something else
SKY_THIN_FRAC = 0.0085    # (of the width) a near structure narrower than this against the sky is a wire / an extra
SOFT_LABELS = ("bed", "blanket", "pillow", "towel", "rug", "curtain", "sofa")   # fabrics: one smooth surface each
SOFT_SIGMA_FRAC = 0.01    # (of the width) how far a fabric's depth is smoothed: its folds and pattern carry no depth


def _plane_fit(inv: np.ndarray, ring: np.ndarray):
    """(a, b, c) of inv = a x + b y + c over the ring's pixels (a plane's inverse depth is linear in the image),
    a few reweighting steps against what is not the wall (a shelf, a vase in the ring). None when it cannot, or when
    the ring is no one plane (its median misfit over PANE_FIT_TOL of its depth)."""
    ys, xs = np.nonzero(ring)
    if len(xs) < 50:
        return None
    v = inv[ys, xs].astype(np.float64)
    A = np.stack([xs, ys, np.ones_like(xs)], 1).astype(np.float64)
    w = np.ones_like(v)
    for _ in range(4):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(A * sw[:, None], v * sw, rcond=None)
        r = np.abs(v - A @ coef)
        w = 1.0 / (1.0 + (r / max(0.02 * float(np.median(v)), 1e-6)) ** 2)
    if float(np.median(r)) > PANE_FIT_TOL * max(float(np.median(v)), 1e-6):
        return None                     # the ring is not one surface: glass standing in the room (a shower screen), not set in a wall
    return coef


def flatten_panes(z: np.ndarray, pane: np.ndarray) -> np.ndarray:
    """Depth z with every glass pane (a window, a mirror: pane, uint8 mask) in the plane of the wall around it.
    What is seen in glass is not the glass's surface: the depth model gives it the depth of the view beyond or of
    a reflection, so the pane slid against its own frame and tore along it (user review 2026-12-15: depth is not for
    glass or wires, the rear plane). With its frame, in the wall's plane - fitted, so a pane on a receding wall recedes with it - the
    pane moves with the wall and keeps its picture."""
    n, lab = cv2.connectedComponents((pane > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return z
    inv = (1.0 / np.maximum(z, 1e-6)).astype(np.float32)
    out = inv.copy()
    area = float(z.size)
    h, w = z.shape
    for i in range(1, n):
        comp = (lab == i).astype(np.uint8)
        if comp.sum() < 0.0005 * area or comp.sum() > PANE_MAX * area:
            continue
        ys0, xs0 = np.nonzero(comp)
        if ys0.min() <= 2 or xs0.min() <= 2 or ys0.max() >= h - 3 or xs0.max() >= w - 3:
            continue                    # cut by the photo's edge: its surround is partial (two walls), its plane a guess
        inside = cv2.dilate(comp, np.ones((2 * PANE_FRAME + 1,) * 2, np.uint8))        # the pane and its frame
        ring = (cv2.dilate(comp, np.ones((2 * (PANE_FRAME + PANE_RING) + 1,) * 2, np.uint8)) > 0) & (inside == 0)
        coef = _plane_fit(inv, ring)
        if coef is None:
            continue
        ys, xs = np.nonzero(inside)
        plane = (coef[0] * xs + coef[1] * ys + coef[2]).astype(np.float32)
        if (plane <= 0).any():
            continue
        band = (inside > 0)[ys, xs] & (comp == 0)[ys, xs]                 # the frame: it must lie on that wall
        own = inv[ys[band], xs[band]]
        if own.size and float(np.median(np.abs(plane[band] - own) / np.maximum(own, 1e-6))) > PANE_FRAME_TOL:
            continue                    # not set in that wall (glass standing in the room, a mirror on another wall)
        out[ys, xs] = plane
    return (1.0 / np.maximum(out, 1e-6)).astype(np.float32)


def flatten_sky_extras(z: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Depth z with what is thin against the sky - wires, cable bundles, the blobs where they cross, aerials - given
    the depth behind it (user review 2026-12-15: no depth on wires). The thin-structure pass (flatten_thin) misses
    a cable bundle the depth model has blurred wider than THIN_FRAC; here near structures up to SKY_THIN_FRAC wide
    are opened away where the sky is near. A pole or a chimney, wider, keeps its depth."""
    h, w = z.shape
    k = max(THIN_MIN_PX, int(round(SKY_THIN_FRAC * w))) * 2 + 1
    inv = (1.0 / np.maximum(z, 1e-6)).astype(np.float32)
    opened = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    near_sky = cv2.dilate((sky > 0).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    thin = ((inv - opened) > THIN_DROP * np.maximum(inv, 1e-6)) & near_sky
    thin = cv2.dilate(thin.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    inv = np.where(thin, np.minimum(inv, np.maximum(opened, 1e-6)), inv)
    return (1.0 / np.maximum(inv, 1e-6)).astype(np.float32)


def smooth_soft(z: np.ndarray, soft: np.ndarray) -> np.ndarray:
    """Depth z smoothed within each fabric (soft: int id map, 0 none - a duvet, a throw, pillows, towels, curtains,
    a rug). The depth model reads a fold, a stripe or a knit as relief and the throw rippled as the camera slid
    (Bella Vista 2026-12-15); a fabric is one smooth surface. Its outline keeps its own depth step."""
    ids = [i for i in np.unique(soft) if i > 0]
    if not ids:
        return z
    h, w = z.shape
    sg = max(2.0, SOFT_SIGMA_FRAC * w)
    inv = (1.0 / np.maximum(z, 1e-6)).astype(np.float32)
    out = inv.copy()
    for i in ids:
        m = (soft == i).astype(np.float32)
        if m.sum() < 0.001 * z.size:
            continue
        num = cv2.GaussianBlur(inv * m, (0, 0), sg)
        den = cv2.GaussianBlur(m, (0, 0), sg)
        inner = cv2.erode((soft == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        out[inner] = num[inner] / np.maximum(den[inner], 1e-3)
    return (1.0 / np.maximum(out, 1e-6)).astype(np.float32)


def background(img: np.ndarray, z: np.ndarray, band: int, far_fill: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(colour, depth) of what is behind the near side of each occlusion edge, `band` px deep: those
    pixels inpainted from the far side, their depth the far side's (the farthest within band)."""
    inv = (1.0 / z).astype(np.float32)
    e = depth_edges(inv)
    zmax = cv2.dilate(z, np.ones((2 * band + 1,) * 2, np.float32))
    near_side = cv2.dilate(e.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    near_side &= z < 0.9 * zmax
    strip = cv2.dilate(near_side.astype(np.uint8), np.ones((2 * band + 1,) * 2, np.uint8)) > 0
    strip &= z < 0.9 * zmax                                  # only the near side's pixels are replaced
    if strip.any():
        # filled only from the far side of the same edge, never with colour of another surface (client review
        # 2026-12, item 1): each strip pixel takes the colour of the nearest pixel that is outside the strip and
        # at the far side's depth (>= FAR_SHARE x the farthest depth within the band), smoothed along the strip
        src = ~strip & (z >= FAR_SHARE * zmax)
        # ... and not beside a depth edge: the depth model gives a thin bright lip (a roof's fascia, a frame's edge) the
        # far side's depth, and its colour then streaked into the fill as white blobs along the edge (user review
        # 2026-12-15): the colour is taken only from pixels SRC_CLEAR px clear of any depth edge
        clear = cv2.erode(src.astype(np.uint8), np.ones((2 * SRC_CLEAR + 1,) * 2, np.uint8)) > 0
        if clear.sum() >= 0.2 * src.sum():
            src = clear
        if far_fill and src.any():
            from scipy import ndimage
            _, (iy, ix) = ndimage.distance_transform_edt(~src, return_indices=True)
            bg = img.copy()
            bg[strip] = img[iy[strip], ix[strip]]
            # only a light smoothing (the far side's own grain stays): the earlier band/6 blur showed as a soft
            # smeared band beside every edge the slide uncovered (user review 2026-12-15, "the filling in")
            soft = cv2.GaussianBlur(bg, (0, 0), FILL_SIGMA)
            bg[strip] = soft[strip]
        else:
            bg = cv2.inpaint(img, strip.astype(np.uint8), 7, cv2.INPAINT_TELEA)
    else:
        bg = img.copy()
    bz = np.where(strip, zmax, z).astype(np.float32)
    return bg, bz


def band_px(cap_px: float) -> int:
    """(WORK_W px) how deep behind an edge the background is made: what a cap_px slide can uncover."""
    return int(cap_px * 1.5) + 6


def save_depth(path: str, img: np.ndarray, inv_rel: np.ndarray, cap_px: float, masks: dict | None = None) -> list[str]:
    """The photo's depth (metric_depth of the model's relative inverse depth) and its background, at
    the working size."""
    z = L.metric_depth(inv_rel).astype(np.float32)
    if z.shape != img.shape[:2]:
        z = cv2.resize(z, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    notes: list[str] = []
    m = masks or {}
    for name, step in (("flatten_panes", lambda a: a if m.get("pane") is None else flatten_panes(a, m["pane"])),
                       ("flatten_sky_extras", lambda a: a if m.get("sky") is None else flatten_sky_extras(a, m["sky"])),
                       ("smooth_soft", lambda a: a if m.get("soft") is None else smooth_soft(a, m["soft"])),
                       ("flatten_thin", lambda a: flatten_thin(a)), ("straighten_lines", lambda a: straighten_lines(img, a))):
        try:                                   # a refinement that cannot run (a library difference) leaves the depth as it was:
            z = step(z)                        # the shot still gets its depth effect, and the cause is in the warnings
        except Exception as e:  # noqa: BLE001
            notes.append(f"depth_refine_failed:{name}:{type(e).__name__}:{str(e)[:120]}")
    try:
        bg, bz = background(img, z, band_px(cap_px))
    except Exception as e:  # noqa: BLE001 - the far-side fill needs scipy; without it the old inpaint fills the strip
        notes.append(f"depth_refine_failed:background:{type(e).__name__}:{str(e)[:120]}")
        bg, bz = background(img, z, band_px(cap_px), far_fill=False)
    tmp = path + ".tmp.npz"
    np.savez(tmp, z=z, bg=bg, bz=bz, cap=np.array(cap_px, np.float32))
    os.replace(tmp, path)
    return notes


class ShotDepthWarp:
    """The per-pixel drawer for one photo shot (render/frames.ShotWarp: draw, c, touches as ShotParallax)."""

    def __init__(self, images: str, name: str, src: np.ndarray, frames: list, cap_px: float, progress):
        """frames: the shot's camera [((cx, cy, zoom), roll)]; progress(fr) -> 0..1, the move's progress
        at fractional frame fr (the slide follows it)."""
        d = np.load(depth_path(images, name))
        sh, sw_ = src.shape[:2]
        self.s = min(1.0, MAX_W / sw_)                         # depth px per photo px
        w, h = (sw_, sh) if self.s == 1.0 else (round(sw_ * self.s), round(sh * self.s))
        inv = cv2.resize((1.0 / d["z"]).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        binv = cv2.resize((1.0 / d["bz"]).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        self.inv, self.binv = inv, binv
        self.bg = d["bg"]                                      # (WORK_W px: the fill is soft anyway)
        self.bs = self.bg.shape[1] / w                         # background px per depth px
        self.w, self.h = w, h
        self.K = L.intrinsics(w, h)
        self.progress = progress
        self.c = [0]                                           # (one surface: frames.ShotWarp's dynamic set)
        # the slide: the window's travel (x right, y down, in window widths) and its zoom, as the layers
        (cx0, cy0, z0), _ = frames[0]
        (cx1, cy1, z1), _ = frames[-1]
        win = 1.0 / np.sqrt(z0 * z1)
        direction = np.array([(cx1 - cx0) / win, (cy1 - cy0) * h / (w * win), np.log(z1 / z0) * 0.5])
        self.T = np.zeros(3)
        n = float(np.linalg.norm(direction))
        if n > 1e-6:
            u = direction / n
            z = 1.0 / np.maximum(inv, 1e-6)
            dinv = 1.0 / np.percentile(z, 2) - 1.0 / np.percentile(z, 98)     # near-far, as the prototype
            one = self.K[0, 0] * float(np.hypot(u[0], u[1])) * dinv + FWD_R * w * abs(float(u[2])) * dinv
            if one > 1e-9:
                self.T = u * (cap_px * w / WORK_W) / one
        shift = float(np.abs(self.K @ self.T)[:2].max() * inv.max() + FWD_R * w * abs(self.T[2]) * inv.max())
        self.shift_px = shift / self.s                         # (photo px) the most any pixel slides: render/frames keeps the
        r = max(1, int(np.ceil(NEAR_START_R * shift)))          # window this far inside the photo
        self.inv_near = cv2.dilate(inv, np.ones((2 * r + 1,) * 2, np.float32))
        self._grid = None

    def touches(self, i: int, boxes_src) -> bool:
        return True                                            # (the live photo is sampled everywhere)

    def _solve(self, inv: np.ndarray, qx, qy, kt, start=None):
        """(x, y, landed) for each output pixel's q in the moved view, on the depth map inv."""
        r = cv2.remap(start if start is not None else inv, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        px, py = qx + r * (kt[0] - qx * kt[2]), qy + r * (kt[1] - qy * kt[2])
        for _ in range(SOLVE_STEPS):
            r = cv2.remap(inv, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            px, py = qx + r * (kt[0] - qx * kt[2]), qy + r * (kt[1] - qy * kt[2])
        # landed: the pixel's own projection comes back onto q (x' = (x - rho Kt_xy) / (1 - rho tz))
        r = cv2.remap(inv, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        den = 1.0 - r * kt[2]
        ex = (px - r * kt[0]) / den - qx
        ey = (py - r * kt[1]) / den - qy
        return px, py, (ex * ex + ey * ey) < RESIDUAL_PX * RESIDUAL_PX

    def _close_thin(self, col: np.ndarray, a: np.ndarray, up) -> tuple[np.ndarray, np.ndarray]:
        """A gap too thin to be a reveal (a roof's lip, a frame's rim, a wire that slid less than the surface it belongs to:
        the trailing line of user review 2026-12-15) is closed with the picture beside it, not the background fill: only
        a gap wider than THIN_GAP_2160 (output px at 2160 p) shows the background."""
        hole = (a < 0.5).astype(np.uint8)
        # (sized in output px at 2160 p, so a 4K frame closes the same gaps as the 1080 p frame it was tuned on)
        r = max(1, int(round(THIN_GAP_2160 * min(col.shape[:2]) / 2160.0 / SOLVE_STEP / 2)))
        k = np.ones((2 * r + 1,) * 2, np.uint8)
        thin = hole & ~cv2.dilate(cv2.erode(hole, k), k)
        if not thin.any():
            return col, a
        m = up(cv2.dilate(thin, np.ones((3, 3), np.uint8)).astype(np.float32))[..., None] > 0.01
        w = (~m).astype(np.float32)
        r = 5 * r * (col.shape[1] // max(1, a.shape[1])) + 1        # (reaches across the widest thin gap)
        num = cv2.boxFilter(col.astype(np.float32) * w, -1, (r, r))
        den = cv2.boxFilter(w[..., 0], -1, (r, r))[..., None]
        col = np.where(m & (den > 0.05), np.clip(num / np.maximum(den, 0.05) + 0.5, 0, 255), col).astype(np.uint8)
        return col, np.where(thin > 0, 1.0, a).astype(np.float32)

    def draw(self, crop: np.ndarray, fr: float, ow: int, oh: int, live=None, reveal: list | None = None) -> np.ndarray:
        """The frame for framing `crop` (output px -> photo px) at fractional frame fr. live: the photo as
        drawn this frame (sky, motion regions), at photo px. The depth is solved on a grid SOLVE_STEP
        output px apart and its maps interpolated up (the photo's depth is far coarser than a 4K frame;
        across an edge the interpolation is the anti-alias)."""
        g = SOLVE_STEP
        sw_, sh_ = -(-ow // g) + 1, -(-oh // g) + 1
        if self._grid is None or self._grid[0].shape != (sh_, sw_):
            self._grid = np.meshgrid(np.arange(sw_, dtype=np.float64) * g, np.arange(sh_, dtype=np.float64) * g)
        gu, gv = self._grid
        m = np.diag([self.s, self.s, 1.0]) @ crop               # output px -> depth px
        den = m[2, 0] * gu + m[2, 1] * gv + m[2, 2]
        qx = ((m[0, 0] * gu + m[0, 1] * gv + m[0, 2]) / den).astype(np.float32)
        qy = ((m[1, 0] * gu + m[1, 1] * gv + m[1, 2]) / den).astype(np.float32)
        kt = (self.K @ (self.T * (self.progress(fr)))).astype(np.float32)
        s = np.float32(1.0 / self.s)                             # depth px -> photo px
        up = lambda a: cv2.resize(a, (sw_ * g, sh_ * g), interpolation=cv2.INTER_LINEAR)[:oh, :ow]   # noqa: E731
        if not np.any(np.abs(kt) > 1e-9):
            return cv2.warpPerspective(live, crop, (ow, oh), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
        # the nearest surface first (it covers), then from q itself; the photo's where one landed
        nx, ny, n_ok = self._solve(self.inv, qx, qy, kt, self.inv_near)
        fx, fy, f_ok = self._solve(self.inv, qx, qy, kt)
        px, py = np.where(n_ok, nx, fx), np.where(n_ok, ny, fy)
        if reveal is not None:                                   # (depth_check: drawn from beyond the photo's edge)
            reveal.append((px < -0.5) | (py < -0.5) | (px > self.w - 0.5) | (py > self.h - 0.5))
        a = (n_ok | f_ok).astype(np.float32)
        col = cv2.remap(live, up(px * s), up(py * s), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if a.min() >= 1.0:
            return col
        col, a = self._close_thin(col, a, up)
        if reveal is not None:                                   # (depth_check: where the background fill shows, solve grid)
            reveal.append(a < 0.5)
        if a.min() >= 1.0:
            return col
        bx, by, _ = self._solve(self.binv, qx, qy, kt)
        back = cv2.remap(self.bg, up(bx * np.float32(self.bs)), up(by * np.float32(self.bs)), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        a = up(cv2.blur(a, (FEATHER, FEATHER)))[..., None]
        out = col.astype(np.float32) * a + back.astype(np.float32) * (1.0 - a)
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

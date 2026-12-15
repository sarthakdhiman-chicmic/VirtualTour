"""Tree motion against the shot's static surfaces (client review 2026-12-11 item 4: "tree motion ... sits clearly
above that shot's static walls"). A few pairs of frames PAIR_GAP_FRAMES apart. The trees' side is exact: how far
their leaves travel between the two instants (the sway field itself, on screen, the camera held at the first frame's).
The static side is measured on the two real drawn frames: optical flow with the camera's own move removed (a
homography fitted to the static pixels), p90 over everything that is not animated (walls, roofs, ground) - what
the depth parallax, the motion blur and the resampling leave, the floor a flow measure of the finished video also
meets. A tree that does not stand RATIO_MIN above it fails the render (tree_motion_not_above_walls)."""
from __future__ import annotations

import cv2
import numpy as np

PAIR_GAP_FRAMES = 4            # the two frames of a pair (0.13 s: the flow's error grows with the camera's travel between them)
PAIRS = 3                      # spread over the shot (5 until 2026-12-15: each pair draws two 4K frames on the CPU - 60 s of the Bella Vista render)
FLOW_LONG_SIDE = 960           # the flow is computed at this size, px scaled back to the output's
STATIC_MARGIN = 0.02           # share of the short side: kept off the animated regions' edges
STATIC_FLOOR_PX = 0.25         # at 1080p: a wall cannot be measured stiller than this (the ratio's denominator)
P = 90                         # percentile of both: the points that move, and the static surfaces' residuals
TRAVEL_PX = 3.0                # at 2160 p: the travel a tree must have between a pair's frames (3 x the walls' ~0.9 px)
RATIO_MIN = 3.0                # the trees' p95 over the static surfaces' p95


def _mask_out(sw, region, f: int) -> np.ndarray:
    """The region's mask in output pixels at frame f (the camera's homography maps output to photo px)."""
    return cv2.warpPerspective(region.feather.astype(np.float32), sw.homography(f), (sw.ow, sw.oh),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _travel_px(sw, region, f0: int, f1: int) -> float:
    """p90 on screen (output px) of how far the region's moving points travel between frame f0's instant and f1's."""
    from tour_worker.motion.region import apply_regions
    from tour_worker.render.frames import MOTION_PROBE_STEP, homography_maps
    xs = np.arange(0, sw.ow, MOTION_PROBE_STEP, dtype=np.float64)
    ys = np.arange(0, sw.oh, MOTION_PROBE_STEP, dtype=np.float64)
    grid = np.meshgrid(xs, ys)
    bx, by = homography_maps(sw.homography(f0), grid)
    scale = MOTION_PROBE_STEP / max(1e-9, float(np.median(np.abs(np.diff(bx, axis=1)))))
    out = []
    for f in (f0, f1):
        mx, my = bx.copy(), by.copy()
        apply_regions(mx, my, [region], f / sw.fps, step=1)
        out.append((mx - bx, my - by))
    d = np.hypot(out[1][0] - out[0][0], out[1][1] - out[0][1])
    moving = (np.hypot(*out[0]) > 0) | (np.hypot(*out[1]) > 0)
    return float(np.percentile(d[moving], P)) * scale if moving.any() else 0.0


def tree_travel_px(sw, region) -> float:
    """The region's typical travel between the frames of a pair (the median over the PAIRS pairs): what a flow
    measure of the video sees of the tree, in output px."""
    if sw.n <= PAIR_GAP_FRAMES + 1:
        return 0.0
    pairs = [round(i * (sw.n - 1 - PAIR_GAP_FRAMES) / max(1, PAIRS - 1)) for i in range(PAIRS)]
    return float(np.median([_travel_px(sw, region, f, f + PAIR_GAP_FRAMES) for f in pairs]))


def _residual(flow: np.ndarray, static: np.ndarray) -> np.ndarray:
    """flow minus the camera's own motion: a homography fitted (RANSAC) to the static pixels' flow."""
    h, w = static.shape
    ys, xs = np.nonzero(static[::8, ::8])
    if len(xs) < 40:
        return flow
    p = np.c_[xs * 8, ys * 8].astype(np.float32)
    q = p + flow[ys * 8, xs * 8]
    H, _ = cv2.findHomography(p, q, cv2.RANSAC, 0.5)
    if H is None:
        return flow
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pts = np.stack([gx, gy], -1).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(pts, H).reshape(h, w, 2)
    return flow - (moved - np.stack([gx, gy], -1))


def tree_vs_static(sw, trees: list) -> list[dict]:
    """[{id, tree_px, static_px, ratio}] for the tree regions `trees` of the ShotWarp sw (output px, p95)."""
    k = min(1.0, FLOW_LONG_SIDE / max(sw.ow, sw.oh))
    size = (int(sw.ow * k), int(sw.oh * k))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    animated = [r for r in sw.regions]
    pairs = [round(i * (sw.n - 1 - PAIR_GAP_FRAMES) / max(1, PAIRS - 1)) for i in range(PAIRS)] if sw.n > PAIR_GAP_FRAMES + 1 else []
    tree_v = {r.spec.id: [] for r in trees}
    static_v = []
    margin = max(3, int(STATIC_MARGIN * min(size)))
    for f in pairs:
        a, b = sw.frame(f), sw.frame(f + PAIR_GAP_FRAMES)
        ga = cv2.cvtColor(cv2.resize(a, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(cv2.resize(b, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        flow = dis.calc(ga, gb, None)
        busy = np.zeros(size[::-1], np.float32)
        masks = {}
        for r in animated:
            m = cv2.resize(_mask_out(sw, r, f), size, interpolation=cv2.INTER_AREA)
            masks[r.spec.id] = m
            busy = np.maximum(busy, m)
        if sw.sky is not None:                       # the moving sky is no static surface either
            sky = cv2.warpPerspective(sw.sky.alpha.astype(np.float32), sw.homography(f), (sw.ow, sw.oh),
                                      flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            busy = np.maximum(busy, cv2.resize(sky, size, interpolation=cv2.INTER_AREA))
        static = cv2.erode((cv2.dilate((busy > 0.02).astype(np.uint8), np.ones((margin, margin), np.uint8)) == 0).astype(np.uint8),
                           np.ones((3, 3), np.uint8)) > 0
        res = np.hypot(*np.moveaxis(_residual(flow, static), -1, 0)) / k
        if static.sum() > 400:
            static_v.append(res[static])
        for r in trees:
            tree_v[r.spec.id].append(_travel_px(sw, r, f, f + PAIR_GAP_FRAMES))
    wall = max(float(np.percentile(np.concatenate(static_v), P)) if static_v else 0.0,
               STATIC_FLOOR_PX * min(sw.ow, sw.oh) / 1080)
    # (the median over the pairs: a tree typical of the shot, not at one phase of its sway)
    trav = {r.spec.id: float(np.median(tree_v[r.spec.id])) if tree_v[r.spec.id] else 0.0 for r in trees}
    return [{"id": r.spec.id, "tree_px": round(trav[r.spec.id], 2), "static_px": round(wall, 2),
             "ratio": round(trav[r.spec.id] / wall, 2)} for r in trees]

"""Does a photo shot's depth effect uncover more than its background fill can hide?

The per-pixel depth effect (parallax/depthwarp.py) slides near surfaces over far ones; what a near surface uncovers
is drawn from the prepared background fill (depthwarp.background) - the far side's colour carried in. On a plain wall
that is invisible; behind a window frame looking out onto a street, a pillow in front of patterned bedding or a sign
in front of a hedge it shows as streaks and blocks (Bella Vista review 2026-12-15, "the filling in").

The check draws the shot's middle and last frame at CHECK_W, and counts the fill pixels that carry picture detail
(gradient over GRAD); a fill that is flat colour is not counted, nor its border with the surface that slid (that is
an edge either way). The count is in output px at 2160 p. render/direct._reveals_stay_hidden eases the shot's depth
travel until it is under VIS_PX, else draws the shot flat.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

CHECK_W = 1920                 # the frames are judged at this width
GRAD = 6.0                     # (levels / px at CHECK_W) a fill pixel with more gradient carries visible detail
VIS_PX = float(os.environ.get("TOUR_REVEAL_VIS_PX", "2000"))    # (output px at 2160 p) visible fill a shot may show
ENABLED = os.environ.get("TOUR_DEPTH_CHECK", "1") != "0"
#  calibration, Bella Vista 22 photos, a 12% slide and a 1.3x push at cap 32 (2026-12-15): window frame onto the
#  street 8700-11300 (the seam is plain to see); bathroom vanity 450, front of the house 360, bedroom 20-180: clean


def shot_reveal(sw) -> dict | None:
    """{"vis_px": the worst of the middle and last frame, "frames": [...]} for one ShotWarp drawn with the per-pixel
    depth effect, else None."""
    par = getattr(sw, "par", None)
    if par is None or not hasattr(par, "shift_px") or not np.any(getattr(par, "T", 0)):
        return None
    k = CHECK_W / sw.ow
    sow, soh = CHECK_W, max(2, int(round(sw.oh * k)))
    down = np.diag([1 / k, 1 / k, 1.0])
    to_2160 = (2160.0 / min(sow, soh)) ** 2
    rows = []
    for f in sorted({sw.n // 2, sw.n - 1}):
        rv: list = []
        out = par.draw(sw.homography(f) @ down, float(f), sow, soh, live=sw.src, reveal=rv)
        vis = 0.0
        if len(rv) > 1:
            hole = rv[1].astype(np.uint8)
            g = hole.shape[1] and max(1, round(sow / hole.shape[1]))
            hole = cv2.resize(hole, (hole.shape[1] * g, hole.shape[0] * g), interpolation=cv2.INTER_NEAREST)[:soh, :sow]
            inner = cv2.erode(hole, np.ones((5, 5), np.uint8)) > 0
            grey = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
            grad = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)) / 8
            vis = float(((grad > GRAD) & inner).sum()) * to_2160
        rows.append({"frame": f, "vis_px": round(vis)})
    return {"frames": rows, "vis_px": max(r["vis_px"] for r in rows)}

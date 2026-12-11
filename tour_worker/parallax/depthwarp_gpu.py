"""The per-pixel depth parallax (parallax/depthwarp.py) on a torch device (client review item 22: a photo tour
drawn with parallax used to be routed off the GPU photo path, because only the OpenCV drawer had it).

Same maths as ShotDepthWarp.draw, on tensors: for each output pixel q of the moved view the photo pixel x it
shows is found by a few fixed-point steps on the depth map (nearest surface first, then from q itself), a
solve that does not land shows the background instead. It returns SOURCE-pixel maps, not a picture, so the
caller (render/frames_gpu.GpuShot) samples the live photo through them - the moving sky and the motion
regions then ride on the surface they are on, exactly as on the CPU path - and blends the background in
where the alpha says so.

Built from the CPU drawer (ShotDepthWarp), whose prepared arrays and slide it reuses unchanged."""
from __future__ import annotations

import os

import numpy as np

from tour_worker.parallax.depthwarp import FEATHER, RESIDUAL_PX, SOLVE_STEPS

# Output px between the depth solve's samples (the CPU drawer's is 2, parallax/depthwarp.SOLVE_STEP). The photo's
# depth is at most 3840 px wide and mostly 1920, far coarser than a 4K frame, and the maps are interpolated up, so
# a coarser grid costs little at an edge and saves most of the solve: the GPU draws every frame under one lock,
# and at step 2 the solve was ~5x the rest of a frame (pod, 2026-12-08). PARALLAX_GPU_SOLVE_STEP overrides it.
GPU_SOLVE_STEP = max(1, int(os.environ.get("PARALLAX_GPU_SOLVE_STEP", "4")))
BLUR_STEP_FACTOR = 2      # a motion-blur sample is averaged with the others: solved on a grid this much coarser


def _t():
    import torch
    return torch


def _sample(img, u, v):
    """img (H, W) or (H, W, C) float32 at (u, v) in img px: bilinear, replicated border (cv2.remap's
    BORDER_REPLICATE). Returns u.shape or (*u.shape, C)."""
    from tour_worker.render.frames_gpu import _sample as sample
    return sample(img, u, v, "border")


class GpuDepthWarp:
    """The device twin of ShotDepthWarp for one photo shot."""

    def __init__(self, cpu, device):
        torch = _t()
        self.dev = device
        f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=device).to(torch.float32)   # noqa: E731
        self.inv, self.binv, self.inv_near = f32(cpu.inv), f32(cpu.binv), f32(cpu.inv_near)
        self.bg = f32(cpu.bg)                                   # (h, w, 3) BGR, 0-255
        self.s, self.bs, self.K, self.T, self.progress = cpu.s, cpu.bs, cpu.K, cpu.T, cpu.progress
        self._grid = None

    # ---- the depth solve (ShotDepthWarp._solve) -------------------------------------------------
    @staticmethod
    def _solve(inv, qx, qy, kt, start=None):
        """(x, y, landed) for each q on the depth map inv; the same fixed point as the CPU drawer."""
        r = _sample(start if start is not None else inv, qx, qy)
        px, py = qx + r * (kt[0] - qx * kt[2]), qy + r * (kt[1] - qy * kt[2])
        for _ in range(SOLVE_STEPS):
            r = _sample(inv, px, py)
            px, py = qx + r * (kt[0] - qx * kt[2]), qy + r * (kt[1] - qy * kt[2])
        r = _sample(inv, px, py)
        den = 1.0 - r * kt[2]
        ex = (px - r * kt[0]) / den - qx
        ey = (py - r * kt[1]) / den - qy
        return px, py, (ex * ex + ey * ey) < RESIDUAL_PX * RESIDUAL_PX

    @staticmethod
    def _up(a, ow: int, oh: int, g: int):
        """The coarse solve grid's values to output size (cv2.resize INTER_LINEAR, then cropped)."""
        import torch.nn.functional as F
        h, w = a.shape
        return F.interpolate(a[None, None], size=(h * g, w * g), mode="bilinear", align_corners=False)[0, 0][:oh, :ow]

    def maps(self, crop: np.ndarray, fr: float, ow: int, oh: int, blur: bool = False, clk=None):
        """crop: output px -> photo px (the shot's camera at this instant); fr: fractional frame.
        None when the camera does not move the view (the plain warp is the frame). Else
        (mx, my, alpha, bx, by): output px -> photo px maps of the surface, and - where something was
        uncovered (alpha < 1; None when nowhere) - the weight of the photo against the background and the
        background's own maps (bg px). blur: one sample of a motion-blurred frame (a coarser solve)."""
        torch = _t()
        tick = clk or (lambda name: None)            # per-step times (render/frames_gpu._Clock, draw_profile)
        kt = (self.K @ (self.T * (self.progress(fr) - 0.5))).astype(np.float32)
        if not np.any(np.abs(kt) > 1e-9):
            return None
        g = GPU_SOLVE_STEP * (BLUR_STEP_FACTOR if blur else 1)
        sw_, sh_ = -(-ow // g) + 1, -(-oh // g) + 1
        if self._grid is None or self._grid[2] != (g, sh_, sw_):
            xs = torch.arange(sw_, dtype=torch.float64, device=self.dev) * g
            ys = torch.arange(sh_, dtype=torch.float64, device=self.dev) * g
            self._grid = (xs[None, :].expand(sh_, sw_), ys[:, None].expand(sh_, sw_), (g, sh_, sw_))
        gu, gv, _ = self._grid
        m = np.diag([self.s, self.s, 1.0]) @ crop                       # output px -> depth px
        den = m[2, 0] * gu + m[2, 1] * gv + m[2, 2]
        qx = ((m[0, 0] * gu + m[0, 1] * gv + m[0, 2]) / den).to(torch.float32)
        qy = ((m[1, 0] * gu + m[1, 1] * gv + m[1, 2]) / den).to(torch.float32)
        k = [float(x) for x in kt]
        tick("par_grid")
        nx, ny, n_ok = self._solve(self.inv, qx, qy, k, self.inv_near)   # the nearest surface first (it covers)
        fx, fy, f_ok = self._solve(self.inv, qx, qy, k)                  # then from q itself
        px, py = torch.where(n_ok, nx, fx), torch.where(n_ok, ny, fy)
        a = (n_ok | f_ok).to(torch.float32)
        tick("par_solve")
        inv_s = np.float32(1.0 / self.s)                                  # depth px -> photo px
        mx, my = self._up(px * inv_s, ow, oh, g), self._up(py * inv_s, ow, oh, g)
        tick("par_upsample")
        if bool(a.min() >= 1.0):
            tick("par_check")
            return mx, my, None, None, None
        tick("par_check")
        bx, by, _ = self._solve(self.binv, qx, qy, k)
        import torch.nn.functional as F
        soft = F.avg_pool2d(a[None, None], FEATHER, stride=1, padding=FEATHER // 2, count_include_pad=False)[0, 0]
        bs = np.float32(self.bs)
        out = mx, my, self._up(soft, ow, oh, g), self._up(bx * bs, ow, oh, g), self._up(by * bs, ow, oh, g)
        tick("par_background")
        return out

    def blend(self, col, a, bx, by):
        """The photo's colour col (oh, ow, 3) over the background where alpha says so."""
        if a is None:
            return col
        back = _sample(self.bg, bx, by)
        return col * a[..., None] + back * (1.0 - a[..., None])

"""Photo frames drawn on the GPU (torch): ShotWarp.frame()'s work - the camera warp of the whole frame,
then the window with moving regions redrawn through displaced maps - as tensor operations.

Why (user 2026-11-16): a 4K photo tour on the A100 pod spent 742 s drawing and encoding on the CPU;
drawing (the motion fields above all) was most of the CPU it used. On the GPU a frame is drawn in
milliseconds and the CPU is left to x264 - the same split as 3D tours (render/splat_shot.py).

Everything a shot sets up once (camera frames, regions and their masks, the sky, the window probe)
is ShotWarp's: GpuShot wraps one and only replaces the per-frame pixel work. The effects run the
same code as on the CPU (tour_worker.motion.xp: their fields take torch tensors), the coarse field
grids are the CPU path's (motion.region), and every sample is bilinear with pixel centres at
integers (grid_sample, align_corners=True) as OpenCV's remap - frames match the CPU path to within
a level or two (tests/render/test_frames_gpu.py), and are deterministic for a given GPU and driver.
"""
from __future__ import annotations

import os
import threading

import numpy as np

from tour_worker.motion import region as R

GPU_LOCK = threading.Lock()      # (kept for callers; the frame drawer takes a draw slot, below)


class _DrawSlots:
    """How many frames are drawn on the device at once. 1 (the default): one at a time under a lock, on the
    default stream - the drawer's behaviour until 2026-12-11. n > 1: n threads draw at the same time, each in its
    own CUDA stream: the GPU was ~3 GB of 79 in use with 27 encoder threads waiting on one frame at a time (pod
    profile, 2026-12-10: 0.25-0.37 s a frame, a good part of it host-side launches and syncs the next frame can
    overlap). The frames are the same ops in the same order, so the same pixels."""

    def __init__(self, n: int):
        self.n = max(1, int(n))
        self.sem = threading.Semaphore(self.n)
        self.lock = threading.Lock()
        self.free: list = []


_SLOTS = _DrawSlots(int(os.environ.get("TOUR_GPU_DRAW_SLOTS", "2") or 2))


def set_draw_slots(n: int | None) -> int:
    """Set the number of concurrent frame draws (None: the TOUR_GPU_DRAW_SLOTS default); returns it. Call it
    between renders, not during one."""
    global _SLOTS
    _SLOTS = _DrawSlots(n if n else int(os.environ.get("TOUR_GPU_DRAW_SLOTS", "2") or 2))
    return _SLOTS.n


def draw_slots() -> int:
    return _SLOTS.n


import contextlib   # noqa: E402


@contextlib.contextmanager
def draw_slot(device):
    """A place to draw one frame on `device`: with 1 slot the global lock and the default stream; with more, a
    slot of its own with a CUDA stream, synchronised before it is given back (the frame is finished, and its
    memory is no one's but the caller's)."""
    slots = _SLOTS
    if slots.n == 1 or getattr(device, "type", "cpu") != "cuda":
        with GPU_LOCK:
            yield
        return
    import torch
    slots.sem.acquire()
    with slots.lock:
        stream = slots.free.pop() if slots.free else torch.cuda.Stream(device)
    try:
        with torch.cuda.stream(stream):
            yield
        stream.synchronize()
    finally:
        with slots.lock:
            slots.free.append(stream)
        slots.sem.release()
FEATHER_MIN = 1e-3         # a region's feather weight at or under this moves nothing (apply_regions)


def photo_device(backend: str = "auto"):
    """The torch device photo frames are drawn on, or None for the CPU path: "auto" / "gpu" use
    CUDA when it is there, "cpu" never. (None also when torch is missing.)"""
    if backend == "cpu":
        return None
    try:
        import torch
    except ImportError:
        return None
    return torch.device("cuda") if torch.cuda.is_available() else None      # one frame at a time on the device: identical frames however many encoders run


def _t():
    import torch
    return torch


def _sample(img, u, v, border: str):
    """img (H, W, C) or (H, W) float32 tensor at points (u, v) (any shape, source px): bilinear,
    border 'border' (replicate) or 'zeros'. Returns (*u.shape, C) or u.shape."""
    torch = _t()
    import torch.nn.functional as F
    h, w = img.shape[:2]
    chw = img.permute(2, 0, 1)[None] if img.dim() == 3 else img[None, None]
    gx = (u.to(torch.float32) / max(w - 1, 1)) * 2 - 1
    gy = (v.to(torch.float32) / max(h - 1, 1)) * 2 - 1
    grid = torch.stack([gx.reshape(1, 1, -1), gy.reshape(1, 1, -1)], -1)
    out = F.grid_sample(chw, grid, mode="bilinear", padding_mode=border, align_corners=True)[0]   # (C, 1, N)
    if img.dim() == 3:
        return out[:, 0].permute(1, 0).reshape(*u.shape, img.shape[2])
    return out[0, 0].reshape(u.shape)


def _reflect(u, n: int):
    """Coordinates folded back into [-0.5, n - 0.5] as OpenCV's BORDER_REFLECT does (the edge pixel
    repeated: ...cba|abc...); sampled with a replicated border after, they read what cv2.remap reads."""
    torch = _t()
    p = torch.remainder(u + 0.5, 2.0 * n)
    return torch.where(p >= n, 2.0 * n - p, p) - 0.5


class GpuSky:
    """motion/sky.SkyMotion.frame on the GPU (client review item 22: the sky was ~280 s of CPU time a
    4K tour from 8K photos, taken from the x264 encoders): the same coarse noise grids (the noise runs
    on torch), upsampled bicubic as cv2.resize does (half-pixel centres), the sky plate resampled with
    a reflected border, the cloud shadows - all on the device. Returns the photo with the sky in
    motion as a float32 (H, W, 3) tensor."""

    def __init__(self, sky, device, src=None):
        torch = _t()
        self.k, self.dev = sky, device
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=device).to(torch.float32)   # noqa: E731
        # held compact on the device (photo-sized: at 8K each float32 copy was 0.5 GB, and every shot of a tour is
        # loaded at once - with the pod's AI models on the same GPU the render ran out of memory and slowed down
        # throughout, 2026-12-08); made float32 per frame, one frame at a time. The photo and the plate are
        # 8-bit already (exact); the 0..1 weights are kept in half precision (error under 1/4000)
        self.src = src if src is not None else _compact(sky.src, device)
        self.plate = _compact(sky.plate, device)
        self.share = torch.as_tensor(np.ascontiguousarray(sky._share), device=device).to(torch.float16)   # (H, W, 1)
        self.shadow_w = torch.as_tensor(np.ascontiguousarray(sky.shadow_w), device=device).to(torch.float16)
        self.drift_w = t(sky.drift_w)                                  # (H, 1)
        self.gx = torch.as_tensor(sky.gx, dtype=torch.float64, device=device)
        self.gy = torch.as_tensor(sky.gy, dtype=torch.float64, device=device)
        rows = np.clip(sky.gy.astype(np.int64), 0, sky.h - 1)
        self.shadow_rows = torch.as_tensor(sky.shadow_speed[rows, 0], dtype=torch.float64, device=device)
        self.tint = torch.as_tensor([c for c in __import__("tour_worker.motion.sky", fromlist=["SHADOW_TINT"]).SHADOW_TINT],
                                    dtype=torch.float32, device=device)

    def _up(self, f):
        import torch.nn.functional as F
        k = self.k
        return F.interpolate(f.to(_t().float32)[None, None], size=(k.h, k.w), mode="bicubic",
                             align_corners=False)[0, 0]

    def frame(self, t: float):
        torch = _t()
        from tour_worker.motion import sky as S
        k = self.k
        out = self.src.to(torch.float32)                               # (a new tensor: the photo stays as it is)
        if "shadows" in k.effects:
            s = S.SHADOW_SCALE * k.w
            sweep = k.wind * S.SHADOW_SPEED * k.speed * k.w * t * self.shadow_rows / s
            n = self._up(k.nc(self.gx / s - sweep, self.gy / (0.5 * s), 0.04 * t))
            shade = ((n - S.SHADOW_COVER) / S.SHADOW_EDGE + 0.5).clamp(0.0, 1.0)
            shade = shade * shade * (3 - 2 * shade)
            d = (k.k * S.SHADOW_DEPTH) * shade * self.shadow_w
            out *= 1.0 - d[..., None] * self.tint
        if "drift" in k.effects or "billow" in k.effects:
            dx = torch.zeros((k.h, k.w), dtype=torch.float32, device=self.dev)
            dy = torch.zeros_like(dx)
            if "drift" in k.effects:
                dx += float(k.wind * k.speed * k.w * (t - k.duration / 2)) * self.drift_w
            if "billow" in k.effects:
                f = S.BILLOW_SCALE * k.w
                amp = k.k * k.billow_px
                dx += amp * self._up(k.na(self.gx / f, self.gy / f, t * k.billow_hz))
                dy += 0.6 * amp * self._up(k.nb(self.gx / f, self.gy / f, t * k.billow_hz + 17.0))
            xs = torch.arange(k.w, dtype=torch.float32, device=self.dev)[None, :]
            ys = torch.arange(k.h, dtype=torch.float32, device=self.dev)[:, None]
            plate = self.plate.to(torch.float32)
            sky = _sample(plate, _reflect(xs - dx, k.w), _reflect(ys - dy, k.h), "border")
            out += self.share * (sky - plate)
            del plate, sky
        return (out + 0.5).floor_().clamp_(0, 255)


class GpuShot:
    """frame(f) -> BGR uint8 (numpy) of one photo shot, drawn on `device`."""

    def __init__(self, sw, device):
        torch = _t()
        self.sw, self.dev = sw, device
        self.src = _compact(sw.src, device)                  # 8-bit on the device; float32 per frame (frame_t)
        ys = torch.arange(sw.oh, dtype=torch.float64, device=device)
        xs = torch.arange(sw.ow, dtype=torch.float64, device=device)
        self.xs, self.ys = xs, ys
        # each region's feather is photo-sized but zero outside the region: only the part around it goes to the
        # device (one or two 8K float32 masks a shot were ~0.4 GB), sampled at the same points shifted by its corner
        self.feathers = {id(r): _crop_nonzero(r.feather, device, FEATHER_MIN) for r in sw.regions}
        self.k = R.grid_scale((sw.oh, sw.ow))
        sky = getattr(sw, "sky", None)
        self.sky = (GpuSky(sky, device, self.src if sky.src is sw.src else None)   # (the same photo: one copy)
                    if sky is not None else None)
        # depth parallax (per pixel, parallax/depthwarp_gpu.py): the shot's surface is sampled through its maps
        par = getattr(sw, "par", None)
        self.pw = None
        if par is not None and hasattr(par, "inv") and not hasattr(par, "homographies"):
            from tour_worker.parallax.depthwarp_gpu import GpuDepthWarp
            self.pw = GpuDepthWarp(par, device)

    # ---- maps -------------------------------------------------------------------------------
    def maps(self, m: np.ndarray, r0=0, r1=None, c0=0, c1=None):
        """homography_maps on the device: OUTPUT px -> SOURCE px for rows r0:r1, cols c0:c1, float32
        (each projective term a row part plus a column part, as on the CPU)."""
        torch = _t()
        x, y = self.xs[c0:c1], self.ys[r0:r1]
        ax, ay = (m[0, 0] * x).to(torch.float32), (m[0, 1] * y + m[0, 2]).to(torch.float32)
        bx, by = (m[1, 0] * x).to(torch.float32), (m[1, 1] * y + m[1, 2]).to(torch.float32)
        mx = ay[:, None] + ax[None, :]
        my = by[:, None] + bx[None, :]
        if not (m[2, 0] == 0 and m[2, 1] == 0 and m[2, 2] == 1):
            wx, wy = (m[2, 0] * x).to(torch.float32), (m[2, 1] * y + m[2, 2]).to(torch.float32)
            wgt = wy[:, None] + wx[None, :]
            mx, my = mx / wgt, my / wgt
        return mx, my

    # ---- motion regions (motion.region.apply_regions on tensors) ---------------------------
    def _screen_box(self, r, mx, my):
        torch = _t()
        h, w = mx.shape
        ys, xs = R._sample_grid(h, w, R.ROI_PROBE, R.ROI_PROBE)
        iy, ix = torch.as_tensor(ys, device=self.dev), torch.as_tensor(xs, device=self.dev)
        pu = mx.index_select(0, iy).index_select(1, ix).cpu().numpy()
        pv = my.index_select(0, iy).index_select(1, ix).cpu().numpy()
        spacing = max([1e-6] + [float(np.median(np.abs(np.diff(c, axis=ax)))) for c, ax in ((pu, 1), (pv, 0))
                                if c.shape[ax] > 1])
        return R.probe_box(r, pu, pv, ys, xs, h, w), R.ROI_PROBE / spacing

    def _coarse_eval(self, r, fn, n_out, mx, my, step, box, origin, frame_shape):
        torch = _t()
        oy, ox = origin
        ys, xs = R._sample_grid(*frame_shape, *step)
        r0, r1, c0, c1 = box
        i0, i1 = np.searchsorted(ys, r0, "right") - 1, np.searchsorted(ys, r1 - 1, "left")
        j0, j1 = np.searchsorted(xs, c0, "right") - 1, np.searchsorted(xs, c1 - 1, "left")
        iy = torch.as_tensor(ys[i0:i1 + 1] - oy, device=self.dev)
        ix = torch.as_tensor(xs[j0:j1 + 1] - ox, device=self.dev)
        cu = mx.index_select(0, iy).index_select(1, ix).to(torch.float64)
        cv = my.index_select(0, iy).index_select(1, ix).to(torch.float64)
        cell = 1.0
        for c in (cu, cv):
            for ax in (0, 1):
                if c.shape[ax] > 1:
                    cell = max(cell, float(torch.diff(c, dim=ax).abs().max()))
        mg = 1.5 * cell
        need = (cu >= r.x0 - mg) & (cu <= r.x0 + r.bw + mg) & (cv >= r.y0 - mg) & (cv <= r.y0 + r.bh + mg)
        anyneed = bool(need.any())
        vals = fn(cu[need], cv[need]) if anyneed else [None] * n_out
        G = (slice(int(ys[i0]), int(ys[i1]) + 1), slice(int(xs[j0]), int(xs[j1]) + 1))
        # the full-res pixels' positions in the coarse grid (motion.region._coarse_grid's np.interp,
        # piecewise linear over the uneven last cell), made here on the device: built on the CPU and
        # uploaded per region per frame (up to 2 x 32 MB at 4K) they were most of a frame's time
        fx = self._grid_pos(xs, step[1], frame_shape[1])[G[1]] - float(j0)
        fy = self._grid_pos(ys, step[0], frame_shape[0])[G[0]] - float(i0)
        lx, ly = torch.broadcast_tensors(fx[None, :], fy[:, None])
        out = []
        for k, val in enumerate(vals):
            if val is None:
                out.append(None)
                continue
            c = torch.full(cu.shape, 1.0 if k == 2 else 0.0, dtype=torch.float32, device=self.dev)
            c[need] = val.to(torch.float32) if torch.is_tensor(val) else torch.tensor(float(val), device=self.dev)
            out.append(_sample(c, lx, ly, "border"))
        if not anyneed and n_out >= 2:
            z = torch.zeros(lx.shape, dtype=torch.float32, device=self.dev)
            out[:2] = [z, z]
        Rs = (slice(G[0].start - oy, G[0].stop - oy), slice(G[1].start - ox, G[1].stop - ox))
        return Rs, out

    def _grid_pos(self, pts: np.ndarray, step: int, n: int):
        """np.interp(arange(n), pts, arange(len(pts))) as a float32 device vector, cached."""
        torch = _t()
        cache = self.__dict__.setdefault("_gpos", {})
        key = (len(pts), int(pts[-1]), step, n)
        if key not in cache:
            p = torch.as_tensor(pts, dtype=torch.float64, device=self.dev)
            x = torch.arange(n, dtype=torch.float64, device=self.dev)
            k = (torch.bucketize(x, p, right=True) - 1).clamp_(0, len(pts) - 2)
            cache[key] = (k + (x - p[k]) / (p[k + 1] - p[k])).to(torch.float32)
        return cache[key]

    def apply_regions(self, mx, my, t: float, origin, frame_shape, clk=None):
        """motion.region.apply_regions on device maps (in place); returns the gain or None."""
        torch = _t()
        gain = None
        k = self.k
        oy, ox = origin
        tick = clk or (lambda name: None)
        for r in self.sw.regions:
            box, screen_per_src = self._screen_box(r, mx, my)
            tick("screen_box")
            if box is None:
                continue
            st = R.adaptive_step(r, R.field_step(r.effect, k), screen_per_src, k)
            gbox = (box[0] + oy, box[1] + oy, box[2] + ox, box[3] + ox)
            smooth = R.smooth_step(r.effect, k)
            irr = None
            if max(st) > 1:
                Rs, (fdx, fdy, fb) = self._coarse_eval(r, lambda u, v: r.fields(u, v, t), 3, mx, my, st, gbox,
                                                       origin, frame_shape)
            elif smooth:
                Rs, (irr,) = self._coarse_eval(r, lambda u, v: (r.calm_irregular(u, v, t),), 1, mx, my, smooth,
                                               gbox, origin, frame_shape)
            else:
                Rs = (slice(box[0], box[1]), slice(box[2], box[3]))
            tick("coarse_fields")
            u, v = mx[Rs], my[Rs]
            fe, fx0, fy0 = self.feathers[id(r)]
            w = _sample(fe, u - fx0, v - fy0, "zeros")
            ww = torch.where(w > FEATHER_MIN, w, torch.zeros_like(w)).to(torch.float64)
            if not bool((ww > 0).any()):
                continue
            u64, v64 = u.to(torch.float64), v.to(torch.float64)
            if max(st) <= 1:
                dx, dy, b = r.fields(u64, v64, t, None if irr is None else irr.to(torch.float64))
            else:
                dx, dy = fdx.to(torch.float64), fdy.to(torch.float64)
                b = fb.to(torch.float64) if fb is not None else None
            if b is not None:
                if gain is None:
                    gain = torch.ones(mx.shape, dtype=torch.float32, device=self.dev)
                gain[Rs] = gain[Rs] * (1.0 + ww * (b - 1.0)).to(torch.float32)
            mx[Rs] = (u64 - ww * dx).to(torch.float32)
            my[Rs] = (v64 - ww * dy).to(torch.float32)
            tick("displace")
        return gain

    # ---- the frame ---------------------------------------------------------------------------
    def frame(self, f: int) -> np.ndarray:
        return self.frame_t(f).cpu().numpy()

    def frame_t(self, f: int, stats: dict | None = None):
        """Frame f as a uint8 (oh, ow, 3) tensor on the device. The moving sky (CPU, OpenCV - it
        releases the GIL) is made before the GPU lock, so parallel encoders make theirs at once."""
        import time
        torch = _t()
        sw = self.sw
        t0 = time.perf_counter()
        t1 = time.perf_counter()
        with draw_slot(self.dev), torch.no_grad():
            t2 = time.perf_counter()
            clk = _Clock(self.dev, stats)
            # the sky on the device too (GpuSky): the CPU is left to the encoders
            src = self.sky.frame(f / sw.fps) if self.sky is not None else self.src.to(torch.float32)
            if self.sky is not None:
                clk("sky")

            def draw(m, fr=None, blur=False):
                par = self.pw.maps(m, f if fr is None else fr, sw.ow, sw.oh, blur, clk) if self.pw is not None else None
                if par is None:
                    mx, my = self.maps(m)
                    alpha = bgx = bgy = None
                else:                       # the surface slid by the photo's depth (and what it uncovered)
                    mx, my, alpha, bgx, bgy = par
                img = _sample(src, mx, my, "border")                        # (oh, ow, 3)
                clk("base")
                win = sw.window(m) if sw.regions else None
                clk("window")
                if win is not None:
                    r0, r1, c0, c1 = win
                    wx, wy = mx[r0:r1, c0:c1].clone(), my[r0:r1, c0:c1].clone()
                    gain = self.apply_regions(wx, wy, f / sw.fps, (r0, c0), (sw.oh, sw.ow), clk)
                    patch = _sample(src, wx, wy, "border")
                    if gain is not None:
                        patch = patch * gain[..., None]
                    img[r0:r1, c0:c1] = patch
                    clk("patch")
                if alpha is not None:
                    img = self.pw.blend(img, alpha, bgx, bgy)
                    clk("parallax")
                return img

            # motion blur (client review item 7), as on the CPU path (ShotWarp._blurred): the mean
            # of the camera warps at the shutter's instants; regions and sky keep frame f's time
            n = sw.blur_n[f] if getattr(sw, "blur_n", None) is not None else 1
            if n > 1:
                from tour_worker.render.frames import blur_offsets
                img = None
                for o in blur_offsets(n, sw.blur.shutter):
                    one = draw(sw._homography_of(sw.state_at(f + o)), fr=f + o, blur=True)
                    img = one if img is None else img + one
                img = img / n
            else:
                img = draw(sw.homography(f))
            out = torch.round(img).clamp_(0, 255).to(torch.uint8)
            clk("out")
        if self.dev.type == "cuda" and draw_slots() > 1:
            out.record_stream(torch.cuda.current_stream(self.dev))     # (drawn on a slot's stream, used on this one)
        if stats is not None:
            t3 = time.perf_counter()
            _add(stats, sky_s=t1 - t0, gpu_wait_s=t2 - t1, gpu_draw_s=t3 - t2)
        return out


_STATS_LOCK = threading.Lock()
# per-step times of a frame (draw_base, draw_sky, ...): each reading waits for the device, ~10 waits a frame that
# leave the GPU idle while the next step is queued - only when TOUR_DRAW_PROFILE=1 (the frame's total, gpu_draw_s,
# is always recorded; without the waits it is the time the frame held the GPU lock, not the device's time)
DRAW_PROFILE = os.environ.get("TOUR_DRAW_PROFILE", "").strip().lower() in ("1", "true", "yes")
_PROFILE_JOB = threading.Event()     # set for one render whose request asks for draw_profile (render/direct.py)


def _compact(a: np.ndarray, device):
    """A photo-sized array on the device as compactly as it is exact: 8-bit stays 8-bit, else float32."""
    torch = _t()
    t = torch.as_tensor(np.ascontiguousarray(a), device=device)
    return t if t.dtype == torch.uint8 else t.to(torch.float32)


def _crop_nonzero(a: np.ndarray, device, above: float = 0.0, margin: int = 2):
    """(tensor, x0, y0): the part of a 2-D float mask around its pixels over `above` (plus `margin` px of the mask
    around them), float32 on the device. Sampled bilinearly with a zero border, it reads what the whole mask would
    wherever that is over `above` (further out the whole mask is at most `above`, the crop 0)."""
    torch = _t()
    big = a > above
    rows, cols = np.flatnonzero(big.any(axis=1)), np.flatnonzero(big.any(axis=0))
    del big
    if len(rows) == 0:                                   # nothing: a 2 x 2 of zeros far away samples 0 everywhere
        return torch.zeros((2, 2), dtype=torch.float32, device=device), -1e9, -1e9
    h, w = a.shape[:2]
    y0, y1 = max(0, int(rows[0]) - margin), min(h, int(rows[-1]) + 1 + margin)
    x0, x1 = max(0, int(cols[0]) - margin), min(w, int(cols[-1]) + 1 + margin)
    if y1 - y0 < 2 or x1 - x0 < 2:                       # (one row or column would map every point to it)
        y0, y1 = (y0, y1) if y1 - y0 >= 2 else (max(0, y1 - 2), max(0, y1 - 2) + 2)
        x0, x1 = (x0, x1) if x1 - x0 >= 2 else (max(0, x1 - 2), max(0, x1 - 2) + 2)
    t = torch.as_tensor(np.ascontiguousarray(a[y0:y1, x0:x1]), device=device).to(torch.float32)
    return t, float(x0), float(y0)


class _Clock:
    """Per-step time inside a frame's GPU section: waits for the device before each reading (calls
    are asynchronous - otherwise a step's time lands on whichever step syncs next). Off unless DRAW_PROFILE."""

    def __init__(self, dev, stats):
        import time
        self.dev, self.stats, self.time = dev, stats, time
        self.t = time.perf_counter()

    def __call__(self, name: str) -> None:
        if self.stats is None or not (DRAW_PROFILE or _PROFILE_JOB.is_set()):
            return
        torch = _t()
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)
        now = self.time.perf_counter()
        _add(self.stats, **{"draw_" + name: now - self.t})
        self.t = now


def _add(stats: dict, **kw) -> None:
    with _STATS_LOCK:
        for k, v in kw.items():
            stats[k] = stats.get(k, 0.0) + v

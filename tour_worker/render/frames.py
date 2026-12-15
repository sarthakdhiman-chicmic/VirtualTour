"""Every frame of a shot, drawn with OpenCV (ShotWarp): the camera (ken_burns, keyframe_path or
compound; projection crop with roll, or rotate) as one homography from output to source pixels,
beat-sync retiming (time_warp) and zoom punches, and the shot's motion regions.

Frame f of a shot with n rendered frames is the camera at t = f / (n - 1). The whole frame is
warped with warpPerspective (exact homography from tour_worker.render.camera_path, linear
interpolation); where a motion region can be on screen, that window is redrawn with one cv2.remap
whose maps are the camera homography plus the regions' displacement (tour_worker.motion.region),
so the content moves inside its masks with a single resample. Regions too faint to read on screen
are dropped (visible_motion_px).
"""
import os

import cv2
import numpy as np

import math

from tour_worker.render.camera_path import (KeyframePath, base_window, roll_fit_scale, rotate_homography, DEFAULT_HFOV_DEG,
                                 time_warp_at)
from tour_worker.motion.loader import load_regions
from tour_worker.motion.region import ROI_PROBE, apply_regions, field_align, grid_scale, probe_box
from tour_worker.cpus import usable_cpus
from tour_worker.errors import WorkerError
from tour_worker.io.images import prepared_scales

def crop_roll_homography(cx, cy, zoom, roll_deg, src_w, src_h, out_w, out_h):
    """OUTPUT px -> SOURCE px for a crop window rolled by roll_deg about the frame centre and scaled
    by roll_fit_scale, exactly as the old browser renderer drew it (CSS rotate(roll) scale(fit)
    about the centre over the window)."""
    bw, bh = base_window(src_w, src_h, out_w, out_h)
    w = bw / zoom * src_w
    h = bh / zoom * src_h
    k = w / out_w                                 # source px per unrotated output px
    th = math.radians(roll_deg)
    f = roll_fit_scale(th, out_w, out_h)
    c, s_ = math.cos(-th) / f, math.sin(-th) / f  # q = centre + R(-th)(p - centre) / f
    ox, oy = out_w / 2, out_h / 2
    a = [[c, -s_, ox - c * ox + s_ * oy], [s_, c, oy - s_ * ox - c * oy], [0.0, 0.0, 1.0]]
    left, top = cx * src_w - w / 2, cy * src_h - h / 2
    m = [[k, 0.0, left], [0.0, k, top], [0.0, 0.0, 1.0]]
    return (np.array(m) @ np.array(a)).tolist()


def homography_maps(m: np.ndarray, grid: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Source sampling maps (float32) for OUTPUT px -> SOURCE px homography m, on a regular grid
    (meshgrid of output cols / rows). Each of the three projective terms is a column part plus a
    row part, computed in float64 per row / col and summed per pixel in float32 (remap resolves
    1/32 px; this differs from all-float64 by < 0.001 px) - full-frame float64 passes were the
    frame drawing's main memory traffic."""
    x = np.asarray(grid[0][0], np.float64)          # output cols
    y = np.asarray(grid[1][:, 0], np.float64)       # output rows
    ax, ay = (m[0, 0] * x).astype(np.float32), (m[0, 1] * y + m[0, 2]).astype(np.float32)
    bx, by = (m[1, 0] * x).astype(np.float32), (m[1, 1] * y + m[1, 2]).astype(np.float32)
    map_x = ay[:, None] + ax[None, :]
    map_y = by[:, None] + bx[None, :]
    if not (m[2, 0] == 0 and m[2, 1] == 0 and m[2, 2] == 1):     # projective (rotate): divide by w
        wx, wy = (m[2, 0] * x).astype(np.float32), (m[2, 1] * y + m[2, 2]).astype(np.float32)
        w = wy[:, None] + wx[None, :]
        np.divide(map_x, w, out=map_x)
        np.divide(map_y, w, out=map_y)
    return map_x, map_y


_EASINGS = {"linear": lambda t: t, "ease_in": lambda t: t * t,
            "ease_out": lambda t: 1 - (1 - t) * (1 - t), "ease_in_out": lambda t: t * t * (3 - 2 * t)}


def ken_burns_frames(cam, n: int, ts: list | None = None) -> list:
    """Plan <= 1.2 "ken_burns" cameras (start -> end with easing), exactly as the browser drew
    them (the old renderer's cameraAt): centre linear, zoom in log space, roll linear."""
    ease = _EASINGS.get(getattr(cam, "easing", None) or "ease_in_out", _EASINGS["ease_in_out"])
    a, b = cam.start, cam.end
    out = []
    for f in range(n):
        p = ease(max(0.0, min(1.0, ts[f] if ts is not None else f / max(1, n - 1))))
        z = a.zoom * (b.zoom / a.zoom) ** p if a.zoom > 0 and b.zoom > 0 else a.zoom + (b.zoom - a.zoom) * p
        r0, r1 = getattr(a, "roll_deg", None) or 0.0, getattr(b, "roll_deg", None) or 0.0
        out.append(((a.cx + (b.cx - a.cx) * p, a.cy + (b.cy - a.cy) * p, z), r0 + (r1 - r0) * p))
    return out


def camera_frames(shot, n: int, out_w: int, out_h: int, fps: float) -> list:
    """A photo shot's camera on each of its n frames: [((cx, cy, zoom), roll_deg)], with the
    beat-sync time warp and zoom punches applied. The one place the frames are made: the render
    (ShotWarp) and the cut measurements (render/continuity.py) both use it."""
    from tour_worker.contract.plan import compound_path  # plan_io imports camera_path; avoid a cycle
    cam = shot.camera
    path = (compound_path(shot, out_w, out_h) if cam.type == "compound"
            else KeyframePath([k.model_dump() for k in cam.keyframes]) if cam.type == "keyframe_path"
            else None)                                   # ken_burns: start -> end
    path_s = getattr(cam, "path_s", None)
    if path_s and cam.type == "keyframe_path":
        # continuous cuts: the move at its planned pace, eased only at the tour's ends (camera_path.RAMP)
        from tour_worker.render.camera_path import path_time, ramp_profile
        us = [ramp_profile(cam.easing, path_time(path_s, f, fps)) for f in range(n)]
        frames = [(path.at_progress(u), path.roll_at_progress(u)) for u in us]
        if getattr(cam, "punches", None):
            frames = [((cx, cy, z * punch_scale(cam.punches, f / fps)), r) for f, ((cx, cy, z), r) in enumerate(frames)]
        return frames
    warp = getattr(cam, "time_warp", None)
    ts = [time_warp_at(warp, f / max(1, n - 1)) for f in range(n)]    # beat-sync retiming
    if path is None:
        frames = ken_burns_frames(cam, n, ts)
    else:
        rolls = ([path.roll_deg_at(t) for t in ts] if cam.type == "keyframe_path" else [0.0] * n)
        frames = list(zip((path.at(t) for t in ts), rolls))
    if getattr(cam, "punches", None):                                   # beat-sync punches
        frames = [((cx, cy, z * punch_scale(cam.punches, f / fps)), r) for f, ((cx, cy, z), r) in enumerate(frames)]
    return frames


def punch_scale(punches, t: float) -> float:
    """Zoom factor of the shot's punches at t s into the shot (beat sync): each rises over its
    attack (smoothstep) to 1 + amount at at_s and eases back over decay_s ((1-x)^2, fast then
    soft - a hit, not a breath). Zoom IN only, about the frame centre: the frame stays inside the
    window the planner validated."""
    z = 1.0
    for p in punches or []:
        dt = t - p.at_s
        if dt < 0:
            if p.attack_s <= 0 or dt <= -p.attack_s:
                continue
            x = 1.0 + dt / p.attack_s
            w = x * x * (3 - 2 * x)
        elif dt < p.decay_s:
            w = (1.0 - dt / p.decay_s) ** 2
        else:
            continue
        z *= 1.0 + p.amount * w
    return z


# A region whose motion would not read on screen is left still (the backend's rule "too small on
# screen to read as motion", applied with the real leaf-weighted mask and the real camera path;
# the backend sees only a bounding box). Review 2026-10-19: trees whose on-screen part was trunk,
# hedge or low branches - held still by leaf_weight - moved 0-0.6 px and failed the quality gate.
VISIBLE_MOTION_PX = 2.0         # = tools/quality/perceptual_quality LIMITS["motion_min_p95_px"], at 1080p


BOOST_EFFECTS = ("canopy_flutter", "foliage_sway")
BOOST_MAX = 2.5                 # a near-miss tree is strengthened at most this much ...
NEAR_MISS = 0.25                # ... from this share of the floor (1080p: 0.5 px) up
BOOST_HEADROOM = 1.1            # a little over the floor (the probe is a sample)


# trees (client review 2026-12-11 item 4: "Turkey Trot's trees still measure as still as the house walls"): they must
# read clearly at 4K - TREE_FLOOR_X x the floor, strengthened up to TREE_BOOST_MAX x; a tree that still falls short
# fails the render (never dropped), except a mask with no leaves to move (under TREE_NO_LEAVES_PX at 1080p: a trunk, a
# hedge, a shadow) or a crown under TREE_MIN_LEAF_SHARE of the photo. TOUR_TREE_MOTION_FAIL=0 turns the failure into a drop with a warning.
TREE_FLOOR_X = 1.5            # (was 2.5 on 2026-12-11; the client's Turkey Trot render then showed trees too strong, 2026-12-15)
TREE_BOOST_MAX = 9.0
TREE_CAP_X = 3.0              # a tree is eased down to this x the floor (12 px at 4K): the planner's own amplitude reached 22-34 px
TREE_NO_LEAVES_PX = 0.5
SHOT_PARALLAX_CAP: dict = {}     # shot id -> depth travel (px) the line check settled on; 0: drawn flat (render/direct.py, cleared per tour)
TREE_WALLS_FAIL = os.environ.get("TOUR_TREE_WALLS_FAIL", "0").lower() in ("1", "true", "yes", "on")   # tree_vs_walls under its ratio: a warning (render/direct.py)
EDGE_MARGIN_R = 1.15           # x the depth effect's largest slide (photo px): the window keeps this far inside the photo
EDGE_MIN_K = 0.9               # ... shrinking it by no more than this (a larger need is the depth check's to ease)
TREE_HEADROOM = 1.15           # a little over the travel floor (the probe is a sample)
TREE_MIN_LEAF_SHARE = 0.005     # of the photo: a smaller crown (Turkey Trot's patio speck, 0.2 %) is too small to read, and is dropped
TREE_FAIL = os.environ.get("TOUR_TREE_MOTION_FAIL", "1").lower() not in ("0", "false", "no", "off")


def visible_motion_px(ow: int, oh: int) -> float:
    """The readability floor for this output (reviewed at 1080p; scales with the short side)."""
    return VISIBLE_MOTION_PX * min(ow, oh) / 1080


# motion blur (client review 2026-11-20, item 7; plan output.motion_blur): min_px_f is reviewed at
# 1080p and scales with the output diagonal; samples are spaced at most BLUR_SAMPLE_PX apart
BLUR_REF_DIAG = math.hypot(1920, 1080)
BLUR_SAMPLE_PX = 0.5
BLUR_MIN_SAMPLES = 3


def blur_offsets(n: int, shutter: float) -> list[float]:
    """Fixed sub-frame instants (frames, about the frame's own instant) of an n-sample shutter."""
    return [shutter * ((i + 0.5) / n - 0.5) for i in range(n)]
MOTION_PROBE_FRAMES = 9
MOTION_PROBE_STEP = 6           # output px between probe points (exact field at each point)


def probe_frames(n: int) -> list[int]:
    return sorted({round(i * (n - 1) / (MOTION_PROBE_FRAMES - 1)) for i in range(MOTION_PROBE_FRAMES)})


def region_motion_px(sw, region, frames: list[int] | None = None) -> float:
    """How far a region's content moves on screen: p95 of its moving points' displacement
    (screen px), the most over the probe frames. Exact field on a coarse output grid."""
    xs = np.arange(0, sw.ow, MOTION_PROBE_STEP, dtype=np.float64)
    ys = np.arange(0, sw.oh, MOTION_PROBE_STEP, dtype=np.float64)
    grid = np.meshgrid(xs, ys)
    best = 0.0
    for f in probe_frames(sw.n) if frames is None else frames:
        bx, by = homography_maps(sw.homography(f), grid)
        scale = MOTION_PROBE_STEP / max(1e-9, float(np.median(np.abs(np.diff(bx, axis=1)))))
        mx, my = bx.copy(), by.copy()
        apply_regions(mx, my, [region], f / sw.fps, step=1)
        d = np.hypot(mx - bx, my - by)
        if (d > 0).any():
            best = max(best, float(np.percentile(d[d > 0], 95)) * scale)
    return best


class ShotWarp:
    """Everything needed to draw any frame of one shot (shared by the render, the parallel
    workers and tools/quality/perceptual_quality.py, so they cannot drift apart). Errors keep the
    code "prewarp" (unreadable image, wrong aspect) as before."""

    def __init__(self, plan, shot, n: int, images: str, warnings: list | None = None):
        cam = shot.camera
        self.shot, self.n, self.fps = shot, n, plan.output.fps
        self.ow, self.oh = plan.output.width, plan.output.height
        self.src = cv2.imread(os.path.join(images, shot.image_uri.split("/")[-1]), cv2.IMREAD_COLOR)
        if self.src is None:
            raise RuntimeError(f"prewarp: cannot read the image for shot {shot.shot_id}")
        if getattr(shot, "look", None):            # the tour's one look: matched to the hero photo (planner/look.py)
            from tour_worker.planner.look import apply_look
            self.src = apply_look(self.src, shot.look.model_dump())
        sh, sw = self.src.shape[:2]
        pw, ph = shot.source.width, shot.source.height
        if (sw, sh) != (pw, ph):
            # the same photo (same aspect) at another size - a different aspect means a different
            # image: refuse
            if abs(sw / sh - pw / ph) > 0.01 * (pw / ph):
                raise RuntimeError(f"prewarp: shot {shot.shot_id} image is {sw}x{sh}, plan says {pw}x{ph}")
            if sw < pw and prepared_scales(plan).get(shot.image_uri.split("/")[-1], 1.0) < 1.0:
                # a large photo prepared down to what this tour needs (io/images.prepared_scales):
                # drawn at that size, the motion amplitudes (source px) scaled with it
                k = sw / pw
                shot = shot.model_copy(update={"motion_regions": [
                    r.model_copy(update={"amplitude_px": r.amplitude_px * k}) for r in shot.motion_regions or []] or None})
                self.shot = shot
            else:                    # drawn at the plan's size, as the browser path did
                interp = cv2.INTER_AREA if sw > pw else cv2.INTER_CUBIC
                self.src = cv2.resize(self.src, (pw, ph), interpolation=interp)
                if warnings is not None:
                    warnings.append(f"image_resized:{shot.shot_id}:{sw}x{sh}->{pw}x{ph}")
                sw, sh = pw, ph      # the camera and the masks work on the photo as drawn, not as stored
        self.sw, self.sh = sw, sh
        self.rotate = cam.projection == "rotate"
        self.hfov = cam.hfov_deg if cam.hfov_deg is not None else DEFAULT_HFOV_DEG
        self.frames = camera_frames(shot, n, self.ow, self.oh, self.fps)
        from tour_worker.contract.plan import compound_path  # (avoids an import cycle)
        self._cam = cam
        self._path = (compound_path(shot, self.ow, self.oh) if cam.type == "compound"
                      else KeyframePath([k.model_dump() for k in cam.keyframes]) if cam.type == "keyframe_path"
                      else None)
        self.regions, region_warnings = load_regions(shot, images, sw, sh, self.src)
        # the sky (sky_drift): a layer under everything - each frame's photo is the moving sky
        # composited in first; a sky that cannot be prepared stays still (a warning, never a failure)
        self.sky = None
        for spec in [r for r in shot.motion_regions or [] if r.effect == "sky_drift"][:1]:
            try:
                from tour_worker.motion.sky import load_sky
                self.sky = load_sky(shot, spec, images, self.src, n / self.fps, self.ow, self.oh)
            except Exception as e:  # noqa: BLE001
                reason = str(e) if isinstance(e, FileNotFoundError) else f"error_{type(e).__name__}"
                region_warnings.append(f"motion_region_dropped:{shot.shot_id}:{spec.id}:{reason}")
        self.motion_px = {}
        keep = []
        for r in self.regions:
            px = region_motion_px(self, r)
            self.motion_px[r.spec.id] = px
            tree = r.effect == "canopy_flutter"
            floor = visible_motion_px(self.ow, self.oh) * (TREE_FLOOR_X if tree else 1.0)
            # a tree / plant under the floor is strengthened to it (client review item 12 / 2026-12-11 item 4:
            # "trees don't move" - most of Turkey Trot's trees were dropped at 2.6-3.8 px of a 4 px floor); a
            # plant under NEAR_MISS of its floor stays still. A tree that cannot be made to move that much is
            # not dropped: the render fails (below), unless its mask has no leaves to move (trunk, hedge)
            low = TREE_NO_LEAVES_PX * min(self.ow, self.oh) / 1080 if tree else NEAR_MISS * floor
            cap = TREE_BOOST_MAX if tree else BOOST_MAX
            amp0, px0 = r.amp, px
            if r.effect in BOOST_EFFECTS and low <= px < floor and px > 0:
                # strengthened to the floor; the guard around solid objects widens with the amplitude, so one step can fall
                # short - up to 4 steps, never past the cap x the plan's amplitude. Short at the end: the plan's amplitude stays
                for _ in range(4):
                    k = min(cap / max(1.0, r.amp / amp0), BOOST_HEADROOM * floor / px)
                    if k <= 1.001:
                        break
                    r.amp *= k
                    self._reweight(r)
                    px = region_motion_px(self, r)
                    if px >= floor:
                        break
                if px >= floor:
                    region_warnings.append(f"motion_region_boosted:{shot.shot_id}:{r.spec.id}:{r.amp / amp0:.2f}x")
                else:
                    r.amp, px = amp0, px0
                    self._reweight(r)
                self.motion_px[r.spec.id] = px
            if tree and px > TREE_CAP_X * floor / TREE_FLOOR_X:
                # a tree is not made to move more than TREE_CAP_X x the floor (12 px at 4K): eased down, never under the
                # floor. (The travel between frames is measured and reported - render/tree_check.py - but not chased with
                # amplitude: at a 0.5 Hz sway 3 px of travel took 5-8x the planned amplitude, 2026-12-15.)
                k = max(TREE_CAP_X * floor / TREE_FLOOR_X / px, floor / px)
                r.amp *= k
                self._reweight(r)
                px = region_motion_px(self, r)
                self.motion_px[r.spec.id] = px
                region_warnings.append(f"motion_region_eased:{shot.shot_id}:{r.spec.id}:{k:.2f}x")
            if tree:
                self.tree_floor_px = floor
                if px >= floor:
                    region_warnings.append(f"tree_motion:{shot.shot_id}:{r.spec.id}:{px:.1f}px:floor_{floor:.1f}px:travel_in_walls_check")
                elif px >= low and TREE_FAIL and float((r.feather > 0).mean()) >= TREE_MIN_LEAF_SHARE:
                    raise WorkerError("tree_motion_too_faint",
                                      f"shot {shot.shot_id} tree {r.spec.id} moves {px:.1f} px on screen (needs {floor:.1f} px)")
            # fire lives mostly in its light (2026-10-21): the displacement floor does not apply
            if r.effect == "fire_flicker" or px >= floor:
                keep.append(r)
            else:
                region_warnings.append(f"motion_region_dropped:{shot.shot_id}:{r.spec.id}:faint_{px:.1f}px")
        self.regions = keep
        if warnings is not None:
            warnings.extend(region_warnings)
        self.grid = (np.meshgrid(np.arange(self.ow, dtype=np.float64), np.arange(self.oh, dtype=np.float64))
                     if self.regions else None)
        self.align = field_align(self.regions, grid_scale((self.oh, self.ow)))
        self.probe_ys = np.unique(np.r_[np.arange(0, self.oh, ROI_PROBE), self.oh - 1])
        self.probe_xs = np.unique(np.r_[np.arange(0, self.ow, ROI_PROBE), self.ow - 1])   # (before the blur plan draws)
        # depth parallax (client review 2026-11-20, item 10; plan output.parallax): the photo's rigid
        # layers slide against each other the way the move goes (tour_worker/parallax); its inputs are
        # prepared by the render job (parallax/prepare.py). A shot that cannot have it is drawn flat.
        self.par, self.par_dynamic = None, set()
        self._images, self._plan_par = images, getattr(plan.output, "parallax", None)
        if self._plan_par is not None:
            cap = SHOT_PARALLAX_CAP.get(shot.shot_id, self._plan_par.cap_px)   # (eased / dropped by the line check: render/direct.py)
            if cap > 0:
                self.set_parallax_cap(cap, warnings)
        # motion blur: whether each frame blurs is decided once, before the first frame (blur_plan)
        self.blur = getattr(plan.output, "motion_blur", None)
        self.blur_n = None              # per frame: shutter samples (1 = drawn as without blur)
        self.blur_extent = None         # per frame: on-screen travel while the shutter is open, px
        if self.blur is not None and self._path is not None:
            self.blur_n = self.blur_plan(warnings)

    def set_parallax_cap(self, cap: float, warnings: list | None = None) -> None:
        """Build (or rebuild) the shot's depth drawer at `cap` px of near-far travel; cap 0: the shot is drawn flat.
        The render's line check eases a shot whose long line bends (render/direct._lines_stay_straight)."""
        self.par, self.par_dynamic = None, set()
        par, shot, sw = self._plan_par, self.shot, self.sw
        from tour_worker.parallax.prepare import depth_wanted
        if par is None or cap <= 0 or not depth_wanted(shot):      # exterior shots: flat
            return
        try:
            if getattr(par, "method", "depth") == "layers":
                from tour_worker.parallax.shot import ShotParallax as Drawer
            else:                                       # per pixel (option B, user 2026-11-30)
                from tour_worker.parallax.depthwarp import ShotDepthWarp as Drawer
            self.par = Drawer(self._images, shot.image_uri.split("/")[-1], self.src, self.frames, cap, self.move_progress)
            # layers with live content: all under a moving sky (its cloud shadows fall on the ground
            # and the house), else those a motion region reaches
            pad = 0.02 * sw                                 # (the regions' sway reaches a little past their box)
            boxes = [(r.x0 - pad, r.y0 - pad, r.x0 + r.bw + pad, r.y0 + r.bh + pad) for r in self.regions]
            self.par_dynamic = {i for i in range(len(self.par.c))
                                if self.sky is not None or self.par.touches(i, boxes)}
        except Exception as e:  # noqa: BLE001 - parallax is an addition: without it the shot is as before
            self.par = None
            if warnings is not None:
                warnings.append(f"enhancement_dropped:{shot.shot_id}:parallax:error_{type(e).__name__}:{str(e)[:120]}")

    def _reweight(self, r) -> None:
        """A tree whose amplitude changed gets its hold-still weights again at that amplitude: the guard around solid
        objects (railings, poles, walls) is sized by the motion's reach, so a stronger sway must keep further from
        them or it drags them along (Turkey Trot 2026-12-15: balusters warping beside boosted trees)."""
        raw = getattr(r, "raw", None)
        if raw is not None and r.effect == "canopy_flutter":
            from tour_worker.motion.canopy import leaf_weight
            r.feather, r.solid = leaf_weight(self.src, raw, float(r.amp))

    def homography(self, f: int) -> np.ndarray:
        return self._homography_of(self.frames[f])

    def _inside(self, m: np.ndarray) -> np.ndarray:
        """m (output px -> photo px) with its window kept EDGE_MARGIN_R x the depth effect's largest slide inside the photo:
        a window reaching the photo's edge (a move ending on the whole photo, zoom ~1) had its edge drawn from beyond the
        photo, its last row or column repeated as streaks (Bella Vista staircase 2026-12-15). The window shrinks about
        its centre by the least that keeps it in - a few % at most, only on shots drawn with depth."""
        mpx = float(getattr(self.par, "shift_px", 0.0) or 0.0) if getattr(self, "par", None) is not None else 0.0
        if mpx <= 0:
            return m
        margin = EDGE_MARGIN_R * mpx
        pts = m @ np.array([[self.ow / 2, 0, self.ow, 0, self.ow], [self.oh / 2, 0, 0, self.oh, self.oh], [1, 1, 1, 1, 1]], float)
        pts = pts[:2] / pts[2]
        cx, cy = pts[:, 0]
        k = 1.0
        for x, y in pts[:, 1:].T:
            for d, lo, hi in ((x - cx, cx - margin, self.sw - margin - cx), (y - cy, cy - margin, self.sh - margin - cy)):
                room = lo if d < 0 else hi
                if abs(d) > 1e-6 and room > 0 and abs(d) > room:
                    k = min(k, room / abs(d))
        k = max(k, EDGE_MIN_K)
        if k >= 1.0:
            return m
        c = np.array([[1, 0, self.ow / 2], [0, 1, self.oh / 2], [0, 0, 1]], float)
        return m @ c @ np.diag([k, k, 1.0]) @ np.linalg.inv(c)

    def maps(self, f: int, step: int | None = None):
        """Full-frame (map_x, map_y, gain or None) of frame f with the motion regions applied
        (the reference for tools/quality/perceptual_quality.py; frame() only builds the moving window)."""
        map_x, map_y = homography_maps(self.homography(f), self.grid)
        gain = apply_regions(map_x, map_y, self.regions, f / self.fps, step=step)
        return map_x, map_y, gain

    def window(self, m: np.ndarray):
        """(r0, r1, c0, c1): the part of the frame where any region can be, aligned so the
        regions' coarse field grids fit inside; None when no region is on screen."""
        px, py = np.meshgrid(self.probe_xs.astype(np.float64), self.probe_ys.astype(np.float64))
        pu, pv = homography_maps(m, (px, py))
        boxes = [b for r in self.regions
                 if (b := probe_box(r, pu, pv, self.probe_ys, self.probe_xs, self.oh, self.ow)) is not None]
        if not boxes:
            return None
        a = self.align
        r0, c0 = min(b[0] for b in boxes) // a * a, min(b[2] for b in boxes) // a * a
        r1 = min(self.oh - 1, -(-(max(b[1] for b in boxes) - 1) // a) * a) + 1
        c1 = min(self.ow - 1, -(-(max(b[3] for b in boxes) - 1) // a) * a) + 1
        return r0, r1, c0, c1

    def _homography_of(self, state) -> np.ndarray:
        (cx, cy, z), r = state
        return self._inside(np.array(rotate_homography(cx, cy, z, self.sw, self.sh, self.ow, self.oh, self.hfov) if self.rotate
                                     else crop_roll_homography(cx, cy, z, r, self.sw, self.sh, self.ow, self.oh)))

    def state_at(self, fr: float):
        """The camera ((cx, cy, zoom), roll) at fractional frame fr - the formulas of camera_frames
        (which holds whole frames): with path_s the move at its planned pace, else the plan's timing."""
        fr = min(float(self.n - 1), max(0.0, fr))
        cam, path = self._cam, self._path
        ps = getattr(cam, "path_s", None)
        if ps and cam.type == "keyframe_path":
            from tour_worker.render.camera_path import ramp_profile
            u = ramp_profile(getattr(cam.easing, "value", cam.easing), min(1.0, fr / self.fps / ps))
            (cx, cy, z), roll = path.at_progress(u), path.roll_at_progress(u)
        else:
            t = time_warp_at(getattr(cam, "time_warp", None), fr / max(1, self.n - 1))
            cx, cy, z = path.at(t)
            roll = path.roll_deg_at(t) if cam.type == "keyframe_path" else 0.0
        if getattr(cam, "punches", None):
            z *= punch_scale(cam.punches, fr / self.fps)
        return (cx, cy, z), roll

    def move_progress(self, fr: float) -> float:
        """The planned move's progress (0..1) at fractional frame fr: with path_s its planned pace
        (ramp_profile), else the shot's own time - the parallax slide follows it."""
        cam = self._cam
        ps = getattr(cam, "path_s", None)
        if ps and cam.type == "keyframe_path":
            from tour_worker.render.camera_path import ramp_profile
            return ramp_profile(getattr(cam.easing, "value", cam.easing), min(1.0, max(0.0, fr) / self.fps / ps))
        return min(1.0, max(0.0, fr / max(1, self.n - 1)))

    def blur_extent_px(self, f: int) -> float:
        """How far the picture travels on screen while the shutter is open around frame f: RMS
        over a 3x3 grid of screen points, output px."""
        half = self.blur.shutter / 2
        m = self.homography(f)
        a = np.linalg.inv(self._homography_of(self.state_at(f - half)))
        b = np.linalg.inv(self._homography_of(self.state_at(f + half)))
        xs, ys = np.meshgrid(np.linspace(0, self.ow, 3), np.linspace(0, self.oh, 3))
        p = np.stack([xs.ravel(), ys.ravel(), np.ones(9)])
        q = m @ p                                           # the source points on screen at f
        pa, pb = a @ q, b @ q
        d = pa[:2] / pa[2] - pb[:2] / pb[2]
        return float(np.sqrt((d * d).sum(axis=0).mean()))

    def blur_plan(self, warnings: list | None = None) -> list[int] | None:
        """Shutter samples per frame (1: drawn exactly as without blur), or None when the shot cannot
        blur (the reason is a warning; the shot renders as without blur)."""
        try:
            k = math.hypot(self.ow, self.oh) / BLUR_REF_DIAG
            floor = self.blur.min_px_f * k * self.blur.shutter      # extent at the threshold speed
            out, self.blur_extent = [], []
            for f in range(self.n):
                e = self.blur_extent_px(f)
                self.blur_extent.append(e)
                out.append(1 if e <= floor else
                           int(min(self.blur.max_samples, max(BLUR_MIN_SAMPLES, math.ceil(e / BLUR_SAMPLE_PX) + 1))))
            if max(out) > 1:                                # pre-flight: draw the fastest frame once
                f = int(np.argmax(out))
                self._blurred(f, out[f])
            return out
        except Exception as e:  # noqa: BLE001 - blur is an addition: without it the shot is as before
            if warnings is not None:
                warnings.append(f"enhancement_dropped:{self.shot.shot_id}:motion_blur:error_{type(e).__name__}")
            return None

    def frame(self, f: int, step: int | None = None) -> np.ndarray:
        """Frame f: the plain frame (_draw), or with motion blur the mean of its shutter samples."""
        if self.blur_n is not None and self.blur_n[f] > 1 and step is None:
            try:
                return self._blurred(f, self.blur_n[f])
            except Exception:  # noqa: BLE001 - this process draws the rest of the shot unblurred
                self.blur_n = None
        return self._draw(self.homography(f), f, step)

    def _blurred(self, f: int, samples: int) -> np.ndarray:
        """Mean of `samples` warps at fixed instants across the shutter; the motion regions and the
        sky keep frame f's own time (their motion within one shutter is far below a pixel)."""
        acc = None
        for o in blur_offsets(samples, self.blur.shutter):
            img = self._draw(self._homography_of(self.state_at(f + o)), f, fr=f + o).astype(np.float32)
            acc = img if acc is None else acc + img
        return (acc / samples + 0.5).astype(np.uint8)

    def _draw(self, m: np.ndarray, f: int, step: int | None = None, fr: float | None = None) -> np.ndarray:
        """The camera warp m of the whole frame, then the window with moving regions (at frame f's
        time) redrawn through the displaced maps (warpPerspective and remap agree within 1 level).
        With parallax: the layers at fractional frame fr (default f), the live content per layer."""
        src = self.sky.frame(f / self.fps) if self.sky is not None else self.src
        if self.par is not None and not hasattr(self.par, "homographies"):
            # per pixel: the live photo (sky, motion regions moved to this frame) is what it samples
            img = self._live_src(f, step, src) if self.regions else src
            return self.par.draw(m, f if fr is None else fr, self.ow, self.oh, img)
        if self.par is not None:
            dyn = self.par_dynamic
            live = None
            if dyn:
                img = self._live_src(f, step, src)          # once a frame, warped by every layer that shows it
                live = lambda i, mi, box: self._warp_box(img, mi, box) if i in dyn else None   # noqa: E731
            return self.par.draw(m, f if fr is None else fr, self.ow, self.oh, live)
        frame = cv2.warpPerspective(src, m, (self.ow, self.oh), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
        win = self.window(m) if self.regions else None
        if win is None:
            return frame
        frame[win[0]:win[1], win[2]:win[3]] = self._region_patch(m, win, f, step, src)
        return frame

    @staticmethod
    def _warp_box(img: np.ndarray, m: np.ndarray, box) -> np.ndarray:
        """img through m (output px -> img px) over the output box (r0, r1, c0, c1); m may be the
        box's own (map x, map y) in img px (a bent parallax layer)."""
        if isinstance(m, tuple):
            return cv2.remap(img, m[0], m[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        r0, r1, c0, c1 = box
        mm = m @ np.array([[1, 0, c0], [0, 1, r0], [0, 0, 1]], float)
        return cv2.warpPerspective(img, mm, (c1 - c0, r1 - r0), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)

    def _live_src(self, f: int, step, src) -> np.ndarray:
        """The photo (or the sky frame) with the motion regions moved to frame f's time, in photo px:
        the regions' box redrawn through the identity map plus their displacement (parallax shots draw
        it once a frame; each layer then warps it with its own homography)."""
        if not self.regions:
            return src
        if getattr(self, "_src_box", None) is None:
            a = field_align(self.regions, grid_scale((self.sh, self.sw)))
            pad = max(r.amp for r in self.regions) * 2 + 4
            x0 = max(0, int(min(r.x0 for r in self.regions) - pad))
            y0 = max(0, int(min(r.y0 for r in self.regions) - pad))
            x1 = min(self.sw, int(max(r.x0 + r.bw for r in self.regions) + pad) + 1)
            y1 = min(self.sh, int(max(r.y0 + r.bh for r in self.regions) + pad) + 1)
            r0, c0 = y0 // a * a, x0 // a * a
            r1 = min(self.sh - 1, -(-(y1 - 1) // a) * a) + 1
            c1 = min(self.sw - 1, -(-(x1 - 1) // a) * a) + 1
            self._src_box = (r0, r1, c0, c1)
        r0, r1, c0, c1 = self._src_box
        map_x, map_y = np.meshgrid(np.arange(c0, c1, dtype=np.float32), np.arange(r0, r1, dtype=np.float32))
        gain = apply_regions(map_x, map_y, self.regions, f / self.fps, step=step, origin=(r0, c0),
                             frame_shape=(self.sh, self.sw))
        patch = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if gain is not None:
            patch = np.clip(patch.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)
        out = src.copy()
        out[r0:r1, c0:c1] = patch
        return out

    def _region_patch(self, m: np.ndarray, win, f: int, step, src) -> np.ndarray:
        """The window win of the frame drawn through m with the motion regions' displacement."""
        r0, r1, c0, c1 = win
        map_x, map_y = homography_maps(m, (self.grid[0][r0:r1, c0:c1], self.grid[1][r0:r1, c0:c1]))
        gain = apply_regions(map_x, map_y, self.regions, f / self.fps, step=step, origin=(r0, c0),
                             frame_shape=(self.oh, self.ow))
        patch = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if gain is not None:            # calm_water light follows the wave slope
            patch = np.clip(patch.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)
        return patch


# Frames are independent (frame f depends only on f), so they are drawn in parallel processes
# (tour_worker/render/direct.py); the output is byte-identical to drawing them one by one.
# A worker's peak grows with the output size: it holds the maps and motion fields of the two shots
# it is on, and pipes its frames to its own x264. Measured 2026-10-27 (Turkey Trot, worst shots):
# drawing 0.41 GB a shot at 1080x1920 and 1.06 GB at 4K; x264 0.48 GB and 1.68 GB. A flat 600 MB
# let a 4K tour start 4-5 workers on a 15 GB machine, which ran out of memory and went down.
WORKER_MEM_BASE = 300 * 2**20           # interpreter, plan, a shot's source photo and masks
WORKER_MEM_PER_MPX = 450 * 2**20        # per output megapixel: two shots' maps + the encoder
MEM_SHARE = 0.6                          # of the memory this job may use, what the workers may take
# the optional H.265 copy runs an x265 next to the x264 (measured 2026-11-02: 0.43 GB at 1080p,
# 1.35 GB at 4K)
HEVC_MEM_BASE = 100 * 2**20
HEVC_MEM_PER_MPX = 150 * 2**20
# the MLS copy runs a second x264 (an encoder's share of WORKER_MEM_PER_MPX: 0.48 GB at 1080x1920)
MLS_MEM_BASE = 50 * 2**20
MLS_MEM_PER_MPX = 230 * 2**20


def worker_mem_bytes(width: int, height: int, hevc: bool = False, mls: bool = False) -> int:
    """A render worker's peak at this output size (1080p ~1.2 GB, 4K ~4 GB; with the H.265 copy
    ~1.6 GB and ~5.4 GB; the MLS copy adds a second x264)."""
    mem = WORKER_MEM_BASE + WORKER_MEM_PER_MPX * width * height / 1e6
    if hevc:
        mem += HEVC_MEM_BASE + HEVC_MEM_PER_MPX * width * height / 1e6
    if mls:
        mem += MLS_MEM_BASE + MLS_MEM_PER_MPX * width * height / 1e6
    return int(mem)


def _available_memory() -> int | None:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _cgroup_headroom() -> int | None:
    """What this process's cgroup (and every cgroup above it) still allows: memory.max -
    memory.current, the smallest on the way up (a systemd scope's MemoryMax, a container's
    limit). None when there is no limit or no cgroup v2."""
    try:
        path = next(l.split(":", 2)[2].strip() for l in open("/proc/self/cgroup") if l.startswith("0::"))
    except (OSError, StopIteration):
        return None
    room = None
    while True:
        d = os.path.join("/sys/fs/cgroup", path.lstrip("/"))
        try:
            limit = open(os.path.join(d, "memory.max")).read().strip()
            if limit != "max":
                left = int(limit) - int(open(os.path.join(d, "memory.current")).read())
                room = left if room is None else min(room, left)
        except (OSError, ValueError):
            pass
        if path in ("", "/"):
            return room
        path = os.path.dirname(path)


def memory_budget() -> int | None:
    """The memory this job may use now: the host's available memory, or less inside a limit."""
    vals = [v for v in (_available_memory(), _cgroup_headroom()) if v is not None]
    return min(vals) if vals else None


def render_workers(configured: int | None = None, width: int = 1920, height: int = 1080,
                   hevc: bool = False, mls: bool = False) -> int:
    """Processes for drawing + encoding: `configured` (the PREWARP_WORKERS setting) or the CPUs this
    job may use - 1 (one x264 thread each; the old cap of 8 left the A100 pod's 14-CPU quota idle,
    client review 2026-11-20 item 22), never more than MEM_SHARE of the memory budget holds at this
    output size - a configured count is capped too, so no setting can take the machine down."""
    n = max(1, int(configured)) if configured else max(1, usable_cpus() - 1)
    mem = memory_budget()
    if mem is not None:
        n = min(n, int(mem * MEM_SHARE // worker_mem_bytes(width, height, hevc, mls)))
    return max(1, n)

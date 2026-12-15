"""Direct renderer (2026-10-16): OpenCV draws every frame, ffmpeg encodes it.

Why: in the old Remotion path (removed 2026-10; branch archive/remotion-renderer) every frame went
OpenCV prewarp -> JPEG -> Chrome -> JPEG (quality 80) -> master H.264 -> delivery H.264, and Chrome was both the slowest stage (~8-10 min for a 75 s tour
on the dev box) and the source of render-to-render differences. Every shot can be drawn by the
ShotWarp (tour_worker.render.frames: crop, rotate, roll, ken_burns, motion regions), so frames now go straight from
OpenCV to the delivery encoder: one lossy step, byte-identical output for the same plan.

Composition is the old browser composition's, exactly: shots stacked in order over black, each faded in by
smoothstep over its fade frames (hard cuts: fade 0). Encoding is tour_worker.render.encode's delivery
encode: chunks of whole GOPs, x264 single-threaded per chunk (deterministic), VBV-capped, joined by
stream copy. Each chunk's process draws its own frames, so drawing and encoding run in parallel.

Audio: the plan's music (plan 1.5) - the track queued `loops` times, each copy cut at loop_s (the
bar where its beat stops), or sync v2's segments, trimmed to the tour, faded out over fade_out_s -
normalised to -14 LUFS / -1.5 dBTP (two-pass, linear gain), made once as AAC and stream-copied into
every copy; else a silent track (players and platforms expect one).
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from tour_worker.errors import WorkerError
from tour_worker.io.images import clip_dest
from tour_worker.render.encode import (CHUNK_GOPS, CRF, GOP_S, PRESET, VBV_INIT_CHUNK, _run,
                                       hevc_args, video_profile)
from tour_worker.render.frames import BLUR_REF_DIAG, ShotWarp, render_workers
from tour_worker.render.overlays import Overlays
from tour_worker.render.timeline import compute_timeline

AUDIO_BITRATE = "192k"
# motion blur's extra draws (shutter samples beyond the first) may add at most this share of the
# tour's frames: above it every blurred frame uses BLUR_CAPPED_SAMPLES, and if that is still too
# many, only the fastest frames are blurred (the speed threshold rises)
BLUR_EXTRA_SHARE = 0.25
BLUR_CAPPED_SAMPLES = 3


def _per_shot(items, fn):
    """fn(item) for every item, a thread each (up to the usable CPUs): the results in item order, the first
    failure (in item order) raised after all have finished. A shot's setup and checks are independent of the
    others' and spend their time in OpenCV / numpy (GIL released), so 16 shots take about one shot's time on
    16 CPUs instead of 16 times it (render time, client review 2026-12 item 14)."""
    from concurrent.futures import ThreadPoolExecutor
    from tour_worker.cpus import usable_cpus
    items = list(items)
    if len(items) <= 1:
        return [fn(i) for i in items]
    out, err = [None] * len(items), [None] * len(items)

    def one(k):
        try:
            out[k] = fn(items[k])
        except BaseException as e:  # noqa: BLE001 - re-raised below, in shot order
            err[k] = e
    with ThreadPoolExecutor(max_workers=max(1, min(len(items), usable_cpus()))) as pool:
        list(pool.map(one, range(len(items))))
    for e in err:
        if e is not None:
            raise e
    return out


def _trees_vs_walls(sws, warnings) -> None:
    """Each exterior shot's trees against its static surfaces (render/tree_check.py; client review 2026-12-11 item 4):
    tree_vs_walls lines in the warnings (the render job's motion report reads them). A tree under RATIO_MIN x the walls is
    reported only; TOUR_TREE_WALLS_FAIL=1 makes it fail the render (off: the depth effect moves the walls too, and
    strengthening trees to clear them made them too strong and dragged their neighbours, 2026-12-15)."""
    from tour_worker.errors import WorkerError
    from tour_worker.render import frames as fr
    from tour_worker.render import tree_check as tc
    def check(sw):
        trees = [r for r in sw.regions if r.effect == "canopy_flutter"]
        if not trees:
            return []
        rows = tc.tree_vs_static(sw, trees)
        return [(sw, row) for row in rows]
    for rows in _per_shot(sws, check):
        for sw, row in rows:
            if warnings is not None:
                warnings.append(f"tree_vs_walls:{sw.shot.shot_id}:{row['id']}:{row['tree_px']}px:{row['static_px']}px:{row['ratio']}x")
            if row["ratio"] < tc.RATIO_MIN and fr.TREE_FAIL and fr.TREE_WALLS_FAIL:
                raise WorkerError("tree_motion_not_above_walls",
                                  f"shot {sw.shot.shot_id} tree {row['id']} travels {row['tree_px']} px between frames, "
                                  f"{row['ratio']}x its static surfaces' {row['static_px']} px (needs {tc.RATIO_MIN}x)")


EASE_STEPS = (0.75, 0.5, 0.25)       # a shot whose long line bends is drawn with this share of the depth travel, in turn


def _lines_stay_straight(sws, warnings) -> None:
    """Each depth-effect photo shot's long lines on its first, middle and last frame (render/line_check.py; client
    review 2026-12 item 1): a line_check:shot:lines:bend:first:mid:last line per shot in the warnings (the render
    job's line report reads them). A shot with a line bending more than line_check.BEND_PX is not drawn like that:
    its depth travel is eased in EASE_STEPS (line_check_eased:shot:cap:bend), and if no step is clean it is drawn
    flat (line_check_flat:shot) - a flat shot has one camera transform, so nothing can bend. The render does not
    fail for it (a heuristic limit failing whole tours at random). TOUR_LINE_CHECK_FAIL=0: reported only;
    TOUR_LINE_CHECK=0: not run."""
    from tour_worker.render import frames as fr
    from tour_worker.render import line_check as lc
    if not lc.ENABLED:
        return

    def check(sw):
        try:
            r = lc.shot_lines(sw)
            if r is None or r["bend_px"] <= lc.BEND_PX or not lc.FAIL:
                return sw, r, None, None, []
            cap0 = float(sw._plan_par.cap_px)
            notes = []
            for share in EASE_STEPS:
                sw.set_parallax_cap(cap0 * share)
                r2 = lc.shot_lines(sw) if sw.par is not None else None
                if r2 is not None and r2["bend_px"] <= lc.BEND_PX:
                    notes.append(f"line_check_eased:{sw.shot.shot_id}:{cap0 * share:.1f}px:from_{r['bend_px']}px")
                    return sw, r2, cap0 * share, None, notes
            sw.set_parallax_cap(0)
            notes.append(f"line_check_flat:{sw.shot.shot_id}:from_{r['bend_px']}px")
            return sw, None, 0.0, None, notes
        except Exception as e:  # noqa: BLE001 - a check that cannot run is a warning, not a failed render
            return sw, None, None, e, []
    for sw, r, cap, e, notes in _per_shot(sws, check):
        if e is not None:
            if warnings is not None:
                warnings.append(f"line_check_failed:{sw.shot.shot_id}:{type(e).__name__}")
            continue
        if cap is not None:
            fr.SHOT_PARALLAX_CAP[sw.shot.shot_id] = cap
        if warnings is not None:
            warnings.extend(notes)
        if r is None:
            continue
        per = {f["frame"]: f["bend_px"] for f in r["frames"]}
        if warnings is not None:
            warnings.append(f"line_check:{sw.shot.shot_id}:{r['lines']}:{r['bend_px']}px:"
                            + ":".join(str(per.get(f, "-")) for f in (0, sw.n // 2, sw.n - 1)))


def _reveals_stay_hidden(sws, warnings) -> None:
    """Each depth-effect photo shot's visible background fill on its middle and last frame (render/depth_check.py;
    Bella Vista review 2026-12-15, "the filling in"): a depth_check:shot:vis_px:mid:last line per shot. A shot whose
    fill shows more than depth_check.VIS_PX is eased like a bending line (EASE_STEPS of the travel it has, after the
    line check: depth_check_eased:shot:cap:from_vis), and drawn flat if no step hides it (depth_check_flat:shot).
    TOUR_DEPTH_CHECK=0: not run."""
    from tour_worker.render import depth_check as dc
    from tour_worker.render import frames as fr
    if not dc.ENABLED:
        return

    def check(sw):
        try:
            r = dc.shot_reveal(sw)
            if r is None or r["vis_px"] <= dc.VIS_PX:
                return sw, r, None, None, []
            cap0 = float(fr.SHOT_PARALLAX_CAP.get(sw.shot.shot_id, sw._plan_par.cap_px))
            for share in EASE_STEPS:
                sw.set_parallax_cap(cap0 * share)
                r2 = dc.shot_reveal(sw) if sw.par is not None else None
                if r2 is not None and r2["vis_px"] <= dc.VIS_PX:
                    return sw, r2, cap0 * share, None, [f"depth_check_eased:{sw.shot.shot_id}:{cap0 * share:.1f}px:from_{r['vis_px']}px"]
            sw.set_parallax_cap(0)
            return sw, None, 0.0, None, [f"depth_check_flat:{sw.shot.shot_id}:from_{r['vis_px']}px"]
        except Exception as e:  # noqa: BLE001 - a check that cannot run is a warning, not a failed render
            return sw, None, None, e, []
    for sw, r, cap, e, notes in _per_shot(sws, check):
        if e is not None:
            warnings is not None and warnings.append(f"depth_check_failed:{sw.shot.shot_id}:{type(e).__name__}")
            continue
        if cap is not None:
            fr.SHOT_PARALLAX_CAP[sw.shot.shot_id] = cap
        if warnings is not None:
            warnings.extend(notes)
            if r is not None:
                per = {f["frame"]: f["vis_px"] for f in r["frames"]}
                warnings.append(f"depth_check:{sw.shot.shot_id}:{r['vis_px']}px:"
                                + ":".join(str(per.get(f, "-")) for f in (sw.n // 2, sw.n - 1)))


def blur_budget(sws, n: int, mb, warnings: list | None):
    """The plan's motion_blur, adjusted so blur adds at most BLUR_EXTRA_SHARE x n extra draws;
    deterministic (it depends on the plan only), so every render process draws the same frames."""
    budget = BLUR_EXTRA_SHARE * max(1, n)
    extents = sorted((e for sw in sws if sw.blur_n is not None
                      for e, k in zip(sw.blur_extent, sw.blur_n) if k > 1), reverse=True)
    extra = sum(k - 1 for sw in sws if sw.blur_n is not None for k in sw.blur_n)
    if extra <= budget:
        return mb
    update = {"max_samples": min(mb.max_samples, BLUR_CAPPED_SAMPLES)}
    keep = int(budget // (update["max_samples"] - 1))
    if keep < len(extents):
        # the fastest `keep` frames: the threshold moves to just above the next one's travel
        k = math.hypot(sws[0].ow, sws[0].oh) / BLUR_REF_DIAG
        update["min_px_f"] = round(extents[keep] / (k * mb.shutter) + 1e-3, 3)
    if warnings is not None:
        warnings.append("motion_blur_budget:" + ",".join(f"{a}={b}" for a, b in sorted(update.items())))
    return mb.model_copy(update=update)
_STATE: dict = {}


def fade_opacity(f: int, fade: int) -> float:
    """Opacity of a shot f frames into its fade-in of `fade` frames (smoothstep; the Remotion
    composition's fadeOpacity)."""
    if fade <= 0 or f >= fade:
        return 1.0
    if f < 0:
        return 0.0
    x = (f + 1) / (fade + 1)
    return x * x * (3 - 2 * x)


COLOUR_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
HEVC_NAME = "out_hevc.mp4"
MLS_NAME = "out_mls.mp4"


def wants_hevc(plan) -> bool:
    """The plan asks for the optional H.265 copy next to the H.264 master."""
    return bool(getattr(plan.output, "hevc", False))


def wants_mls(plan) -> bool:
    """The plan asks for the MLS copy: the same frames without the room labels (render/overlays.py)."""
    return bool(getattr(plan.output, "mls_copy", False))


def _hevc_part(part: str) -> str:
    return part[:-len(".mp4")] + "_hevc.mp4"


def _mls_part(part: str) -> str:
    return part[:-len(".mp4")] + "_mls.mp4"


def total_frames(plan) -> int:
    return compute_timeline(plan)[-1]["nominal_end"] if plan.shots else 0


def _init(plan, images: str, splat=None, supersample: float = 1.5, photo_device=None, x264_preset=None) -> None:
    cv2.setNumThreads(1)
    _STATE.clear()
    timeline = compute_timeline(plan)
    # splat: the scene's renderer for plan 1.6 3D shots (render/splat_shot.py), drawn in this process;
    # photo_device: photo shots drawn on that torch device (render/frames_gpu.py), in this process too
    _STATE.update(plan=plan, images=images, timeline=timeline, shots={}, drawn={}, building={}, splat=splat,
                  supersample=supersample, splat_stats={}, photo_device=photo_device,
                  x264_preset=x264_preset or PRESET, abort=threading.Event(), frames_done=0)
    overlays = Overlays(plan, timeline, images)
    _STATE["overlays"] = overlays if overlays.active else None
    if photo_device is not None:
        # device copies of masks a region effect samples (motion/masks.py) are kept by the module across shots and
        # renders: none from an earlier render
        from tour_worker.motion import masks
        masks._IMG_CACHE.clear()


_SHOTS_LOCK = threading.Lock()


class RenderAborted(Exception):
    """Another chunk failed: this one stops drawing (its error is the render's)."""


def _shot(i: int):
    """Shot i's frame source: a ShotWarp (photo) or a SplatShot (plan 1.6 3D), same interface.
    Thread-safe: 3D chunks and GPU photo chunks are encoded by parallel threads that share this cache."""
    cache = _STATE["shots"]
    plan = _STATE["plan"]
    cam_type = plan.shots[i].camera.type
    dev = _STATE.get("photo_device")
    if cam_type in ("bezier_path", "video_clip") or dev is None:
        with _SHOTS_LOCK:                  # 3D / clips (they share the one scene renderer), and the CPU path's one
            got = cache.get(i)             # thread: made under the cache lock, as before
            if got is None:
                got = cache[i] = _make_shot(i, cache)
            return got
    # a GPU photo shot is made under its own lock: the cache lock is taken by every drawn frame (_drawn), so
    # making a shot under it (reading the 8K photo, the sky, the depth: seconds) stopped all drawing meanwhile
    with _SHOTS_LOCK:
        got = cache.get(i)
        if got is not None:
            return got
        lock = _STATE["building"].setdefault(i, threading.Lock())
    with lock:
        with _SHOTS_LOCK:
            got = cache.get(i)
        if got is None:
            got = _make_shot(i, None)
            with _SHOTS_LOCK:
                cache[i] = got
        return got


def _make_shot(i: int, cache: dict | None):
    plan = _STATE["plan"]
    # photo shots run in order in their process: keep the last two (a ShotWarp holds a prewarped
    # photo); SplatShots, and photo shots on the GPU, are visited out of order by parallel
    # threads: keep them all (GPU photo shots are freed by _drawn after their last frame)
    dev = _STATE.get("photo_device")
    _keep_types = ("bezier_path", "video_clip")
    if cache is not None:
        for k in [k for k in cache if k < i - 1 and plan.shots[k].camera.type not in _keep_types and dev is None]:
            del cache[k]
    n = _STATE["timeline"][i]["render_frames"]
    cam_type = plan.shots[i].camera.type
    if cam_type == "bezier_path":
        from tour_worker.render.splat_shot import SplatShot
        return SplatShot(plan, plan.shots[i], n, _STATE["splat"], _STATE["supersample"], _STATE["splat_stats"],
                         start_frame=_STATE["timeline"][i]["render_from"])
    if cam_type == "video_clip":
        from tour_worker.render.clip import ClipShot
        cam = plan.shots[i].camera
        path = clip_dest(_STATE["images"], cam.clip_uri)
        return ClipShot(path, cam.in_s or 0.0, n, plan.output.width, plan.output.height, plan.output.fps,
                        zoom_end=cam.zoom_end or 1.0)
    got = ShotWarp(plan, plan.shots[i], n, _STATE["images"])
    if dev is not None:
        from tour_worker.render.frames_gpu import GpuShot
        got = GpuShot(got, dev)
    return got


def _drawn(i: int, frames: int) -> None:
    """One more frame of GPU photo shot i is drawn; the last one frees the shot. Every shot's photo, sky and
    depth live on the device, and the shots are drawn by parallel chunks out of order, so without this all of
    them stay until the render ends (8K photos held as float32: ~22 GB, which ran a pod with the AI models
    loaded out of GPU memory, 2026-12-08; frames_gpu now holds them compact too). A shot needed again (a chunk
    drawn twice) is simply made again."""
    with _SHOTS_LOCK:
        n = _STATE["drawn"][i] = _STATE["drawn"].get(i, 0) + 1
        if n >= frames:
            _STATE["drawn"].pop(i, None)
            _STATE["shots"].pop(i, None)


def draw_frame(g: int) -> np.ndarray:
    """Output frame g of the tour (BGR uint8)."""
    plan, tl = _STATE["plan"], _STATE["timeline"]
    canvas = None
    for i, t in enumerate(tl):
        f = g - t["render_from"]
        if not 0 <= f < t["render_frames"]:
            continue
        img = _shot(i).frame(f)
        a = fade_opacity(f, t["fade_frames"])
        if a >= 1.0 or canvas is None and a >= 1.0:
            canvas = img
        else:
            base = canvas if canvas is not None else np.zeros_like(img)
            canvas = np.clip(base.astype(np.float32) * (1 - a) + img.astype(np.float32) * a + 0.5,
                             0, 255).astype(np.uint8)
    if canvas is None:
        canvas = np.zeros((plan.output.height, plan.output.width, 3), np.uint8)
    return canvas


def draw_frame_t(g: int):
    """draw_frame on the GPU (photo shots on a photo_device): the frame as a uint8 tensor there.
    Cuts and fades are composed on the device."""
    import torch
    plan, tl = _STATE["plan"], _STATE["timeline"]
    stats = _STATE.setdefault("draw_stats", {})
    canvas = None
    for i, t in enumerate(tl):
        f = g - t["render_from"]
        if not 0 <= f < t["render_frames"]:
            continue
        img = _shot(i).frame_t(f, stats)
        _drawn(i, t["render_frames"])
        a = fade_opacity(f, t["fade_frames"])
        if a >= 1.0 or canvas is None and a >= 1.0:
            canvas = img
        else:
            base = canvas if canvas is not None else torch.zeros_like(img)
            canvas = (base.to(torch.float32) * (1 - a) + img.to(torch.float32) * a + 0.5).clamp_(0, 255).to(torch.uint8)
    if canvas is None:
        dev = _STATE["photo_device"]
        canvas = torch.zeros((plan.output.height, plan.output.width, 3), dtype=torch.uint8, device=dev)
    return canvas


def _gpu_photo() -> bool:
    return _STATE.get("photo_device") is not None and _STATE.get("splat") is None


def _close_inputs(procs) -> None:
    """Close every encoder's input (a broken one does not keep the others open)."""
    for p in procs:
        try:
            p.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass


def _encode_chunk(task) -> str:
    k, a, b, out_dir = task
    plan = _STATE["plan"]
    w, h, fps = plan.output.width, plan.output.height, plan.output.fps
    vp = video_profile(w, h, plan.total_duration_s, getattr(plan.output, "max_bytes", None))
    part = os.path.join(out_dir, f"part_{k:04d}.mp4")
    # BT.709 for HD and 4K, conversion and tags (client review 2026-11-05: the demo was tagged BT.601)
    to_yuv = ("scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,"
              "format=yuv420p,"
              # ffmpeg 7+ lets the frames' own colour properties win over the -color_* output tags (the
              # primaries / transfer came out unspecified): state them on the frames too
              "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv")
    colour = [*COLOUR_TAGS, "-r", str(fps), "-an"]
    x264 = ["-c:v", "libx264", "-preset", _STATE.get("x264_preset") or PRESET, "-crf", str(CRF), "-maxrate", vp.maxrate, "-bufsize", vp.bufsize,
            "-profile:v", "high", "-level:v", vp.level, "-g", str(GOP_S * fps), "-keyint_min", str(fps),
            "-x264-params", f"nal-hrd=vbr:threads=1:vbv-init={VBV_INIT_CHUNK}"]
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    raw_in = list(cmd)
    if wants_hevc(plan):     # the same frames, converted once, to a second encoder in the same process
        cmd += ["-filter_complex", f"[0:v]{to_yuv},split=2[v264][v265]",
                "-map", "[v264]", *x264, *colour, part,
                "-map", "[v265]", *hevc_args(vp, fps, VBV_INIT_CHUNK), *colour, _hevc_part(part)]
    else:
        cmd += ["-vf", to_yuv, *x264, *colour, part]
    # each encoder's messages go to a file: a pipe nobody reads while the frames are written fills up and stops
    # the encoder, and with it the chunk
    logs = [open(part + ".log", "w+b")]
    procs = [subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=logs[0])]
    if wants_mls(plan):      # the MLS copy: its own x264, fed the frames before the room labels
        logs.append(open(_mls_part(part) + ".log", "w+b"))
        procs.append(subprocess.Popen(raw_in + ["-vf", to_yuv, *x264, *colour, _mls_part(part)],
                                      stdin=subprocess.PIPE, stderr=logs[1]))
    overlays = _STATE.get("overlays")
    gpu = _gpu_photo()
    abort = _STATE.get("abort")
    done = True
    try:
        for g in range(a, b):
            if abort is not None and abort.is_set():
                raise RenderAborted()
            if gpu:                  # drawn, composed and overlaid on the device; only finished frames come back
                import time
                from tour_worker.render.frames_gpu import _add
                ft = draw_frame_t(g)
                t0 = time.perf_counter()
                outs = ([ft] if overlays is None else
                        [overlays.apply(ft, g)] + ([overlays.apply(ft, g, captions=False)] if len(procs) > 1 else []))
                outs = [o.cpu().numpy() for o in outs]
                del ft
                t1 = time.perf_counter()
                for k, p in enumerate(procs):
                    p.stdin.write(outs[min(k, len(outs) - 1)].tobytes())
                _add(_STATE["draw_stats"], overlay_download_s=t1 - t0, write_s=time.perf_counter() - t1)
            else:
                frame = draw_frame(g)
                if overlays is None:
                    for p in procs:
                        p.stdin.write(frame.tobytes())
                else:
                    procs[0].stdin.write(overlays.apply(frame, g).tobytes())
                    if len(procs) > 1:
                        procs[1].stdin.write(overlays.apply(frame, g, captions=False).tobytes())
            with _SHOTS_LOCK:
                _STATE["frames_done"] = _STATE.get("frames_done", 0) + 1
        _close_inputs(procs)
    except BrokenPipeError:
        # an encoder stopped early: its exit code and log say why (below). Every encoder's input is closed first -
        # one left open (the MLS copy's, when the master's broke) waits for frames forever, and so did the chunk
        _close_inputs(procs)
    except BaseException:
        done = False
        if abort is not None:
            abort.set()              # the other chunks stop too: the render fails now, not after every chunk is drawn
        raise
    finally:
        if not done:                 # this chunk failed: its encoders are stopped, not left waiting for frames
            for p in procs:
                p.kill()
                p.wait()
            for f in logs:
                f.close()
    for p, f in zip(procs, logs):
        rc = p.wait()
        f.seek(0)
        err = f.read().decode(errors="replace")
        f.close()
        if rc != 0:
            if abort is not None:
                abort.set()
            raise WorkerError("encode_failed", err[-2000:])
    for f in logs:
        try:
            os.remove(f.name)
        except OSError:
            pass
    return part


# delivery loudness (client review 2026-11-05: the demo was -10.1 LUFS with a +0.4 dBTP peak, i.e.
# clipping): -14 LUFS integrated, true peak at most -1 dBTP. Normalised in two passes - measure,
# then one linear gain (loudnorm linear=true), so the music's dynamics are untouched and the
# same plan gives the same bytes. TP aims a little lower than the check so AAC's overshoot fits.
LOUDNESS_I, LOUDNESS_TP, LOUDNESS_LRA = -14.0, -1.5, 20.0
FADE_CURVE = "tri"           # linear gain: the fade is heard over its whole length (qsin held, then dropped)


def _music_graph(plan, music_path: str | None, first_input: int) -> tuple[list[str], str] | None:
    """(input args, filter graph ending in [music], 48 kHz) for the plan's music; None: no music."""
    end = round(plan.total_duration_s, 3)
    m = plan.music
    if m is None or not music_path or not os.path.exists(music_path):
        return None
    fade = min(m.fade_out_s, end)
    tail = (f"[q]atrim=0:{end},asetpts=PTS-STARTPTS,"
            f"afade=t=out:st={max(0.0, end - fade)}:d={fade}:curve={FADE_CURVE},aresample=48000[music]")
    if getattr(m, "segments", None):
        return _segment_inputs(m, music_path, first_input, tail)
    n = max(1, int(m.loops))
    loop = m.loop_s or m.track_duration_s or end
    start = max(0.0, float(getattr(m, "start_s", 0.0) or 0.0))      # sync v2 may start mid-track
    ins = []
    for _ in range(n):
        ins += ["-i", music_path]

    def trim(k: int) -> str:
        a = start if k == 0 else 0.0                                   # only the first copy starts late
        if k < n - 1:
            return f"atrim={a}:{loop},"
        return f"atrim=start={a}," if a > 0 else ""

    parts = [f"[{first_input + k}:a]" + trim(k) + f"asetpts=PTS-STARTPTS[a{k}]" for k in range(n)]
    return ins, ";".join(parts) + ";" + "".join(f"[a{k}]" for k in range(n)) + f"concat=n={n}:v=0:a=1[q];" + tail


def _loudness(ins: list[str], graph: str) -> dict:
    """loudnorm's first-pass measurement of [mix] (input_i, input_tp, input_lra, input_thresh,
    target_offset)."""
    import json
    target = f"I={LOUDNESS_I}:TP={LOUDNESS_TP}:LRA={LOUDNESS_LRA}"
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info", *ins, "-filter_complex",
                        f"{graph};[mix]loudnorm={target}:print_format=json[o]", "-map", "[o]", "-f", "null", "-"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise WorkerError("encode_failed", p.stderr[-2000:])
    return json.loads(p.stderr[p.stderr.rindex("{"):p.stderr.rindex("}") + 1])


def _voice_graph(plan, voice_path: str, index: int, music: bool) -> str:
    """The voiceover from the tour's start, trimmed / padded to the tour; with music, the music
    ducks under it (a sidechain compressor keyed by the voice; voiceover.balance 0..1 sets how far)
    and the two are summed into [mix]."""
    end = round(plan.total_duration_s, 3)
    ratio = 2.0 + 14.0 * float(plan.voiceover.balance)
    fmt = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"   # one format for the mix
    voice = f"[{index}:a]{fmt},atrim=0:{end},asetpts=PTS-STARTPTS,apad=whole_dur={end}"
    if not music:
        return voice + "[mix]"
    return (voice + "[vraw];[vraw]asplit=2[voice][key];"
            f"[music]{fmt}[mus];"
            f"[mus][key]sidechaincompress=threshold=0.03:ratio={ratio:.2f}:attack=15:release=350[duck];"
            "[duck][voice]amix=inputs=2:normalize=0:duration=first[mix]")


def _audio_track(plan, music_path: str | None, out_path: str, voice_path: str | None = None) -> str:
    """The tour's audio as PCM (WAV) in out_path, made once; each copy encodes it to AAC aligned
    to its own video (encode.mux_aligned): the music (plan
    1.5) - the track queued `loops` times or played as sync v2 segments, trimmed to the tour, faded
    out - with the voiceover over it (the music ducking under the voice), normalised to LOUDNESS_I /
    LOUDNESS_TP; with neither, a silent track (players and platforms expect one)."""
    end = round(plan.total_duration_s, 3)
    built = _music_graph(plan, music_path, 0)
    voice = voice_path if (voice_path and os.path.exists(voice_path) and getattr(plan, "voiceover", None)) else None
    if built is None and voice is None:
        _run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-t", str(end), "-i",
              "anullsrc=channel_layout=stereo:sample_rate=48000", "-c:a", "pcm_f32le", out_path])
        return out_path
    ins, graph = built if built is not None else ([], "")
    if voice is not None:
        vg = _voice_graph(plan, voice, ins.count("-i"), built is not None)
        ins, graph = ins + ["-i", voice], (graph + ";" + vg) if graph else vg
    else:
        graph += ";[music]anull[mix]"
    m = _loudness(ins, graph)
    norm = (f"loudnorm=I={LOUDNESS_I}:TP={LOUDNESS_TP}:LRA={LOUDNESS_LRA}:measured_I={m['input_i']}:"
            f"measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
            f"offset={m['target_offset']}:linear=true")
    _run(["ffmpeg", "-y", "-loglevel", "error", *ins, "-filter_complex", f"{graph};[mix]{norm},aresample=48000[o]",
          "-map", "[o]", "-c:a", "pcm_f32le", "-ac", "2", "-t", str(end), out_path])
    return out_path


def _segment_inputs(m, music_path: str, first_input: int, tail: str) -> tuple[list[str], str]:
    """Sync v2 music edits: the segments back to back, each join an equal-power crossfade of
    crossfade_s CENTRED on it - each piece runs half the crossfade past its join (the next one
    starts half of it early), so every join's sound sits exactly where the planner put it."""
    segs, x = m.segments, float(m.crossfade_s or 0.0)
    h, n = x / 2, len(segs)
    ins, parts = [], []
    for k, s in enumerate(segs):
        ins += ["-i", music_path]
        a = s.from_s - (h if k > 0 else 0.0)
        b = s.to_s + (h if k < n - 1 else 0.0)
        parts.append(f"[{first_input + k}:a]atrim={a:.6f}:{b:.6f},asetpts=PTS-STARTPTS[a{k}]")
    if n == 1:
        chain = "[a0]anull[q]"
    else:
        steps, prev = [], "a0"
        for k in range(1, n):
            nxt = "q" if k == n - 1 else f"x{k}"
            steps.append(f"[{prev}][a{k}]acrossfade=d={x:.6f}:c1=qsin:c2=qsin[{nxt}]" if x > 0
                         else f"[{prev}][a{k}]concat=n=2:v=0:a=1[{nxt}]")
            prev = nxt
        chain = ";".join(steps)
    return ins, ";".join(parts) + ";" + chain + ";" + tail


def _run_chunks(pool, tasks, progress, n: int, live: bool) -> list[str]:
    """The chunks on `pool`; their parts in chunk order. progress(frames done, n) is called from this thread
    (the job's progress reporter is this thread's): live - frames as they are drawn (threads in this process),
    else the frames of finished chunks (worker processes). Progress used to count finished chunks in chunk order,
    and with the chunks drawn side by side the first finished ~60 % of the way in: the bar sat at 0 till then.
    The first failure ends the render: chunks not started are cancelled, the running ones stop at their next
    frame (threads), and the error raised is the failing chunk's, not another chunk's RenderAborted."""
    from concurrent.futures import FIRST_EXCEPTION, wait
    futs = {pool.submit(_encode_chunk, t): t for t in tasks}
    parts: dict[int, str] = {}
    pending, finished, last = set(futs), 0, -1
    while pending:
        done, pending = wait(pending, timeout=2.0, return_when=FIRST_EXCEPTION)
        errors: list[BaseException] = [e for f in done if (e := f.exception()) is not None]
        if errors:
            abort = _STATE.get("abort")
            if abort is not None:
                abort.set()
            for f in pending:
                f.cancel()
            rest, _ = wait([f for f in pending if not f.cancelled()])
            errors += [e for f in rest if (e := f.exception()) is not None]
            raise next((e for e in errors if not isinstance(e, RenderAborted)), errors[0])
        for f in done:
            t = futs[f]
            parts[t[0]] = f.result()
            finished += t[2] - t[1]
        if progress:
            d = min(n, _STATE.get("frames_done", 0) if live else finished)
            if d != last:
                progress(d, n)
                last = d
    return [parts[k] for k in sorted(parts)]


def _gpu_mem_start(device):
    """The device allocator's counters before the render (None off CUDA)."""
    if device is None or getattr(device, "type", None) != "cuda":
        return None
    import torch
    torch.cuda.reset_peak_memory_stats(device)
    return torch.cuda.memory_stats(device)


def _gpu_mem_end(device, before) -> dict | None:
    """What the render took on the device: peak allocated / reserved (GB), the device's free memory at the end,
    and the allocator's retries (each: a request that did not fit, every cached block freed - waiting for the
    device - and tried again; many mean the render is short of memory and slowed throughout) and its
    out-of-memory errors during the render. The cache is then given back (other processes share the GPU)."""
    if before is None:
        return None
    import torch
    try:
        s = torch.cuda.memory_stats(device)
        free, total = torch.cuda.mem_get_info(device)
        out = {"peak_allocated_gb": round(s.get("allocated_bytes.all.peak", 0) / 2**30, 2),
               "peak_reserved_gb": round(s.get("reserved_bytes.all.peak", 0) / 2**30, 2),
               "alloc_retries": s.get("num_alloc_retries", 0) - before.get("num_alloc_retries", 0),
               "ooms": s.get("num_ooms", 0) - before.get("num_ooms", 0),
               "device_free_gb_at_end": round(free / 2**30, 2), "device_total_gb": round(total / 2**30, 2)}
        torch.cuda.empty_cache()
        return out
    except Exception:  # noqa: BLE001 - a report only
        return None


def render_direct(plan, workdir: str, warnings: list | None = None, music_path: str | None = None,
                  workers: int | None = None, voice_path: str | None = None, timings=None,
                  progress=None, splat=None, splat_supersample: float = 1.5, photo_device=None,
                  x264_preset: str | None = None, draw_profile: bool = False,
                  draw_slots: int | None = None) -> str:
    """Draw and encode the whole tour; returns <workdir>/out.mp4 (and writes <workdir>/out_hevc.mp4,
    the H.265 copy with the same audio, and <workdir>/out_mls.mp4, the MLS copy without the room
    labels, when the plan asks for them). timings: a tour_worker.timing.Stopwatch (stages
    draw_encode, audio, join; info render_workers, chunks); progress(frames done, frames): called
    as frames are drawn (every ~2 s; worker processes: as their chunks finish). splat: the scene renderer for a plan 1.6 tour (render/splat_shot.make_renderer);
    its frames are drawn in this process, in order (one GPU), and fed to the same chunk encoders.
    photo_device: a torch device (render/frames_gpu.photo_device) - photo frames are then drawn on it
    in this process (composition and overlays too), and the chunks encoded by threads, as for 3D."""
    from contextlib import nullcontext
    stage = timings.stage if timings is not None else (lambda name: nullcontext())
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    images = os.path.join(workdir, "images")
    tl = compute_timeline(plan)
    three_d = any(s.camera.type == "bezier_path" for s in plan.shots)
    has_clips = any(s.camera.type == "video_clip" for s in plan.shots)
    if three_d and splat is None:
        raise WorkerError("scene_render_failed", "a 3D plan needs its scene renderer")
    if getattr(splat, "stage_s", None) is not None:    # the renderer is cached across jobs: this job's stages only
        splat.stage_s.clear()
    from tour_worker.render import frames as _fr
    _fr.SHOT_PARALLAX_CAP.clear()                # (this tour's only: shot ids repeat between tours)
    with stage("shot_setup"):                  # every photo loaded, looked, its depth and masks read
        def setup(job):
            shot, t = job
            own: list = []                     # (a shot's warnings are merged in shot order below)
            return ShotWarp(plan, shot, t["render_frames"], images, own), own
        built = _per_shot([(shot, t) for shot, t in zip(plan.shots, tl)
                           if shot.camera.type not in ("bezier_path", "video_clip")], setup)
        sws = [b[0] for b in built]            # validate early; warnings once
        if warnings is not None:
            for b in built:
                warnings.extend(b[1])
    with stage("shot_checks"):                 # trees against walls, lines first/middle/last frame, depth fill
        _trees_vs_walls(sws, warnings)
        _lines_stay_straight(sws, warnings)
        _reveals_stay_hidden(sws, warnings)       # (after the lines: it eases from the travel the line check left)
    if photo_device is not None and any(hasattr(getattr(sw, "par", None), "homographies") for sw in sws):
        # the rigid-layer parallax drawer (method "layers") has no device version: its tour is drawn on the CPU
        warnings is not None and warnings.append("photo_gpu_unavailable:parallax_layers")
        photo_device = None
    n = total_frames(plan)
    if getattr(plan.output, "motion_blur", None) is not None:
        if sws:                               # (the GPU photo path blurs too: frames_gpu.GpuShot.frame_t)
            mb = plan.output.motion_blur
            plan.output.motion_blur = blur_budget(sws, n, mb, warnings)
            if timings is not None:
                k = math.hypot(plan.output.width, plan.output.height) / BLUR_REF_DIAG
                floor = plan.output.motion_blur.min_px_f * k * mb.shutter
                timings.info["motion_blur_frames"] = sum(e > floor for sw in sws if sw.blur_n is not None
                                                         for e in sw.blur_extent)
    del sws
    step = CHUNK_GOPS * GOP_S * plan.output.fps
    # photo tours: worker processes, each drawing and encoding its chunks. 3D tours: the scene lives on
    # the one GPU renderer in this process, so chunks are encoded by threads here instead - one x264
    # per chunk, as many at once as the photo path would use, all drawing through the same renderer
    workers = render_workers(workers, plan.output.width, plan.output.height,
                             hevc=wants_hevc(plan), mls=wants_mls(plan))
    out_path = os.path.join(workdir, "out.mp4")
    with tempfile.TemporaryDirectory(prefix="direct_", dir=workdir) as td:
        tasks = [(k, a, min(n, a + step), td) for k, a in enumerate(range(0, n, step))]
        if timings is not None:
            timings.info.update(render_workers=workers, chunks=len(tasks), frames=n,
                                photo_draw="gpu" if photo_device is not None else "cpu")
        parts = []
        with (timings.stage("draw_encode", f"{workers} workers, {len(tasks)} chunks, {n} frames")
              if timings is not None else nullcontext()):
            # 3D tours and photo frames on the GPU: one drawer in this process (torch is loaded once -
            # worker processes each importing it from the pod's network volume stalled for minutes),
            # chunks encoded by threads. The frame stays on the device through composition and the
            # overlays; the CPU work left per frame (the sky) runs outside the GPU lock
            in_process = three_d or has_clips or photo_device is not None
            switch = sys.getswitchinterval()
            if photo_device is not None:
                # the drawer makes hundreds of small torch calls a frame, each giving up the GIL; at the
                # default 5 ms switch interval the encoder threads' Python holds it in between
                sys.setswitchinterval(0.0005)
            if in_process or workers <= 1 or len(tasks) <= 1:
                _init(plan, images, splat, splat_supersample, photo_device, x264_preset)
                mem0 = _gpu_mem_start(photo_device)
                from tour_worker.render import frames_gpu
                if draw_profile:             # per-step GPU times for this render (request draw_profile; slower)
                    frames_gpu._PROFILE_JOB.set()
                if photo_device is not None:
                    frames_gpu.set_draw_slots(draw_slots)
                try:
                    if in_process and workers > 1 and len(tasks) > 1:
                        with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                            parts = _run_chunks(pool, tasks, progress, n, live=True)
                    else:
                        for t in tasks:
                            parts.append(_encode_chunk(t))
                            if progress:
                                progress(_STATE.get("frames_done", 0), n)
                finally:
                    sys.setswitchinterval(switch)
                    frames_gpu._PROFILE_JOB.clear()
                    if photo_device is not None:
                        if timings is not None:
                            timings.info["draw_slots"] = frames_gpu.draw_slots()
                        frames_gpu.set_draw_slots(None)
                    if photo_device is not None:
                        _STATE["shots"].clear()        # the shots' device memory back (next job, other processes)
                        mem = _gpu_mem_end(photo_device, mem0)
                        if mem is not None and timings is not None:
                            timings.info["photo_gpu_memory"] = mem
                if photo_device is not None and timings is not None:
                    timings.info.update(photo_draw_parts={k: round(v, 1) for k, v in _STATE.get("draw_stats", {}).items()})
                if three_d and timings is not None:
                    st = _STATE["splat_stats"]
                    timings.info.update(splat_backend=getattr(splat, "info", {}), supersample=splat_supersample,
                                        rasterise_s=round(st.get("rasterise_s", 0.0), 3),
                                        frames_rasterised=st.get("frames", 0),
                                        splat_stages={k: round(v, 2) for k, v in getattr(splat, "stage_s", {}).items()})
            else:
                with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=mp.get_context("spawn"),
                                         initializer=_init, initargs=(plan, images, None, 1.5, None, x264_preset)) as pool:
                    parts = _run_chunks(pool, tasks, progress, n, live=False)
        with stage("audio"):
            audio = _audio_track(plan, music_path, os.path.join(td, "audio.wav"), voice_path)
        with stage("join"):
            _join(plan, parts, os.path.join(td, "parts.txt"), audio, out_path)
            if wants_hevc(plan):
                _join(plan, [_hevc_part(p) for p in parts], os.path.join(td, "parts_hevc.txt"), audio,
                      os.path.join(workdir, HEVC_NAME))
            if wants_mls(plan):
                _join(plan, [_mls_part(p) for p in parts], os.path.join(td, "parts_mls.txt"), audio,
                      os.path.join(workdir, MLS_NAME))
                mls_metadata(plan, os.path.join(workdir, MLS_NAME))
    return out_path


MLS_COMMENT = "Unbranded MLS copy: no agent branding, contact details or logos"


def mls_metadata(plan, path: str) -> None:
    """SOW BR-03 (started): the MLS copy carries neutral container metadata only - any inherited tags
    dropped, a title from the listing and a comment saying what the copy is - with the master's mux
    flags (no edit lists, negative composition offsets: the same sync) and bit-exact muxing (the
    same bytes every run). The MLS rules themselves (watermark, required fields) are an open client
    decision."""
    tmp = path + ".meta.mp4"
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-map", "0", "-c", "copy", "-map_metadata", "-1",
          "-metadata", f"title={plan.listing_id} (MLS)", "-metadata", f"comment={MLS_COMMENT}",
          "-fflags", "+bitexact", "-use_editlist", "0", "-movflags", "+faststart+negative_cts_offsets", tmp])
    os.replace(tmp, path)


def _join(plan, parts: list[str], listing: str, audio: str, out_path: str) -> None:
    """The chunks back to back (stream-copied) and the tour's audio, encoded to AAC aligned to this
    copy's own video with no edit lists (encode.mux_aligned: in sync in every player), moov first."""
    from tour_worker.render.encode import mux_aligned
    with open(listing, "w") as f:
        f.writelines(f"file '{p}'\n" for p in parts)
    video = os.path.splitext(listing)[0] + "_video.mp4"
    end = round(plan.total_duration_s, 3)
    _run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing,
          "-map", "0:v:0", "-c", "copy", "-t", str(end), video])
    mux_aligned(video, audio, out_path, end_s=end, bitrate=AUDIO_BITRATE)
    os.remove(video)

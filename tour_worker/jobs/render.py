"""`tour_render` job: plan -> images (+ masks, music) -> direct render -> checks -> <output_prefix>master.mp4
(+ master_hevc.mp4, master_mls.mp4 when the plan asks for those copies).

Request / result: tour_worker.contract.jobs (TourRenderRequest / TourRenderResult); failures are
{"status": "failed", "error": {"code", "message"}} (tour_worker.errors)."""
from __future__ import annotations

import os
import time

from tour_worker import progress as report
from tour_worker.config import Settings, get_settings
from tour_worker.contract.plan import parse_plan, plan_failure
from tour_worker.errors import failure, from_exception
from tour_worker.io.images import fetch_and_prepare
from tour_worker.scene import SceneInvalid
from tour_worker.render.direct import HEVC_NAME, MLS_NAME, render_direct, wants_hevc, wants_mls
from tour_worker.render.probe import verify
from tour_worker.timing import Stopwatch


_SCENE: dict = {}          # the last scene's renderer, kept for the next render of the same scene


def scene_renderer(plan, storage, settings, image_urls: dict, sw, workdir: str):
    """The plan's scene, fetched, checked, loaded and on its renderer. The last one is kept in this
    process's memory (a 6 M-splat scene takes ~4 s to load and 1-2 GB to hold), so the next render
    of the same scene neither downloads nor loads it again.

    On disk: with SCENE_CACHE_DIR set, the file is kept there by sha256 (fetched once). Unset (the
    default), it is fetched into this job's workdir and deleted as soon as it is loaded."""
    from tour_worker.render.splat_shot import make_renderer
    from tour_worker.scene.cache import ensure_scene
    from tour_worker.scene.splat_io import load_scene
    sc = plan.scene
    key = (sc.sha256, settings.splat_sh_degree, settings.splat_backend)
    if _SCENE.get("key") == key:
        sw.info.update(scene_cached=True)
        report.note("scene: already loaded (same scene as the last render)")
        return _SCENE["renderer"]
    _SCENE.clear()
    keep = bool(settings.scene_cache_dir)
    with sw.stage("scene_fetch"):
        path = ensure_scene(sc.uri, sc.sha256, sc.format, storage,
                            settings.scene_cache_dir if keep else os.path.join(workdir, "scene"),
                            image_urls.get(sc.uri), verify=settings.scene_verify_hash)
    try:
        with sw.stage("scene_load"):
            model = load_scene(path, sc.format, max_sh_degree=settings.splat_sh_degree)
            renderer = make_renderer(model, settings.splat_backend, settings.splat_sh_degree)
    finally:
        if not keep and os.path.exists(path):
            os.remove(path)                       # no disk cache: the scene lives in memory only
    sw.info.update(scene_splats=len(model), scene_sh_degree=model.sh_degree, scene_cached=False)
    report.note(f"scene: {len(model):,} splats, SH degree {model.sh_degree}")
    _SCENE.update(key=key, renderer=renderer)
    return renderer


def scene_motion(plan, renderer, storage, image_urls: dict, sw, workdir: str, warnings: list) -> None:
    """Attach the plan's 3D motion (scene.motion_uri) to the renderer, or take it off when the plan
    has none. A motion file that cannot be used never fails the tour: it renders still, with a
    warning (scene_motion_skipped)."""
    from tour_worker.render.splat_shot import GPU_LOCK
    from tour_worker.scene.cache import ensure_scene
    from tour_worker.scene.motion3d import MotionInvalid, check_binding, load_motion
    sc = plan.scene
    want = sc.motion_sha256 if sc.motion_uri else None
    if not hasattr(renderer, "attach_motion") or renderer.motion_sha256 == want:
        if want is not None:
            sw.info.update(motion_cached=True)
        return
    if want is None:
        with GPU_LOCK:
            renderer.attach_motion(None)
        return
    try:
        with sw.stage("motion_fetch"):
            path = ensure_scene(sc.motion_uri, sc.motion_sha256, "npz", storage, os.path.join(workdir, "motion"),
                                image_urls.get(sc.motion_uri))
        field = load_motion(path)
        why = check_binding(field, sc.sha256, int(renderer.means.shape[0]))
        if why:
            raise MotionInvalid(why)
    except Exception as e:                       # noqa: BLE001 - motion never fails the tour
        warnings.append("scene_motion_skipped")
        sw.info.update(motion_skipped=str(e)[:300])
        report.note(f"motion skipped: {type(e).__name__}")
        with GPU_LOCK:
            renderer.attach_motion(None)
        return
    with GPU_LOCK:
        renderer.attach_motion(field, sc.motion_sha256)
    sw.info.update(motion_splats=len(field), motion_classes=field.classes, motion_cached=False)
    report.note(f"motion: {len(field):,} moving splats ("
                + ", ".join(f"{k} {v:,}" for k, v in field.classes.items()) + ")")


def run_tour(request: dict, storage, workdir: str, settings: Settings | None = None, progress=None) -> dict:
    """Run one tour_render request in workdir (an empty folder the caller removes). progress(done,
    total): render progress in frames, as they are drawn (the RunPod handler reports it)."""
    start_time = time.time()
    settings = settings or get_settings()
    sw = Stopwatch()
    try:
        plan_dict = request.get("plan", {})
        try:
            plan = parse_plan(plan_dict)
        except ValueError as e:
            return plan_failure(e)

        # cut continuity (client review 2026-11-20, items 1-9): every cut's speeds, direction change
        # and beat offset, judged before anything is drawn; enforced only when CONTINUITY_ENFORCE
        # is set (report-only while the planner is brought within the limits)
        from tour_worker.render import continuity
        cuts = continuity.report(plan)
        broken = continuity.violations(cuts)
        if broken and getattr(settings, "continuity_enforce", False):   # (a service started before this setting existed)
            return failure("cuts_out_of_limits", "cuts_out_of_limits: " + ", ".join(broken[:20]))
        warnings_cuts = broken

        # music licence (client review 2026-12-11 item 11): no cleared licence with proof, no render
        from tour_worker.render.licence import licence_problem
        lic_problem = licence_problem(plan)
        if lic_problem and getattr(settings, "music_licence_required", True):
            track = getattr(plan.music, "uri", None) or "the track"
            return failure("music_licence", f"{lic_problem}: {track} has no licence cleared for commercial use "
                                            "with proof (MUSIC_LICENCE_REQUIRED=0 renders it with a warning)")
        if lic_problem:
            warnings_cuts = list(warnings_cuts) + [lic_problem]

        # required (it defaulted to "s3://dummy/out/" before 2026-10: a render nobody could find)
        output_prefix = request.get("output_prefix")
        if not output_prefix:
            return failure("invalid_request", "output_prefix is required")

        image_urls = request.get("image_urls", {})
        o = plan.output
        report.note(f"{o.width}×{o.height} · {plan.total_duration_s:.1f} s tour · {len(plan.shots)} shots"
                    + (" · 3D scene" if plan.scene is not None else "") + (" · music" if plan.music else ""))
        sw.lap()
        warnings = fetch_and_prepare(plan, storage, workdir, image_urls)
        warnings += warnings_cuts

        music_path = None
        if plan.music is not None:                 # plan 1.5: fetch the track
            # named after the plan's URI (not the fetch URL, whose query string is a signature)
            music_path = os.path.join(workdir, "music", os.path.basename(plan.music.uri) or "track")
            os.makedirs(os.path.dirname(music_path), exist_ok=True)
            try:
                # like photos and masks: image_urls may map the track's URI to a fetch URL
                storage.get(image_urls.get(plan.music.uri, plan.music.uri), music_path)
            except Exception:
                warnings.append("music_fetch_failed")
                music_path = None
        voice_path = None
        if plan.voiceover is not None:             # fetched like the music (image_urls may map it)
            voice_path = os.path.join(workdir, "voiceover", os.path.basename(plan.voiceover.uri) or "voice")
            os.makedirs(os.path.dirname(voice_path), exist_ok=True)
            try:
                storage.get(image_urls.get(plan.voiceover.uri, plan.voiceover.uri), voice_path)
            except Exception:
                warnings.append("voiceover_fetch_failed")
                voice_path = None
        sw.lap("fetch")
        splat = None
        if plan.scene is not None:                 # plan 1.6: the 3D scene and its renderer
            try:
                splat = scene_renderer(plan, storage, settings, image_urls, sw, workdir)
            except SceneInvalid as e:
                return failure("scene_invalid", str(e))
            scene_motion(plan, splat, storage, image_urls, sw, workdir, warnings)
        ss = request.get("splat_supersample") or settings.splat_supersample
        three_d = {"splat": splat, "splat_supersample": float(ss)} if splat is not None else {}
        def chunks_done(done: int, total: int) -> None:       # the log's bar, and the caller's callback
            report.progress(done, total, "frames")
            if progress:
                progress(done, total)
        from tour_worker.render.frames_gpu import photo_device
        dev = None if plan.scene is not None else photo_device(settings.photo_backend)
        if dev is None and settings.photo_backend == "gpu" and plan.scene is None:
            warnings.append("photo_gpu_unavailable")
        if getattr(plan.output, "parallax", None) is not None and not settings.parallax_enabled:
            # parked (user 2026-11-26): no depth / segmentation prep, the photos drawn flat
            warnings.append("enhancement_dropped:tour:parallax:parked")
            plan.output.parallax = None
        if getattr(plan.output, "parallax", None) is not None:
            # depth parallax (client review item 10): depth + segmentation per photo (GPU when there),
            # the photo's planes saved beside it for the render processes; a photo that fails renders flat
            from tour_worker.parallax.prepare import photo_names, prepare
            if photo_names(plan):
                with sw.stage("parallax_prep"):
                    sw.info["parallax"] = prepare(plan, os.path.join(workdir, "images"), settings, warnings)
        from tour_worker.render.encode import PRESET
        sw.info["x264_preset"] = request.get("x264_preset") or PRESET            # (item 22: timed per preset)
        preset = {"x264_preset": request["x264_preset"]} if request.get("x264_preset") else {}
        if request.get("draw_profile"):          # per-step GPU draw times in the timings (photo_draw_parts; slower)
            preset["draw_profile"] = True
        if request.get("draw_slots"):            # frames drawn on the GPU at once (tuning; default TOUR_GPU_DRAW_SLOTS)
            preset["draw_slots"] = int(request["draw_slots"])
        import contextlib
        sampler = None
        if request.get("stack_profile"):         # where the wall time goes, every thread sampled (tuning)
            from tour_worker.stack_sampler import StackSampler
            sampler = StackSampler()
        prof = None
        if request.get("torch_profile"):         # torch ops' CPU and CUDA times (tuning; slow)
            import torch.profiler as tp
            acts = [tp.ProfilerActivity.CPU] + ([tp.ProfilerActivity.CUDA] if dev is not None else [])
            prof = tp.profile(activities=acts)
        workers = int(request["render_workers"]) if request.get("render_workers") else settings.render_workers
        with sampler if sampler is not None else contextlib.nullcontext(), \
                prof if prof is not None else contextlib.nullcontext():
            out_path = render_direct(plan, workdir, warnings=warnings, music_path=music_path, voice_path=voice_path,
                                     workers=workers, timings=sw, progress=chunks_done,
                                     photo_device=dev, **three_d, **preset)
        if sampler is not None:
            sw.info["stack_profile"] = sampler.summary()
        if prof is not None:
            ka = prof.key_averages()
            sw.info["torch_profile"] = {
                "by_cpu": ka.table(sort_by="cpu_time_total", row_limit=40, max_name_column_width=60),
                "by_self_cpu": ka.table(sort_by="self_cpu_time_total", row_limit=40, max_name_column_width=60),
                "by_cuda": (ka.table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=60)
                            if dev is not None else None)}

        sw.lap()
        verify(out_path, plan)

        master_uri = output_prefix + "master.mp4"
        hevc_uri = mls_uri = None
        if wants_hevc(plan):                       # checked like the master, before any is stored
            hevc_path = os.path.join(workdir, HEVC_NAME)
            verify(hevc_path, plan, codec="hevc")
        if wants_mls(plan):
            mls_path = os.path.join(workdir, MLS_NAME)
            verify(mls_path, plan)
        sw.lap("verify")
        storage.put(out_path, master_uri)
        if wants_hevc(plan):
            hevc_uri = output_prefix + "master_hevc.mp4"
            storage.put(hevc_path, hevc_uri)
        if wants_mls(plan):
            mls_uri = output_prefix + "master_mls.mp4"
            storage.put(mls_path, mls_uri)
        stills = None
        if request.get("stills"):                  # SOW EX-03: Instagram feed stills, one a room
            from tour_worker.render.stills import feed_stills
            try:
                made = feed_stills(mls_path if wants_mls(plan) else out_path, plan, os.path.join(workdir, "stills"))
                stills = []
                for st in made:
                    uri = output_prefix + "stills/" + st["name"]
                    storage.put(st["path"], uri)
                    stills.append({"uri": uri, "room_key": st["room_key"], "room_type": st["room_type"], "t": st["t"]})
            except Exception as e:                 # stills never fail a tour
                warnings.append(f"stills_failed:{type(e).__name__}")
                stills = None
        sw.lap("upload")
        if warnings:
            report.note("warnings: " + ", ".join(sorted(set(map(str, warnings))))[:300])
        sw.info.update(width=plan.output.width, height=plan.output.height, video_s=plan.total_duration_s)

        return {
            "status": "completed",
            "video_uri": master_uri,
            "duration_s": plan.total_duration_s,
            "width": plan.output.width,
            "height": plan.output.height,
            "fps": plan.output.fps,
            "codec": plan.output.codec,
            "render_seconds": time.time() - start_time,
            "plan_hash": plan.provenance.plan_hash if hasattr(plan, "provenance") else None,
            "warnings": warnings,
            "hevc_uri": hevc_uri,
            "mls_uri": mls_uri,
            "stills": stills,
            "continuity": {"summary": continuity.summary(cuts), "cuts": cuts},
            "sky": _sky_report(plan, warnings),
            "motion": _motion_report(plan, warnings),
            "line_check": _line_report(warnings),
            "depth_check": _depth_report(warnings),
            "timings": sw.result(),
            "error": None
        }
    except Exception as e:
        return from_exception(e)


def _motion_report(plan, warnings: list | None = None) -> list[dict]:
    """Every animated region per shot with its class, effect and the shot's interior / exterior setting
    (client review item 3): what moves, and under which rule. Trees also carry the px they move on screen
    (p95, at the output's size) and the floor they had to reach (client review 2026-12-11 item 4), from the
    render's own tree_motion / tree_vs_walls lines - a tree below it fails the render, so none is listed under it."""
    on_screen, walls = {}, {}
    for w in warnings or []:
        if w.startswith("tree_motion:"):
            _, shot_id, rid, px, floor, _travel = w.split(":")
            on_screen[(shot_id, rid)] = (float(px[:-2]), float(floor[6:-2]))
        elif w.startswith("tree_vs_walls:"):
            _, shot_id, rid, tree, wall, ratio = w.split(":")
            walls[(shot_id, rid)] = (float(tree[:-2]), float(wall[:-2]), float(ratio[:-1]))
    rows = []
    for shot in plan.shots:
        regions = shot.motion_regions or []
        out = []
        for r in regions:
            row = {"id": r.id, "class": r.label, "effect": r.effect, "amplitude_px": r.amplitude_px}
            if (shot.shot_id, r.id) in on_screen:
                row["screen_px"], row["floor_px"] = on_screen[(shot.shot_id, r.id)]
            if (shot.shot_id, r.id) in walls:
                row["tree_travel_px"], row["static_px"], row["ratio_to_static"] = walls[(shot.shot_id, r.id)]
            out.append(row)
        rows.append({"shot_id": shot.shot_id, "room_type": shot.room_type,
                     "setting": next((r.setting for r in regions if r.setting), None), "regions": out})
    return rows


def _num(x: str):
    try:
        return float(x)
    except ValueError:
        return None


def _line_report(warnings: list | None) -> list[dict]:
    """Per photo shot: its long lines judged and the worst bend (output px at 2160 p) on the first, middle and last
    frame (render/line_check.py, client review 2026-12 item 1), from the render's own line_check lines."""
    rows, action = [], {}
    for w in warnings or []:
        if w.startswith("line_check_eased:"):               # drawn with less depth travel
            _, shot_id, cap, was = w.split(":")
            action[shot_id] = {"action": "eased", "cap_px": float(cap[:-2]), "was_bend_px": float(was[5:-2])}
        elif w.startswith("line_check_flat:"):               # drawn without depth
            _, shot_id, was = w.split(":")
            action[shot_id] = {"action": "flat", "cap_px": 0.0, "was_bend_px": float(was[5:-2])}
    for w in warnings or []:
        if w.startswith("line_check:"):
            _, shot_id, lines, worst, first, mid, last = w.split(":")
            rows.append({"shot_id": shot_id, "lines": int(lines), "bend_px": float(worst[:-2]),
                         "first_px": _num(first), "middle_px": _num(mid), "last_px": _num(last),
                         **action.pop(shot_id, {})})
    rows += [{"shot_id": k, "lines": None, "bend_px": None, **v} for k, v in action.items()]     # (flat: not measured again)
    return rows


def _depth_report(warnings: list | None) -> list[dict]:
    """Per photo shot drawn with depth: its visible background fill (output px at 2160 p) on the middle and last frame
    and what the render did about it (render/depth_check.py), from the render's own depth_check lines."""
    rows, action = [], {}
    for w in warnings or []:
        if w.startswith("depth_check_eased:"):
            _, shot_id, cap, was = w.split(":")
            action[shot_id] = {"action": "eased", "cap_px": float(cap[:-2]), "was_vis_px": float(was[5:-2])}
        elif w.startswith("depth_check_flat:"):
            _, shot_id, was = w.split(":")
            action[shot_id] = {"action": "flat", "cap_px": 0.0, "was_vis_px": float(was[5:-2])}
    for w in warnings or []:
        if w.startswith("depth_check:"):
            _, shot_id, worst, mid, last = w.split(":")
            rows.append({"shot_id": shot_id, "vis_px": float(worst[:-2]), "middle_px": _num(mid), "last_px": _num(last),
                         **action.pop(shot_id, {})})
    rows += [{"shot_id": k, "vis_px": None, **v} for k, v in action.items()]
    return rows


def _sky_report(plan, warnings: list) -> list[dict]:
    """The sky effects and their strengths per shot (motion/sky.sky_report); never fails a render."""
    try:
        from tour_worker.motion.sky import sky_report
        return sky_report(plan)
    except Exception as e:  # noqa: BLE001
        warnings.append(f"sky_report_failed:{type(e).__name__}")
        return []

import hashlib
import json
import math
from typing import Any

from tour_worker.scoring.rooms import canon
from tour_worker.scoring.schemas import ScoringReport

from .allocate import SelectedShot, allocate_shots
from .camera import generate_ken_burns
from .captions import apply_captions
from .transitions import choose_transitions
from .cinematic import ShotInput, plan_cameras
from .config import PlannerConfig
from .music_sync import apply_sync, sync_to_music
from .perceptual import plan_motion_regions
from .presets import LATERAL_PRESETS, preset_to_camera, select_preset
from tour_worker.scoring.autoroom import is_indoors, is_open_air
from .scene_context import blend_grid, from_scene
from .schemas import (
    CameraEasing,
    MotionBlur,
    Parallax,
    CameraParams,
    CameraPoint,
    OutputParams,
    Branding,
    PlanProvenance,
    RoomLabels,
    Shot,
    ShotPlan,
    SourceImage,
    TransitionParams,
    Voiceover,
)


def _compute_plan_hash(plan_dict: dict) -> str:
    # Remove provenance.plan_hash if exists
    if "provenance" in plan_dict and "plan_hash" in plan_dict["provenance"]:
        plan_dict["provenance"].pop("plan_hash", None)

    canonical_json = json.dumps(
        plan_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def build_shot_plan(
    report: ScoringReport,
    listing_id: str,
    assets: dict[str, dict[str, Any]],
    preset: str = "property_showcase",
    budget_blocked: bool = False,
    cfg: PlannerConfig | None = None,
    detections_by_photo: dict[str, list[dict] | None] | None = None,
    music_track: dict | None = None,
    scenes_by_photo: dict[str, dict | None] | None = None,
) -> ShotPlan:
    """The shot plan (_build_shot_plan), never longer than cfg.max_total_s: the music sync
    lengthens shots (room shots up to 1.25x) after they are chosen, so a tour chosen at the cap
    can end over it (2026-11-20: 112 s against a 90 s cap) - it is chosen again with the budget
    cut by the overshoot, at most MAX_RECUT times (warning synced_over_cap_recut)."""
    cfg = cfg or PlannerConfig()
    cap = cfg.max_total_s
    args = (report, listing_id, assets, preset, budget_blocked)
    kw = dict(detections_by_photo=detections_by_photo, music_track=music_track, scenes_by_photo=scenes_by_photo)
    plan = _build_shot_plan(*args, cfg=cfg, **kw)
    budget = cap
    for _ in range(MAX_RECUT):
        if plan.total_duration_s <= cap + 1e-3:
            break
        budget *= 0.98 * cap / plan.total_duration_s
        plan = _build_shot_plan(*args, cfg=cfg.model_copy(update={"max_total_s": budget}), **kw)
        _add_warning(plan, "synced_over_cap_recut")
    if plan.total_duration_s > cap + 1e-3:
        _add_warning(plan, "over_max_total")
    return plan


def _add_warning(plan: ShotPlan, w: str) -> None:
    """A warning added after the plan is built: the hash covers the warnings, so it is redone."""
    if w not in plan.warnings:
        plan.warnings = sorted(plan.warnings + [w])
        plan.provenance.plan_hash = None
        plan.provenance.plan_hash = _compute_plan_hash(plan.model_dump(mode="json"))


MAX_RECUT = 3


CUT_TURN_DEG = 40.0  # the sync cuts where the direction change into the next shot stays under this (45 less a margin)
PHASE_DEG = 30.0   # a cut is made in the move's last phase: its exit within this of the path's end exit
HEALTHY = 0.5      # a cut where the move runs at under half its own typical pace stops the camera


def _angle(a, b) -> float:
    """Angle between two (x, y, forward) motions, degrees (0 when either is still)."""
    na, nb = math.sqrt(sum(c * c for c in a)), math.sqrt(sum(c * c for c in b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (na * nb)))))


def cut_windows(shots, cfg) -> list:
    """Per shot, the earliest cut (s) from which its move keeps moving to the end of the sync's window
    - a move that slows or turns back inside its handles (a pan that comes back to the room's centre)
    is only cut once it is under way again; None: no limit (planner/speed_band speeds, at the
    shot's own easing)."""
    from tour_worker.render.continuity import Motion, turn_between

    from .speed_band import _ends, _entry_motion, _exit_motion
    out = []
    fps = cfg.fps
    for k, s in enumerate(shots):
        cam = s.camera
        if cam.type != "keyframe_path" or not getattr(cam, "path_s", None) or s.source is None:
            out.append(None)
            continue
        w, h = s.source.width, s.source.height
        lo_s = max(0.5, s.duration_s - cfg.cut_handle_s)
        hi_s = min(cam.path_s, s.duration_s + cfg.cut_handle_s)
        steps = max(2, int(round((hi_s - lo_s) * fps / 3)))
        ds = [lo_s + (hi_s - lo_s) * i / steps for i in range(steps + 1)]
        v = [_ends(cam, w, h, cfg.output_width, cfg.output_height, d, fps)[1] for d in ds]
        typical = sorted(v)[len(v) // 2]
        entry = _ends(cam, w, h, cfg.output_width, cfg.output_height, s.duration_s, fps)[0]
        ref = max(typical, entry)
        dirs = [_exit_motion(cam, w, h, cfg.output_width, cfg.output_height, d, fps) for d in ds]
        # the cut into the next shot (same part of the home): where the end of the window holds the
        # direction rule, no cut earlier than the rule holds (item 10; 8K demo 2026-12-16: a reveal cut just
        # into its pull-back turned 46.9 deg where a cut 0.5 s later turned 23)
        turn_to = None
        nx = shots[k + 1] if k + 1 < len(shots) else None
        if nx is not None and _part(nx) == _part(s) and nx.source is not None and nx.camera.type == "keyframe_path" \
                and getattr(nx.camera, "path_s", None):
            e = Motion(*_entry_motion(nx.camera, nx.source.width, nx.source.height, cfg.output_width,
                                      cfg.output_height, fps))
            def turn_to(m, e=e):           # noqa: E306
                t = turn_between(Motion(*m), e)
                return 0.0 if t is None else t
            if turn_to(dirs[-1]) > CUT_TURN_DEG:
                turn_to = None             # (not held anywhere in the window: the planner's to fix)
        start = None
        for d, x, m in zip(reversed(ds), reversed(v), reversed(dirs)):
            if x < HEALTHY * ref or _angle(m, dirs[-1]) > PHASE_DEG or (turn_to and turn_to(m) > CUT_TURN_DEG):
                break                     # (or still in an earlier phase of the move: a reveal's pan
            start = d                     #  before its pull-back exits another way - the planner
                                          #  judged the cut on the last phase, cinematic.move_ends)
        out.append(None if start is None or start <= lo_s + 1e-6 else round(start, 3))
    return out


def _part(shot) -> str:
    """The part of the home a shot is in: interior, or exterior (the entrance and the outdoor close)."""
    return "exterior" if shot.narrative_stage in ("exterior_open", "amenity_close") else "interior"


def set_continuous_easing(shots) -> None:
    """Continuous cuts (client review 2026-11-20, item 2): the camera eases in on the tour's first
    shot and out on its last, and holds a steady speed through every cut between (linear); a lone
    shot eases both ways. Only cameras with path_s (render/camera_path.ramp_profile)."""
    moving = [s for s in shots if getattr(s.camera, "path_s", None)]
    for s in moving:
        s.camera.easing = CameraEasing.LINEAR
    if moving:
        moving[0].camera.easing = CameraEasing.EASE_IN
        moving[-1].camera.easing = CameraEasing.EASE_IN_OUT if len(moving) == 1 else CameraEasing.EASE_OUT


def _build_shot_plan(
    report: ScoringReport,
    listing_id: str,
    assets: dict[str, dict[str, Any]],
    preset: str = "property_showcase",
    budget_blocked: bool = False,
    cfg: PlannerConfig | None = None,
    detections_by_photo: dict[str, list[dict] | None] | None = None,
    music_track: dict | None = None,
    scenes_by_photo: dict[str, dict | None] | None = None,
) -> ShotPlan:
    """detections_by_photo: photo_id -> mask regions (the tour_segment job, OneFormer), used
    for perceptual motion regions (plan 1.4). None or missing photos: no regions.
    music_track: {track_id, s3_uri, sha256, analysis} from the music library: shot lengths are
    snapped to its beats before the cameras are planned (plan 1.5, planner/music_sync.py).
    scenes_by_photo: photo_id -> OneFormer scene summary (segment_photos scenes_out): what each
    photo shows drives shot lengths and camera moves (planner/scene_context.py); without it the
    saliency signals alone are used."""
    if cfg is None:
        cfg = PlannerConfig()

    warnings = []

    # 9. Presets handling
    from .tour_presets import TOUR_PRESETS
    if preset not in TOUR_PRESETS:
        warnings.append("preset_not_defined")

    # Unclassified photos warning
    unclassified = sum(1 for p in report.photos if p.room_type is None)
    if unclassified > 0:
        warnings.append(f"unclassified_photos:{unclassified}")

    # 1. Mode determination
    num_photos = len(report.photos)
    distinct_rooms = len({p.room_type for p in report.photos if p.room_type})

    mode = "cinematic"
    fallback_reason = None

    if budget_blocked:
        mode = "slideshow"
        fallback_reason = "budget_exceeded"
    elif num_photos < cfg.min_photos:
        mode = "slideshow"
        fallback_reason = "insufficient_photos"
    elif distinct_rooms < cfg.min_room_types:
        mode = "slideshow"
        fallback_reason = "insufficient_room_types"

    # 2. Shot Selection
    contexts = {}
    for p in report.photos:
        m = p.motion
        contexts[p.photo_id] = from_scene(
            (scenes_by_photo or {}).get(p.photo_id),
            *((m.peak_x, m.peak_y, m.spread) if m else (0.5, 0.5, 0.4)),
        )

    shots_to_use: list[SelectedShot] = []
    if mode == "cinematic":
        shots_to_use, alloc_warnings = allocate_shots(report, cfg, contexts)
        for w in alloc_warnings:
            if w not in warnings:
                warnings.append(w)
    else:
        # Slideshow mode: up to slideshow_max_shots best photos (heroes first, narrative order)
        # We need heroes in narrative order, then remaining photos in narrative order,
        # sorted by score.
        heroes = []
        for r_key in report.sequence:
            room = next((r for r in report.rooms if r.room_key == r_key), None)
            if room:
                heroes.append((room, room.hero_photo_id))

        # Build list of candidates.
        # Determinism: ties broken by (score desc, photo_id). Actually report.photos
        # is already ordered? No.
        # But we sort here.
        hero_ids = {h[1] for h in heroes}
        candidates = []
        for h_room, h_id in heroes:
            candidates.append(
                SelectedShot(
                    h_id,
                    h_room.room_key,
                    "hero",
                    cfg.base_shot_s,
                    is_hero=True,
                    narrative_order=h_room.narrative_order,
                )
            )

        remaining = []
        for room in report.rooms:
            for p in room.photos:
                if p.photo_id not in hero_ids:
                    remaining.append((room, p))

        # Sort remaining by (narrative_order, -score, photo_id)
        remaining.sort(key=lambda x: (x[0].narrative_order, -x[1].total, x[1].photo_id))
        for r_room, r_p in remaining:
            candidates.append(
                SelectedShot(
                    r_p.photo_id,
                    r_room.room_key,
                    "detail",
                    cfg.base_shot_s,
                    is_hero=False,
                    narrative_order=r_room.narrative_order,
                )
            )

        max_allowed_shots = min(
            cfg.slideshow_max_shots,
            int(cfg.max_total_s // cfg.shot_min_s),
        )
        shots_to_use = candidates[:max_allowed_shots]

        # Allocate durations within [min_total_s, max_total_s]
        if shots_to_use:
            target_dur = max(
                cfg.min_total_s,
                min(cfg.max_total_s, len(shots_to_use) * cfg.base_shot_s),
            )
            per_shot = round(target_dur / len(shots_to_use), 2)
            per_shot = max(cfg.shot_min_s, min(cfg.shot_max_s, per_shot))

            # While total exceeds max_total_s, trim lowest priority shots
            while len(shots_to_use) * per_shot > cfg.max_total_s and len(shots_to_use) > 1:
                shots_to_use.pop()

            for i, s in enumerate(shots_to_use):
                s.order_idx = i + 1
                s.final_duration = per_shot

    # Build Output
    output_params = OutputParams(
        width=cfg.output_width, height=cfg.output_height, fps=cfg.fps, codec="h264",
        max_bytes=cfg.output_max_bytes, hevc=cfg.output_hevc or None,
        room_labels=RoomLabels(**cfg.output_room_labels) if cfg.output_room_labels is not None else None,
        mls_copy=cfg.output_mls_copy or None,
        branding=Branding(**cfg.output_branding) if cfg.output_branding else None,
        motion_blur=MotionBlur(shutter=cfg.motion_blur_shutter, min_px_f=cfg.motion_blur_min_px_f,
                               max_samples=cfg.motion_blur_max_samples) if cfg.motion_blur else None,
        parallax=Parallax(cap_px=cfg.parallax_cap_px) if cfg.parallax else None,
    )

    # 3. Assemble Plan
    final_shots: list[Shot] = []
    total_dur = 0.0
    prev_selected_preset: str | None = None
    lateral_run = 0
    last_lateral: str | None = None
    wide_rooms = frozenset(cfg.motion_wide_rooms)
    tall_rooms = frozenset(cfg.motion_tall_rooms)
    small_rooms = frozenset(cfg.motion_small_rooms)

    for idx, sel_shot in enumerate(shots_to_use):
        # find photo_score
        ps = next((p for p in report.photos if p.photo_id == sel_shot.photo_id), None)
        if not ps:
            continue

        # extract dimensions and canonical uri from assets dict
        asset_info = assets.get(sel_shot.photo_id, {})
        sw = asset_info.get("width")
        sh = asset_info.get("height")
        canonical_uri = asset_info.get("uri", "")

        if not sw or not sh:
            if "source_dims_missing" not in warnings:
                warnings.append("source_dims_missing")
            # fallback static camera
            sw, sh = cfg.output_width, cfg.output_height

        # extract framing
        sub_x, sub_y = 0.5, 0.5
        framing_details = ps.criteria.get("framing")
        if framing_details and framing_details.details:
            if "subject_x" in framing_details.details and "subject_y" in framing_details.details:
                sub_x = float(framing_details.details["subject_x"] or 0.5)
                sub_y = float(framing_details.details["subject_y"] or 0.5)

        if cfg.use_motion_presets:
            shot_id = f"s{sel_shot.order_idx:02d}"

            selected_preset = select_preset(
                idx=idx,
                total_shots=len(shots_to_use),
                role=sel_shot.role,
                order=sel_shot.order_idx,
                prev_preset=prev_selected_preset,
                cycle=cfg.motion_preset_cycle,
                first_preset=cfg.motion_preset_first,
                last_preset=cfg.motion_preset_last,
                hero_preferred=cfg.motion_preset_hero_preferred,
                hero_alternate=cfg.motion_preset_hero_alternate,
                detail_preferred=cfg.motion_preset_detail_preferred,
                detail_alternate=cfg.motion_preset_detail_alternate,
                room_type=ps.room_type,
                lateral_run=lateral_run,
                last_lateral=last_lateral,
                wide_rooms=wide_rooms,
                tall_rooms=tall_rooms,
                max_lateral_run=cfg.motion_max_lateral_run,
                tall_preferred=cfg.motion_preset_tall_preferred,
                tall_alternate=cfg.motion_preset_tall_alternate,
                hero_sweep=cfg.motion_preset_hero_sweep,
            )
            prev_selected_preset = selected_preset

            room_speed = (
                cfg.motion_speed_small if canon(ps.room_type) in small_rooms else cfg.motion_speed
            )
            speed = room_speed * min(1.0, sel_shot.final_duration / cfg.motion_reference_shot_s)

            cam_dict, fallback_label = preset_to_camera(
                preset=selected_preset,
                src_w=sw,
                src_h=sh,
                out_w=cfg.output_width,
                out_h=cfg.output_height,
                subject_x=sub_x,
                subject_y=sub_y,
                order=sel_shot.order_idx,
                max_zoom=cfg.motion_max_zoom,
                zoom_step=cfg.motion_zoom_step,
                scale_factors=cfg.motion_scale_factors,
                subject_x_high=cfg.motion_subject_x_high,
                subject_x_low=cfg.motion_subject_x_low,
                speed=speed,
            )

            if cam_dict["preset"] in LATERAL_PRESETS:
                lateral_run += 1
                last_lateral = cam_dict["preset"]
            else:
                lateral_run = 0

            if fallback_label != "none":
                warnings.append(f"preset_downgraded:{shot_id}:{fallback_label}")

            cam_params = CameraParams(**cam_dict)
        else:
            # Variety based on order_idx (4 distinct cinematic moves:
            # dramatic push-in, sweeping pan, gentle push+vertical pan, diagonal drift)
            variety = sel_shot.order_idx % 4
            ex, ey = sub_x, sub_y

            # Deterministic delta based on role
            if idx == len(shots_to_use) - 1:
                delta = cfg.kb_final_zoom_delta * 2.0  # Make it more dramatic
            elif sel_shot.is_hero:
                delta = cfg.kb_hero_zoom_delta * 1.5
            else:
                delta = cfg.kb_zoom_delta * 1.5

            if variety == 0:
                # Variety 0: Dramatic Push-In (Center to Subject)
                sx, sy = 0.5, 0.5
                z_start = 1.0
                z_end = 1.0 + delta + 0.10
            elif variety == 1:
                # Variety 1: Sweeping Horizontal Pan (Constant Zoom)
                sx = 0.2 if sub_x >= 0.5 else 0.8
                sy = sub_y
                z_start = 1.15
                z_end = 1.15 + (delta * 0.5)
            elif variety == 2:
                # Variety 2: Gentle Push-In + Vertical Pan
                sx = sub_x
                sy = 0.2 if sub_y >= 0.5 else 0.8
                z_start = 1.10
                z_end = 1.10 + delta
            else:
                # Variety 3: Slow Diagonal Drift
                sx = 0.2 if sub_x >= 0.5 else 0.8
                sy = 0.2 if sub_y >= 0.5 else 0.8
                z_start = 1.15
                z_end = 1.15 + (delta * 0.5)

            cam_params, cam_warning = generate_ken_burns(
                source_w=sw,
                source_h=sh,
                output_w=cfg.output_width,
                output_h=cfg.output_height,
                start_x=sx,
                start_y=sy,
                end_x=ex,
                end_y=ey,
                zoom_start=z_start,
                zoom_end=z_end,
            )
            if cam_warning and cam_warning not in warnings:
                warnings.append(cam_warning)

            # For missing dimensions, enforce static camera (zoom 1.0 at both ends, centred)
            if sw is None or sh is None:
                c = CameraPoint(cx=0.5, cy=0.5, zoom=1.0)
                cam_params = CameraParams(
                    type="ken_burns", easing=CameraEasing.EASE_IN_OUT, start=c, end=c
                )

        # Transition
        transition = TransitionParams(type="cut", duration_s=0.0)

        # URI
        # As per instructions: "each shot's image_uri is what the worker fetches".
        # The planner contract needs an image_uri.
        # "If a worker-side fallback is needed, add an optional image_urls map
        # keyed by s3:// URI, outside the plan and excluded from plan_hash."

        narrative_stage_val = "unknown"
        room = next((r for r in report.rooms if r.room_key == sel_shot.room_key), None)
        if room:
            narrative_stage_val = room.narrative_stage

        final_shots.append(
            Shot(
                shot_id=f"s{sel_shot.order_idx:02d}",
                order=sel_shot.order_idx,
                asset_id=sel_shot.photo_id,
                image_uri=canonical_uri,
                source=SourceImage(width=sw, height=sh),
                room_key=sel_shot.room_key,
                room_type=ps.room_type or "unknown",
                narrative_stage=narrative_stage_val,
                role=sel_shot.role,
                duration_s=sel_shot.final_duration,
                camera=cam_params,
                transition_in=transition,
            )
        )
        total_dur += sel_shot.final_duration

    # Beat sync (plan 1.5): cuts on the track's hooks and beats within each shot's role bounds.
    # Time-warp sync: the cameras are planned for the shots' NORMAL lengths (below); each shot then
    # gets its synced length and a time warp (user 2026-10-19). Continuous cuts (client review
    # 2026-11-20, item 3): the cameras are planned first, a handle long, and the sync cuts each
    # move only where it is still moving (cut_windows) - never retimed.
    music, synced_durations, synced = None, None, None

    def run_sync(windows=None):
        nonlocal music, synced_durations, synced
        c = cfg if windows is None else cfg.model_copy(update={"cut_windows": windows})
        synced = sync_to_music([s.duration_s for s in final_shots], music_track, c, [s.role for s in final_shots])
        synced_durations = synced.durations
        music = synced.music
        if synced.warning:
            warnings.append(synced.warning)
        warnings.extend(synced.extra_warnings or [])

    cams_first = cfg.continuous_cuts and cfg.motion_engine == "cinematic" and mode == "cinematic"
    if music_track and final_shots and not cams_first:
        run_sync()

    chosen_plan_version = "1.2" if cfg.use_motion_presets else "1.1"

    # Cinematic engine (plan 1.3): replaces each shot's camera with a reveal chosen from the room
    # type, role, the photo's motion signals (scoring/motion.py) and the shot's allocated length.
    if cfg.motion_engine == "cinematic" and mode == "cinematic" and final_shots:
        scores = {p.photo_id: p for p in report.photos}
        # the length each move is planned for: with continuous cuts and music, a handle longer
        # than the shot (the sync cuts it inside); else the shot's own length
        handle = cfg.cut_handle_s if (cfg.continuous_cuts and music_track) else 0.0
        path_len = {shot.shot_id: shot.duration_s + handle for shot in final_shots}
        inputs = []
        for shot in final_shots:
            m = scores[shot.asset_id].motion
            ctx = contexts.get(shot.asset_id)
            inputs.append(ShotInput(
                shot_id=shot.shot_id, src_w=shot.source.width, src_h=shot.source.height,
                room_type=shot.room_type, narrative_stage=shot.narrative_stage, role=shot.role,
                room_key=shot.room_key, duration_s=path_len[shot.shot_id],
                cut_from_u=max(0.0, 1.0 - 2 * handle / path_len[shot.shot_id]) if handle else 1.0,
                **({"peak_x": ctx.interest_x if ctx else m.peak_x,
                    "peak_y": ctx.interest_y if ctx else m.peak_y, "spread": m.spread,
                    "coverage_class": m.coverage_class,
                    "grid": blend_grid(m.grid, ctx) if ctx else m.grid} if m else {}),
                ctx=ctx if ctx is not None and ctx.semantic else None,
            ))
        # rendered frames per shot: the worker's timeline for hard cuts (boundaries rounded)
        bounds, cum = [0], 0.0
        for shot in final_shots:
            cum += path_len[shot.shot_id]
            bounds.append(round(cum * cfg.fps))
        frames = [b - a for a, b in zip(bounds, bounds[1:], strict=False)]
        result = plan_cameras(
            inputs, frames, cfg.output_width, cfg.output_height, cfg.cinematic_speed
        )
        for k, (shot, cam) in enumerate(zip(final_shots, result.cameras, strict=True)):
            shot.camera = cam
            # a cut into another part of the home may turn the camera around (item 5): marked, with why
            if k and _part(final_shots[k - 1]) != _part(shot):
                shot.cut_reason = f"part_of_home:{_part(final_shots[k - 1])}->{_part(shot)}"
            if cfg.continuous_cuts and cam.type == "keyframe_path":
                cam.path_s = round(path_len[shot.shot_id], 3)
        warnings.extend(w for w in result.warnings if w not in warnings)
        chosen_plan_version = "1.3"

    if music_track and final_shots and cams_first:
        set_continuous_easing(final_shots)          # (the windows judge each move at its own easing)
        run_sync(cut_windows(final_shots, cfg) if chosen_plan_version == "1.3" else None)
    if synced_durations is not None:                 # retime every shot to its synced length
        apply_sync(final_shots, synced, cfg)
        total_dur = sum(synced_durations)
    if cfg.continuous_cuts:
        set_continuous_easing(final_shots)
    if cfg.continuous_cuts and cfg.speed_band and chosen_plan_version == "1.3":
        # one speed band per tour, matched across every cut at the cuts as synced (client review
        # 2026-11-20, item 4; planner/speed_band.py)
        from .speed_band import apply_speed_band
        warnings.extend(apply_speed_band(final_shots, cfg.pacing, cfg.output_width, cfg.output_height, cfg.fps))
    if chosen_plan_version == "1.3":
        # Perceptual motion (plan 1.4): curtains, plants, trees and water move inside their masks.
        if cfg.perceptual_motion and detections_by_photo:
            # every shot, exteriors included: OneFormer finds trees and water as well as
            # curtains and plants
            for shot in final_shots:
                dets = detections_by_photo.get(shot.asset_id)
                if dets is None:
                    if shot.asset_id in detections_by_photo:
                        warnings.append(f"perceptual_unavailable:{shot.shot_id}")
                    continue
                regions = plan_motion_regions(
                    listing_id, shot.shot_id, shot.camera, dets, shot.source.width,
                    shot.source.height, cfg.output_width, cfg.output_height, cfg,
                    room_type=shot.room_type,
                    indoors=is_indoors((scenes_by_photo or {}).get(shot.asset_id)),
                    open_air=is_open_air((scenes_by_photo or {}).get(shot.asset_id)),
                )
                if regions:
                    shot.motion_regions = regions
                    chosen_plan_version = "1.4"


    if music is not None:
        chosen_plan_version = "1.5"

    # transitions chosen by content: cuts by default, a fade
    # for daylight <-> twilight (planner/transitions.py); centred on the cuts, so they stay on the beat
    if cfg.transitions and mode == "cinematic" and len(final_shots) > 1:
        choose_transitions(final_shots, cfg.dusk_photos)

    # room labels and the staged disclosure (render/overlays.py); unset fields stay out of the JSON
    apply_captions(final_shots, cfg.output_room_labels is not None, cfg.staged_photos)

    # each shot's effective enlargement of its source (output px per source px at its tightest frame);
    # over 1 the photo is smaller than the frame shows it
    from tour_worker.render.camera_path import shot_enlargement
    for s in final_shots:
        if s.source is None:
            continue
        e = shot_enlargement(s.camera, s.source.width, s.source.height, output_params.width, output_params.height)
        if e is not None:
            s.enlargement = round(e, 3)
            if e > 1.0 + 1e-3:
                warnings.append(f"source_below_output:{s.shot_id}:{e:.2f}x")

    prov = PlanProvenance(
        scoring_config_version=report.config.version,
        planner_config_version=cfg.version,
        plan_hash=None,
    )

    plan = ShotPlan(
        plan_version=chosen_plan_version,
        listing_id=listing_id,
        mode=mode,
        fallback_reason=fallback_reason,
        preset=preset,
        output=output_params,
        total_duration_s=round(total_dur, 2),
        shots=final_shots,
        warnings=sorted(warnings),
        provenance=prov,
        music=music,
        voiceover=Voiceover(**cfg.voiceover) if cfg.voiceover else None,
    )

    plan_dict = plan.model_dump(mode="json")
    plan.provenance.plan_hash = _compute_plan_hash(plan_dict)

    return plan

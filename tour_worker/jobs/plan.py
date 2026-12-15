"""`tour_plan` job: a tour's photos -> photo scoring -> shot plan (the plan tour_render renders).

Request:  {"job_type": "tour_plan", "job_id": ..., "listing_id": ...,
           "photos": [{"photo_id", "uri", "room_type", "room_label"?, "staged"?}], "image_urls"?: {uri: fetch URL},
           "segments"?: {photo_id: [region, ...] | None}, "scenes"?: {photo_id: summary | None},
           "music_track"?: {"track_id", "s3_uri", "sha256", "analysis"},
           "options"?: {"preset", "budget_blocked", "output_width", "output_height", "max_total_s",
                        "max_bytes", "hevc", "parallax"?: bool (default true), "parallax_cap_px"?: 4-48, "pacing"?: slow|normal|fast,
                        "room_labels"?: {"font", "scale", "placement"}, "mls_copy"}}
Response: {"status": "completed", "plan": {...}, "plan_hash": ..., "scoring": {...},
           "warnings": [...], "seconds": ...}

The photos are fetched like tour_render's (image_urls maps a photo's uri to the URL to fetch
instead; the plan keeps the uri, as hashed). Scoring (tour_worker.scoring) and planning
(tour_worker.planner.build_shot_plan) are the backend's former code, unchanged: the same inputs
give the same plan, byte for byte. `segments` and `scenes` are the tour_segment job's `results`
and `scenes`. The plan is checked with contract.plan.parse_plan, the validator tour_render uses,
before it is returned.

A photo that cannot be fetched or decoded is left out with a warning (photo_fetch_failed:<id>,
photo_unreadable:<id>); with no photo left the job fails with image_fetch_failed. Scoring or
planning errors fail it with planning_failed; a plan the validator rejects keeps the validator's
code (invalid_plan, ...).
Contracts: tour_worker.contract.jobs (TourPlanRequest / TourPlanResult).
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np

from tour_worker.contract.jobs import TourPlanRequest
from tour_worker.contract.plan import parse_plan, plan_failure
from tour_worker.errors import failure
from tour_worker.planner.transitions import is_dusk
from tour_worker.scoring.rooms import tier_for
from tour_worker.timing import Stopwatch


def _tour_looks(plan_dict: dict, stats: dict, tiers: dict, warnings: list) -> None:
    """One look per tour (planner/look.py): each interior photo matched to the hero's colour and exposure, on its
    shots; the plan hash is taken again over the plan with them."""
    from tour_worker.contract.plan import compute_plan_hash
    from tour_worker.planner.look import build_looks
    interiors = {p for p, t in tiers.items() if t != "exterior"}
    shots = plan_dict.get("shots") or []
    hero = next((s["asset_id"] for s in shots if s.get("role") == "hero" and s["asset_id"] in interiors
                 and tiers.get(s["asset_id"]) == "living_room"), None) \
        or next((s["asset_id"] for s in shots if s.get("role") == "hero" and s["asset_id"] in interiors), None)
    if hero is None:                      # no interior hero (a tour whose heroes are exteriors): the first interior shot that
        for s in shots:                   # is not a close-up is the reference - the tour still gets one look
            if s["asset_id"] in interiors and s.get("role") != "close":
                hero = s["asset_id"]
                break
        if hero is None:
            hero = next((s["asset_id"] for s in shots if s["asset_id"] in interiors), None)
        if hero is None:
            return
        warnings.append(f"look_reference:{hero}:no_interior_hero")
    looks = build_looks(stats, hero, {s["asset_id"] for s in shots} & interiors, warnings)
    if not looks:
        return
    for s in shots:
        if s["asset_id"] in looks:
            s["look"] = looks[s["asset_id"]]
    plan_dict["provenance"]["plan_hash"] = compute_plan_hash(plan_dict)


def _fetch_photos(req: TourPlanRequest, storage, workdir: str):
    """(scoring inputs, assets, warnings, twilight photo ids, look stats by photo). assets: photo_id -> {uri, width, height}, the planner's
    asset map (width / height as OpenCV decodes the photo, EXIF orientation applied)."""
    inputs, assets, warnings, dusk, stats = [], {}, [], set(), {}
    from tour_worker.io.images import prefetch     # all at once (one at a time: 34 s for the 8K listing)
    prefetch(storage, [(req.image_urls.get(p.uri, p.uri), os.path.join(workdir, f"photo_{i:03d}"))
                       for i, p in enumerate(req.photos)])
    for i, photo in enumerate(req.photos):
        local = os.path.join(workdir, f"photo_{i:03d}")
        try:
            if not os.path.exists(local):
                storage.get(req.image_urls.get(photo.uri, photo.uri), local)
            with open(local, "rb") as f:
                data = f.read()
        except Exception as e:  # noqa: BLE001 - one photo never fails the job
            warnings.append(f"photo_fetch_failed:{photo.photo_id}:{type(e).__name__}")
            continue
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            warnings.append(f"photo_unreadable:{photo.photo_id}")
            continue
        inputs.append((photo.photo_id, data, photo.room_type))
        if tier_for(photo.room_type) == "exterior" and is_dusk(img):   # daylight <-> twilight: a fade
            dusk.add(photo.photo_id)
        if tier_for(photo.room_type) != "exterior":
            from tour_worker.planner.look import measure
            stats[photo.photo_id] = measure(img)
        assets[photo.photo_id] = {"uri": photo.uri, "width": img.shape[1], "height": img.shape[0]}
    return inputs, assets, warnings, frozenset(dusk), stats


def _branding(raw: dict | None) -> dict | None:
    """options.branding, checked against the plan contract (contract.plan.Branding); None or empty: none."""
    if not raw:
        return None
    from tour_worker.contract.plan import Branding
    return Branding(**raw).model_dump(exclude_none=True)


def _voiceover(raw: dict | None) -> dict | None:
    """options.voiceover, checked against the plan contract (contract.plan.Voiceover)."""
    if not raw:
        return None
    from tour_worker.contract.plan import Voiceover
    v = Voiceover(**raw)
    if not 0.0 <= v.balance <= 1.0:
        raise ValueError("voiceover.balance must be within 0-1")
    return v.model_dump()


def _planner_config(req: TourPlanRequest, **extra_fields):
    """The planner's settings from the request's options (preset, pacing, output, branding, labels,
    voiceover): the same for a photo tour and a 3D tour."""
    from tour_worker.planner.config import PlannerConfig
    from tour_worker.planner.tour_presets import preset as tour_preset
    opts = req.options
    pre = tour_preset(opts.preset)
    branding = _branding(opts.branding)
    if pre.get("kicker"):                      # Just Listed: a line above the address
        branding = {**(branding or {}), "kicker": pre["kicker"]}
    end_card = bool(branding and (branding.get("agent") or branding.get("logo_uri")))
    extra = {"final_shot_min_s": PlannerConfig().end_card_hold_s} if end_card else {}
    if pre.get("outdoor_boost"):
        extra["outdoor_boost"] = pre["outdoor_boost"]
    if pre.get("open_high"):
        extra["music_v2_open_high"] = 6.0
    if opts.parallax_cap_px is not None:
        extra["parallax_cap_px"] = opts.parallax_cap_px
    return PlannerConfig(**extra, **extra_fields, pacing=opts.pacing or pre["pacing"],
                         output_width=opts.output_width, output_height=opts.output_height,
                         max_total_s=opts.max_total_s, walkthrough=opts.walkthrough, output_max_bytes=opts.max_bytes,
                         output_hevc=opts.hevc, output_mls_copy=opts.mls_copy, parallax=opts.parallax,
                         output_room_labels=opts.room_labels.model_dump() if opts.room_labels else None,
                         output_branding=branding, voiceover=_voiceover(opts.voiceover))


def _run_plan_3d(req: TourPlanRequest, storage, workdir: str, sw, t0: float) -> dict:
    """A 3D tour: fetch and load the scene, plan it from its rooms (tour_worker/planner3d)."""
    from tour_worker.planner3d.plan import plan_tour_3d
    from tour_worker.scene import SceneInvalid
    from tour_worker.scene.cache import ensure_scene
    from tour_worker.scene.splat_io import load_scene
    sc = req.scene
    try:
        from tour_worker.config import get_settings
        cache = get_settings().scene_cache_dir         # the scene cache (SCENE_CACHE_DIR): fetched once
        with sw.stage("scene_fetch"):
            path = ensure_scene(sc.uri, sc.sha256, sc.format, storage, cache or os.path.join(workdir, "scene"),
                                req.image_urls.get(sc.uri), verify=get_settings().scene_verify_hash)
        with sw.stage("scene_load"):
            model = load_scene(path, sc.format, max_sh_degree=0)
        if not cache:
            os.remove(path)
    except SceneInvalid as e:
        return failure("scene_invalid", str(e))
    except Exception as e:  # noqa: BLE001
        return failure("scene_fetch_failed", f"{type(e).__name__}: {e}")
    labels, label_warnings = None, []
    if sc.labels_uri:                              # what every splat is (the scene_label job)
        from tour_worker.scene.semantics import check_binding, load_labels
        try:
            with sw.stage("labels_fetch"):
                lpath = ensure_scene(sc.labels_uri, sc.labels_sha256 or "", "npz", storage,
                                     os.path.join(workdir, "labels"), req.image_urls.get(sc.labels_uri))
                labels = load_labels(lpath)
            why = check_binding(labels, sc.sha256, len(model))
            if why:
                raise ValueError(why)
        except Exception as e:  # noqa: BLE001 - labels never fail a plan: it plans from the geometry
            labels, label_warnings = None, [f"scene_labels_skipped:{type(e).__name__}"]
    try:
        cfg = _planner_config(req)
        with sw.stage("planning"):
            plan, rep, rooms_report = plan_tour_3d(
                model, sc.model_dump(exclude_none=True), [r.model_dump() for r in req.rooms], req.listing_id, cfg,
                music_track=req.music_track.model_dump() if req.music_track else None, preset=req.options.preset,
                labels=labels, drone_clips=req.drone_clips or None)
    except Exception as e:  # noqa: BLE001
        return failure("planning_failed", f"planning_failed: {type(e).__name__}: {e}")
    plan_dict = plan.model_dump(mode="json")
    try:
        parse_plan(plan_dict)
    except ValueError as e:
        return plan_failure(e)
    summary = _scoring_summary(rooms_report)
    summary["photos"] = 0
    return {"status": "completed", "plan": plan_dict, "plan_hash": plan.provenance.plan_hash,
            "scoring": summary, "warnings": label_warnings, "planner_3d": rep,
            "music_licence": _licence(req, plan), "seconds": round(time.time() - t0, 2), "timings": sw.result()}


def _gallery(report, req) -> list[dict]:
    """SOW EL-02's last fallback, the static gallery: every scored photo in tour order - the rooms
    in narrative order, each room's hero first, then its others best first - with its room.
    Returned with every plan, so a tour whose video cannot be made still has something to show."""
    uri = {str(p.photo_id): p.uri for p in req.photos}
    out = []
    for r in report.rooms:
        for n, p in enumerate(r.photos):
            out.append({"photo_id": p.photo_id, "uri": uri.get(str(p.photo_id)), "room_key": r.room_key,
                        "room_type": r.room_type, "hero": n == 0})
    order = {k: i for i, k in enumerate(report.sequence)}
    return sorted(out, key=lambda g: (order.get(g["room_key"], len(order)), not g["hero"]))


def _licence(req, plan) -> dict | None:
    """SOW MU-06: the licence of the track the plan uses (None: no music, or the library sent none).
    Unlicensed use of a track is warned, never silent."""
    mt = getattr(req, "music_track", None)
    if mt is None or getattr(plan, "music", None) is None:
        return None
    if mt.licence is None:
        return {"track_id": mt.track_id, "licence": None, "warning": "music_licence_missing"}
    lic = mt.licence.model_dump()
    out = {"track_id": mt.track_id, "licence": lic}
    if not lic.get("commercial_use"):
        out["warning"] = "music_not_cleared_for_commercial_use"
    return out


def _scoring_summary(report) -> dict:
    return {
        "config_version": report.config.version,
        "photos": len(report.photos),
        "rooms": [{"room_key": r.room_key, "room_type": r.room_type,
                   "narrative_order": r.narrative_order, "hero_photo_id": r.hero_photo_id,
                   "photo_ids": [p.photo_id for p in r.photos]} for r in report.rooms],
        "sequence": list(report.sequence),
        "warnings": list(report.warnings),
    }


def run_plan(request: dict, storage, workdir: str) -> dict:
    """Run one tour_plan request (already shape-checked by the router) in workdir."""
    t0 = time.time()
    try:
        req = TourPlanRequest.model_validate(request)
    except ValueError as e:
        return failure("invalid_request", str(e))

    sw = Stopwatch()
    fallback: list[str] = []
    if req.scene is not None:                     # a splat scene: the 3D planner (planner3d)
        out = _run_plan_3d(req, storage, workdir, sw, t0)
        if out.get("status") == "completed" or not req.photos:
            return out
        fallback = [f"scene_fallback:{out['error']['code']}"]   # the photos instead
    inputs, assets, warnings, dusk, stats = _fetch_photos(req, storage, workdir)
    warnings = fallback + warnings
    if req.scenes:                                 # SOW IN-04: untyped photos named from what they show
        from tour_worker.scoring.autoroom import fill_room_types
        inputs, auto = fill_room_types(inputs, req.scenes)
        warnings += auto
    sw.lap("fetch")
    if not inputs:
        return failure("image_fetch_failed",
                       f"none of the {len(req.photos)} photos could be fetched and decoded")

    from tour_worker.planner.config import PlannerConfig
    from tour_worker.planner.planner import build_shot_plan
    from tour_worker.scoring.pipeline import score_photos

    opts = req.options
    try:
        report = score_photos(inputs, labels={p.photo_id: p.room_label for p in req.photos if p.room_label})
        warnings += [w for w in report.warnings if w.startswith("duplicate_photo:")]
        sw.lap("scoring")
        if opts.photo_order == "manual":           # drag-to-reorder: the request's order, not the narrative
            from tour_worker.scoring.selector import manual_order
            report = manual_order(report, [p.photo_id for p in req.photos])
        cfg = _planner_config(req, staged_photos=frozenset(p.photo_id for p in req.photos if p.staged),
                              dusk_photos=dusk)
        plan = build_shot_plan(
            report, req.listing_id, assets, preset=opts.preset,
            budget_blocked=opts.budget_blocked, cfg=cfg,
            detections_by_photo=req.segments,
            music_track=req.music_track.model_dump() if req.music_track else None,
            scenes_by_photo=req.scenes or None,
        )
    except Exception as e:  # noqa: BLE001
        return failure("planning_failed", f"planning_failed: {type(e).__name__}: {e}")

    sw.lap("planning")
    plan_dict = plan.model_dump(mode="json")
    tiers = {p.photo_id: tier_for(p.room_type) for p in req.photos}
    for pid, _data, rtype in inputs:               # types the scenes named
        tiers[pid] = tier_for(rtype)
    _tour_looks(plan_dict, stats, tiers, warnings)
    try:
        parse_plan(plan_dict)                      # the renderer's own validator
    except ValueError as e:
        return plan_failure(e)

    return {"status": "completed", "plan": plan_dict, "plan_hash": plan_dict["provenance"]["plan_hash"],
            "scoring": _scoring_summary(report), "warnings": warnings, "gallery": _gallery(report, req),
            "music_licence": _licence(req, plan), "seconds": round(time.time() - t0, 2), "timings": sw.result()}

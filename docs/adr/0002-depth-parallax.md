# ADR 0002: Depth parallax on photo tours - parked 2026-11-26, unparked 2026-11-30 (per-pixel)

- **Status:** Updated 2026-12-15 (depth on by default in the backend too, client review 2026-12-11 item 2;
  exterior shots flat, ADR 0012). Before that, updated 2026-12-08. The 2026-11-26 decision to park the rigid-layer build is superseded by the
  2026-11-30 decision (product owner, "option B") to draw parallax per pixel and turn it on. Item 10 is
  built and on by default; no client sign-off on the per-pixel result is recorded yet.
- **Date:** 2026-11-26 (parked), 2026-11-30 (unparked); this record revised 2026-12-08 and 2026-12-15
- **Scope:** photo tours (`tour_worker/parallax/`, `planner/config.py`,
  `config.py`, `jobs/render.py`, `render/frames.py`, `render/direct.py`).

## Context

Item 10 asks for depth on every photo-tour hero shot: Depth Anything V2 Small depth with the existing
segmentation, structure held as rigid planes, objects separated at depth edges, capped travel with
edge-extension fill.

**First build (rigid layers, 2026-11-23 to 2026-11-25; `parallax/shot.py`, `parallax/layers.py`).** Rendered
on two listings at 16, 24 and 32 px of travel. On real listings the segmentation often splits one
continuous surface into several labelled regions, or labels a large region wrongly (a wall as "table",
ceiling over the walls). Each region became a layer at its own depth, and the layers tore apart along
irregular boundaries as the camera moved - on counters, rails, door frames and mirrors. Soft seams, upright
object planes, colour-edge snapping and depth-following layers (commits 2977d7f, cf74bf3) reduced it a
great deal but not to a standard we would ship. It was parked on 2026-11-26.

## Decision

**2026-11-30: draw the parallax per pixel, from the photo's own depth, and turn it on** (`parallax/depthwarp.py`,
the way 3D Ken Burns moves a still). No segmentation layers, so there are no seams to tear:

- Prepared once per photo (`parallax/prepare.py`): depth (Depth Anything V2 Small) and a background - the
  photo with the near side of every depth edge inpainted with what is behind it.
- Each frame, every output pixel is traced back to the photo pixel it shows by a few fixed-point steps on
  the depth map, started from the nearest depth so a near surface covers the far one. A solve that does not
  land (the move uncovered something the photo never saw) draws the background there.
- The live photo (moving sky, motion regions) is what the maps sample, so moving content stays with its
  surface.
- Travel is capped: `parallax_cap_px` = 16 px of near-far disparity at a 1920-wide copy (approved on the
  prototype 2026-11-25).

Switches: `PlannerConfig.parallax` (default True) plans it; `PARALLAX_ENABLED` (default 1) lets the render
draw it. `PARALLAX_ENABLED=0` renders a plan that asks for it flat and skips the depth / segmentation prep
(warning `enhancement_dropped:tour:parallax:parked`). A photo whose depth fails to prepare renders flat. The
rigid-layer drawer stays in the code (`par.method == "layers"`), unused by default.

## Consequences

- Photo tours meet item 10 in code; hero shots are no longer a single camera transform per frame. The
  client's check (hero shots fail a single-homography fit, straight lines stay straight) has not been run
  on the per-pixel build; do it on the next render.
- **Speed (item 22):** until 2026-12-08 parallax was drawn on the CPU path only, so a tour that asked for it was
  routed off the GPU photo path. The per-pixel drawer now has a device twin (`parallax/depthwarp_gpu.py`,
  used by `render/frames_gpu.GpuShot`): it makes the same source-pixel maps on the GPU and the live photo
  (moving sky, motion regions) is sampled through them. A default photo tour is drawn on the GPU path with
  parallax on. Only `method: "layers"` still falls back to the CPU. Not yet timed on the pod.
- **Per tour:** parallax is a request option (`options.parallax`, default on). The backend's create-tour field
  `parallax` defaults to on as well, since 2026-12-14 (backend a0fca29, client review 2026-12-11 item 2): a
  request that leaves it out gets depth, and only an explicit false draws the tour flat. Tours saved before the
  toggle have no key and keep the worker's default, on.
- **Not on exterior shots** (2026-12-15, ADR 0012): exterior-tier rooms are drawn flat whatever the request says.
- **No render yet shows it.** The one render of the per-pixel build on the pod (2026-11-30, 8K listing, 16 px)
  ran on the GPU path, which then dropped parallax (`enhancement_dropped:tour:parallax:gpu_photo_path`; no
  `parallax_prep` stage in its timings), so it was drawn flat. The GPU drawer of 2026-12-08 is not on the pod
  yet. Until a render's timings show `parallax_prep` and its warnings carry no `enhancement_dropped:tour:parallax`,
  item 10 is built but not confirmed.
- 3D tours are unaffected (their camera moves through a real scene).

## Alternatives considered

- **Keep it parked.** Photo tours would stay at the Fallback 1 level for depth (rejected 2026-11-30).
- **Ship the rigid layers at a low travel (8-16 px).** Tears still visible on review.
- **Rigid layers only on shots with clean segmentation.** No reliable automatic test for "clean".

## Addendum 2026-12-14: zero-start and the line check

The per-pixel drawer's displacement now starts at zero and builds to the cap (`T * progress`, was centred on
mid-shot), the default cap is 32 px, and every shot is checked for bent long lines - see ADR 0007. The
"hero shots fail a single-homography fit, straight lines stay straight" check named under Consequences is now
the per-shot `line_check` in the render result. The other open item stands: no pod render of the zero-start
build has been confirmed yet.

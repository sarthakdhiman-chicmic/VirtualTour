# ADR 0007: Every shot opens clean - zero-start depth effect, one depth per structure, line check

- **Status:** Implemented 2026-12-14 (client review 2026-12 item 1). Not yet confirmed on a pod render; the
  6 px limit below is our choice, not a client number.
- **Date:** 2026-12-14
- **Scope:** photo tours (`tour_worker/parallax/depthwarp.py`, `depthwarp_gpu.py`, `shot.py`,
  `planner/config.py`, `render/line_check.py`, `render/direct.py`, `jobs/render.py`).

## Context

The client's frames showed the depth effect strongest on a shot's first frame, with bent mullions, cords and
door frames. Cause: the drawers displaced each pixel by `T * (progress - 0.5)`, so a shot began already
displaced by -T/2 and ended at +T/2; it passed through zero only mid-shot.

## Decision

- **Zero start.** Displacement is `T * progress`: nothing at frame 0 (the photo's own viewpoint), full `T` at the end.
  `T` is scaled so near-far disparity equals `parallax_cap_px` (default 48 -> **32 px**, 1920-wide basis).
- **Thin structures take their surface's depth.** Prepared depth (`DEPTH_VERSION d3`, new cache name) is
  flattened under a grey opening (`flatten_thin`), then each long detected line (>= 12% of the width) gets one
  robust affine fit of depth along it (`straighten_lines`).
- **Fill from the far side only.** The revealed strip takes the colour of the nearest pixel outside it that is at
  >= 85% of the far depth (Telea inpaint only when there is none).
- **Check, and what a bent line does (revised 2026-12-15).** `render/line_check.py` measures long lines on the first,
  middle and last frame of every depth-effect shot: each sampled point moves by its own depth, a straight line is
  fitted, bend = largest deviation (output px at 2160 p). Over `TOUR_LINE_BEND_PX` (**6.0**, about a baluster /
  mullion width at 4K) the shot is **not drawn that way**: its depth travel is eased to 75%, 50%, 25% of the cap in
  turn, and if no step is clean it is drawn flat (a flat shot is one camera transform: nothing can bend). The tour
  does not fail for it - the first pod render (2026-12-15) measured 9.4 px on a Turkey Trot kitchen (2 lines over) and a
  hard fail on a heuristic limit would fail tours at random. The render result's `line_check` report lists every
  shot (lines, bend, first / middle / last) and, for an eased or flat one, `action`, `cap_px`, `was_bend_px`.
  `TOUR_LINE_CHECK_FAIL=0`: reported only; `TOUR_LINE_CHECK=0`: not run.

## Consequences

- First frame has 0.0 px bend by construction; local photos stayed within about 3-4 px at the last frame, with
  two known outliers (a pendant cord through a metal cap; a window-frame edge sitting on a depth step).
- The depth effect is weaker than before at the same setting (32 px, not 48); raise `parallax_cap_px` only with
  the line check passing.
- The check costs about 0.2 s a shot and runs on every shot in parallel (item 14).

## Alternatives considered

- **Pixel-matching the lines between frames.** Dropped: it locked onto the wrong curtain fold or cord.
- **Segmentation layers to hold structure.** Parked for tearing (ADR 0002).

## Note 2026-12-15: OpenCV 5 and the first pod run

The pod runs OpenCV 5.0.0.93, whose line detectors return segments as (N, 4) not (N, 1, 4). The first pod render hit a
`TypeError` in depth preparation on all 16 photos, so every shot was drawn flat (no depth effect, no `line_check`).
Fixed in `render/line_check.detect_lines` (both shapes); a refinement step that cannot run now leaves the depth as it
was and puts `depth_refine_failed:<step>:<error>` in the warnings instead of dropping the photo's depth.

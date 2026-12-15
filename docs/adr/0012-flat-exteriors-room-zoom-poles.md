# ADR 0012: Exterior shots drawn flat, one zoom per room, poles kept out of the sky

- **Status:** Implemented 2026-12-15 (user, after the Bella Vista walkthrough render). Checked on local plans and
  sky masks; not yet confirmed on a pod render.
- **Date:** 2026-12-15
- **Scope:** `parallax/prepare.py` (`depth_wanted`), `render/frames.py` (`set_parallax_cap`),
  `planner/cinematic.py` (`select`, `zoom_way`), `planner/planner.py`, `motion/sky.py` (`poles`).

## Context

The user reviewed the 20-photo walkthrough (`render-bella-walk1`) and asked for three changes:

1. "remove depth from exterior shots";
2. "reduce the frequency [of] zoom in and zoom out in [a] single scene";
3. "the telephone and electric poles are being affected by the cloud shift movement".

On (2): no single shot in that plan zooms in and then back out; every shot's zoom runs one way. The back and
forth was across a room's shots. In the primary bath it went pull-back (out), glide, then push (in). The
staircase went push-in, then tilt-down (out). Bedroom 3 went glide, push (in), tilt-down (out). Overall, 7 of
the 20 shots were zoom-led (push, pull-back, crane).

On (3): the sunlit side of the wooden pole and its crossarms is light, low-saturation grey-beige (BGR around
191/197/204). `refine_alpha` reads that colour as cloud. It is no darker than the sky, so the existing rule for
thin things hanging off the foreground misses it, and the pole drifted with the clouds.

## Decision

- **Exterior shots are flat.** `depth_wanted(shot)` is false for exterior-tier rooms (front, back, garden,
  balcony, aerial ...). These photos skip depth prep, and their shots draw without depth. The check sits in
  `set_parallax_cap`, so neither the line check nor the depth check can turn depth back on.
- **One zoom per room.**
  - At most 1/5 of a tour's shots are zoom-led (was 1/3).
  - In `select`, a room's second zoom-led move costs 2.0, and 6.0 if it zooms the other way.
  - The camera planner now receives each shot's `room_key`, so two bedrooms of the same type count as two
    rooms.
- **Poles stay out of the sky (`poles()`).** The sky removes pieces that pass all of these tests:
  - not blue;
  - thinner than 1.2 % of the width (an opening, run at quarter size);
  - sharp-edged along at least 60 % of their rim (a cloud's edge is soft);
  - mean Lab L under 230;
  - joined to the foreground through non-sky pixels.

  The brightness test is the one that separates poles from clouds. Turkey Trot's cloud slivers along
  treetops sit at L 226–246, while Bella Vista's sunlit pole sits at 177–220. A shape test (long and straight)
  was tried and dropped: wires cut the pole into short pieces, and with the wires removed the pole and its
  crossarms form a cross that no fill ratio accepts.

## Result

| | before | after |
|---|---|---|
| zoom-led shots (walkthrough) | 7 of 20; three rooms zoomed in and out | 4 of 20 (s03, s06, s10, s17); one per room at most |
| gimbal_track | 3× | 4× (s07, s09, s13, s15): what the fewer push / pull options leave |
| 056 sky: pole and crossarms | in the sky (drift) | out: 13,937 px |
| Turkey Trot exteriors (6) | | no cloud removed; 0–124 px at eaves and rails |

`refine_alpha` takes about 4.6 s on a 4500 px photo, with `poles()` included.

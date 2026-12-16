# ADR 0013: Every change of direction is judged at a cut; no render without a cleared music licence

- **Status:** Implemented 2026-12-15 (client review 2026-12-11 items 10 and 11). The licence rule is confirmed on a
  pod render (it failed as it should). The continuity change is confirmed on a pod render (walk5, 2026-12-16: 19 of 19 cuts within the limits).
- **Date:** 2026-12-15
- **Scope:** `render/continuity.py` (`turn_between`), `planner/cinematic.py` (`move_ends`, `cut_cost`, `select`),
  `planner/planner.py` (`cut_windows`), `planner/speed_band.py` (`_motion`, `_exit_motion`),
  `planner3d/moves.py` (`cut_test`), `render/licence.py`, `jobs/render.py`, `config.py`.

## Context

**Item 10.** "The cut at 59 s goes from a sideways move to a pull-back. A sideways-to-forward or sideways-to-back
change counts as a 90 degree turn, so it fails the 45 degree rule." Until now the check compared only the
sideways (x, y) parts of the two moves, and only when both ends moved sideways. A slide cut into a pull-back
had no sideways part on one side, so it passed.

**Item 11.** "Every track in the library needs a licence cleared for commercial use with proof attached, and a
render fails if it doesn't have one." The plans recorded Pixabay tracks with commercial use false, or no
licence. The worker only warned.

## Decision

### Item 10: the whole motion is compared

- `turn_between(a, b)` returns the larger of two angles:
  - the sideways turn, as before;
  - the turn of the whole motion, with sideways and forward together.

  A slide into a pull-back is now 90 degrees and breaks the 45 degree rule. The photo planner (`cut_cost`), the
  3D planner (`cut_test`) and the render's continuity report all use this one function.
- **The planner judges a cut where the sync can make it.** A photo move is planned with a 1 s handle, and the
  beat sync cuts it anywhere from its planned length minus the handle to the end of its path. The planner used
  to judge the exit at one point (80% of the path). The Bella Vista walkthrough showed why that misses:
  - Reveal moves have two phases: a pan or tilt, then a pull-back.
  - Cut at 70% of the path, still pulling back, two cuts turned 54 degrees. Judged at 80%, the planner saw 40.

  The exit is now sampled across the whole range the sync may cut in, and the cut is judged on the worst sample.
- **Only the last phase counts.** The sampled range covers only the move's last phase: its exit stays within
  30 degrees (`PHASE_DEG`) of the exit at the end of the path. `cut_windows` gives the sync the same limit, so
  it never cuts a move in its earlier phase. A reveal's pan, before its pull-back, leaves the frame another way
  (up to 150 degrees off).
- **Selection weighs continuity higher.**
  - A broken cut costs 24 points in `select` (was 8). At 8, the beam traded breaks for a slightly better-fitting
    move.
  - The beam keeps up to 30 beams for each move of every shot, so the way out of a direction dead end is not
    pruned.
  - A third shot in a row on the same move costs 8 points. The higher penalty would otherwise buy continuity
    by repeating one sideways move across a whole bedroom run (five gimbal tracks in a row at 24 without it).
- `CONTINUITY_ENFORCE` stays off: a break is reported in the render result and does not fail the render.

### Item 11: no render without a cleared licence

- `render/licence.licence_problem(plan)` checks that the plan's music licence:
  - exists;
  - has `commercial_use: true`;
  - has a `proof_uri`;
  - has not lapsed (`expires`).
- `tour_render` fails with code `music_licence` when any check fails, and names the reason:
  `music_licence_missing`, `_not_commercial`, `_no_proof` or `_expired:<date>`.
- A tour without music is not checked.
- `MUSIC_LICENCE_REQUIRED=0` turns the failure off for internal test renders only. It is on by default.

## Results

- **Licence:** the Bella Vista walkthrough render `walk3` (pod, 2026-12-15) failed with
  `music_licence_not_commercial` on the Pixabay demo track, as intended.
- **Continuity:** these are local plans of the 20-photo Bella Vista walkthrough, checked by the render's own
  continuity report.

  | Plan | Cuts breaking the new rule |
  | --- | --- |
  | Planned before item 10 | 8 of 19 |
  | New rule, the planner's old single-point exit | 5 |
  | This change | 2 (55 and 55 degrees) |

  The music still syncs (89.7 s), and no move plays three shots in a row.
- **The 2 left are dead ends in the move set.** In both, every candidate move of the next shot breaks the cut,
  or moves the break to the cut after it.

## Consequences

- **Bedroom shots play slower.** The moves that keep the direction through the bedroom run (gimbal tracks and
  pans) have less room in the photo to speed up. Six more shots play under the speed band: 1.6 to 2.1 %fw/s
  against 2.6, reported as `speed_band_short`. Judge this on the next render.
- 3D plans may drop or reverse more moves to keep their cuts, since sideways-to-forward is now a turn there too.
- The Pixabay demo tracks fail item 11. Client renders need tracks with a commercial licence and proof first.

## Update 2026-12-16: the last two breaks

The two breaks left in the table above came from one pattern. A reveal closes on a zoom-out, and cut into a move
sliding sideways, that zoom-out alone turned the cut about 55 degrees (s11 -> s12, s14 -> s15).

`ease_closing_zoom` (`planner/cinematic.py`) now runs after the cameras are final. That order matters: the
speed cap scales a move about its end, so a change made before it would lift the whole move.

- **What it changes:** where a cut breaks, the outgoing move keeps its sideways travel and loses part of its
  last segment's zoom-out, in steps (`CLOSING_ZOOM_STEPS`), until the cut holds.
- **What it never does:**
  - enlarge the photo (it keeps 1 source px per output px, or what the move already had);
  - break the cut into the shot it eases.
- **What it reports:** `cut_zoom_eased:<shot>:<share kept>` in the plan's warnings.

Pod render `walk5` (2026-12-16):

- s11 and s14 eased to 0.4 of their closing zoom-out;
- 19 of 19 cuts within the limits;
- line check worst 4.42 px;
- no new enlargement;
- render time 226 s.

## Update 2026-12-16 (later): a margin inside 45 degrees

The 8K demo pod render, re-segmented for item 5, broke one cut at 46.9 degrees: s11 -> s12. s11 is a tilt-up
reveal. The sync cut it at 0.67 of its path, just after its pull-back starts, where the exit is nearly pure
pull-back, and it met s12's sideways entry. The planner had judged that cut under 45. Easing the closing
zoom-out could not reach it without enlarging the photo.

- **The final cameras are eased to 40 degrees** (`PLAN_TURN_MARGIN_DEG` 5 inside the render's 45). Moves are
  still chosen at 45: choosing them at 40 changed the walkthrough's moves and broke two of its cuts.
- **The sync cuts no earlier than the direction holds.** This applies to a shot whose window ends with the turn
  into the next shot (same part of the home) under 40 degrees (`cut_windows`, `CUT_TURN_DEG`).

Local plans after this change:

| Tour | Breaks | Largest turn |
| --- | --- | --- |
| 8K demo | 0 | 43.8 deg |
| Bella Vista walkthrough | 0 | 43.9 deg |
| Turkey Trot | 0 | - |

Not yet re-rendered on the pod.

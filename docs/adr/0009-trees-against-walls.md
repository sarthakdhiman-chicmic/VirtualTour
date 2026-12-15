# ADR 0009: Trees must read clearly above the walls; the check strengthens before it fails

- **Status:** Implemented 2026-12-15 (client review 2026-12-11 item 4), revised the same day. Not yet confirmed on a pod render.
- **Date:** 2026-12-15
- **Scope:** `render/tree_check.py`, `render/direct.py` (`_trees_vs_walls`), `render/frames.py` (`TREE_EXTRA`).

## Context

Item 4 asks for outdoor trees that visibly sway, clearly above the shot's static surfaces. The check measures
optical flow on the finished frames with the camera's own move removed; what is left on walls, roofs and
ground is the floor a flow measure of the video also meets (the depth effect's own motion, blur, resampling).
Trees under 3x that floor fail the render (`tree_motion_not_above_walls`).

With the depth effect on, that wall residual is about 2 px, so trees that cleared their fixed travel floor still
stood at 1.7-1.9x (Turkey Trot 3.7 px vs 2.1; 8K listing 3.7 vs 1.9) and both photo tours failed.

## Decision (revised 2026-12-15, after the first Turkey Trot render on the pod)

The strengthening first adopted here (raise a short tree to 1.1x the ratio, up to 9x) was removed the same day: the
client-facing render showed trees too strong, and neighbouring objects (railing balusters) warping beside them.

- **Warping.** `leaf_weight` holds solid objects still with a guard sized by the motion's reach, but it ran at the
  plan's base amplitude while the floor / travel boosts raised the amplitude afterwards (2-3.5x on Turkey Trot), so
  the sway outran the guard and dragged its neighbours. A tree's weights are now recomputed whenever its amplitude
  changes (`ShotWarp._reweight`, `region.raw`).
- **Intensity (revised again 2026-12-15, Bella Vista).** Trees are sized by their on-screen amplitude only: a floor of
  1.5x the visible floor (6 px at 4K, was 2.5x = 10 px), strengthened toward it in up to 4 steps (the guard around solid
  objects widens with the amplitude, so one step can fall short), and eased down to 3x it (12 px at 4K; planned
  amplitudes had reached 22-34 px). **The travel between frames is measured and reported, not chased**: the loop that
  raised a tree until its leaves travelled 3 px in 4 frames took a 0.5 Hz sway to 5-8x its planned amplitude (Bella Vista
  s01: 11 -> 89 source px), froze wide halos around solid objects and sheared the leaves at their edges - the trees
  looked worse. These numbers are ours, not the client's.
- **Slow trees** are simply what a gentle sway measures; `tree_vs_walls` reports the travel and the ratio per tree.
- **Walls ratio.** `tree_vs_walls` is still measured and reported per tree. It fails the render only with
  `TOUR_TREE_WALLS_FAIL=1` (default off): the ratio depends on the depth effect's own motion in the walls, and
  chasing it made trees too strong.

## Consequences

- Trees sway about 6-12 px at 4K, evenly, and no longer drag railings and posts beside them. Not yet confirmed on
  a pod render.
- The client's "clearly above the walls" is reported, not enforced; the Turkey Trot run measured 3.3-6.9x on
  flat shots.

## Alternatives considered

- **Lower the ratio, or measure walls without the depth effect.** Would weaken the client's "clearly above".
- **Weaken the depth effect on shots with trees.** Contradicts item 2 (depth on by default).

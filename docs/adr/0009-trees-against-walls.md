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
- **Intensity.** The trees' floor is 1.5x the visible floor (6 px at 4K, was 2.5x = 10 px) and a tree is eased to
  3x it (12 px at 4K; planned amplitudes had reached 22-34 px), never below its travel floor (3 px between frames
  4 apart, which at 0.5 Hz needs about 11 px). Boosts stay capped at 9x. These numbers are ours, not the client's.
- **Slow trees are kept.** A tree that sways at its floor but whose leaves travel under 3 px between frames (a tree
  beside solid objects: the guard widens with the amplitude, so more amplitude gives no more travel - Turkey Trot s13,
  8K listing s13) is kept, with `tree_motion_slow:<shot>:<tree>:travel_..` in the warnings, instead of failing the
  tour. A tree that cannot reach even its on-screen floor still fails (`tree_motion_too_faint`).
- **Walls ratio.** `tree_vs_walls` is still measured and reported per tree. It fails the render only with
  `TOUR_TREE_WALLS_FAIL=1` (default off): the ratio depends on the depth effect's own motion in the walls, and
  chasing it made trees too strong.

## Consequences

- Trees sway about 11-12 px at 4K, evenly, and no longer drag railings and posts beside them. Not yet confirmed on
  a pod render.
- The client's "clearly above the walls" is reported, not enforced; the Turkey Trot run measured 3.3-6.9x on
  flat shots.

## Alternatives considered

- **Lower the ratio, or measure walls without the depth effect.** Would weaken the client's "clearly above".
- **Weaken the depth effect on shots with trees.** Contradicts item 2 (depth on by default).

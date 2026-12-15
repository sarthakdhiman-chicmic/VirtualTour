# ADR 0009: Trees must read clearly above the walls; the check strengthens before it fails

- **Status:** Implemented 2026-12-15 (client review 2026-12-11 item 4). First pod run (2026-12-15) failed both
  photo tours at 1.7-1.9x; the strengthening step below follows from it and is not yet confirmed on the pod.
- **Date:** 2026-12-15
- **Scope:** `render/tree_check.py`, `render/direct.py` (`_trees_vs_walls`), `render/frames.py` (`TREE_EXTRA`).

## Context

Item 4 asks for outdoor trees that visibly sway, clearly above the shot's static surfaces. The check measures
optical flow on the finished frames with the camera's own move removed; what is left on walls, roofs and
ground is the floor a flow measure of the video also meets (the depth effect's own motion, blur, resampling).
Trees under 3x that floor fail the render (`tree_motion_not_above_walls`).

With the depth effect on, that wall residual is about 2 px, so trees that cleared their fixed travel floor still
stood at 1.7-1.9x (Turkey Trot 3.7 px vs 2.1; 8K listing 3.7 vs 1.9) and both photo tours failed.

## Decision

- When a tree is under the ratio, strengthen its amplitude to 1.1x the ratio and measure again (two rounds),
  never past 9x the plan's amplitude (`TREE_BOOST_MAX`); the extra is carried to the drawing
  (`frames.TREE_EXTRA`, cleared per tour). A tree still short after that fails as before.
- Sway stays at 0.5 Hz; the travel floor and the 3x ratio are unchanged.

## Consequences

- Trees in shots with a strong depth effect sway more than the plan's base amplitude. The motion report's
  per-tree ratio is the measured one after strengthening.
- If a tour still fails, the message names the shot, tree, travel and wall residual.

## Alternatives considered

- **Lower the ratio, or measure walls without the depth effect.** Would weaken the client's "clearly above".
- **Weaken the depth effect on shots with trees.** Contradicts item 2 (depth on by default).

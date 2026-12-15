# 0010 - Where the depth effect breaks, and what the render does about it

Status: accepted, 2026-12-15 (Bella Vista review)

## Context

The per-pixel depth effect (ADR 0002) slid surfaces that should not slide, and showed the background fill where
it could not hide. The client saw "the filling in" and trailing lines along thin objects. All 22 true-4K Bella
Vista photos were then prepared and pushed through strong moves (a 12% slide and a 1.3x push at cap 32). Their
depth maps and drawn frames were read one by one, to find every way it breaks, not only the ones reported.

## What breaks, and the fix for each

| Break | Seen on | Cause | Fix |
|---|---|---|---|
| Trailing line along a roof lip, a frame or a shelf edge | front of the house, bathroom glass, library | the model gives a thin rim the far side's depth; the rim lags, the gap shows the fill | gaps under 24 px (at 2160 p) are closed with the picture beside them (`_close_thin`); the fill's colour is taken 4 px clear of any depth edge |
| Smeared band beside edges | everywhere a slide reveals | the fill was blurred wide | the fill is smoothed 1.5 px only |
| Window and mirror tearing against the frame | bathrooms, bedrooms | the model gives the glass the depth of the view or the reflection | panes (segmenter `windowpane`, `mirror`) and their frame take the fitted plane of the wall around them |
| ... a mirror or glass screen not set in that wall | bathroom (shower screen, a mirror cut by the photo's edge) | the fitted plane is a compromise of two walls; lines along it bent 15-20 px | a pane is left alone when its surround is not one plane, its frame is off that plane, or the photo's edge cuts it |
| Wires and their crossing blobs sliding against the sky | every exterior with poles | a cable bundle blurred wider than the thin-structure pass | near structures up to 0.85% of the width next to the sky take the sky's depth; poles keep theirs |
| A throw or duvet rippling | bedroom (throw on the bed) | folds and stripes read as relief | depth is smoothed within each fabric (`bed`, `blanket`, `pillow`, `towel`, `rug`, `curtain`, `sofa`) |
| Streaks at the frame's edge | staircase (the move that ends on the whole photo) | near pixels at the window's edge were drawn from beyond the photo, repeating its last column | the window keeps 1.15x the largest slide inside the photo (at most a 10% shrink about its centre) |
| Fill showing as streaks and blocks behind near objects | a window frame onto the street, a vanity, a sign before a hedge | wide reveals behind very near surfaces | the depth check (below) |

## The depth check

`render/depth_check.py` draws each depth shot's middle and last frame and counts fill pixels that carry picture
detail (output px at 2160 p). Over 2000 the shot's depth travel is eased (75 / 50 / 25%), else the shot is drawn
flat - the same way a bending line is (ADR 0002). The render reports `depth_check` per shot next to `line_check`.
Calibration on the 22 photos: the window-frame view 8700-11300 (the seam is plain to see), a vanity 450, the
front of the house 360, bedrooms 0-180. On the planned Bella Vista tour every shot is under it (s06 1476).

## Not fixed here

- Shower screens and glass doors have no segmenter class: their glass keeps the model's depth.
- A large depth "tongue" at the foot of a bed is kept: the foot is nearer.
- The planner does not yet know a photo's depth risk when it picks the move; the render eases after the fact.
  Moving the depth preparation before the plan would let the planner avoid a slide across a risky edge.

## Switches

`TOUR_PANE_FLAT=0` (no segmenter passes in the depth prep), `TOUR_DEPTH_CHECK=0`, `TOUR_REVEAL_VIS_PX`.
The prepared depth's format is `d6`; older files are prepared again.

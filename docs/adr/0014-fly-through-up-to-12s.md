# ADR 0014: A 3D fly-through into the next room may run up to 12 s

- **Status:** Approved departure (client review 2026-12-11 item 9, recorded as item 15 asks). Built 2026-12-11
  (worker 3f1afb5). Checked on the green house local plan; not yet confirmed on a pod render.
- **Date:** 2026-12-11 (built), 2026-12-15 (recorded)
- **Scope:** 3D tours: `planner3d/plan.py` (`SHOT_MAX_S`, `SHOT_MAX_THROUGH_S`, the trim before `_finish`),
  `planner3d/moves.py` (`THROUGH_S_MAX`, `FLIGHT_S`, `BRIDGE_MIN_S`).

## Context

The client's shot-length rule is 3 to 8 s for every shot. Item 9 makes one exception, approved by the client:
"a fly-through that passes through a doorway from one room into the next, which may run up to 12 s. A
fly-through must reveal new space throughout (no pause or hover), stay within the tour's speed band and meet
item 8's near-lens limit."

Before this change, three green-house room shots ran over 8 s without passing through a door: living 10.4 s,
kitchen 10.0 s and bedroom 10.7 s. A through flight could also run 14 s.

## Decision

- **Every 3D shot plays 3 to 8 s.** The one exception is a through flight (a move of kind `through`, from inside
  one room through a door into the next), which may play up to 12 s.
- **Room for the music sync.** The beat sync may cut a shot up to one handle past its planned length. So a shot
  is planned one handle under its limit, and the sync cannot push it over.
- **A long shot keeps its ending.** A shot over its limit has its start dropped at the pace it plays
  (`trim_move_start`). The way in goes with its time; the end it frames and its pace stay.
  - A shot joined seamlessly to the one before it keeps its start, and its end is dropped instead.
  - A back-out is never trimmed below its door-keeping path.
  - A move joined at both ends cannot be trimmed. It is reported as `shot_over_limit:<room>:<kind>:<s>`.
- **Through flights are capped.** `THROUGH_S_MAX` drops from 14 to 12 s.
- **No short pieces.** Flight legs and bridges are never under 3 s.
- **The flight's other conditions are enforced elsewhere:**
  - new space throughout: through flights do not hover;
  - the speed band: the 3D band, ADR 0006 and the pace rules;
  - the near-lens limit (item 8, fd4f1ff): nothing within 0.6 m covers over 10% of the frame, door flights
    included.

## Results

Green house local plan (2026-12-11):

- all 12 shots play 3.1 to 8.0 s, the flight included at 8.0 s;
- 9 of 9 cuts are within the limits.

## Consequences

- Any other shot over 8 s is a departure. Under item 15, it needs the client's written approval and an ADR
  before it is built.
- Trimming a start can make a room's establishing reveal shorter. The room's ending frame is kept.

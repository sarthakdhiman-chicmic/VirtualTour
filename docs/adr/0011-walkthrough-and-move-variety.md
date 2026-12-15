# ADR 0011: Walkthrough tours, room labels in the plan request, less move reuse

- **Status:** Implemented 2026-12-15 (user, Bella Vista). Checked on a local plan; not yet confirmed on a pod render.
- **Date:** 2026-12-15
- **Scope:** `contract/jobs.py` (`PlanPhoto.room_label`, `PlanOptions.walkthrough`), `jobs/plan.py`,
  `scoring/pipeline.py`, `planner/config.py`, `planner/allocate.py`, `planner/cinematic.py` (`select`).

## Context

The user asked for a 20-photo Bella Vista walkthrough filling 90 s at Normal pacing. They also said the camera
move "is being reused" and the tour "feels too fast". The earlier 22-photo plan had 9 shots and lasted 50 s.
Three causes:

1. **Rooms merged.** The plan request carried only `room_type`. Every bedroom photo became one room, and so did
   every bathroom photo. Each room got at most 1 + 2 shots. Scoring already keyed rooms by
   `(room_type, room_label)`, but the contract had no label to pass in.
2. **Room budgets dropped photos.** The allocator gives each room a time budget, one shot per `room_shot_s`.
   It stretches the tour only up to `min_total_s` (60 s), so a listing never reaches 90 s.
3. **Close-ups flashed past.** Every room's close-up (scoring coverage "tight") played as a 1.2–2.5 s detail
   shot. At that length gimbal_track is the only move that fits, so the 9-shot tour had three 1.2–2.1 s
   gimbal_track flashes. These were the "reused" move and the "too fast" feel. The on-screen speed itself was
   at or under the Normal band (2.6 %fw/s; `speed_band_short` warnings).

## Decision

- **`PlanPhoto.room_label`** (optional). Photos with the same type and label form one room. Different labels
  ("Bedroom 2", "Bedroom 3") form different rooms. It is passed to scoring as `labels`.
- **`PlanOptions.walkthrough`** (default false). When it is on:
  - every photo plays, including low-score photos, with no per-room cap;
  - close-ups play as room shots, so no detail flashes;
  - the tour is planned to 92 % of `max_total_s` (`WALK_SYNC_ROOM`), leaving the music sync room to grow
    shots onto its beats;
  - if the tour is over that, every shot first shortens toward its type's floor (room 3 s, hero 5 s at
    Normal). Photos are dropped only after that;
  - if it is under, room and hero shots stretch, up to their range ceiling.
- **Move variety in `select`.** Repeating the move from two shots back now costs 1.5 (was 1.0). Repeating the
  move from three shots back costs 1.0 (new). Each use of a move past its second costs 1.0 (before, the cost
  started past the third use, at 1.5).

## Result (local plan, Bella Vista, 20 photos, my room labels)

| | before | after |
|---|---|---|
| shots / length | 15 / 60.1 s (walkthrough off) | 20 / 89.7 s, music synced |
| shortest shot | 1.63 s | 3.27 s |
| gimbal_track | 4×, every close-up | 3× (s07, s09, s14) |

The move list is: rise ×2, crane ×2, tilt_up ×3, slider ×2, pull_back ×2, gimbal_track ×3, push_pan ×2,
push_in, tilt_down ×2, pan.

## Not changed

- The Normal speed band (2.6 %fw/s, client review 2026-11-20 item 4).
- The client's shot-length table for non-walkthrough tours.

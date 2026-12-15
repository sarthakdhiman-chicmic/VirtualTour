# ADR 0008: One consistent look per tour

- **Status:** Implemented 2026-12-13 (client review 2026-12 item 6). Not yet confirmed on a real multi-room
  tour render; clamps below are our choices.
- **Date:** 2026-12-13
- **Scope:** `tour_worker/planner/look.py`, `contract/plan.py` (`Shot.look`), `jobs/plan.py`, `render/frames.py`.

## Context

Interior photos of one listing differ in white balance and exposure, so the tour flickers between warm and
cool rooms at cuts.

## Decision

- Measured per photo at 256 px in linear light: white balance from near-neutral pixels (saturation < 0.30, luma
  0.04-0.80, at least 3% of the frame), brightness as the 65th percentile of luma over the whole frame.
- Reference = the living-room hero, else the first interior hero. Every other interior photo gets per-channel
  gains and an exposure ratio toward it, **clamped** to gain 0.85-1.18 and exposure 0.72-1.40.
- Beyond gain 0.70-1.40 or exposure 0.45-2.2 the photo is left as shot and flagged
  (`look_exception:<id>:gain...`); too few neutral pixels = exposure only (`colour_untrusted`); an unmeasurable
  photo or hero is flagged (`unmeasurable`, `look_reference_unmeasurable`). Exteriors and the hero are untouched.
- Stored in the plan per shot (`shot.look`, plan hash recomputed) and applied by lookup table at load, so the
  render is the same on every host.

## Consequences

- A strong cast is only partly corrected (clamp); the exception list names the photos that need a re-shoot or a
  manual grade.
- 8-10% casts of the same photo recovered to within about 3 grey levels in tests.

## Alternatives considered

- **Per-pixel auto white balance / tone mapping.** Risks altering real finishes; rejected.
- **Brightness as the 75th percentile within a luma band.** Failed on blown windows; replaced.

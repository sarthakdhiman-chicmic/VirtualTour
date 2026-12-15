"""Music licence check (SOW MU-06; client review 2026-12-11 item 11: "Every track in the library needs a licence
cleared for commercial use with proof attached, and a render fails if it doesn't have one").

The plan records the track's licence as the music library holds it (plan.music.licence, contract.jobs.MusicLicence).
A tour with music renders only when that licence exists, is cleared for commercial use, has its proof attached and
has not lapsed. A tour without music has nothing to check."""
from __future__ import annotations

import datetime as dt


def licence_problem(plan, today: dt.date | None = None) -> str | None:
    """None when the plan's music may be used; else why not (music_licence_missing | _not_commercial |
    _no_proof | _expired:<date>)."""
    music = getattr(plan, "music", None)
    if music is None:
        return None
    lic = getattr(music, "licence", None)
    if not lic:
        return "music_licence_missing"
    if not lic.get("commercial_use"):
        return "music_licence_not_commercial"
    if not lic.get("proof_uri"):
        return "music_licence_no_proof"
    exp = lic.get("expires")
    if exp:
        try:
            if dt.date.fromisoformat(str(exp)[:10]) < (today or dt.date.today()):
                return f"music_licence_expired:{str(exp)[:10]}"
        except ValueError:
            return f"music_licence_expired:unreadable_{str(exp)[:20]}"
    return None

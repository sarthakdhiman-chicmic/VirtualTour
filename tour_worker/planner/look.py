"""One look per tour (client review 2026-12, item 6): the interior photos of a tour are matched, in white
balance and exposure, to the tour's hero photo, so the cuts between rooms do not jump in colour or brightness.

  - measure(img): what a photo's light is - the colour of its near-neutral surfaces (walls, ceilings) and how
    bright those are, in linear light;
  - build_looks(...): per interior photo, the gains that bring it to the hero's: {"gain": [b, g, r], "exposure"}
    or, for a deliberate exception (twilight, a correction too large to be a white-balance slip), none and a
    reason that goes to the plan warnings;
  - apply_look(img, look): the gains applied to the decoded photo (render/frames.py), through one LUT per channel.

Exteriors are not matched (daylight outdoors is not the room's light) and the hero keeps its own colours. The
corrections are limited (GAIN_LIMIT, EXPOSURE_LIMIT): a photo that would need more is left as shot and flagged."""
from __future__ import annotations

import cv2
import numpy as np

SIDE = 256                       # the photo is measured at this width
MIN_NEUTRAL_SHARE = 0.03         # of the frame: fewer near-neutral pixels and the colour is not trusted
NEUTRAL_SAT = 0.30               # HSV saturation below which a pixel counts as a near-neutral surface
LUMA_PERCENTILE = 65             # the brightness measured: this percentile of the whole frame (monotone in exposure)
LUMA_BAND = (0.04, 0.80)         # linear luma of the pixels measured (no deep shadow, no blown highlight)
GAIN_LIMIT = (0.85, 1.18)        # per-channel gain, relative to green
EXPOSURE_LIMIT = (0.72, 1.40)    # x linear light
EXCEPTION_GAIN = (0.70, 1.40)    # a correction beyond this is a deliberate light (twilight, coloured gels), not a slip
EXCEPTION_EXPOSURE = (0.45, 2.2)
IDENTITY_EPS = 0.01              # a look this close to 1 is not stored


def _linear(x: np.ndarray) -> np.ndarray:
    """sRGB 0-1 -> linear light."""
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _encode(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 0.0), 1 / 2.4) - 0.055)


def measure(img: np.ndarray) -> dict | None:
    """{"bgr": linear mean colour of the near-neutral surfaces, "luma": the frame's linear brightness (65th
    percentile), "share": the part of the frame they are}. None: nothing measurable (a flat frame)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (SIDE, max(1, int(SIDE * h / w))), interpolation=cv2.INTER_AREA)
    lin = _linear(small.astype(np.float32) / 255.0)
    luma = lin[..., 2] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 0] * 0.0722
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32) / 255.0
    band = (luma >= LUMA_BAND[0]) & (luma <= LUMA_BAND[1])
    if int(band.sum()) < 50:
        return None
    neutral = band & (sat < NEUTRAL_SAT)
    share = float(neutral.mean())
    pick = neutral if share >= MIN_NEUTRAL_SHARE else band     # too few neutrals: brightness only (colour not trusted)
    return {"bgr": [float(lin[..., c][pick].mean()) for c in range(3)],
            "luma": float(np.percentile(luma, LUMA_PERCENTILE)),
            "share": share}


def _limited(v: float, lim: tuple[float, float]) -> float:
    return float(min(max(v, lim[0]), lim[1]))


def build_looks(stats: dict[str, dict | None], hero: str, interiors: set[str],
                warnings: list[str] | None = None) -> dict[str, dict]:
    """{photo_id: {"gain": [b, g, r], "exposure": e}} for the interior photos that need a correction. stats:
    photo_id -> measure(); hero: the photo the tour is matched to; interiors: the photos that are matched."""
    ref = stats.get(hero)
    out: dict[str, dict] = {}
    if ref is None:
        if warnings is not None:
            warnings.append(f"look_reference_unmeasurable:{hero}")
        return out
    ref_bgr = np.asarray(ref["bgr"])
    ref_chroma = ref_bgr / max(ref_bgr[1], 1e-6)                # relative to green
    for pid in sorted(interiors):
        st = stats.get(pid)
        if pid == hero:
            continue
        if st is None:
            if warnings is not None:
                warnings.append(f"look_exception:{pid}:unmeasurable")
            continue
        bgr = np.asarray(st["bgr"])
        chroma = bgr / max(bgr[1], 1e-6)
        trust_colour = st["share"] >= MIN_NEUTRAL_SHARE and ref["share"] >= MIN_NEUTRAL_SHARE
        if not trust_colour and warnings is not None:
            warnings.append(f"look_exception:{pid}:colour_untrusted")     # exposure only
        gain = ref_chroma / chroma if trust_colour else np.ones(3)
        exposure = ref["luma"] / max(st["luma"], 1e-6)
        if (gain.min() < EXCEPTION_GAIN[0] or gain.max() > EXCEPTION_GAIN[1]
                or not EXCEPTION_EXPOSURE[0] <= exposure <= EXCEPTION_EXPOSURE[1]):
            if warnings is not None:       # a deliberately different light (twilight, a coloured scene): as shot
                warnings.append(f"look_exception:{pid}:gain{gain.round(2).tolist()}:exposure{exposure:.2f}")
            continue
        gain = np.clip(gain, *GAIN_LIMIT)
        exposure = _limited(exposure, EXPOSURE_LIMIT)
        if np.abs(gain - 1).max() < IDENTITY_EPS and abs(exposure - 1) < IDENTITY_EPS:
            continue
        out[pid] = {"gain": [round(float(g), 4) for g in gain], "exposure": round(exposure, 4)}
    return out


_LUT_X = (np.arange(256, dtype=np.float32) / 255.0)


def apply_look(img: np.ndarray, look: dict | None) -> np.ndarray:
    """img (BGR, uint8) with the look's gains applied in linear light: one 256-entry table per channel."""
    if not look:
        return img
    lin = _linear(_LUT_X)
    e = float(look.get("exposure", 1.0))
    luts = [np.clip(_encode(np.clip(lin * float(g) * e, 0.0, 1.0)) * 255.0 + 0.5, 0, 255).astype(np.uint8)
            for g in look["gain"]]
    return cv2.merge([cv2.LUT(c, luts[k]) for k, c in enumerate(cv2.split(img))])

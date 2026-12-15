# Licences

## Segmentation (tour_segment, scene_label)
- OneFormer COCO since 2026-11-20 (`shi-labs/oneformer_coco_swin_large`, revision and sha256 pinned in
  `tour_worker/vision/segment.py`; docs/adr/0001).
- Mask2Former was retired on 2026-12-08: the ADE20K weights (`facebook/mask2former-swin-large-ade-panoptic`) are in
  no path of the worker. `training/fireplace_adapter/` is an offline experiment and is not used by any job.

## Music tracks (SOW §5.3C, MU-06; client review 2026-12-11 item 11)
Only commercially licensed music is rendered. Each track's licence comes from the music library with the track
(`music_track.licence`), is recorded in the plan (`music.licence`) and echoed in the plan job's `music_licence`.
A tour with music renders only when that licence:
- exists,
- is cleared for commercial use (`commercial_use: true`),
- has its proof attached (`proof_uri`), and
- has not lapsed (`expires`, when given).

Otherwise `tour_render` fails with code `music_licence` and says why (`music_licence_missing`,
`_not_commercial`, `_no_proof` or `_expired:<date>`; `render/licence.py`). `MUSIC_LICENCE_REQUIRED=0` turns
the failure off for internal test renders only; it is on by default. A tour without music has nothing to check.

The demo tracks downloaded from Pixabay (`poradovskyi`, "Real Estate Luxury Music", download 530233; `solarflex`)
have no licence cleared for commercial use with proof: `solarflex` is recorded with `commercial_use: false`, and a
render with it failed on this rule on 2026-12-15 (`music_licence_not_commercial`). They are for internal tests only;
every track in the library needs a licence cleared for commercial use, with proof, before a client render.

## 3D tours (plan 1.6)
- **gsplat** (Apache-2.0, nerfstudio-project): the CUDA rasteriser for Gaussian splat scenes
  (`tour_worker/render/splat_shot.py`). It is imported only on the GPU host, from the RunPod
  image's pinned requirements; the worker does not install it.
- **Not used, on purpose:** Inria's `diff-gaussian-rasterization` and the original 3DGS code
  (non-commercial research licence). The CPU reference rasteriser (`render/splat_cpu.py`) is our
  own code, written from the published method, and uses only `torch` (BSD-3-Clause) and `numpy`.
- Scene files (`.ply`, `.splat`) are the customer's data; no third-party scene or model ships here.

## Music analysis (the `music` extra, offline)
- `librosa` (ISC), `scipy` (BSD-3-Clause), `soundfile` (BSD-3-Clause).

## Room-label fonts (`tour_worker/render/fonts`)
All under the SIL Open Font License 1.1; each font's licence text is next to it (`OFL-*.txt`).
Bundling them in the worker and drawing them into videos is allowed; the fonts themselves may not
be sold on their own.
- **Sacramento** (default): Brian J. Bonislawsky, Astigmatic.
- **Mr Dafoe:** Alejandro Paul (Sudtipos).
- **Pacifico:** The Pacifico Project Authors.
- **Kaushan Script:** Pablo Impallari, Igino Marini.
- **Playfair Display:** The Playfair Display Project Authors (Claus Eggers Sørensen).
- **Lato** (the room index, the "Virtually Staged" label and the title / end card text): Łukasz
  Dziedzic (tyPoland).

## Codecs
- H.264 is encoded with ffmpeg / x264, which are system tools and not shipped in this package.
  Codec patents are a separate question from software licences.

## Not supported: HEIC / HEIF photos (2026-10)
The ready-made decoder, `pillow-heif`, ships binary wheels under GPLv2 because they bundle the x265
encoder. Its own code is BSD-3, and the decoders are LGPLv3 (libheif, libde265). A decode-only
build would avoid the GPL: pillow-heif built from source against system libheif + libde265, with no
x265. That option was deferred, so HEIC photos are left out of tours for now. HEVC decoding also
carries its own patent question, separate from the software licences.

## Removed (2026-10)
The Remotion renderer (Remotion licence: paid "Automators" tier for automated rendering) and the
Depth Anything V2 parallax experiment are no longer part of the worker. Both remain on the branch
`archive/remotion-renderer`.

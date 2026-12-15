"""Parallax inputs for a tour's photos (run by the tour_render job before drawing, on the GPU when there).

For every photo a photo shot draws: a working copy WORK_W wide, Depth Anything V2 Small's relative
depth and OneFormer's panoptic segmentation at the working size, turned into the photo's rigid planes
(layers.build_planes) and saved next to the image as <images>/.parallax/<name>.planes.npz. The render
processes build the drawable layers from it at the size they draw the photo (parallax/shot.py).

A photo that cannot be prepared is a warning; its shots render flat."""
from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np

from tour_worker.parallax import layers as L

WORK_W = 1920                     # depth, segmentation and the planes (the size the prototype was approved at)
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"     # apache-2.0
DEPTH_REV = "5426e4f0f36572d16453bbda7a8389317b1bef99"
DIRNAME = ".parallax"

_DEPTH: dict = {}


def get_depth(settings):
    """The depth pipeline, loaded once per warm worker (weights cached under MODELS_DIR/hf)."""
    if "pipe" not in _DEPTH:
        import torch
        from transformers import pipeline
        _DEPTH["pipe"] = pipeline("depth-estimation", model=DEPTH_MODEL, revision=DEPTH_REV,
                                  device=0 if torch.cuda.is_available() else -1,
                                  model_kwargs={"cache_dir": os.path.join(settings.models_dir, "hf")})
    return _DEPTH["pipe"]


def planes_path(images: str, name: str) -> str:
    return os.path.join(images, DIRNAME, name + ".planes.npz")


def depth_wanted(shot) -> bool:
    """Exterior shots (front, back, garden, aerial ...) are drawn flat (user 2026-12-15: "remove depth from
    exterior shots"): the house, trees and wires against the sky are where the depth broke most."""
    from tour_worker.scoring.rooms import tier_for
    return tier_for(getattr(shot, "room_type", None)) != "exterior"


def photo_names(plan) -> list[str]:
    return sorted({s.image_uri.split("/")[-1] for s in plan.shots
                   if s.camera.type not in ("bezier_path", "video_clip") and s.image_uri and depth_wanted(s)})


def segment(seg, rgb) -> tuple[np.ndarray, dict[int, str]]:
    """OneFormer panoptic at the image's own size: (segment id map, {id: common label})."""
    import torch
    inputs = seg.processor(images=rgb, task_inputs=["panoptic"], return_tensors="pt").to(seg.device)
    with torch.no_grad():
        out = seg.model(**inputs)
    r = seg.processor.post_process_panoptic_segmentation(out, target_sizes=[rgb.size[::-1]], label_ids_to_fuse=set())[0]
    return (r["segmentation"].cpu().numpy().astype(np.int32),
            {int(s["id"]): seg.id2label[s["label_id"]] for s in r["segments_info"]})


def save_planes(path: str, planes, z: np.ndarray, shape) -> None:
    idx = np.full(shape[:2], -1, np.int16)
    for i, p in enumerate(planes):
        idx[p.mask] = i
    tmp = path + ".tmp.npz"
    np.savez(tmp, idx=idx, z=z.astype(np.float32), n=np.array([p.n for p in planes], np.float64).reshape(-1, 3),
             c=np.array([p.c for p in planes], np.float64), depth=np.array([p.depth for p in planes], np.float64),
             labels=np.array(json.dumps([p.label for p in planes])))
    os.replace(tmp, path)


DEPTH_BATCH = max(1, int(os.environ.get("PARALLAX_DEPTH_BATCH", "4") or 4))   # photos per depth call
PREP_THREADS = max(1, int(os.environ.get("PARALLAX_PREP_THREADS", "8") or 8))  # read / background-fill threads


def _depth_all(depth, rgbs: list) -> list:
    """Inverse depth of every photo, in order. Photos of one size go through the pipeline together (batches of
    DEPTH_BATCH - a batch can only hold one size); a batch that fails is redone photo by photo, and a photo that
    still fails is None (its shots render flat)."""
    out = [None] * len(rgbs)
    groups: dict = {}
    for i, im in enumerate(rgbs):
        groups.setdefault(im.size, []).append(i)
    for idx in groups.values():
        try:
            res = depth([rgbs[i] for i in idx], batch_size=DEPTH_BATCH) if len(idx) > 1 else [depth(rgbs[idx[0]])]
            for i, r in zip(idx, res):
                out[i] = np.array(r["predicted_depth"]).astype(np.float32)
        except Exception:  # noqa: BLE001
            for i in idx:
                try:
                    out[i] = np.array(depth(rgbs[i])["predicted_depth"]).astype(np.float32)
                except Exception:  # noqa: BLE001
                    out[i] = None
    return out


def _scene_masks(settings, ims: list, warnings: list) -> list:
    """Per photo, from the segmenter's own classes (one OneFormer pass each): {"pane": its glass (windows, mirrors),
    "sky", "soft": an id map of its fabrics} (depthwarp.PANE_LABELS / SOFT_LABELS) - or None where it cannot be had
    (the depth effect then runs without them, one warning). TOUR_PANE_FLAT=0 turns it off."""
    if os.environ.get("TOUR_PANE_FLAT", "1") == "0":
        return [None] * len(ims)
    from tour_worker.parallax.depthwarp import PANE_LABELS, SOFT_LABELS
    try:
        from tour_worker.jobs.segment import get_segmenter
        seg = get_segmenter(settings)
    except Exception as e:  # noqa: BLE001
        warnings.append(f"pane_mask_unavailable:{type(e).__name__}:{str(e)[:100]}")
        return [None] * len(ims)
    out = []
    for im in ims:
        try:
            _, ids, info = seg.panoptic(im)
            size = (im.shape[1], im.shape[0])
            lab = {s["id"]: seg.id2label.get(s["label_id"]) for s in info}

            def mask(names):
                want = [i for i, n in lab.items() if n in names]
                return cv2.resize(np.isin(ids, want).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) if want else None
            soft = np.where(np.isin(ids, [i for i, n in lab.items() if n in SOFT_LABELS]), ids, 0).astype(np.int32)
            out.append({"pane": mask(PANE_LABELS), "sky": mask(("sky",)),
                        "soft": cv2.resize(soft, size, interpolation=cv2.INTER_NEAREST) if soft.any() else None})
        except Exception as e:  # noqa: BLE001
            warnings.append(f"pane_mask_failed:{type(e).__name__}:{str(e)[:100]}")
            out.append(None)
    return out


def _prepare_depth(plan, images: str, settings, warnings: list, t0: float) -> dict:
    """The per-pixel inputs of every photo: read and shrink (threads), depth in batches (one pipeline call on a
    list - what transformers asks for instead of "using the pipelines sequentially on GPU"), then each photo's
    background filled behind its depth edges (threads: OpenCV / numpy let go of the GIL). A photo that fails is
    a warning; its shots render flat. Returns {"photos", "seconds", "method", and the seconds each step took}."""
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    from tour_worker.parallax.depthwarp import depth_path, save_depth

    par = plan.output.parallax
    todo = [(n, depth_path(images, n)) for n in photo_names(plan)]
    todo = [(n, out) for n, out in todo if not os.path.exists(out)]
    steps = {"read_s": 0.0, "model_load_s": 0.0, "depth_s": 0.0, "pane_s": 0.0, "fill_s": 0.0}

    def read(name):
        im = cv2.imread(os.path.join(images, name), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(name)
        h, w = im.shape[:2]
        if w > WORK_W:
            im = cv2.resize(im, (WORK_W, round(WORK_W * h / w)), interpolation=cv2.INTER_AREA)
        return im

    def drop(name, e):
        warnings.append(f"enhancement_dropped:{name}:parallax:error_{type(e).__name__}:{str(e)[:120]}")

    done = 0
    if todo:
        t1 = time.time()
        with ThreadPoolExecutor(max_workers=PREP_THREADS) as pool:
            futs = [(n, out, pool.submit(read, n)) for n, out in todo]
            ims = []
            for n, out, f in futs:
                try:
                    ims.append((n, out, f.result()))
                except Exception as e:  # noqa: BLE001
                    drop(n, e)
        steps["read_s"] = time.time() - t1
        if ims:
            try:
                t1 = time.time()
                depth = get_depth(settings)
                steps["model_load_s"] = time.time() - t1
                t1 = time.time()
                rgbs = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for _, _, im in ims]
                invs = _depth_all(depth, rgbs)
                steps["depth_s"] = time.time() - t1
            except Exception as e:  # noqa: BLE001 - parallax is an addition: every shot renders flat
                for n, _, _ in ims:
                    drop(n, e)
                ims, invs = [], []
            keep = [(i, v) for i, v in enumerate(invs) if v is not None]
            for i, v in enumerate(invs):
                if v is None:
                    drop(ims[i][0], RuntimeError("depth"))
            ims, invs = [ims[i] for i, _ in keep], [v for _, v in keep]
            t1 = time.time()
            panes = _scene_masks(settings, [im for _, _, im in ims], warnings)
            steps["pane_s"] = time.time() - t1
            t1 = time.time()
            with ThreadPoolExecutor(max_workers=PREP_THREADS) as pool:
                futs = [(n, pool.submit(save_depth, out, im, inv, float(par.cap_px), pm)) for (n, out, im), inv, pm in zip(ims, invs, panes)]
                for n, f in futs:
                    try:
                        warnings.extend(f"{x}:{n}" for x in (f.result() or []))
                        done += 1
                    except Exception as e:  # noqa: BLE001
                        drop(n, e)
            steps["fill_s"] = time.time() - t1
    return {"photos": done, "seconds": round(time.time() - t0, 1), "method": "depth",
            **{k: round(v, 1) for k, v in steps.items()}}


def prepare(plan, images: str, settings, warnings: list) -> dict:
    """Parallax inputs for every photo the plan draws - per pixel ("depth", the default): its depth and
    background (depthwarp.save_depth); "layers": its planes. Returns {"photos": n prepared, "seconds": s}."""
    from PIL import Image

    par = plan.output.parallax
    os.makedirs(os.path.join(images, DIRNAME), exist_ok=True)
    t0, done = time.time(), 0
    if getattr(par, "method", "depth") != "layers":
        return _prepare_depth(plan, images, settings, warnings, t0)
    from tour_worker.jobs.segment import get_segmenter
    depth = seg = None
    for name in photo_names(plan):
        out = planes_path(images, name)
        if os.path.exists(out):
            continue
        try:
            im = cv2.imread(os.path.join(images, name), cv2.IMREAD_COLOR)    # as ShotWarp reads it
            if im is None:
                raise FileNotFoundError(name)
            h, w = im.shape[:2]
            if w > WORK_W:
                im = cv2.resize(im, (WORK_W, round(WORK_W * h / w)), interpolation=cv2.INTER_AREA)
            if depth is None:
                depth, seg = get_depth(settings), get_segmenter(settings)
            rgb = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            inv = np.array(depth(rgb)["predicted_depth"]).astype(np.float32)
            ids, labels = segment(seg, rgb)
            planes, _, _ = L.build_planes(im.shape, inv, ids, labels)
            save_planes(out, planes, L.PHOTO_DEPTH[0], im.shape)
            done += 1
        except Exception as e:  # noqa: BLE001 - parallax is an addition: the photo's shots render flat
            warnings.append(f"enhancement_dropped:{name}:parallax:error_{type(e).__name__}")
    return {"photos": done, "seconds": round(time.time() - t0, 1)}

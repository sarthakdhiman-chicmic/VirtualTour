"""Worker settings: read from the environment ONCE (get_settings()), nowhere else.

Every setting, its environment variable and default (also in README.md):

  WORKER_STORAGE       ""         "local": dev mode - every image / mask / output URI, s3:// and
                                  https:// included, is served from IMAGES_DIR by basename
                                  (tour_render and tour_plan; tour_segment always uses S3 / HTTPS).
                                  Anything else: by URI scheme (s3://, https://, file:// or a path)
  IMAGES_DIR           "/tmp"     the folder WORKER_STORAGE=local reads from and writes to
  PREWARP_WORKERS      (auto)     processes drawing + encoding frames; auto = CPUs - 1,
                                  capped by available memory (600 MB each)
  MODELS_DIR           <repo>/models   where model weights live (one folder per model)
  SEGMENT_MODEL        "oneformer_coco"  the tour_segment model (tour_worker.vision.segment.MODELS):
                                  OneFormer COCO panoptic, one pass for every motion class
  SEGMENT_DIR          (unset)    its weights folder; default MODELS_DIR/<its dir name>
  SPLAT_BACKEND        "auto"     3D tours (plan 1.6): "gsplat" (CUDA), "cpu" (the reference
                                  rasteriser: slow, for checking a scene without a GPU) or "auto"
                                  (gsplat when CUDA is available, else the render fails)
  SPLAT_SUPERSAMPLE    1.5        3D frames are rasterised at this x the output size, then reduced
  SPLAT_SH_DEGREE      3          view-dependent colour detail kept from the scene (0-3)
  SCENE_CACHE_DIR      (unset)    keep scene files here by sha256 (fetched once). Unset: no disk
                                  cache - a scene is fetched into the job's folder and deleted once
                                  loaded (the last scene stays in memory for the next render)

The HTTP service (python -m tour_worker.service; handler.py, the RunPod entry, ignores these):

  JOB_CONCURRENCY      1          jobs run at once (a render already uses every CPU it is given)
  JOBS_DIR             (unset)    folder to keep job records in (one JSON per job), so statuses
                                  survive a restart; unset: in memory only
  JOB_TTL_S            86400      how long a finished job's status is kept (seconds)
  RUNSYNC_TIMEOUT_S    300        how long POST /runsync waits before returning the job's status
  STATUS_WAIT_MAX_S    85         the longest GET /status?wait= holds a request open (under the
                                  RunPod proxy's ~100 s limit): the result returns as the job ends
  HOST                 127.0.0.1  address the service listens on (the Docker images set 0.0.0.0)
  PORT                 8000       its port
  SERVICE_PREFIXES     (unset)    extra path prefixes the routes also answer under, comma
                                  separated, e.g. "/tour/render,/tour/segment": the backend's
                                  RUNPOD_ENDPOINT_URL + RUNPOD_TOUR_*_PATH routed here

AWS credentials and region are not settings of the worker: boto3 reads them itself
(AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION, or an instance role).
"""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import Mapping

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass(frozen=True)
class Settings:
    storage: str = "remote"                 # "remote" | "local"
    images_dir: str = "/tmp"
    render_workers: int | None = None       # None: automatic
    models_dir: str = os.path.join(REPO_ROOT, "models")
    segment_model: str = "oneformer_coco"
    segment_dir: str | None = None
    # depth parallax (client item 10): per pixel (parallax/depthwarp.py, user 2026-11-30, option B) -
    # unparked; PARALLAX_ENABLED=0 renders a plan asking for it flat, with no parallax_prep
    parallax_enabled: bool = True
    # the HTTP service (tour_worker.service)
    job_concurrency: int = 1
    # tour_segment / tour_plan on threads of their own, beside the renders (service/jobs.LIGHT_JOBS); 0: one queue
    light_job_concurrency: int = 1
    jobs_dir: str | None = None
    job_ttl_s: float = 86400.0
    runsync_timeout_s: float = 300.0
    status_wait_max_s: float = 85.0
    host: str = "127.0.0.1"
    port: int = 8000
    service_prefixes: tuple[str, ...] = ()
    # 3D tours (plan 1.6; tour_worker/render/splat_shot.py)
    splat_backend: str = "auto"
    splat_supersample: float = 1.5
    splat_sh_degree: int = 3
    scene_cache_dir: str | None = None      # None: no disk cache (fetched per job, deleted after loading)
    # SCENE_VERIFY_HASH=0 (the default): the scene's sha256 in a request is only its identity (the backend may send a
    # stand-in made from the object's ETag, TOUR_SCENE_HASH_MODE=etag): the fetched file is not hashed
    scene_verify_hash: bool = False
    # photo tours: "gpu" (the default) / "auto" - frames drawn on CUDA (render/frames_gpu.py), the CPU path
    # when there is no CUDA or the plan asks for the rigid-layer parallax; "cpu" - the OpenCV path, worker
    # processes (it was faster on the A100 pod, 742 s vs the GPU path's 1263 s for Turkey Trot 4K, 2026-11-16)
    photo_backend: str = "gpu"
    # cut continuity (render/continuity.py): fail a render whose cuts break the limits (CONTINUITY_ENFORCE=1);
    # off: the cuts are reported (result "continuity") and each broken one is a warning
    continuity_enforce: bool = False
    # music licence (client review 2026-12-11 item 11): a render whose track has no licence cleared for commercial
    # use, with proof, fails (render/licence.py); MUSIC_LICENCE_REQUIRED=0: reported as a warning only
    music_licence_required: bool = True

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        workers = env.get("PREWARP_WORKERS", "").strip()
        return cls(
            storage="local" if env.get("WORKER_STORAGE") == "local" else "remote",
            images_dir=env.get("IMAGES_DIR", "/tmp"),
            render_workers=max(1, int(workers)) if workers else None,
            models_dir=env.get("MODELS_DIR") or os.path.join(REPO_ROOT, "models"),
            segment_model=env.get("SEGMENT_MODEL", "oneformer_coco"),
            segment_dir=env.get("SEGMENT_DIR") or None,
            parallax_enabled=env.get("PARALLAX_ENABLED", "1").strip().lower() in ("1", "true", "yes"),
            job_concurrency=max(1, int(env.get("JOB_CONCURRENCY") or 1)),
            light_job_concurrency=max(0, int(env.get("LIGHT_JOB_CONCURRENCY") or 1)),
            jobs_dir=env.get("JOBS_DIR") or None,
            job_ttl_s=max(0.0, float(env.get("JOB_TTL_S") or 86400)),
            runsync_timeout_s=max(0.0, float(env.get("RUNSYNC_TIMEOUT_S") or 300)),
            status_wait_max_s=max(0.0, float(env.get("STATUS_WAIT_MAX_S") or 85)),
            host=env.get("HOST") or "127.0.0.1",
            port=int(env.get("PORT") or 8000),
            service_prefixes=tuple("/" + p.strip().strip("/") for p in (env.get("SERVICE_PREFIXES") or "").split(",")
                                   if p.strip().strip("/")),
            splat_backend=(env.get("SPLAT_BACKEND") or "auto").strip().lower(),
            splat_supersample=min(3.0, max(1.0, float(env.get("SPLAT_SUPERSAMPLE") or 1.5))),
            splat_sh_degree=min(3, max(0, int(env.get("SPLAT_SH_DEGREE") or 3))),
            scene_cache_dir=(env.get("SCENE_CACHE_DIR") or "").strip() or None,
            scene_verify_hash=(env.get("SCENE_VERIFY_HASH") or "0").strip().lower() in ("1", "true", "yes"),
            photo_backend=(env.get("PHOTO_BACKEND") or "gpu").strip().lower(),
            continuity_enforce=env.get("CONTINUITY_ENFORCE", "") == "1",
            music_licence_required=(env.get("MUSIC_LICENCE_REQUIRED") or "1").strip().lower() not in ("0", "false", "no"),
        )

    def segment_path(self) -> str:
        """The folder of the configured segmentation model's weights."""
        from tour_worker.vision.segment import MODELS
        return self.segment_dir or os.path.join(self.models_dir, MODELS[self.segment_model]["dir"])


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The process's settings, read from the environment on first use."""
    return Settings.from_env()


def reset_settings() -> None:
    """Forget the cached settings (tests that change the environment)."""
    get_settings.cache_clear()

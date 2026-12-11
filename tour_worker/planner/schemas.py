from enum import Enum

from pydantic import BaseModel, Field, model_serializer


def _omit_none(d: dict, keys: tuple[str, ...]) -> dict:
    """Fields added after plan 1.5 are left out of the JSON when unset, so a plan without them (and
    its plan_hash) is exactly what it was before they existed."""
    for k in keys:
        if d.get(k) is None:
            d.pop(k, None)
    return d


class CameraEasing(str, Enum):
    LINEAR = "linear"
    EASE_IN = "ease_in"
    EASE_OUT = "ease_out"
    EASE_IN_OUT = "ease_in_out"


class RoomLabels(BaseModel):
    font: str = "sacramento"
    scale: float = 0.8
    placement: str = "bottom_left"


class AgentCard(BaseModel):
    name: str | None = None
    phone: str | None = None
    email: str | None = None
    photo_uri: str | None = None


class Branding(BaseModel):
    kicker: str | None = None
    address: str | None = None
    locality: str | None = None
    title: str | None = None
    agent: AgentCard | None = None
    logo_uri: str | None = None
    corner_logo: bool = False


class MotionBlur(BaseModel):
    """A film shutter on fast camera frames (client review 2026-11-20, item 7; contract.plan.MotionBlur)."""
    shutter: float = 0.5
    min_px_f: float = 1.0
    max_samples: int = 5


class Parallax(BaseModel):
    """Depth parallax on photo shots (client review 2026-11-20, item 10; contract.plan.Parallax)."""
    cap_px: float = 16.0
    method: str = "depth"            # "depth": per pixel (parallax/depthwarp.py); "layers": rigid layers (parallax/shot.py)


class OutputParams(BaseModel):
    width: int
    height: int
    fps: int
    codec: str = "h264"
    max_bytes: int | None = None     # a platform's file-size limit (render/encode.py video_profile)
    hevc: bool | None = None         # True: also an H.265 copy (render/direct.py); None when not asked
    room_labels: RoomLabels | None = None   # room-name captions (render/overlays.py); None: none
    mls_copy: bool | None = None     # True: also the MLS copy, without captions; None when not asked
    branding: Branding | None = None # title card, end card, corner logo; None: none
    motion_blur: MotionBlur | None = None   # photo shots' fast frames blurred (render/frames.py); None: none
    parallax: Parallax | None = None        # photo shots drawn as sliding depth layers (tour_worker/parallax); None: flat

    @model_serializer(mode="wrap")
    def _omit_unset_additions(self, handler):
        return _omit_none(handler(self), ("max_bytes", "hevc", "room_labels", "mls_copy", "branding", "motion_blur", "parallax"))


class SourceImage(BaseModel):
    width: int
    height: int


class CameraPoint(BaseModel):
    cx: float
    cy: float
    zoom: float
    roll_deg: float = 0.0


class Keyframe(BaseModel):
    """keyframe_path point (plan 1.3). t in [0, 1]; roll_deg (addendum 1.3.3) is crop-only."""
    t: float
    cx: float
    cy: float
    zoom: float
    roll_deg: float | None = None


class Segment(BaseModel):
    """compound phase (addendum 1.3.2): move to (cx, cy, zoom) over path parameter [t0, t1]."""
    t0: float
    t1: float
    cx: float
    cy: float
    zoom: float


class BezierSegment(BaseModel):
    """Plan 1.6 bezier_path: one cubic Bezier for the eye and one for the point it looks at, four
    control points each, in scene units. Consecutive segments join end to start."""
    eye: list[list[float]]
    target: list[list[float]]


class Timing(BaseModel):
    s0: float
    s1: float
    turn: float | None = None


class CameraParams(BaseModel):
    """ken_burns (plan 1.0-1.2): start + end + easing.
    keyframe_path (1.3): move + keyframes (+ projection, hfov_deg).
    compound (1.3.2): move + start + segments + timing (+ projection, hfov_deg).
    video_clip: a drone/exterior video file; clip_uri is the S3 URI, in_s the trim start."""
    type: str = "ken_burns"
    easing: CameraEasing = CameraEasing.EASE_IN_OUT
    preset: str | None = None
    start: CameraPoint | None = None
    end: CameraPoint | None = None
    move: str | None = None
    keyframes: list[Keyframe] | None = None
    segments: list[Segment | BezierSegment] | None = None   # compound phases; bezier_path (1.6) curves
    timing: Timing | None = None
    projection: str | None = None        # "crop" (default) | "rotate"
    hfov_deg: float | list[float] | None = None   # one value; bezier_path (1.6): [start, end]
    # beat sync (plan 1.5): [output t, move t] points, monotone - the move planned for the shot's
    # normal length, retimed to its synced length (the rear speeds up / slows down to the cut)
    time_warp: list[list[float]] | None = None
    # beat sync: zoom punches on the music's hooks (a shot opening on a drop, an accent mid-shot)
    punches: list["Punch"] | None = None
    # video_clip (plan 1.6+): drone / exterior video file used as a shot
    clip_uri: str | None = None          # S3 URI of the video clip
    in_s: float | None = None            # trim start in seconds (0 or unset = from the beginning)
    zoom_end: float | None = None        # optional slow push: final zoom multiplier (e.g. 1.05)
    # continuous cuts (client review 2026-11-20, items 2-3; render/camera_path.ramp_profile): the
    # move spans path_s seconds at its planned pace - a handle longer than the shot - and the shot
    # is cut inside it; easing then means linear (between the tour's first and last shots),
    # ease_in (the first), ease_out (the last). None: the plan version's timing (time_warp etc.)
    path_s: float | None = None
    # bezier_path with path_s: [[path fraction, speed x], ...] - the move's pace along its path (a walk
    # through a door hurries under it and settles in the room, user 2026-11-27); path_s is its time
    speed_profile: list[list[float]] | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_additions(self, handler):
        return _omit_none(handler(self), ("clip_uri", "in_s", "zoom_end", "path_s", "speed_profile"))


class Punch(BaseModel):
    """A short zoom-in pulse on a musical hit: the camera's zoom x (1 + amount * pulse), the pulse
    rising over attack_s to 1 at at_s (s into the shot) and easing back to 0 over decay_s. Zoom
    in only, about the frame centre, so the frame stays inside the window the planner checked."""
    at_s: float
    amount: float
    attack_s: float = 0.0
    decay_s: float


class MotionRegion(BaseModel):
    """Perceptual motion inside an object mask (plan 1.4): the worker displaces the photo's pixels
    in the mask, in source-pixel space, before the camera warp. The mask is a full-frame 0/255 PNG
    of the detected image; the worker scales it to the source photo."""
    id: str
    effect: str                      # fabric_sway | foliage_sway | canopy_flutter | calm_water
    mask_uri: str
    bbox: list[float]                # [x1, y1, x2, y2], normalised to the photo (0-1)
    amplitude_px: float              # peak displacement, source px
    freq_hz: float
    anchor: str                      # "top" (hangs: curtains) | "bottom" (rooted: plants)
    seed: int
    label: str | None = None         # detect class name
    # sway phase (radians) for fabric_sway / foliage_sway: curtains and plants of a shot are set
    # half a cycle apart so they swing opposite ways (worker: random phase when None)
    phase: float | None = None
    # sky_drift only: which of the sky's effects play (motion/sky.py); None = all of them. A sky
    # seen through a window gets no cloud shadows: they would fall on the room (2026-11-20)
    sky_effects: list[str] | None = None
    # the shot's motion setting the region was allowed under: "interior" | "exterior" (the render report)
    setting: str | None = None

    @model_serializer(mode="wrap")
    def _ser(self, handler):
        return _omit_none(handler(self), ("sky_effects", "setting"))


class TransitionParams(BaseModel):
    type: str = "cut"
    duration_s: float = 0.0


class Shot(BaseModel):
    shot_id: str
    order: int
    asset_id: str
    image_uri: str | None = None     # every photo shot has one; a 3D shot (plan 1.6) has none
    source: SourceImage | None = None
    room_key: str
    room_type: str | None = None
    narrative_stage: str
    role: str
    duration_s: float
    camera: CameraParams
    transition_in: TransitionParams = Field(default_factory=TransitionParams)
    motion_regions: list[MotionRegion] | None = None
    caption: str | None = None       # the room label, on a room's first shot (planner/captions.py)
    caption_at_s: float | None = None  # s into the shot the label comes in: where a walk through a door enters the room
    staged: bool | None = None       # True: a virtually staged photo (the disclosure label)
    enlargement: float | None = None # photo shots: output px per source px at the tightest frame
    # why the cut INTO this shot may reverse the camera's direction (client review 2026-11-20, item 5):
    # "part_of_home:<from>-><to>" where the tour changes part of the home; None: it must not
    cut_reason: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_additions(self, handler):
        return _omit_none(handler(self), ("image_uri", "source", "caption", "caption_at_s", "staged", "enlargement", "cut_reason"))


class MusicTrack(BaseModel):
    """The tour's music (plan 1.5): the worker trims the (queued) track to end_s with a fade-out
    and muxes it. Cuts were snapped to its beats when synced (planner/music_sync.py)."""

    track_id: str
    uri: str                         # s3:// URI of the track
    sha256: str
    analysis_version: str
    tempo_bpm: float
    start_s: float = 0.0
    end_s: float                     # = the tour's length
    track_duration_s: float
    loops: int = 1                   # copies of the track queued back to back
    loop_s: float | None = None      # each copy plays [0, loop_s) (last bar before the music ends)
    fade_out_s: float
    synced: bool
    fallback_reason: str | None = None
    cuts_on_bar: int | None = None   # boundaries (incl. the tour end) on a bar start
    cut_lead_frames: int = 0         # cuts sit this many frames before their beat
    hooks_required: bool = False     # every hook moment was given a cut (else only preferred)
    hooks: list["MusicHook"] | None = None   # the track's hooks inside the tour and what got them
    sync_version: int | None = None  # 2: hero sync (planner/music_sync_v2.py); None: v3
    # sync v2: the track pieces the tour plays, back to back, joined with a crossfade_s crossfade
    # centred on each join (music edits: bars trimmed out); edits says which and why
    segments: list["MusicSegment"] | None = None
    crossfade_s: float | None = None
    edits: list[dict] | None = None
    # SOW MU-06 / client review 2026-11-20 item 20: the track's licence as the music library holds it
    # (contract.jobs.MusicLicence), recorded in the plan; None: none was sent (music_licence_missing)
    licence: dict | None = None
    # the musical moment (tour time, s: the attack, onset lag taken off) each cut was put on, in cut
    # order - what the render report measures each cut's beat offset against (render/continuity.py)
    cut_beats_s: list[float] | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_additions(self, handler):
        return _omit_none(handler(self), ("sync_version", "segments", "crossfade_s", "edits", "licence",
                                          "cut_beats_s"))


class MusicSegment(BaseModel):
    from_s: float                    # track time
    to_s: float


class MusicHook(BaseModel):
    t: float                         # s, tour time of the hook (before the cut lead)
    kind: str                        # "cut" | "accent" (zoom punch, no cut) | "uncut" (no cut, punches
    #                                  off) | "covered" (its
    #                                  moment's cut / accent is within merge_s) | "missed"
    reason: str | None = None        # accent / missed: "merged" | "too_close_to_start" | "no_fit"
    tier: int | None = None          # sync v2: the hero's tier (1 = drop, 2 = entry / whoosh / hit)
    hero: str | None = None          # sync v2: what the hero is (drop, dropout, whoosh, ...)

    @model_serializer(mode="wrap")
    def _omit_unset_additions(self, handler):
        return _omit_none(handler(self), ("tier", "hero"))


class Scene(BaseModel):
    """Plan 1.6: the Gaussian splat scene the tour is rendered from (tour_worker/scene)."""
    uri: str
    sha256: str
    format: str                      # "ply" | "splat"
    json_uri: str | None = None      # scene.json, when an operator authored one
    json_sha256: str | None = None
    up_axis: list[float] | None = None   # the scene's up in its own axes; None: +z
    # 3D motion labels (tools/scene/label_motion.py, tour_worker/scene/motion3d.py); None: still
    motion_uri: str | None = None
    motion_sha256: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_additions(self, handler):
        return _omit_none(handler(self), ("json_uri", "json_sha256", "up_axis", "motion_uri", "motion_sha256"))


class PlanProvenance(BaseModel):
    scoring_config_version: str
    planner_config_version: str
    plan_hash: str | None = None


class Voiceover(BaseModel):
    uri: str
    balance: float = 0.5


class ShotPlan(BaseModel):
    plan_version: str = "1.2"
    listing_id: str
    mode: str
    fallback_reason: str | None = None
    preset: str
    output: OutputParams
    total_duration_s: float
    shots: list[Shot]
    warnings: list[str] = Field(default_factory=list)
    provenance: PlanProvenance
    music: MusicTrack | None = None
    voiceover: Voiceover | None = None   # narration over the tour; None: none (left out of the JSON)
    scene: Scene | None = None           # plan 1.6: the 3D scene; None: a photo tour (left out)

    @model_serializer(mode="wrap")
    def _omit_unset_additions(self, handler):
        return _omit_none(handler(self), ("voiceover", "scene"))

def build_tour_render_request(
    plan: ShotPlan, 
    job_id: str, 
    output_prefix: str, 
    image_urls: dict[str, str] | None = None
) -> dict:
    """Build the JSON payload for the AI worker."""
    req = {
        "job_id": job_id,
        "job_type": "tour_render",
        "plan": plan.model_dump(mode="json"),
        "output_prefix": output_prefix
    }
    if image_urls is not None:
        req["image_urls"] = image_urls
        
    return {"input": req}

"""Core data models and canonical 10-point turntable definitions for Character Playground."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class TurnaroundViewSpec:
    id: str
    label: str
    short_label: str
    azimuth_deg: float
    elevation_deg: float
    wave: int  # 1 = cardinal anchor, 2 = bracketed oblique/pitch
    brackets: tuple[str, ...]
    needs_face_ref: bool
    nano_angle_brief: str
    h3_angle_brief: str


VIEWS_10: tuple[TurnaroundViewSpec, ...] = (
    TurnaroundViewSpec(
        id="front",
        label="Direct Front (0°)",
        short_label="Front 0°",
        azimuth_deg=0.0,
        elevation_deg=0.0,
        wave=1,
        brackets=(),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT 0-DEGREE DIRECT FRONT VIEW facing straight toward the camera; symmetrical eye-level "
            "orthographic elevation with level head, open relaxed palms, and parallel hip-width feet."
        ),
        h3_angle_brief=(
            "exact orthographic direct FRONT camera angle facing straight toward the lens, body height, "
            "pose, raised bent-elbow arms, open palms with separated straight fingers, parallel hip-width feet, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="front_west",
        label="Front-Left ¾ (+45°)",
        short_label="Front-L +45°",
        azimuth_deg=45.0,
        elevation_deg=0.0,
        wave=2,
        brackets=("front", "west"),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT 45-DEGREE FRONT-LEFT THREE-QUARTER VIEW (+45°, character rotated 45° toward IMAGE LEFT "
            "as one rigid statue so BOTH head AND torso face the exact same +45° diagonal direction; front and left side equally clear)."
        ),
        h3_angle_brief=(
            "exact orthographic front three-quarter (+45 degree) camera angle facing diagonally toward image left, "
            "exact body height, pose, raised bent-elbow arms, clearly separated five-finger hands, standing feet, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="front_east",
        label="Front-Right ¾ (−45°)",
        short_label="Front-R −45°",
        azimuth_deg=-45.0,
        elevation_deg=0.0,
        wave=2,
        brackets=("front", "east"),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT 45-DEGREE FRONT-RIGHT THREE-QUARTER VIEW (−45°, character rotated 45° toward IMAGE RIGHT "
            "as one rigid statue so BOTH head AND torso face the exact same −45° diagonal direction; front and right side equally clear)."
        ),
        h3_angle_brief=(
            "exact orthographic front three-quarter (-45 degree) camera angle facing diagonally toward image right, "
            "exact body height, pose, raised bent-elbow arms, clearly separated five-finger hands, standing feet, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="west",
        label="Left Profile (+90°)",
        short_label="Left +90°",
        azimuth_deg=90.0,
        elevation_deg=0.0,
        wave=1,
        brackets=("front",),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT 90-DEGREE LEFT SIDE PROFILE VIEW (+90°, pure side profile facing straight toward IMAGE LEFT; "
            "arms angled forward ahead of the upper torso so the entire lateral waist, lower ribcage, and back stay completely unobstructed)."
        ),
        h3_angle_brief=(
            "exact orthographic direct LEFT-SIDE profile camera angle (facing image left), body height, "
            "forward-raised bent-elbow arms clearing the ribcage, open fingers, standing feet, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="east",
        label="Right Profile (−90°)",
        short_label="Right −90°",
        azimuth_deg=-90.0,
        elevation_deg=0.0,
        wave=1,
        brackets=("front",),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT 90-DEGREE RIGHT SIDE PROFILE VIEW (−90°, pure side profile facing straight toward IMAGE RIGHT; "
            "arms angled forward ahead of the upper torso so the entire lateral waist, lower ribcage, and back stay completely unobstructed)."
        ),
        h3_angle_brief=(
            "exact orthographic direct RIGHT-SIDE profile camera angle (facing image right), body height, "
            "forward-raised bent-elbow arms clearing the ribcage, open fingers, standing feet, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="back_west",
        label="Back-Left ¾ (+135°)",
        short_label="Back-L +135°",
        azimuth_deg=135.0,
        elevation_deg=0.0,
        wave=2,
        brackets=("back", "west"),
        needs_face_ref=False,
        nano_angle_brief=(
            "EXACT 135-DEGREE BACK-LEFT THREE-QUARTER VIEW (+135°, rotated 135° toward IMAGE LEFT showing back, "
            "left ear, left flank, and both heels as one rigid statue)."
        ),
        h3_angle_brief=(
            "exact orthographic rear three-quarter (+135 degree) camera angle facing diagonally away toward image left "
            "as one completely frozen statue (head, chin, and gaze rigidly aligned with her chest facing 135 degrees "
            "away toward the far left corner so her face is turned completely away out of view), showing the back of "
            "her smooth bald skull, back of her left ear, rear left shoulder blade, spine, left flank, buttocks, and "
            "both heels, exact body height, pose, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="back_east",
        label="Back-Right ¾ (−135°)",
        short_label="Back-R −135°",
        azimuth_deg=-135.0,
        elevation_deg=0.0,
        wave=2,
        brackets=("back", "east"),
        needs_face_ref=False,
        nano_angle_brief=(
            "EXACT 135-DEGREE BACK-RIGHT THREE-QUARTER VIEW (−135°, rotated 135° toward IMAGE RIGHT showing back, "
            "right ear, right flank, and both heels as one rigid statue)."
        ),
        h3_angle_brief=(
            "exact orthographic rear three-quarter (-135 degree) camera angle facing diagonally away toward image right "
            "as one completely frozen statue (head, chin, and gaze rigidly aligned with her chest facing 135 degrees "
            "away toward the far right corner so her face is turned completely away out of view), showing the back of "
            "her smooth bald skull, back of her right ear, rear right shoulder blade, spine, right flank, buttocks, and "
            "both heels, exact body height, pose, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="back",
        label="Direct Back (180°)",
        short_label="Back 180°",
        azimuth_deg=180.0,
        elevation_deg=0.0,
        wave=1,
        brackets=("front",),
        needs_face_ref=False,
        nano_angle_brief=(
            "EXACT 180-DEGREE DIRECT BACK VIEW facing directly away from the camera; symmetrical rear elevation "
            "showing back of head, both ears, shoulder blades, elbows, and both heels."
        ),
        h3_angle_brief=(
            "exact orthographic direct-BACK camera angle facing 180 degrees away from the camera, exact body height, "
            "pose, raised bent-elbow arms, open palms, parallel hip-width feet, and frame margins"
        ),
    ),
    TurnaroundViewSpec(
        id="above",
        label="High-Angle Front (+28°)",
        short_label="Above +28°",
        azimuth_deg=0.0,
        elevation_deg=28.0,
        wave=2,
        brackets=("front",),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT HIGH-ANGLE FRONT-ABOVE VIEW (0° azimuth, camera pitched +28° downward from above looking down at "
            "crown of head, tops of shoulders, arms, and tops of feet; keep head level looking straight ahead)."
        ),
        h3_angle_brief=(
            "dramatic steep high-angle overhead camera boom tilted sharply downward 35 degrees above her head onto a "
            "stationary upright figure frozen like a motionless statue in studio space; her head stays strictly level "
            "(NOT tucked) while the camera itself is high overhead looking steeply down across the top of her smooth "
            "bald crown, upper trapezius, tops of shoulders, collarbones, tops of her breasts, and foreshortened torso "
            "and thighs tapering down to the tops of her bare feet, with her eyes cast downward toward the lower edge "
            "of the frame as her gaze points horizontally out far below the elevated lens"
        ),
    ),
    TurnaroundViewSpec(
        id="below",
        label="Low-Angle Front (−22°)",
        short_label="Below −22°",
        azimuth_deg=0.0,
        elevation_deg=-22.0,
        wave=2,
        brackets=("front",),
        needs_face_ref=True,
        nano_angle_brief=(
            "EXACT LOW-ANGLE FRONT-BELOW VIEW (0° azimuth, camera pitched −22° upward from below showing cleanly "
            "under the chin/jawline, neck, raised arms, and open palms; keep head level looking straight ahead)."
        ),
        h3_angle_brief=(
            "dramatic steep low-angle camera pitched sharply upward 28 degrees from below foot level underneath an "
            "invisible glassless horizontal plane suspended in pure white void; her head stays strictly upright and "
            "level gazing horizontally well above the low camera, while BOTH bare feet rest completely flat on one "
            "level invisible horizontal plane at a relaxed natural 90-degree standing ankle angle so the FULL FLAT "
            "UNDERSIDES (SOLES, HEELS, ARCHES, BALLS, AND ALL TEN TOES) OF BOTH BARE FEET are clearly visible facing "
            "the upward lens, along with the underside of her knees, thighs, under-breast overhang, full underside of "
            "her chin, submental jawline, nostrils, and raised open-palm forearms against an uninterrupted pure white "
            "void with zero floor shadow"
        ),
    ),
)

VIEW_BY_ID: dict[str, TurnaroundViewSpec] = {v.id: v for v in VIEWS_10}

# Ordered rotation ring for the interactive turntable scrubber (counter-clockwise around subject)
ORBIT_RING_ORDER: tuple[str, ...] = (
    "front",
    "front_west",
    "west",
    "back_west",
    "back",
    "back_east",
    "east",
    "front_east",
)

POSE_PRESETS: dict[str, dict[str, Any]] = {
    "spiral_open_a": {
        "id": "spiral_open_a",
        "label": "Spiral Open-A Scan Pose (Recommended)",
        "short_label": "Spiral Open-A",
        "description": (
            "Optimal 10-view ray-locking pose: arms abducted ~44° and angled ~22° forward with gentle "
            "~18° elbow bend and splayed open palms so side profiles, axillae, lateral chest, waist, "
            "and back stay 100% unobstructed across all 10 angles."
        ),
        "has_10view_guides": True,
        "prompt_phrase": (
            "standing straight upright in a symmetrical open A-pose with upper arms held cleanly outward about "
            "30 degrees away from the torso and angled slightly forward about 22 degrees ahead of the hips, "
            "with both open hands and all ten splayed fingers comfortably inside the frame margins, "
            "elbows slightly bent forward leaving wide open daylight gaps under both armpits and across the entire "
            "lateral ribcage and waist, open palms facing forward with all five fingers clearly splayed apart, "
            "and bare feet parallel hip-width apart"
        ),
    },
    "makehuman_forward_w": {
        "id": "makehuman_forward_w",
        "label": "MakeHuman Forward-W Scan Pose (Recommended)",
        "short_label": "Forward-W Scan",
        "description": (
            "Thrum's validated 10-view sculpting pose: elbows bent gently forward so side profiles keep the "
            "entire ribcage, waist, and back unobstructed, with open splayed five-finger palms."
        ),
        "has_10view_guides": True,
        "prompt_phrase": (
            "standing straight in a symmetric neutral scanning pose with upper arms angled slightly outward and forward, "
            "elbows gently bent forward clearing the ribcage, open palms facing forward with all five fingers clearly separated, "
            "and parallel hip-width bare feet"
        ),
    },
    "relaxed_a_pose": {
        "id": "relaxed_a_pose",
        "label": "Relaxed Neutral A-Pose",
        "short_label": "Relaxed A-Pose",
        "description": "Classic 3D character A-pose with arms resting ~30° away from torso and palms facing inward/forward.",
        "has_10view_guides": False,
        "prompt_phrase": (
            "standing straight in a symmetrical relaxed neutral A-pose, arms extended downward at a 30-degree angle clear of the hips, "
            "open hands with naturally separated fingers, straight legs hip-width apart"
        ),
    },
    "neutral_t_pose": {
        "id": "neutral_t_pose",
        "label": "Neutral T-Pose",
        "short_label": "T-Pose",
        "description": "Horizontal extended arms for clean underarm rigging clearance.",
        "has_10view_guides": False,
        "prompt_phrase": (
            "standing straight in a symmetrical neutral T-pose with arms extended horizontally out to the sides, "
            "palms facing forward with straight separated fingers, feet parallel hip-width apart"
        ),
    },
    "portrait_bust": {
        "id": "portrait_bust",
        "label": "Casting Portrait (Head & Shoulders)",
        "short_label": "Casting Portrait",
        "description": "105mm nearly orthographic head-and-shoulders casting still for fast likeness exploration.",
        "has_10view_guides": False,
        "prompt_phrase": (
            "front-facing head and tops of shoulders casting photograph, looking directly at camera, "
            "head level and centered, neutral mouth gently closed, relaxed natural posture"
        ),
    },
}

def default_studio_wear_phrase(frame: str = "female") -> str:
    """Return frame-aware neutral-grey cotton studio garment wording (real fabric texture avoids plastic CGI look)."""
    if (frame or "").strip().lower() == "male":
        return (
            "wearing a neutral-grey fitted studio one-piece "
            "(soft heather-grey cotton sleeveless singlet and matching fitted cotton compression shorts with natural woven fabric texture and subtle stitched seams, bare feet)"
        )
    return (
        "wearing a neutral-grey fitted studio two-piece "
        "(soft heather-grey cotton sports tank top and matching fitted cotton athletic briefs with natural woven fabric texture and subtle stitched seams, bare feet)"
    )


STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "sheets": {
        "id": "sheets",
        "label": "Even Light · For the Sheets",
        "short_label": "Even Light",
        "status": "ready",
        "description": "Even light from all sides on plain white. The character sheets copy the light of the locked picture, so this is the look to cast in.",
    },
    "photoreal": {
        "id": "photoreal",
        "label": "Window Light · One Side Brighter",
        "short_label": "Window Light",
        "status": "ready",
        "description": "Unretouched medium-format studio casting photography with a large window at one side. Not for the character sheets: every view would copy the lamp.",
    },
    "cinematic_photo": {
        "id": "cinematic_photo",
        "label": "Photorealism · Candid Natural",
        "short_label": "Photoreal (Candid)",
        "status": "ready",
        "description": "Candid 35mm overcast daylight photography with natural expression, soft background depth, and organic skin detail.",
    },
    "anime": {
        "id": "anime",
        "label": "Anime · Cel-Shaded (Coming Soon)",
        "short_label": "Anime (Soon)",
        "status": "coming_soon",
        "description": "Planned stylized anime character pipeline — coming after photorealism is locked.",
    },
}


COVERAGE_MODES: dict[str, dict[str, Any]] = {
    "feathered_blue_pigment": {
        "id": "feathered_blue_pigment",
        "label": "Feathered Cobalt-Blue Privacy Pigment (Production Safe)",
        "short_label": "Cobalt Pigment",
        "production_safe": True,
        "prompt_phrase": (
            "completely smooth bald hairless scalp with both ears fully visible, natural bare skin across the body "
            "with a zero-thickness opaque matte cobalt-blue feathered body-pigment privacy mask over intimate zones "
            "(soft airbrushed feathered edges, zero straps, zero fabric thickness, zero waistband, bare feet)"
        ),
    },
    "minimal_neutral_cover": {
        "id": "minimal_neutral_cover",
        "label": "Minimal Fitted Studio Underwear (Neutral Grey)",
        "short_label": "Minimal Cover",
        "production_safe": True,
        "prompt_phrase": (
            "completely smooth bald hairless scalp with both ears fully visible, wearing ultra-thin matte neutral-grey "
            "seamless skin-tight studio compression briefs and matching minimal top with zero loose folds, bare feet"
        ),
    },
    "unobstructed_anatomy": {
        "id": "unobstructed_anatomy",
        "label": "Unobstructed Anatomical Reference (Private R&D / H3)",
        "short_label": "Unobstructed R&D",
        "production_safe": False,
        "prompt_phrase": (
            "completely smooth bald hairless scalp with both ears visible, and natural unobstructed anatomical skin "
            "across the entire body for 3D sculpting reference (no clothing, no underwear, no privacy patches, no blue paint, no jewelry, bare feet)"
        ),
    },
    "clothed_turnaround": {
        "id": "clothed_turnaround",
        "label": "Full Wardrobe & Hair Turnaround (Lookbook)",
        "short_label": "Clothed + Hair",
        "production_safe": True,
        "prompt_phrase": "",  # Uses active hair + outfit from CharacterDNA / LookPreset
    },
}

REFERENCE_ROLES: tuple[str, ...] = (
    "face",
    "body",
    "pose",
    "outfit",
    "hair",
    "style",
)


@dataclass
class CharacterDNA:
    name: str = ""
    age: str = ""
    gender_presentation: str = ""
    frame: str = "female"  # female | male (for Thrum recipe.json)
    height_cm: int = 170
    ancestry_complexion: str = ""
    build: str = ""
    back_profile: str = ""
    face_structure: str = ""
    eyes: str = ""
    nose_lips: str = ""
    distinctive_marks: str = ""
    hair_style: str = ""
    hair_color: str = ""
    facial_hair: str = ""
    outfit: str = ""
    footwear: str = ""
    accessories: str = ""
    art_style: str = "unretouched full-frame studio casting photograph, natural colour, bare unretouched skin"
    lighting: str = (
        "even, flat, symmetrical wrap-around diffuse neutral studio illumination filling equally from front-left, "
        "front-right, overhead, and gently upward from below so both sides of the face, neck, collarbones, bust, "
        "and limbs have balanced low-contrast lighting with very shallow soft shadows"
    )
    background: str = "empty uninterrupted uniformly bright pure white seamless background with equal left-to-right exposure, zero visible studio equipment, and no lettering"
    default_negative: str = (
        "airbrushed skin, beauty filter, waxy CGI render, dramatic rim light, hard cast shadows, "
        "cropped limbs, extra fingers, fused webbed fingers, multiple people, text, watermark, logo, frame"
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CharacterDNA":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class ReferenceAsset:
    id: str
    filename: str
    role: str = "face"  # face | body | pose | outfit | hair | style
    label: str = ""
    enabled: bool = True
    weight: float = 1.0
    sha256: str = ""
    width: int = 0
    height: int = 0
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReferenceAsset":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class LookPreset:
    id: str
    name: str
    hair_style: str
    hair_color: str
    facial_hair: str
    outfit: str
    footwear: str
    accessories: str
    notes: str = ""
    preview_generation_id: str | None = None
    is_signature: bool = False
    source_candidate_id: str | None = None
    turnaround_slots: dict[str, str] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LookPreset":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class GenerationRecord:
    id: str
    character_id: str
    stage: str  # explore | confirm | wardrobe | turnaround | map
    framing: str  # casting_sheet | full_body | portrait
    view: str  # front | front_west | ... | look
    provider: str
    model: str
    seed: int
    seed_locked: bool
    width: int
    height: int
    quality_tier: str  # draft | confirm | master
    prompt: str
    negative_prompt: str
    compiled_prompt: str
    pose_preset: str
    coverage_mode: str
    look_id: str | None
    reference_ids: list[str]  # only what the user attached; everything that was sent is in drawn_with
    guide_used: str | None
    image_relpath: str
    sha256: str
    duration_s: float = 0.0
    starred: bool = False
    pinned_hero: bool = False
    pinned_turnaround: bool = False
    qc: dict[str, Any] | None = None
    parent_id: str | None = None
    pair_id: str | None = None
    candidate_id: str | None = None
    layer: str | None = None  # clothed | studio_grey | bare | bald_sculpt
    face_crop_relpath: str | None = None
    provider_meta: dict[str, Any] = field(default_factory=dict)
    drawn_with: list[dict[str, str]] | None = None  # every picture sent along with the prompt; None = not recorded
    style_preset: str | None = None  # the visual style its words were made with; None = not recorded
    sheet_check: dict[str, Any] | None = None  # can the character sheets be drawn from it? see sheet_casting.py
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GenerationRecord":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class CandidateRecord:
    id: str
    label: str = ""
    root_generation_id: str = ""
    seed: int = 0
    prompt_snapshot: str = ""
    back_profile_note: str = ""
    status: str = "active"  # active | shortlisted | locked | archived
    slots: dict[str, dict[str, str]] = field(default_factory=dict)  # view_id -> layer -> gen_id
    pending_promotions: dict[str, dict[str, str]] = field(default_factory=dict)  # "view:layer" -> {new_id, prev_id, tier}
    face_crop_relpath: str | None = None
    bald_face_crop_relpath: str | None = None
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "root_generation_id": self.root_generation_id,
            "seed": self.seed,
            "prompt_snapshot": self.prompt_snapshot,
            "back_profile_note": self.back_profile_note,
            "status": self.status,
            "slots": {v: dict(layers) for v, layers in self.slots.items()},
            "pending_promotions": {k: dict(v) for k, v in self.pending_promotions.items()},
            "face_crop_relpath": self.face_crop_relpath,
            "bald_face_crop_relpath": self.bald_face_crop_relpath,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidateRecord":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        if "slots" in valid and isinstance(valid["slots"], dict):
            valid["slots"] = {str(v): dict(layers) for v, layers in valid["slots"].items() if isinstance(layers, dict)}
        if "pending_promotions" in valid and isinstance(valid["pending_promotions"], dict):
            valid["pending_promotions"] = {
                str(k): {str(pk): str(pv) for pk, pv in val.items()}
                for k, val in valid["pending_promotions"].items()
                if isinstance(val, dict)
            }
        return cls(**valid)


def infer_generation_layer(g: GenerationRecord) -> str:
    """Determine canonical layer (`clothed | studio_grey | bare | bald_sculpt`) for any generation."""
    if g.layer in ("clothed", "studio_grey", "bare", "bald_sculpt"):
        return g.layer
    if g.stage == "turnaround" and g.coverage_mode != "clothed_turnaround":
        return "bald_sculpt"
    if g.coverage_mode == "unobstructed_anatomy":
        if "bald" in (g.compiled_prompt or "").lower() or "hairless scalp" in (g.compiled_prompt or "").lower():
            return "bald_sculpt"
        return "bare"
    if g.coverage_mode == "minimal_neutral_cover":
        return "studio_grey"
    if g.coverage_mode == "feathered_blue_pigment":
        return "bare"
    return "clothed"


def hydrate_legacy_candidates(proj: "CharacterProject") -> list[CandidateRecord]:
    """Deterministically group legacy explore/confirm rolls into clean CandidateRecords in memory."""
    by_id = {g.id: g for g in proj.generations}
    cands: list[CandidateRecord] = []
    cand_by_key: dict[str, CandidateRecord] = {}
    gen_to_cand: dict[str, CandidateRecord] = {}

    def _quality_rank(q: str) -> int:
        return {"sketch": 0, "draft": 1, "confirm": 2, "master": 3}.get(q or "draft", 1)

    for g in proj.generations:
        if g.stage not in ("explore", "confirm"):
            continue
        layer = infer_generation_layer(g)
        cand: CandidateRecord | None = None
        if g.candidate_id and f"cid:{g.candidate_id}" in cand_by_key:
            cand = cand_by_key[f"cid:{g.candidate_id}"]
        elif g.parent_id and g.parent_id in gen_to_cand:
            cand = gen_to_cand[g.parent_id]
        elif g.pair_id and f"pair:{g.pair_id}" in cand_by_key:
            cand = cand_by_key[f"pair:{g.pair_id}"]
        elif g.framing != "portrait" and f"seed:{g.stage}:{g.view}:{g.seed}" in cand_by_key:
            existing = cand_by_key[f"seed:{g.stage}:{g.view}:{g.seed}"]
            if layer not in existing.slots.get(g.view or "front", {}):
                cand = existing

        if cand is None:
            cid = g.candidate_id or (f"cand-{g.pair_id[-8:]}" if g.pair_id else f"cand-{g.id[-8:]}")
            cand = CandidateRecord(
                id=cid,
                label=f"#{len(cands) + 1}",
                root_generation_id=g.id,
                seed=g.seed,
                prompt_snapshot=g.prompt or "",
                back_profile_note=proj.dna.back_profile or "",
                status="shortlisted" if g.starred else "active",
                slots={},
                face_crop_relpath=g.face_crop_relpath,
                created_at=g.created_at,
            )
            cands.append(cand)
            cand_by_key[f"cid:{cid}"] = cand
            if g.pair_id:
                cand_by_key[f"pair:{g.pair_id}"] = cand
            if g.framing != "portrait":
                cand_by_key[f"seed:{g.stage}:{g.view}:{g.seed}"] = cand

        view_key = g.view or "front"
        v_slots = cand.slots.setdefault(view_key, {})
        prev_gid = v_slots.get(layer)
        if not prev_gid or prev_gid not in by_id or _quality_rank(g.quality_tier) >= _quality_rank(by_id[prev_gid].quality_tier):
            v_slots[layer] = g.id
        if g.starred and cand.status == "active":
            cand.status = "shortlisted"
        if g.face_crop_relpath and not cand.face_crop_relpath:
            cand.face_crop_relpath = g.face_crop_relpath
        if g.id == proj.hero_front_id:
            cand.status = "locked"
        gen_to_cand[g.id] = cand

    # For turnaround-only projects (e.g., Mara), synthesize 1 locked candidate from hero_front or turnaround front
    if not cands:
        anchor_id = proj.hero_front_id or proj.turnaround_slots.get("front")
        if anchor_id and anchor_id in by_id:
            ag = by_id[anchor_id]
            cands.append(
                CandidateRecord(
                    id=f"cand-{ag.id[-8:]}",
                    label="#1",
                    root_generation_id=ag.id,
                    seed=ag.seed,
                    prompt_snapshot=ag.prompt or proj.positive_template,
                    back_profile_note=proj.dna.back_profile or "",
                    status="locked",
                    slots={ag.view or "front": {infer_generation_layer(ag): ag.id}},
                    face_crop_relpath=ag.face_crop_relpath,
                    created_at=ag.created_at,
                )
            )
    return cands


@dataclass
class CharacterProject:
    id: str
    title: str
    character_group: str = ""
    character_name: str = ""
    version_label: str = "v1"
    parent_version_id: str | None = None
    dna: CharacterDNA = field(default_factory=CharacterDNA)
    positive_template: str = ""
    negative_prompt: str = ""
    auto_compose: bool = True
    active_provider: str = "nano_banana"
    style_preset: str = "sheets"  # sheets (even light) | photoreal (a window at one side) | cinematic_photo | (anime coming soon)
    look_rule: int = 2  # 1: from before 31 December 2026, when the window was the only look anybody had chosen
    active_pose: str = "makehuman_forward_w"
    active_coverage: str = "minimal_neutral_cover"
    default_studio_wear: bool = True
    guide_style: str = "auto"  # auto | stick | mono | clay | none
    seed: int = 12345
    seed_locked: bool = False
    references: list[ReferenceAsset] = field(default_factory=list)
    looks: list[LookPreset] = field(default_factory=list)
    active_look_id: str | None = None
    hero_front_id: str | None = None
    hero_portrait_id: str | None = None
    locked_candidate_id: str | None = None
    sculpt_face_crop_relpath: str | None = None
    candidates: list[CandidateRecord] = field(default_factory=list)
    turnaround_slots: dict[str, str] = field(default_factory=dict)  # view_id -> generation_id
    turnaround_maps: dict[str, dict[str, str]] = field(default_factory=dict)  # view_id -> {"normal": relpath, "depth": relpath}
    view_prompt_overrides: dict[str, str] = field(default_factory=dict)
    generations: list[GenerationRecord] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "character_group": self.character_group,
            "character_name": self.character_name,
            "version_label": self.version_label,
            "parent_version_id": self.parent_version_id,
            "dna": self.dna.to_dict(),
            "positive_template": self.positive_template,
            "negative_prompt": self.negative_prompt,
            "auto_compose": self.auto_compose,
            "active_provider": self.active_provider,
            "style_preset": self.style_preset,
            "look_rule": self.look_rule,
            "active_pose": self.active_pose,
            "active_coverage": self.active_coverage,
            "default_studio_wear": self.default_studio_wear,
            "guide_style": self.guide_style,
            "seed": self.seed,
            "seed_locked": self.seed_locked,
            "references": [r.to_dict() for r in self.references],
            "looks": [lk.to_dict() for lk in self.looks],
            "active_look_id": self.active_look_id,
            "hero_front_id": self.hero_front_id,
            "hero_portrait_id": self.hero_portrait_id,
            "locked_candidate_id": self.locked_candidate_id,
            "sculpt_face_crop_relpath": self.sculpt_face_crop_relpath,
            "candidates": [c.to_dict() for c in self.candidates],
            "turnaround_slots": dict(self.turnaround_slots),
            "turnaround_maps": {k: dict(v) for k, v in self.turnaround_maps.items()},
            "view_prompt_overrides": dict(self.view_prompt_overrides),
            "generations": [g.to_dict() for g in self.generations],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CharacterProject":
        title = data.get("title", data["id"].title())
        return cls(
            id=data["id"],
            title=title,
            character_group=data.get("character_group") or "",
            character_name=data.get("character_name") or "",
            version_label=data.get("version_label") or "v1",
            parent_version_id=data.get("parent_version_id"),
            dna=CharacterDNA.from_dict(data.get("dna", {})),
            positive_template=data.get("positive_template", ""),
            negative_prompt=data.get("negative_prompt", ""),
            auto_compose=bool(data.get("auto_compose", True)),
            active_provider=data.get("active_provider", "nano_banana"),
            style_preset="sheets" if data.get("look_rule", 1) < 2 and data.get("style_preset", "photoreal") == "photoreal" else data.get("style_preset", "sheets"),
            active_pose=data.get("active_pose", "makehuman_forward_w"),
            active_coverage=data.get("active_coverage", "minimal_neutral_cover"),
            default_studio_wear=bool(data.get("default_studio_wear", True)),
            guide_style=data.get("guide_style", "auto"),
            seed=int(data.get("seed", 12345)),
            seed_locked=bool(data.get("seed_locked", False)),
            references=[ReferenceAsset.from_dict(r) for r in data.get("references", [])],
            looks=[LookPreset.from_dict(lk) for lk in data.get("looks", [])],
            active_look_id=data.get("active_look_id"),
            hero_front_id=data.get("hero_front_id"),
            hero_portrait_id=data.get("hero_portrait_id"),
            locked_candidate_id=data.get("locked_candidate_id"),
            sculpt_face_crop_relpath=data.get("sculpt_face_crop_relpath"),
            candidates=[CandidateRecord.from_dict(c) for c in data.get("candidates", [])],
            turnaround_slots=dict(data.get("turnaround_slots", {})),
            turnaround_maps={k: dict(v) for k, v in data.get("turnaround_maps", {}).items()},
            view_prompt_overrides=dict(data.get("view_prompt_overrides", {})),
            generations=[GenerationRecord.from_dict(g) for g in data.get("generations", [])],
            created_at=data.get("created_at", utc_now_iso()),
            updated_at=data.get("updated_at", utc_now_iso()),
        )

    def ensure_candidates(self) -> list[CandidateRecord]:
        if not self.candidates and self.generations:
            self.candidates = hydrate_legacy_candidates(self)
        if not self.locked_candidate_id and self.hero_front_id:
            for c in self.candidates:
                if c.root_generation_id == self.hero_front_id or any(
                    self.hero_front_id in layers.values() for layers in c.slots.values()
                ):
                    self.locked_candidate_id = c.id
                    c.status = "locked"
                    break
        return self.candidates


STARTER_PRESETS: dict[str, dict[str, Any]] = {
    "blank_slate": {
        "label": "Blank Slate (Start from scratch)",
        "prompt": "",
        "dna": CharacterDNA().to_dict(),
        "looks": [],
    },
    "mara_inspired": {
        "label": "Template · Athletic Flight-Suit Hero (Mara-style)",
        "prompt": (
            "29-year-old Afro-Brazilian woman, athletic natural proportions, warm rich brown skin with small freckles "
            "across nose and cheeks, strong arched natural brows, amber-brown eyes, full sculpted lips, layered deep mahogany "
            "curly bob with a left side part. Wearing a worn petrol teal technical flight suit with a vermilion inner collar "
            "over a black wetsuit and scuffed charcoal utility boots."
        ),
        "dna": CharacterDNA(
            name="Mara",
            age="29",
            gender_presentation="adult woman",
            frame="female",
            height_cm=171,
            ancestry_complexion="warm rich brown skin with subtle natural tonal variation",
            build="athletic, sturdy natural proportions with defined shoulders and realistic soft tissue",
            face_structure="heart-shaped face, wide defined cheekbones, subtle natural left-right asymmetry",
            eyes="intense amber-brown eyes, strong natural arched dark brows, lifelike wet corneas",
            nose_lips="broad rounded nose with slight upturn, full sculpted lips gently closed in calm neutral expression",
            distinctive_marks="scattered small freckles across nose and cheeks, natural skin pores",
            hair_style="layered dark curly bob with a left side part, loose tousled curls sweeping to the jaw",
            hair_color="deep mahogany with fine copper-lit curls at the hairline",
            facial_hair="none",
            outfit="worn petrol teal technical flight suit with a vermilion red inner collar over a black base layer",
            footwear="scuffed dark charcoal utility boots",
            accessories="none",
        ).to_dict(),
        "looks": [
            {
                "name": "Signature Flight Suit",
                "hair_style": "layered dark curly bob with a left side part, dense tousled loose corkscrew curls sweeping to the jaw",
                "hair_color": "deep mahogany with fine sunlit copper curls at the hairline",
                "facial_hair": "none",
                "outfit": "worn petrol teal technical flight suit with a vermilion red inner collar over a black wetsuit",
                "footwear": "scuffed matte charcoal utility boots",
                "accessories": "none",
            },
            {
                "name": "Off-Duty Linen & Braids",
                "hair_style": "neat shoulder-length box braids pulled half-back away from both ears",
                "hair_color": "espresso black with warm bronze highlights",
                "facial_hair": "none",
                "outfit": "relaxed sand-coloured heavy linen chore jacket over a ribbed ivory tank and tailored olive cargo trousers",
                "footwear": "worn tan leather lace-up boots",
                "accessories": "thin brass wrist watch",
            },
        ],
    },
    "ren_inspired": {
        "label": "Template · Compact Immersion-Suit Diver (Ren-style)",
        "prompt": (
            "36-year-old Japanese woman, compact wiry swimmer's build, broad square face with high cheekbones and hooded almond "
            "amber eyes, light golden-olive skin with a small dark mole beneath her left eye, glossy blue-black hair pulled back "
            "in a low knot behind exposed ears. Wearing a worn signal vermilion immersion suit open over a dark navy ribbed collar."
        ),
        "dna": CharacterDNA(
            name="Kira",
            age="36",
            gender_presentation="adult Japanese woman",
            frame="female",
            height_cm=164,
            ancestry_complexion="light golden-olive sun-touched skin with wind-pink cheeks",
            build="compact, wiry athletic swimmer's build with lean shoulders and strong forearms",
            face_structure="broad compact square face, wide high cheekbones, flared jaw tapering to a gently recessed dimpled chin",
            eyes="long softly hooded almond eyes with epicanthic folds, warm dark amber irises, straight black brows",
            nose_lips="short nose with low bridge and softly modelled tip, crisp cupid's bow, restrained closed-mouth expression",
            distinctive_marks="small distinctive dark mole beneath left eye, natural pores",
            hair_style="glossy hair brushed back in a practical low knot behind both exposed ears",
            hair_color="blue-black",
            facial_hair="none",
            outfit="worn vivid signal vermilion immersion suit open over a dark navy ribbed collar with pale reflective piping",
            footwear="matte black neoprene deck boots",
            accessories="none",
        ).to_dict(),
        "looks": [],
    },
    "ivar_inspired": {
        "label": "Template · Weathered Older Mariner (Ivar-style)",
        "prompt": (
            "67-year-old weathered mariner, tall broad-shouldered sinewy build, long gaunt face with a strong broken Roman nose, "
            "pale grey-blue deep-set eyes, windburnt fair skin, deep forehead wrinkles, short healed scar on left cheek, "
            "coarse silver-grey 2mm stubble and receding swept-back silver hair. Wearing a worn ochre yellow deck jacket over a charcoal rib-knit sweater."
        ),
        "dna": CharacterDNA(
            name="Torsten",
            age="67",
            gender_presentation="older adult man",
            frame="male",
            height_cm=181,
            ancestry_complexion="windburnt fair weathered skin with broken capillaries and fine sun spots",
            build="tall, broad-shouldered sinewy weathered build with long forearms and working hands",
            face_structure="long rectangular gaunt face with broad craggy cheekbones and strong angular jaw",
            eyes="pale grey-blue deep-set eyes, thick greying salt-and-pepper eyebrows, pronounced crow's feet",
            nose_lips="strong broken Roman nose, thin weathered upper lip, firm neutral closed mouth",
            distinctive_marks="deep forehead wrinkles, short old diagonal healed scar high on left cheek",
            hair_style="receding and cropped windswept hair brushed back with tight short sides",
            hair_color="silver-grey with dark roots",
            facial_hair="coarse silver-grey 2mm stubble over jaw and chin",
            outfit="worn ochre yellow waterproof deck jacket unzipped at the raised collar over a charcoal rib-knit high-neck sweater",
            footwear="salt-stained dark brown leather work boots",
            accessories="none",
        ).to_dict(),
        "looks": [],
    },
}

"""Structured prompt compiler wiring Character DNA, Looks, Reference bindings, and proven 10-point rotation prompts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import casting_sheet, sheet_casting
from .models import (
    COVERAGE_MODES,
    POSE_PRESETS,
    VIEW_BY_ID,
    CharacterDNA,
    CharacterProject,
    LookPreset,
    default_studio_wear_phrase,
)

TOKEN_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")

AVAILABLE_TOKENS: list[dict[str, str]] = [
    {"token": "{{name}}", "label": "Name", "desc": "Character name"},
    {"token": "{{identity}}", "label": "Identity", "desc": "Age, presentation, height, complexion & build"},
    {"token": "{{face}}", "label": "Face", "desc": "Face structure, eyes, nose & lips"},
    {"token": "{{marks}}", "label": "Marks", "desc": "Freckles, moles, scars & skin texture"},
    {"token": "{{build}}", "label": "Build", "desc": "Body proportions & height"},
    {"token": "{{back_profile}}", "label": "Back & Glutes", "desc": "Posterior silhouette, back contour, and glute shape"},
    {"token": "{{hair}}", "label": "Hair", "desc": "Active hairstyle, hair colour & facial hair"},
    {"token": "{{outfit}}", "label": "Outfit", "desc": "Active wardrobe, footwear & accessories"},
    {"token": "{{pose}}", "label": "Pose", "desc": "Selected pose preset"},
    {"token": "{{camera_angle}}", "label": "Camera Angle", "desc": "Exact view angle instruction (for 10-pt rotation)"},
    {"token": "{{lighting}}", "label": "Lighting", "desc": "Studio lighting setup"},
    {"token": "{{background}}", "label": "Background", "desc": "Studio backdrop"},
    {"token": "{{style}}", "label": "Art Style", "desc": "Photographic / art direction"},
]


@dataclass(frozen=True)
class ReferenceBinding:
    role: str  # pose_guide | anchor_front | anchor_back | anchor_west | anchor_east | face | body | outfit | hair | style
    label: str
    path: str


@dataclass(frozen=True)
class CompiledPrompt:
    positive: str
    negative: str
    provider_style: str  # minimax_h3 | nano_banana | generic
    variables: dict[str, str]
    reference_bindings: list[dict[str, str]]
    warnings: list[str]


def effective_dna_with_look(dna: CharacterDNA, look: LookPreset | None) -> CharacterDNA:
    if look is None:
        return dna
    d = dna.to_dict()
    d["hair_style"] = look.hair_style
    d["hair_color"] = look.hair_color
    d["facial_hair"] = look.facial_hair
    d["outfit"] = look.outfit
    d["footwear"] = look.footwear
    d["accessories"] = look.accessories
    return CharacterDNA.from_dict(d)


def build_variable_map(
    dna: CharacterDNA,
    *,
    pose_preset: str = "makehuman_forward_w",
    view_id: str = "front",
    coverage_mode: str = "clothed_turnaround",
    look: LookPreset | None = None,
) -> dict[str, str]:
    eff = effective_dna_with_look(dna, look)
    pose_info = POSE_PRESETS.get(pose_preset, POSE_PRESETS["makehuman_forward_w"])
    view_spec = VIEW_BY_ID.get(view_id, VIEW_BY_ID["front"])
    cov_info = COVERAGE_MODES.get(coverage_mode, COVERAGE_MODES["feathered_blue_pigment"])

    hair_parts = [p.strip() for p in (eff.hair_color, eff.hair_style) if p and p.strip().lower() != "none"]
    if eff.facial_hair and eff.facial_hair.strip().lower() != "none":
        hair_parts.append(f"with {eff.facial_hair.strip()}")
    hair_phrase = " ".join(hair_parts)

    outfit_parts = [p.strip() for p in (eff.outfit, eff.footwear) if p and p.strip().lower() != "none"]
    if eff.accessories and eff.accessories.strip().lower() not in ("none", "none, no jewelry or glasses"):
        outfit_parts.append(eff.accessories.strip())
    outfit_phrase = ", ".join(outfit_parts)

    id_parts: list[str] = []
    if eff.age.strip() and eff.gender_presentation.strip():
        id_parts.append(f"fictional {eff.age.strip()}-year-old {eff.gender_presentation.strip()}")
    elif eff.gender_presentation.strip():
        id_parts.append(f"fictional {eff.gender_presentation.strip()}")
    elif eff.age.strip():
        id_parts.append(f"fictional {eff.age.strip()}-year-old adult")
    if eff.height_cm and (eff.build.strip() or id_parts):
        id_parts.append(f"{eff.height_cm} cm tall")
    if eff.ancestry_complexion.strip():
        id_parts.append(eff.ancestry_complexion.strip())
    if eff.build.strip():
        id_parts.append(eff.build.strip())
    identity = ", ".join(id_parts)

    face_parts = [p.strip() for p in (eff.face_structure, eff.eyes, eff.nose_lips) if p and p.strip()]
    face = "; ".join(face_parts)

    cov_phrase = (
        f"completely smooth bald hairless scalp with both ears fully visible, {default_studio_wear_phrase(eff.frame)}"
        if coverage_mode == "minimal_neutral_cover"
        else cov_info["prompt_phrase"]
    )
    return {
        "name": eff.name.strip(),
        "age": eff.age.strip(),
        "height": f"{eff.height_cm} cm" if eff.height_cm else "",
        "identity": identity,
        "face": face,
        "marks": eff.distinctive_marks.strip(),
        "build": ", ".join(p for p in (f"{eff.height_cm} cm tall" if eff.height_cm else "", eff.build.strip()) if p),
        "back_profile": eff.back_profile.strip(),
        "hair": hair_phrase,
        "outfit": outfit_phrase,
        "pose": pose_info["prompt_phrase"],
        "camera_angle": view_spec.nano_angle_brief,
        "coverage": cov_phrase,
        "lighting": eff.lighting.strip(),
        "background": eff.background.strip(),
        "style": eff.art_style.strip(),
    }


_NUDITY_RESTRICTED_PROVIDERS = frozenset({"nano_banana", "openai_imagegen"})


def _join_nonempty(*clauses: str, sep: str = " ") -> str:
    return sep.join(c.strip() for c in clauses if c and c.strip())


def interpolate_template(template: str, variables: dict[str, str]) -> str:
    def _repl(match: re.Match[str]) -> str:
        key = match.group(1)
        return variables.get(key, match.group(0))

    return TOKEN_RE.sub(_repl, template).strip()


_H3_POISON_RE = re.compile(
    r"\b(?:photo\s*-?\s*realistic|hyper\s*-?\s*realistic|3d\s+modelling\s+studio|true\s+skin\s+pores|natural\s+skin\s+pores|natural\s+pores)\b,?\s*",
    re.IGNORECASE,
)
_LEGACY_FLAT_LIGHTING_MARKERS = (
    "cross-polarized",
    "shadowless",
    "no rim light or cast shadows",
    "filling the opposite side",
    "from slightly in front of the camera",
    "softboxes",
    "clamshell bounce reflector",
)
_LEGACY_PURE_WHITE_BG_MARKERS = (
    "#ffffff",
    "no floor line",
    "short soft floor contact shadow",
    "plain off-white seamless",
    "cyclorama backdrop",
)


_H3_ABOVE_EYE_RE = re.compile(
    r",?\s*(?:calm\s+)?[\w-]+\s+eyes(?:\s+with\s+(?:lifelike\s+)?wet\s+corneas)?(?:\s+and)?|"
    r"\b(?:with\s+)?(?:lifelike\s+)?wet\s+corneas\b|\bdirect\s+eye\s+contact\b|\blooking\s+straight\s+at\s+(?:the\s+)?camera\b",
    re.IGNORECASE,
)
_H3_REAR_FACE_RE = re.compile(
    r",?\s*(?:and\s+)?(?:small\s+scattered\s+)?freckles[^.,;]*|,?\s*heart-shaped\s+face[^.,;]*|"
    r",?\s*(?:calm\s+)?[\w-]+\s+eyes[^.,;]*|,?\s*broad\s+rounded\s+nose[^.,;]*|"
    r",?\s*full\s+sculpted\s+lips[^.,;]*|\bboth\s+sides\s+of\s+the\s+face,?\s*|\bcollarbones\b,?\s*|\bbust\b,?\s*",
    re.IGNORECASE,
)


def _clean_h3_text(text: str, *, view_id: str = "front") -> str:
    cleaned = _H3_POISON_RE.sub("", text or "")
    if view_id == "above":
        cleaned = _H3_ABOVE_EYE_RE.sub("", cleaned)
    elif view_id in ("back", "back_west", "back_east"):
        cleaned = _H3_REAR_FACE_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\band\s*,", ",", cleaned)
    cleaned = re.sub(r"[ \t]+([,.;])", r"\1", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = re.sub(r"\.\s*;", ";", cleaned)
    cleaned = re.sub(r";\s*\.", ".", cleaned)
    cleaned = re.sub(r",\s*,+", ", ", cleaned)
    return cleaned.strip(" ,;.")


_REAR_VIEWS = frozenset({"back", "back_west", "back_east"})
_SIDE_OR_REAR_VIEWS = frozenset({"west", "east", "front_west", "front_east", "back_west", "back_east", "back"})


def scope_dna_traits(
    eff_dna: CharacterDNA,
    *,
    view_id: str = "front",
    layer: str | None = None,
    coverage_mode: str | None = None,
) -> dict[str, Any]:
    """Evaluate each structured CharacterDNA trait against target (view_id × layer) instead of flattening blindly."""
    eff_layer = layer
    if not eff_layer and coverage_mode:
        if coverage_mode == "minimal_neutral_cover":
            eff_layer = "studio_grey"
        elif coverage_mode in ("unobstructed_anatomy", "feathered_blue_pigment"):
            eff_layer = "bald_sculpt"

    def _clean_val(raw: str) -> str:
        return _H3_POISON_RE.sub("", (raw or "")).strip(" ,;.")

    age = _clean_val(eff_dna.age)
    gp = _clean_val(eff_dna.gender_presentation)
    id_bits: list[str] = []
    if age and gp:
        id_bits.append(f"a {age}-year-old {gp}")
    elif gp:
        id_bits.append(f"a {gp}")
    elif age:
        id_bits.append(f"a {age}-year-old adult")
    if eff_dna.height_cm and (eff_dna.build.strip() or gp or age):
        id_bits.append(f"{eff_dna.height_cm} cm tall")

    hair_bits = [p for p in (_clean_val(eff_dna.hair_color), _clean_val(eff_dna.hair_style)) if p and p.lower() != "none"]
    hair_val = (" ".join(hair_bits) + " hair") if hair_bits else ""
    if eff_dna.facial_hair.strip() and eff_dna.facial_hair.strip().lower() != "none":
        fh = _clean_val(eff_dna.facial_hair)
        hair_val = f"{hair_val}, {fh}".strip(", ") if hair_val else fh

    outfit_bits = [p for p in (_clean_val(eff_dna.outfit), _clean_val(eff_dna.footwear)) if p and p.lower() != "none"]
    if eff_dna.accessories.strip() and eff_dna.accessories.strip().lower() not in ("none", "none, no jewelry or glasses"):
        outfit_bits.append(_clean_val(eff_dna.accessories))
    outfit_val = ", ".join(outfit_bits)

    blocks = [
        ("identity", "Identity & Stature", ", ".join(id_bits), True, ""),
        ("ancestry_complexion", "Complexion", _clean_val(eff_dna.ancestry_complexion), True, ""),
        ("build", "Build", _clean_val(eff_dna.build), True, ""),
        (
            "face_structure",
            "Face",
            _clean_val(eff_dna.face_structure),
            view_id not in _REAR_VIEWS,
            "rear view — face turned away",
        ),
        (
            "eyes",
            "Eyes & Brows",
            _clean_val(eff_dna.eyes),
            view_id not in _REAR_VIEWS and view_id != "above",
            "rear/overhead view — eyes not facing lens",
        ),
        (
            "nose_lips",
            "Nose & Lips",
            _clean_val(eff_dna.nose_lips),
            view_id not in _REAR_VIEWS,
            "rear view — face turned away",
        ),
        ("distinctive_marks", "Marks", _clean_val(eff_dna.distinctive_marks), True, ""),
        (
            "back_profile",
            "Back & Profile",
            _clean_val(eff_dna.back_profile),
            view_id in _SIDE_OR_REAR_VIEWS,
            "front/pitch view — side & rear silhouette hidden",
        ),
        (
            "hair",
            "Hair",
            hair_val,
            eff_layer != "bald_sculpt",
            "bald sculpt layer — scalp hair removed",
        ),
        (
            "outfit",
            "Wardrobe",
            outfit_val,
            (not eff_layer) or eff_layer == "clothed",
            f"{(eff_layer or 'anatomical').replace('_', ' ')} layer replaces wardrobe",
        ),
    ]

    included: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    filled_count = 0
    for key, label, val, is_inc, reason in blocks:
        if not val:
            continue
        filled_count += 1
        if is_inc:
            included.append({"key": key, "label": label, "value": val})
        else:
            excluded.append({"key": key, "label": label, "value": val, "reason": reason})

    prose_parts = [item["value"] for item in included if item["key"] != "outfit"]
    if not prose_parts and filled_count == 0:
        prose_parts = ["an adult subject"]
    return {
        "included": included,
        "excluded": excluded,
        "has_structured_traits": filled_count > 0,
        "prose": _clean_h3_text(", ".join(prose_parts), view_id=view_id),
    }


def _matches_default_front_trait_assembly(user_prompt: str, eff_dna: CharacterDNA) -> bool:
    """Detect whether custom_positive is simply the unaltered front-view Trait Recipe assembly."""
    up = (user_prompt or "").strip(" ,;.").lower()
    if not up:
        return True
    front_scoped = scope_dna_traits(eff_dna, view_id="front", layer=None)
    if not front_scoped["has_structured_traits"]:
        return False
    # Compare normalized alphanumeric tokens so minor formatting ("a 26-year-old" vs "26-year-old") still matches
    norm = lambda s: re.sub(r"\b(?:a|an)\b|\W+", "", s.lower())
    front_with_outfit = ", ".join(item["value"] for item in front_scoped["included"])
    return norm(up) in {norm(front_scoped["prose"]), norm(front_with_outfit)}


def _h3_natural_subject_prose(
    user_prompt: str,
    eff_dna: CharacterDNA,
    *,
    view_id: str = "front",
    layer: str | None = None,
    coverage_mode: str | None = None,
    all_sides: bool = False,
) -> str:
    """Turn freeform prompt and/or angle-and-layer-scoped DNA fields into natural photographic prose."""
    scoped = scope_dna_traits(eff_dna, view_id=view_id, layer=layer, coverage_mode=coverage_mode)
    if _matches_default_front_trait_assembly(user_prompt, eff_dna) and scoped["has_structured_traits"]:
        back = _clean_h3_text(eff_dna.back_profile, view_id=view_id).strip(" ,;.") if all_sides else ""
        return ", ".join(p for p in (scoped["prose"], back) if p)

    up = _clean_h3_text(user_prompt, view_id=view_id).strip(" ,;.")
    if layer == "bald_sculpt" and up:
        up = re.sub(
            r"(?:^|[,.]\s*)[^,.]*\b(?:hair|haircut|bob|braids?|ponytail|bangs|fringe|curls?|wavy locks)\b[^,.]*",
            "",
            up,
            flags=re.I,
        ).strip(" ,;.")
    if (all_sides or view_id in _SIDE_OR_REAR_VIEWS) and eff_dna.back_profile.strip():
        bp = _clean_h3_text(eff_dna.back_profile, view_id=view_id).strip(" ,;.")
        if bp and bp.lower() not in up.lower():
            up = f"{up}, {bp}".strip(" ,;.") if up else bp
    if up:
        return up
    return scoped["prose"]


def _h3_casting_optics_and_lighting(eff_dna: CharacterDNA, *, framing: str, style_preset: str = "photoreal") -> str:
    """Natural photographic optics and window/bounce light for text-to-image Explore & Confirm (prevents plastic CGI)."""
    if style_preset == "cinematic_photo":
        if framing == "portrait":
            return (
                "Candid unretouched 35 mm colour portrait shot at eye level on an 85 mm lens at f/2.8 in soft overcast "
                "daylight, subtle catchlights in the eyes, real uneven skin tone and fine natural stray hairs, soft "
                "natural background bokeh, organic film-like tonal roll-off, no makeup or airbrushing, no lettering."
            )
        return (
            "Candid unretouched full-length 35 mm colour photograph shot at waist level on a 50 mm lens at f/4 in soft "
            "overcast daylight, natural skin warmth and subtle imperfections, real woven fabric texture, soft ground "
            "contact shadows, natural uncluttered light-grey studio wall behind the subject, no retouching, no lettering."
        )
    if framing == "portrait":
        return (
            "Shot on a medium-format camera at eye height with a 105 mm portrait lens at f/5.6, sharp focus across "
            "eyes, lashes, and cheeks. Soft diffused natural daylight from a large studio window slightly off-axis "
            "with gentle white bounce fill on the opposite cheek and under the chin; lifelike wet catchlights in the "
            "eyes, subtle natural sheen along the nose bridge, matte cheeks with real uneven subcutaneous warmth and "
            "natural fine stray hairs, bare unretouched skin, no makeup or smoothing. Softly lit off-white seamless "
            "studio backdrop behind the shoulders, no lettering."
        )
    return (
        "Shot on a medium-format camera at waist height several metres away with an 85 mm lens at f/5.6, sharp focus "
        "from crown to bare feet with clean margins all around. Soft diffused natural daylight from a large studio "
        "window with gentle white wall bounce filling the opposite side and beneath the chin; subtle natural skin "
        "sheen along the nose bridge and collarbones, matte cheeks and limbs with real uneven skin warmth, authentic "
        "woven cloth texture, natural stray hairs, bare unretouched skin, no smoothing or added sharpening. Standing "
        "on a softly lit neutral off-white seamless studio paper sweep with gentle soft contact shadows under the bare "
        "feet, no lettering."
    )


def _h3_optics_and_lighting(eff_dna: CharacterDNA, *, framing: str, view_id: str = "front", even: bool = False) -> str:
    """Build natural camera optics and light-response clauses proven to avoid plastic CGI skin in H3. `even`: the light and the ground of a casting picture for the sheets."""
    custom_light = eff_dna.lighting.strip()
    is_legacy_light = (not custom_light) or any(m in custom_light.lower() for m in _LEGACY_FLAT_LIGHTING_MARKERS)
    custom_bg = eff_dna.background.strip()
    is_legacy_bg = (not custom_bg) or any(m in custom_bg.lower() for m in _LEGACY_PURE_WHITE_BG_MARKERS)

    if framing == "portrait":
        optics = "Camera level at eye height, 105 mm lens at f/5.6, sharp focus across eyes, lids, and cheeks."
        contact = (
            "Empty uninterrupted uniformly bright pure white background behind the shoulders with identical exposure from left edge to right edge"
            if is_legacy_bg
            else _clean_h3_text(custom_bg)
        )
    elif view_id == "above":
        optics = (
            "Camera elevated high above the subject several metres away, tilted steeply downward 28 degrees, "
            "85 mm lens at f/8, sharp focus from crown to soles with clear margins around head, fingers, and feet."
        )
        contact = (
            "Empty uninterrupted uniformly bright pure white seamless background behind and beneath the figure with identical exposure across all four corners and only the faintest soft contact occlusion right under the soles"
            if is_legacy_bg
            else _clean_h3_text(custom_bg)
        )
    elif view_id == "below":
        optics = (
            "Camera positioned low looking steeply upward 22 degrees from beneath foot level toward the upright figure "
            "standing flat on an invisible horizontal plane suspended in an empty white void; BOTH flat bare soles "
            "(heels, arches, balls of feet, and relaxed uncurled toes lying flat in one horizontal plane with relaxed "
            "90-degree standing ankles) AND the full underside of her chin, submental jawline, and nostrils are clearly "
            "visible; 85 mm lens at f/8, sharp focus from soles to crown with clear margins."
        )
        contact = (
            "Empty uninterrupted uniformly bright pure white seamless void from top edge to bottom edge and left to right"
            if is_legacy_bg
            else _clean_h3_text(custom_bg)
        )
    else:
        optics = (
            "Camera level at waist height several metres away, 85 mm lens at f/8, sharp focus from crown to soles "
            "with clear margins around head, fingers, and feet."
        )
        contact = (
            "Standing on a clean plain bright off-white seamless studio paper sweep curving smoothly up behind the figure with uniform edge-to-edge exposure, zero visible studio gear or window frames, and short soft natural contact shadows directly under the bare feet"
            if is_legacy_bg
            else _clean_h3_text(custom_bg)
        )

    if even:
        lighting = sheet_casting.glow(eff_dna.frame, view_id)
        if view_id not in ("above", "below"):  # those two have a plain white ground of their own
            contact = sheet_casting.GROUND.split(", no lettering")[0]
    elif is_legacy_light:
        if view_id in ("back", "back_west", "back_east"):
            lighting = (
                "Soft diffused neutral studio daylight from large off-camera scrims with balanced white-wall bounce "
                "filling left, right, and overhead equally across the back of the head, neck, shoulder blades, spine, "
                "flanks, and legs; real uneven subcutaneous skin warmth and natural unretouched human skin texture, "
                "no airbrushing or smoothing."
            )
        else:
            lighting = (
                "Soft diffused neutral studio daylight from large off-camera scrims with balanced white-wall bounce "
                "filling both sides and beneath the chin; lifelike wet catchlights in the eyes, subtle natural skin "
                "sheen along the nose bridge and collarbones, matte cheeks and limbs with real uneven subcutaneous "
                "skin warmth and natural micro-tone, bare unretouched human skin, no airbrushing or smoothing."
            )
    else:
        lighting = f"{_clean_h3_text(custom_light, view_id=view_id)}. Bare unretouched skin, neutral colour, no smoothing or added sharpening."

    return f"{optics}\n{lighting}\n{contact}. The photograph has no lettering."


def _format_ref_bindings_h3(bindings: list[ReferenceBinding], view_id: str, dna: CharacterDNA) -> str:
    """MiniMax H3 role-explicit <Picture N> / <Subject N> prompt header (edit-en.txt ownership order)."""
    lines: list[str] = []
    view_spec = VIEW_BY_ID.get(view_id, VIEW_BY_ID["front"])
    subject_introduced = False
    is_non_front = view_id != "front"

    for idx, ref in enumerate(bindings, 1):
        pic = f"<Picture {idx}>"
        if ref.role == "pose_guide":
            if "stick" in Path(ref.path).name.lower():
                lines.append(
                    f"{pic} is <Subject 2> (thin color-coded joint-line skeleton diagram, camera angle and limb-angle guide only): "
                    f"match its exact camera azimuth/elevation, standing frame margins, open-A arm abduction, and splayed five-finger hands "
                    f"({view_spec.h3_angle_brief}); render <Subject 1>'s real human body, true body mass, and natural bare skin with zero drawn lines."
                )
            elif view_id == "above":
                lines.append(
                    f"{pic} is <Subject 2> (pose and camera guide only): match its exact high-angle 28-degree downward "
                    f"camera elevation, level head posture, downcast eye line, body height, raised bent-elbow arms, "
                    f"open five-finger hands, standing feet, and frame margins; replace its grey dummy surface completely."
                )
            else:
                lines.append(
                    f"{pic} is <Subject 2> (pose and camera guide only): match its {view_spec.h3_angle_brief}; "
                    f"exclude its grey surface, shading, face, and generic dummy build."
                )
        elif ref.role == "face":
            age_note = f", age {dna.age.strip()}" if dna.age.strip() else ""
            gaze_excl = ", head angle, and direct eye contact with the camera" if is_non_front else ", head tilt, and background"
            if not subject_introduced:
                lines.append(
                    f"The person in {pic} is <Subject 1> (partially preserved: keep exact facial identity, skull proportions"
                    f"{age_note}, iris colour, complexion, and subtle left-right asymmetry while adapting pose and camera angle). "
                    f"Exclude the lighting{gaze_excl} and background of {pic}."
                )
                subject_introduced = True
            else:
                lines.append(
                    f"{pic} is a close-up of <Subject 1>'s face: preserve exact eye shape, iris colour, lip contour, "
                    f"subtle left-right asymmetry, and natural skin marks; exclude its lighting{gaze_excl} and background."
                )
        elif ref.role.startswith("anchor_"):
            angle_name = ref.role.replace("anchor_", "").replace("_", " ")
            if not subject_introduced:
                if view_id == "front" and angle_name == "front":
                    motion_clause = "while preserving the exact front camera framing, upright stance, and proportions"
                else:
                    motion_clause = "while rotating the camera"
                lines.append(
                    f"The person in {pic} is <Subject 1>, seen from the {angle_name} view (partially preserved: keep exact "
                    f"facial identity, full-body proportions, complexion, and natural skin variation {motion_clause})."
                )
                subject_introduced = True
            else:
                lines.append(
                    f"{pic} shows the same <Subject 1> from the {angle_name} view in the exact same frozen standing pose — "
                    f"position the target camera halfway (45 degrees) between <Picture 1> and {pic}."
                )
        elif ref.role == "body":
            lines.append(f"{pic} supplies the body proportions and build for <Subject 1>.")
        elif ref.role == "outfit":
            lines.append(f"{pic} supplies the clothing design, fabric texture, and silhouette for <Subject 1>.")
        elif ref.role == "hair":
            lines.append(f"{pic} supplies the hairstyle, volume, and hair colour for <Subject 1>.")
        elif ref.role == "style":
            lines.append(f"{pic} guides the photographic lighting and surface realism.")

    return "\n".join(lines)


def _format_ref_bindings_nano(bindings: list[ReferenceBinding]) -> str:
    """Nano Banana Image 1..N conditioning instructions."""
    if not bindings:
        return ""
    lines: list[str] = []
    for idx, ref in enumerate(bindings, 1):
        img = f"Image {idx}"
        if ref.role == "pose_guide":
            lines.append(
                f"Align exact body rotation, head direction (zero extra neck turn), limb/hand positions, and vertical scale "
                f"to the pose guide in {img}. Do NOT draw any grey mannequin, stick lines, or arrows in the output."
            )
        elif ref.role == "face":
            lines.append(f"Preserve the exact facial identity, eyes, nose, lips, and natural marks from {img}.")
        elif ref.role.startswith("anchor_"):
            angle_name = ref.role.replace("anchor_", "").replace("_", " ")
            lines.append(
                f"Match the EXACT SAME person from {img} ({angle_name} view) — identical face, build, proportions, skin tone, and markings."
            )
        elif ref.role == "body":
            lines.append(f"Match the overall body proportions and silhouette from {img}.")
        elif ref.role == "outfit":
            lines.append(f"Dress the character in the garment style and details shown in {img}.")
        elif ref.role == "hair":
            lines.append(f"Match the hairstyle and hair colour shown in {img}.")
        elif ref.role == "style":
            lines.append(f"Match the photographic finish and realism shown in {img}.")
    return "\n".join(lines)


def compile_prompt(
    project: CharacterProject,
    *,
    stage: str = "explore",
    framing: str = "full_body",
    view_id: str = "front",
    provider_id: str | None = None,
    look_id: str | None = None,
    pose_preset: str | None = None,
    coverage_mode: str | None = None,
    layer: str | None = None,
    custom_positive: str | None = None,
    custom_negative: str | None = None,
    retry_note: str = "",
    reference_bindings: list[ReferenceBinding] | None = None,
    supports_native_negative: bool = False,
    include_studio_wear: bool | None = None,
    style_preset: str | None = None,
) -> CompiledPrompt:
    """Compile a prompt-first instruction tailored for the stage, view, and target provider.

    Works seamlessly from a completely blank slate (just a user-written prompt) AND weaves in
    any optional persistent Character Variables or active Look overrides automatically.
    """
    provider = provider_id or project.active_provider
    five = framing == casting_sheet.FRAMING and view_id == "front" and stage in ("explore", "confirm")  # a picture with five photographs: every side of the character shows
    if five:
        style_preset = sheet_casting.PRESET
    pose = pose_preset or ("portrait_bust" if framing == "portrait" else project.active_pose)
    cov = coverage_mode or (project.active_coverage if stage == "turnaround" else "clothed_turnaround")
    warnings: list[str] = []
    effective_cov = cov
    # Cobalt-blue pigment is strictly an automatic best-effort stand-in when a hosted model restricts nudity.
    if stage == "turnaround" and cov == "unobstructed_anatomy" and provider in _NUDITY_RESTRICTED_PROVIDERS:
        effective_cov = "feathered_blue_pigment"
        warnings.append(
            f"Auto-using zero-thickness cobalt pigment stand-in because {provider} restricts unobstructed anatomy."
        )
    # Only apply a Look automatically during Wardrobe or Clothed Turnaround (never hijacking blank-slate Concept!)
    use_look = None
    if stage == "wardrobe" or (stage == "turnaround" and effective_cov == "clothed_turnaround"):
        use_look = next((lk for lk in project.looks if lk.id == (look_id or project.active_look_id)), None)
    eff_dna = effective_dna_with_look(project.dna, use_look)
    variables = build_variable_map(
        project.dna,
        pose_preset=pose,
        view_id=view_id,
        coverage_mode=effective_cov,
        look=use_look,
    )
    view_spec = VIEW_BY_ID.get(view_id, VIEW_BY_ID["front"])
    bindings = list(reference_bindings or [])

    is_h3 = provider == "minimax_h3"
    provider_style = "minimax_h3" if is_h3 else ("nano_banana" if provider == "nano_banana" else "generic")
    negative = (custom_negative if custom_negative is not None else (project.negative_prompt or eff_dna.default_negative)).strip()

    view_override = project.view_prompt_overrides.get(view_id, "").strip() if stage == "turnaround" else ""
    raw_user_prompt = (custom_positive if custom_positive is not None else project.positive_template).strip()
    user_prompt = interpolate_template(raw_user_prompt, variables) if raw_user_prompt else ""

    # Assemble any non-empty optional persistent Character Variables (each on its own line for readability)
    var_clauses = _join_nonempty(
        f"Identity: {variables['identity']}." if variables["identity"] else "",
        f"Face: {variables['face']}." if variables["face"] else "",
        f"Distinctive marks: {variables['marks']}." if variables["marks"] else "",
        sep="\n",
    )
    studio_clauses = _join_nonempty(
        f"{variables['style']}." if variables["style"] else "",
        f"{variables['lighting']}." if variables["lighting"] else "",
        f"{variables['background']}." if variables["background"] else "",
        sep="\n",
    )

    if stage == "turnaround":
        is_hairless_sculpt = cov != "clothed_turnaround"
        if view_override:
            body_text = interpolate_template(view_override, variables)
        else:
            # Carry the user's landed Concept prompt forward into all 10 angles!
            character_brief = _join_nonempty(
                f"Character brief (preserve this person's face, age, complexion, and build): {user_prompt}" if user_prompt else "",
                var_clauses,
            )
            appearance_clause = (
                f"Sculpt prep appearance (override any hair or clothing from the brief): {variables['coverage']}."
                if is_hairless_sculpt
                else _join_nonempty(
                    f"Hair: {variables['hair']}." if variables["hair"] else "",
                    f"Wardrobe: {variables['outfit']}." if variables["outfit"] else "",
                )
            )

            if is_h3:
                header = _format_ref_bindings_h3(bindings, view_id, eff_dna)
                subject_ref = "<Subject 1>" if any(b.role != "pose_guide" for b in bindings) else "one adult"
                bracket_note = ""
                if len(view_spec.brackets) == 2 and any(b.role.startswith("anchor_") for b in bindings):
                    bracket_note = (
                        f" Take the camera exactly halfway between the two anchor angles ({view_spec.brackets[0]} and {view_spec.brackets[1]})."
                    )
                # Route traits cleanly by (view_id × layer) instead of dumping frontal traits onto rear/bald shots
                target_layer = layer or ("bald_sculpt" if is_hairless_sculpt else "clothed")
                h3_character_brief = _h3_natural_subject_prose(
                    user_prompt,
                    eff_dna,
                    view_id=view_id,
                    layer=target_layer,
                    coverage_mode=effective_cov,
                )
                if h3_character_brief and h3_character_brief[-1] not in ".!?":
                    h3_character_brief += "."
                is_strict_profile = view_id in ("west", "east")
                open_eyes_note = (
                    " Both eyes are open with visible irises, pupils, whites, and natural lid folds."
                    if is_hairless_sculpt and view_spec.needs_face_ref and view_id not in ("above", "below", "west", "east")
                    else ""
                )
                cov_text = re.sub(r"\s*for 3D sculpting reference", "", variables["coverage"], flags=re.I)
                angle_brief_h3 = re.sub(r"\bexact orthographic\b", "straight-on full-length", view_spec.h3_angle_brief, flags=re.I)
                if is_hairless_sculpt and is_strict_profile:
                    near_side = "left" if view_id == "west" else "right"
                    far_side = "right" if view_id == "west" else "left"
                    cov_text = re.sub(r"\bwith both ears visible\b", f"with the {near_side} ear bare and clearly visible", cov_text, flags=re.I)
                    open_eyes_note = (
                        f" STRICT 90-DEGREE PURE {near_side.upper()} SIDE PROFILE facing directly {near_side}: "
                        f"only the {near_side} eye, {near_side} ear, {near_side} profile of the nose, {near_side} shoulder, "
                        f"and {near_side} leg are visible; the far {far_side} eye and {far_side} ear are completely hidden behind the nearer profile."
                    )
                h3_appearance = (
                    f"{cov_text}.{open_eyes_note}"
                    if is_hairless_sculpt
                    else _join_nonempty(
                        f"Hair: {variables['hair']}." if variables["hair"] else "",
                        f"Wardrobe: {variables['outfit']}." if variables["outfit"] else "",
                    )
                )
                if view_id == "above":
                    # Image-space downcast-eye wording is already in above's h3_angle_brief; avoid "straight forward"
                    # here because Qwen3-VL/H3 interprets that phrase as eye contact with an overhead camera.
                    frozen_orbit_note = ""
                elif view_id in ("back", "back_west", "back_east"):
                    # Rear views must never mention "facing straight forward" or frontal facial features.
                    frozen_orbit_note = (
                        " The camera is positioned behind the stationary figure in empty studio space so the back of "
                        "her bald skull, rear shoulders, shoulder blades, spine, back, buttocks, and heels face the lens."
                    )
                elif view_id in ("front_west", "front_east"):
                    dir_side = "left" if view_id == "front_west" else "right"
                    far_side = "right" if view_id == "front_west" else "left"
                    frozen_orbit_note = (
                        f" Three-quarter front-{dir_side} angle turned 45 degrees toward the {dir_side} edge of the frame: "
                        f"her head, nose, chest, hips, and toes all point diagonally 45 degrees toward the {dir_side} side of the photograph, "
                        f"with her {dir_side} ear clearly visible and her {far_side} ear hidden behind her head."
                    )
                elif view_id != "front":
                    frozen_orbit_note = (
                        " The subject stands completely still like a frozen statue in empty studio space while only the "
                        "camera moves on a rig around her; her torso, neck, head, and level horizontal gaze stay rigidly fixed "
                        "facing straight forward along her chest axis."
                    )
                else:
                    frozen_orbit_note = ""
                rear_profile_note = ""
                if (
                    view_id in ("front_west", "front_east", "back", "west", "east", "back_west", "back_east")
                    and getattr(eff_dna, "back_profile", "").strip()
                    and eff_dna.back_profile.strip().lower() not in h3_character_brief.lower()
                ):
                    rear_profile_note = f" Back and profile anatomy: {_clean_h3_text(eff_dna.back_profile, view_id=view_id).strip(' .')}."
                body_text = _join_nonempty(
                    header,
                    f"The target image is a single unretouched full-length colour photograph of {subject_ref} "
                    f"matching the {angle_brief_h3}.{bracket_note}{frozen_orbit_note}",
                    h3_character_brief,
                    h3_appearance + rear_profile_note,
                    _h3_optics_and_lighting(eff_dna, framing="full_body", view_id=view_id),
                    sep="\n\n",
                )
            else:
                ref_header = _format_ref_bindings_nano(bindings)
                body_text = _join_nonempty(
                    "Photorealistic technical 3D modelling orthographic turntable photograph of ONE fictional adult.",
                    character_brief,
                    appearance_clause,
                    f"\n\nCamera angle: {view_spec.nano_angle_brief}",
                    f"\n\nPose: {variables['pose']}.",
                    f"\n{ref_header}" if ref_header else "",
                    f"\n\nCamera & studio: orthographic parallel-projection camera, {studio_clauses} "
                    "Single full-length figure only, crisp focus head to toe, no shadows on background, no text, no labels, no guides.",
                )
    elif stage == "wardrobe":
        # Anchor identity to Hero + Concept brief, swapping ONLY hair & outfit from the active Look!
        look_clause = _join_nonempty(
            f"Hair: {variables['hair']}." if variables["hair"] else "",
            f"Wardrobe: {variables['outfit']}." if variables["outfit"] else "",
        )
        frame_clause = (
            "Front-facing head and shoulders portrait, 105mm portrait lens, looking straight at camera, entire hairstyle in frame."
            if framing == "portrait"
            else f"Full-length head-to-toe colour photograph. Pose: {variables['pose']}."
        )
        if is_h3:
            subject_ref = "<Subject 1>" if any(b.role != "pose_guide" for b in bindings) else "one fictional adult"
            h3_base = _clean_h3_text(user_prompt) if user_prompt else _clean_h3_text(var_clauses)
            core = _join_nonempty(
                f"The target image is a single unretouched colour photograph of {subject_ref}. "
                "Keep facial identity, age, proportions, skin tone, and natural marks unchanged; change only hair and wardrobe.",
                h3_base,
                look_clause,
                frame_clause,
                _h3_optics_and_lighting(eff_dna, framing=framing),
                sep="\n\n",
            )
            ref_prefix = _format_ref_bindings_h3(bindings, view_id, eff_dna)
        else:
            core = _join_nonempty(
                "One fictional adult. Keep the exact same person's facial identity, age, proportions, skin tone, and marks locked; change ONLY the hair and wardrobe.",
                f"Base person: {user_prompt}" if user_prompt else "",
                var_clauses,
                look_clause,
                frame_clause,
                studio_clauses,
                sep="\n\n",
            )
            ref_prefix = _format_ref_bindings_nano(bindings)
        body_text = f"{ref_prefix}\n\n{core}".strip() if ref_prefix else core
    else:
        # Stages: explore | confirm — Prompt-first! Your prompt leads, optional Variables & studio framing support it.
        style_preset = style_preset or getattr(project, "style_preset", "photoreal") or "photoreal"
        for_sheets = style_preset == sheet_casting.PRESET
        use_grey_wear = project.default_studio_wear if include_studio_wear is None else bool(include_studio_wear)
        studio_garment_clause = ""
        if framing != "portrait":
            if coverage_mode == "unobstructed_anatomy":
                studio_garment_clause = (
                    "Bare unobstructed natural skin across the entire body with bare feet, zero clothing or jewelry."
                    if is_h3
                    else "Natural unobstructed anatomical skin across the entire body for 3D sculpting reference (no clothing, no underwear, no jewelry, bare feet)."
                )
            elif use_grey_wear and not variables["outfit"]:
                low_p = user_prompt.lower()
                has_explicit_wardrobe = any(
                    w in low_p
                    for w in ("wearing ", "dressed in ", "suit", "jacket", "shirt", "dress", "trousers", "jeans", "pants", "hoodie", "coat", "nude", "naked")
                )
                if not has_explicit_wardrobe:
                    studio_garment_clause = (
                        sheet_casting.wear(eff_dna.frame)
                        if for_sheets
                        else f"{default_studio_wear_phrase(eff_dna.frame).capitalize()}."
                        if is_h3
                        else f"Studio wardrobe: {default_studio_wear_phrase(eff_dna.frame)}."
                    )

        if is_h3:
            subject_prose = _h3_natural_subject_prose(
                user_prompt,
                eff_dna,
                view_id=view_id,
                layer=layer,
                coverage_mode=coverage_mode,
                all_sides=five,
            )
            has_ref_subject = any(b.role != "pose_guide" for b in bindings)
            kind = "photographs" if five else "photograph"
            subject_lead = (
                f"Unretouched colour studio casting {kind} of <Subject 1>, {subject_prose}."
                if has_ref_subject
                else f"Unretouched colour studio casting {kind} of {subject_prose}."
            )
            outfit_line = ""
            if layer == "bald_sculpt":
                outfit_line = (
                    "Completely smooth bald hairless scalp with both ears clearly visible, bare unobstructed natural skin "
                    "across the entire body with bare feet, zero clothing or jewelry."
                )
            elif variables["outfit"] and not user_prompt and (not layer or layer == "clothed"):
                outfit_line = f"Wearing {_clean_h3_text(variables['outfit'])}."
            elif studio_garment_clause:
                outfit_line = studio_garment_clause
            has_pose_guide = any(b.role == "pose_guide" for b in bindings)
            if five:
                pose_line = casting_sheet.layout(eff_dna.frame)
            elif framing == "portrait":
                pose_line = "Front-facing head-and-shoulders casting portrait, looking directly at the lens, head level and centered, calm natural expression."
            elif view_id != "front":
                angle_brief_h3 = re.sub(r"\bexact orthographic\b", "straight-on full-length", view_spec.h3_angle_brief, flags=re.I)
                pose_line = f"Full-length head-to-toe studio photograph matching the {angle_brief_h3}. Pose: {variables['pose']}."
            elif has_pose_guide:
                pose_line = f"Full-length head-to-toe photograph matching the standing stance in the pose guide: {variables['pose']}."
            else:
                pose_line = f"Full-length head-to-toe studio casting photograph, {variables['pose']}, head level, calm neutral expression."
            optics_clause = (
                casting_sheet.optics(eff_dna.frame)
                if five
                else _h3_optics_and_lighting(eff_dna, framing=framing, view_id=view_id, even=for_sheets)
                if view_id != "front"
                else sheet_casting.light(eff_dna.frame, framing)
                if for_sheets
                else _h3_casting_optics_and_lighting(eff_dna, framing=framing, style_preset=style_preset)
            )
            core = _join_nonempty(
                subject_lead,
                outfit_line,
                pose_line,
                optics_clause,
                sep="\n\n",
            )
            ref_prefix = _format_ref_bindings_h3(bindings, view_id, eff_dna)
        else:
            scoped_info = scope_dna_traits(eff_dna, view_id=view_id, layer=layer, coverage_mode=coverage_mode)
            angle_line = f"Camera angle: {view_spec.nano_angle_brief}" if view_id != "front" else ""
            frame_clause = (
                casting_sheet.layout(eff_dna.frame)
                if five
                else "Front-facing head and tops of shoulders casting portrait, 105mm portrait lens, looking straight at camera, head level and centered, calm neutral expression."
                if framing == "portrait"
                else _join_nonempty(
                    f"Full-length head-to-toe studio photograph, single figure with clean margin around head and feet. Pose: {variables['pose']}.",
                    angle_line,
                )
            )
            if _matches_default_front_trait_assembly(user_prompt, eff_dna) and scoped_info["has_structured_traits"]:
                lead_prompt = scoped_info["prose"]
                optional_traits = studio_garment_clause
            else:
                lead_prompt = _h3_natural_subject_prose(user_prompt, eff_dna, view_id=view_id, layer=layer, coverage_mode=coverage_mode) if (view_id != "front" or layer == "bald_sculpt") else (user_prompt if user_prompt else "One fictional adult character.")
                optional_traits = _join_nonempty(
                    var_clauses if view_id == "front" else "",
                    f"Hair: {variables['hair']}." if variables["hair"] and not user_prompt and layer != "bald_sculpt" else "",
                    f"Wardrobe: {variables['outfit']}." if variables["outfit"] and not user_prompt and (not layer or layer == "clothed") else "",
                    studio_garment_clause,
                    sep="\n",
                )
            if lead_prompt and lead_prompt[-1] not in ".!?":
                lead_prompt += "."
            core = _join_nonempty(
                lead_prompt,
                optional_traits,
                frame_clause,
                casting_sheet.optics(eff_dna.frame) if five else sheet_casting.light(eff_dna.frame, framing) if for_sheets and view_id == "front" else studio_clauses,
                sep="\n\n",
            )
            ref_prefix = _format_ref_bindings_nano(bindings)
        body_text = f"{ref_prefix}\n\n{core}".strip() if ref_prefix else core

    if retry_note.strip():
        body_text = f"{body_text}\n\nAdjustment: {retry_note.strip()}"

    if negative and not supports_native_negative:
        if is_h3:
            # MiniMax H3 runs at CFG=1.0 without negative conditioning; weaving negative words ("waxy CGI render")
            # into the positive prompt can activate those unwanted tokens.
            warnings.append(
                "MiniMax H3 runs at CFG=1.0 without a negative prompt — negative terms were omitted so they do not activate unwanted tokens."
            )
        else:
            body_text = f"{body_text}\n\nStrictly avoid: {negative}."
            warnings.append(
                f"Provider '{provider}' does not have a separate negative prompt field — exclusions were woven cleanly into the prompt."
            )

    return CompiledPrompt(
        positive=body_text,
        negative=negative if supports_native_negative else "",
        provider_style=provider_style,
        variables=variables,
        reference_bindings=[{"role": b.role, "label": b.label, "path": b.path} for b in bindings],
        warnings=warnings,
    )

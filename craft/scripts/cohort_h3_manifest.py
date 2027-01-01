"""12-Character Fair, Globally Diverse Showcase MiniMax H3 Cohort (9 Dev incl. Ciara + 3 Sealed Holdouts).

Designed to avoid racial stereotypes and balance body mass, age, and distinctive anatomical traits
fairly across 12 distinct global ancestries, while giving every character a dignified, charismatic,
memorable face and silhouette worthy of a AAA character showcase.

MiniMax H3 prompting rules followed strictly:
  - Positive-only natural human casting descriptions (zero negative clauses, zero CGI buzzwords).
  - Real hair + woven heather-grey cotton studio wear in Step 1 (`stage="explore"`) -> peel to
    `bald_sculpt` (`unobstructed_anatomy`) on clean plain off-white seamless studio paper.
  - High-variance body sizes & ages intentionally distributed fairly across backgrounds.

STRICT HOLDOUT PROTOCOL:
  The 3 characters marked `split="sealed_holdout"` MUST NEVER be visually inspected, rendered into
  visual plates, published to `/sculpt.html`, or used to tune any solver parameter or threshold.
  They are evaluated purely zero-shot via automated `audit_cli.py --gate-profile grind` JSON metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

LIGHTING_CANON = ""
BG_CANON = ""
ART_STYLE_CANON = ""


@dataclass(frozen=True)
class CohortCharacterSpec:
    slug: str
    name: str
    split: str  # "dev" | "sealed_holdout"
    base_seed: int
    frame: str  # "female" | "male"
    age: str
    height_cm: int
    gender_presentation: str
    ancestry_complexion: str
    build: str
    face_structure: str
    eyes: str
    nose_lips: str
    distinctive_marks: str
    diversity_tag: str
    hair_style: str = ""
    hair_color: str = ""
    pose_preset: str = "spiral_open_a"
    back_profile: str = ""

    def to_dna_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "frame": self.frame,
            "age": self.age,
            "height_cm": self.height_cm,
            "gender_presentation": self.gender_presentation,
            "ancestry_complexion": self.ancestry_complexion,
            "build": self.build,
            "back_profile": self.back_profile,
            "face_structure": self.face_structure,
            "eyes": self.eyes,
            "nose_lips": self.nose_lips,
            "distinctive_marks": self.distinctive_marks,
            "hair_style": self.hair_style,
            "hair_color": self.hair_color,
            "facial_hair": "",
            "outfit": "",
            "footwear": "",
            "accessories": "",
            "art_style": ART_STYLE_CANON,
            "lighting": LIGHTING_CANON,
            "background": BG_CANON,
            "default_negative": "",
        }


COHORT_11: tuple[CohortCharacterSpec, ...] = (
    # ==================== 9 DEV CHARACTERS (Ciara retained + 8 globally diverse showcase) ====================
    CohortCharacterSpec(
        slug="ciara",
        name="Ciara",
        split="dev",
        base_seed=932599840,
        frame="female",
        age="22",
        height_cm=175,
        gender_presentation="naturally beautiful woman",
        ancestry_complexion="pale Irish fair skin with subtle natural pink undertones",
        build="tall athletic hourglass build, cinched small waist, full natural breasts, strong athletic legs and thighs",
        back_profile="athletic hourglass back with defined lower-back arch, visibly fuller, rounder, prominently projecting sculpted athletic glutes and full rounded hamstrings",
        face_structure="approachable heart-shaped face, gently defined jawline, softly pointed chin",
        eyes="clear green eyes with natural lid folds",
        nose_lips="straight petite nose, full cupid's bow lips",
        distinctive_marks="light natural scattered freckles across face, shoulders, and arms",
        diversity_tag="F / 22 / 175cm / athletic hourglass / Irish [RETAINED]",
        pose_preset="makehuman_forward_w",
    ),
    CohortCharacterSpec(
        slug="zuri",
        name="Zuri",
        split="dev",
        base_seed=520100300,
        frame="female",
        age="28",
        height_cm=181,
        gender_presentation="tall graceful poised 28-year-old Somali architect and contemporary dancer",
        ancestry_complexion=(
            "deep warm mahogany East African human skin with organic irregular asymmetric pale pinkish-ivory vitiligo "
            "patches—an off-center patch along the left corner of her mouth and jawline, uneven patches on the neck and "
            "right collarbone, and irregular mottled patches across her forearms, wrists, backs of hands, knees, and shins "
            "with natural dermatological borders"
        ),
        build=(
            "tall statuesque slender narrow-boned dancer build, long graceful neck, delicate visible collarbones, "
            "lean waist, straight balanced hips, long slender arms and toned runner legs, expressive slender hands and feet"
        ),
        back_profile="slender athletic dancer back with graceful visible shoulder blades, clean straight spine contour, and taut subtly sculpted glutes",
        face_structure="striking high cheekbones, long oval face, refined calm jawline, poised slender neck",
        eyes="calm intelligent dark brown almond eyes with natural subtle left-right lid asymmetry",
        nose_lips="narrow straight natural nose, full balanced sculptural lips",
        distinctive_marks=(
            "organic irregular asymmetric pale pinkish-ivory vitiligo patches contrasting gently against rich warm mahogany "
            "skin across left lip/jaw, neck, right collarbone, wrists, hands, knees, and shins"
        ),
        diversity_tag="F / 28 / 181cm / slender graceful + asymmetric vitiligo / East African Somali",
        hair_color="jet-black",
        hair_style="short closely cropped natural curls",
    ),
    CohortCharacterSpec(
        slug="idris",
        name="Idris",
        split="dev",
        base_seed=520100800,
        frame="male",
        age="64",
        height_cm=184,
        gender_presentation="distinguished dignified 64-year-old Nigerian Yoruba master cellist",
        ancestry_complexion="rich deep dark-ebony West African human skin with natural warm tonal variation and soft cheekbone sheen",
        build=(
            "lean-medium dignified 64-year-old male build with natural gently softened midsection, balanced upright "
            "shoulders, long expressive cellist forearms and hands, natural mature posture, sturdy legs and feet"
        ),
        back_profile="lean mature male back with defined shoulder blades, natural straight posture, and flat lean natural glutes",
        face_structure=(
            "commanding distinguished mature face, prominent high cheekbones, strong calm jaw, noticeably slightly prominent "
            "ears, natural forehead character lines, gentle weathered laugh crinkles around eyes"
        ),
        eyes="deep calm wise dark brown eyes with relaxed mature eyelids and slight natural asymmetry",
        nose_lips="broad dignified natural nose, calm firm full lips",
        distinctive_marks="subtle faint healed childhood linear scar running gently along his right jawline",
        diversity_tag="M / 64 / 184cm / lean-medium dignified + jaw scar / West African Nigerian Yoruba",
        hair_color="silver-peppered black",
        hair_style="short neat cropped Afro",
    ),
    CohortCharacterSpec(
        slug="henrik",
        name="Henrik",
        split="dev",
        base_seed=520100900,
        frame="male",
        age="52",
        height_cm=180,
        gender_presentation="hugely heavy shockingly massive fat 52-year-old Danish stage actor weighing over 148 kilograms",
        ancestry_complexion="fair ruddy Northern European Nordic human skin with natural warm pinkness across cheeks, nose, and shoulders",
        build=(
            "hugely heavy shockingly massive morbidly fat 52-year-old male body weighing over 148 kilograms, enormous wide "
            "soft protruding round belly apron hanging over wide heavy hips, broad heavy chest fat and thick padded flanks, "
            "very thick heavy fleshy upper arms and sturdy forearms, thick massive thighs, wide solid ankles and broad feet"
        ),
        back_profile="very broad thick heavily padded male back with soft deep back rolls across mid-back and flanks, and heavy full wide buttocks",
        face_structure="warm charismatic full round face, generous rosy cheeks, soft heavy double chin and thick neck, expressive brow",
        eyes="kind crinkled pale steel-blue eyes with warm natural crow's feet and slight left-right lid asymmetry",
        nose_lips="rounded Nordic nose with subtle ruddy warmth, warm calm natural lips",
        distinctive_marks="faint natural pale stretch marks across lower abdomen and flanks, natural fair skin tonal variation",
        diversity_tag="M / 52 / 180cm / massively heavy 148kg+ / Northern European Danish",
        hair_color="ash-blond with silver",
        hair_style="tousled medium-short swept back",
    ),
    CohortCharacterSpec(
        slug="bronwen",
        name="Bronwen",
        split="dev",
        base_seed=520101000,
        frame="female",
        age="45",
        height_cm=164,
        gender_presentation="hugely heavy shockingly massive round plus-size 45-year-old Welsh woman weighing over 142 kilograms",
        ancestry_complexion=(
            "pale rosy fair British-Welsh human skin heavily blanketed in dense natural warm ginger-brown freckles "
            "across face, nose, shoulders, chest, arms, back, thighs, and calves"
        ),
        build=(
            "hugely heavy shockingly massive morbidly fat 45-year-old female body weighing over 142 kilograms, "
            "enormous soft rounded protruding belly apron over wide lush hips, very full heavy soft breasts, thick fleshy "
            "upper arms and forearms, heavy soft thighs touching high up, wide sturdy ankles and broad feet"
        ),
        back_profile="very broad heavily padded female back with soft rounded back rolls, wide flanks, and very full wide rounded projecting buttocks",
        face_structure="radiant warm charismatic full round face, natural soft dimples, full plump cheeks, soft natural double chin",
        eyes="bright expressive hazel-green eyes with warm relaxed eyelids and natural smile crinkles",
        nose_lips="soft slightly upturned fair nose, warm full natural lips",
        distinctive_marks="dense natural warm ginger-brown freckles across face, chest, shoulders, arms, and legs, subtle natural hip stretch marks",
        diversity_tag="F / 45 / 164cm / massively heavy 142kg+ + dense freckles / British Welsh",
        hair_color="copper-auburn",
        hair_style="wavy shoulder-length",
    ),
    CohortCharacterSpec(
        slug="akiko",
        name="Akiko",
        split="dev",
        base_seed=520101100,
        frame="female",
        age="77",
        height_cm=151,
        gender_presentation="petite very thin wiry 77-year-old Japanese master ceramicist weighing about 47 kilograms",
        ancestry_complexion="warm light-golden East Asian elderly human skin with natural uneven tone and subtle delicate sun spots",
        build=(
            "petite short very thin wiry 77-year-old female frame, only 151 centimeters tall and weighing about 47 kilograms, "
            "prominent delicate collarbones and slender shoulder blades, sinewy lean forearms and veined artisan hands, "
            "narrow lean hips, thin sturdy legs, soft papery mature skin folds around elbows, knees, and neck"
        ),
        back_profile="petite narrow thin elderly back with prominent delicate shoulder blades, subtle spine contour, and lean flat glutes",
        face_structure="poised refined weathered 77-year-old face, high graceful cheekbones, delicate defined jawline, calm dignified expression",
        eyes="alert serene dark brown epicanthic almond eyes with gentle mature hooded lids and delicate crow's feet",
        nose_lips="delicate straight narrow nose, calm poised mature lips",
        distinctive_marks="subtle faint warm brown sun spots across cheekbones, forearms, and backs of expressive hands",
        diversity_tag="F / 77 / 151cm / petite very thin wiry 47kg / East Asian Japanese",
        hair_color="silver-white",
        hair_style="neat gathered low bun",
    ),
    CohortCharacterSpec(
        slug="tane",
        name="Tane",
        split="dev",
        base_seed=520101200,
        frame="male",
        age="35",
        height_cm=188,
        gender_presentation="tall broad-framed charismatic 35-year-old Polynesian Maori oceanic navigator and woodcarver weighing about 108 kilograms",
        ancestry_complexion="warm golden-umber Polynesian human skin with rich healthy natural warmth, matte cheeks, and subtle shoulder sheen",
        build=(
            "tall broad-framed athletic craftsman physique weighing about 108 kilograms, powerful natural broad shoulders, "
            "deep solid chest, thick strong waist with healthy normal subcutaneous skin softness, strong sturdy forearms "
            "and broad carver hands, powerful legs and sturdy calves"
        ),
        back_profile="broad muscular craftsman back with wide developed lats, solid deep upper back, and strong solid rounded athletic glutes",
        face_structure="strong charismatic broad jaw, expressive confident brow, prominent natural cheekbones, solid thick neck",
        eyes="calm magnetic deep brown eyes with relaxed natural eyelids",
        nose_lips="broad strong natural Polynesian nose, balanced calm firm lips",
        distinctive_marks="subtle faint pale healed scar over his left collarbone and natural skin tonal variation across shoulders",
        diversity_tag="M / 35 / 188cm / broad athletic craftsman 108kg + collarbone scar / Polynesian Maori",
        hair_color="thick wavy black",
        hair_style="short cropped",
    ),
    CohortCharacterSpec(
        slug="soraya",
        name="Soraya",
        split="dev",
        base_seed=520101300,
        frame="female",
        age="67",
        height_cm=160,
        gender_presentation="dignified striking 67-year-old Middle Eastern Persian retired surgeon and poet",
        ancestry_complexion="warm olive-ivory Iranian human skin with natural mature subcutaneous warmth and faint sun mottling",
        build=(
            "soft natural older full-figured 67-year-old female build, 160 centimeters tall, gently softened waist and "
            "lower torso, mature natural bust, soft rounded upper arms, balanced hips and sturdy legs"
        ),
        back_profile="soft mature full-figured female back with gently rounded shoulders and naturally full rounded hips and buttocks",
        face_structure=(
            "striking aristocratic dignified 67-year-old face, proud strong aquiline nose with sculpted dorsal bridge, "
            "gentle mature jawline, refined high cheekbones, graceful lined neck"
        ),
        eyes="deep-set luminous amber-hazel eyes with poised mature hooded eyelids and gentle smile lines",
        nose_lips="proud strong aquiline Persian nose, poised calm mature lips",
        distinctive_marks="small distinctive natural dark beauty mark just above the left side of her upper lip",
        diversity_tag="F / 67 / 160cm / dignified full-figured + aquiline nose + beauty mark / Persian Iranian",
        hair_color="charcoal streaked with silver",
        hair_style="short wavy bob",
    ),
    CohortCharacterSpec(
        slug="inti",
        name="Inti",
        split="dev",
        base_seed=520101400,
        frame="male",
        age="24",
        height_cm=172,
        gender_presentation="compact very lean athletic 24-year-old Indigenous Andean Quechua high-altitude trail runner weighing about 57 kilograms",
        ancestry_complexion="rich warm copper-bronze Indigenous Andean human skin with healthy sun-warmed undertones",
        build=(
            "compact very lean wiry high-altitude trail runner build weighing about 57 kilograms, subtly visible ribs and "
            "collarbones, lean sinewy arms and narrow waist, compact hips, strong defined endurance runner calves, slender feet"
        ),
        back_profile="lean compact endurance-runner back with visible shoulder blades, narrow waist, and tight compact athletic glutes",
        face_structure=(
            "striking high wide Andean cheekbones, sharp youthful jaw, noticeably prominent outward-angled ears, "
            "strong natural straight neck, poised focused expression"
        ),
        eyes="intense clear dark brown almond eyes with natural subtle left-right asymmetry",
        nose_lips="strong curved aquiline Andean nose bridge, calm firm natural lips",
        distinctive_marks="natural faint wind-warmed redness across high cheekbones and bridge of nose",
        diversity_tag="M / 24 / 172cm / compact lean runner 57kg + prominent ears / Indigenous Andean Quechua",
        hair_color="straight jet-black",
        hair_style="short cropped",
    ),
    # ==================== 3 STRICTLY SEALED ZERO-SHOT HOLDOUTS (NEVER VIEW OR PUBLISH!) ====================
    CohortCharacterSpec(
        slug="holdout_01_ananya",
        name="Ananya",
        split="sealed_holdout",
        base_seed=520200400,
        frame="female",
        age="34",
        height_cm=168,
        gender_presentation="graceful athletic-curvy 34-year-old South Asian Tamil classical Bharatanatyam dancer",
        ancestry_complexion="rich deep warm espresso-brown South Asian Indian human skin with natural healthy sheen and warm undertone variation",
        build=(
            "athletic-curvy dancer physique, upright balanced shoulders, toned narrow-medium waist, full natural hips and "
            "strong expressive calves, graceful slender wrists and feet"
        ),
        back_profile="athletic-curvy dancer back with toned shoulder blades, gentle lower-back curve, and full natural rounded glutes",
        face_structure="striking balanced oval face, expressive refined brow, defined cheekbones, graceful jawline",
        eyes="large expressive deep dark brown eyes with calm natural eyelids",
        nose_lips="defined straight natural South Asian nose bridge, full graceful lips",
        distinctive_marks="subtle natural faint stretch marks along outer hips and thighs",
        diversity_tag="HOLDOUT F / 34 / 168cm / athletic-curvy dancer / South Asian Tamil Indian",
        hair_color="glossy black",
        hair_style="neat braided bun",
    ),
    CohortCharacterSpec(
        slug="holdout_02_lazlo",
        name="Lazlo",
        split="sealed_holdout",
        base_seed=520200500,
        frame="male",
        age="73",
        height_cm=177,
        gender_presentation="hugely heavy massive barrel-bellied 73-year-old Central European Hungarian chess master weighing over 138 kilograms",
        ancestry_complexion="weathered warm olive-tan Central European human skin with natural mature uneven tone and faint age spots",
        build=(
            "hugely heavy massive morbidly fat 73-year-old male body weighing over 138 kilograms, enormous heavy rounded "
            "barrel abdomen protruding far forward, thick heavy chest and flanks, fleshy thick upper arms and sturdy forearms, "
            "thick heavy legs and wide ankles"
        ),
        back_profile="very broad thick heavily padded elderly male back with soft back rolls and broad heavy full buttocks",
        face_structure="heavy broad dignified mature face, prominent deep forehead furrows, soft heavy jowls and double chin, commanding brow",
        eyes="thoughtful tired grey-brown eyes with soft mature drooping lids and deep laugh lines",
        nose_lips="prominent heavy classic Roman nose, calm firm mature lips",
        distinctive_marks="scattered faint mature liver spots on forehead, shoulders, and backs of hands",
        diversity_tag="HOLDOUT M / 73 / 177cm / massively heavy elderly 138kg+ / Central European Hungarian",
        hair_color="thinning white-grey",
        hair_style="short side-swept",
    ),
    CohortCharacterSpec(
        slug="holdout_03_minji",
        name="Minji",
        split="sealed_holdout",
        base_seed=520200600,
        frame="female",
        age="21",
        height_cm=176,
        gender_presentation="tall very lean athletic 21-year-old Korean fencer",
        ancestry_complexion=(
            "fair warm-ivory East Asian Korean human skin with a natural muted rose port-wine birthmark across her left "
            "shoulder and upper arm"
        ),
        build=(
            "tall very lean athletic fencer physique, broad straight athletic shoulders, narrow waist, compact hips, "
            "long lean toned arms and legs, narrow slender hands and feet"
        ),
        back_profile="tall very lean athletic fencer back with straight defined shoulders, narrow waist, and firm compact glutes",
        face_structure="delicate poised oval face, subtle cheekbones, refined jaw, noticeably prominent protruding ears",
        eyes="sharp focused dark brown almond eyes with natural subtle epicanthic fold",
        nose_lips="petite straight natural nose, crisp calm rose lips",
        distinctive_marks="smooth muted rose port-wine birthmark patch across left upper shoulder and upper arm",
        diversity_tag="HOLDOUT F / 21 / 176cm / tall lean fencer + port-wine birthmark + prominent ears / Korean",
        hair_color="natural dark black",
        hair_style="short straight bob",
    ),
)

COHORT_10 = COHORT_11  # Backwards compatibility alias for existing imports
COHORT_BY_SLUG: dict[str, CohortCharacterSpec] = {c.slug: c for c in COHORT_11}
DEV_SLUGS: tuple[str, ...] = tuple(c.slug for c in COHORT_11 if c.split == "dev")
HOLDOUT_SLUGS: tuple[str, ...] = tuple(c.slug for c in COHORT_11 if c.split == "sealed_holdout")

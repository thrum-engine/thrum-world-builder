"""The whole way from a few words about somebody to their finished pictures, maps and films, in order. One table for everybody who needs it:

    python -m thrum_pipeline.sculpt.joint.pictures                                          the table, with {pictures}, {ws} and {tag} where the names belong
    python -m thrum_pipeline.sculpt.joint.pictures juna --ws juna1 --tag v1                 the same with the names of one person in it, to copy from
    python -m thrum_pipeline.sculpt.joint.pictures.go juna --ws juna1 --tag v1              does what needs neither a card nor an eye, and says what comes next (go.py)
    python -m thrum_pipeline.sculpt.joint.pictures.rehearse <empty folder>                  the whole way for somebody invented, without a card (rehearse.py)

{pictures}: the person's folder in <workspace>/studies/pictures. {ws}: their folder in <workspace>/joint with ten views and a fitted body. {tag}: which fit of that body.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass

HERE, TURN = "thrum_pipeline.sculpt.joint.pictures", "python3 thrum_pipeline/sculpt/joint/turn.py"
VIEWS = ("front", "front_west", "front_east", "west", "east", "back", "back_west", "back_east", "above", "below")
ARMS = tuple(f"upper_arm_{side}_{seen}" for side in ("left", "right") for seen in ("front", "back"))
CLOSE = ("face", "face_front_west", "face_front_east", "face_west", "face_east", "neck", *ARMS)  # the neck after the face: from the chin up it takes the finished face
STRONG = ("laugh", "smile_teeth", "anger", "sad", "disgust", "surprise")
HANDS = ("half_front", "half_thumb", "fist_little", "fist_back", "fist_thumb", "hanging_thumb")
NEW = ("front_east", "back_east", "above", "below")  # with hair, nobody has made these before `hair missing`


@dataclass(frozen=True)
class Step:
    what: str  # what it does and what one has to know
    run: tuple[str, ...]  # tools of this package with their arguments
    leaves: tuple[str, ...] = ()  # how one sees that it has been done, see go.Seen
    needs: tuple[str, ...] = ()  # files that somebody else makes: the turnaround, the body, the wrap
    when: str = ""  # only if this is true in words.json
    eye: bool = False  # somebody has to look and choose. The commands are examples of a choice, and the choice that the rehearsal makes
    sheet: tuple[str, ...] = ()  # free commands that lay out or measure what has to be looked at
    program: str = ""  # what a program could decide here by measuring, and how much is known about that
    person: str = ""  # what only somebody can say who looks
    paid: bool = False  # rents a card or keeps it busy, until nothing waits any more
    gb: float = 0  # most memory, for what needs a turn on this computer
    other: tuple[str, ...] = ()  # further commands, only for reading


def one_each(kind: str, way: str = "") -> str:
    """hair_front=<person>_hair_front_M1 and so on. The views that had to be invented end in _new."""
    return " ".join(f"{kind}_{v}={{pictures}}_{kind}_{v}_{way or ('new' if v in NEW else 'M1')}" for v in VIEWS)


J = "workspace/joint/{ws}"
W = J + "/{tag}/wrap"
BEFORE = (  # tools of the Playground and of the sculpt, so not part of this package
    ("A few lines about the person go into scripts/cohort_h3_manifest.py (CohortCharacterSpec: age, frame, origin and skin, build, face, eyes, nose and lips, marks, hair). Then the portrait and ten views of the same body, on a rented card. PAID.",
     "env -u THRUM_OFFLINE .venv/bin/python scripts/run_cohort_mannequin_turnarounds.py --slugs {pictures}"),
    ("The views come into the workspace, with masks, normals and cameras; the larger of the two models that read them needs a rented card (pod.py), --sizes 1b does without. Then the points of the face, and a first fit of the body without fine detail, which is enough for parts 1 to 3.",
     f".venv/bin/python -m thrum_pipeline.sculpt.joint.maps {J} --from workspace/playground/cohort_{{pictures}}", f".venv/bin/python -m thrum_pipeline.sculpt.joint.landmarks {J}", f".venv/bin/python -m thrum_pipeline.sculpt.joint.run {J} --tag {{tag}} --to settle"),
)
CARD = Step("Rents, feeds the cards until nothing waits any more, and gives them back. Only within limits.json, and nobody writes that file without the owner's yes: {{\"most_at_once\": 2, \"most_per_hour\": 0.60, \"cap\": <the sum of everything ever spent, plus this order>}}; "
            "afterwards most_at_once goes back to 0. A card is ready after 8 minutes and ends by itself at the stop time. A second one halves the time and costs the same. Leave `run` going while somebody chooses: each choice sets free what waits for it. "
            "Every still passes through even.py on the card before it is decoded: it takes out the model's own lattice of squares.",
            ('pods up 2 --minutes 120 --gpu "NVIDIA A40"', "run --idle-minutes 10"), paid=True)
ON = Step("What waited for that can be drawn now. A run that is still going takes it up by itself.", ("run --idle-minutes 10",), paid=True)

WAY: dict[str, tuple[Step, ...]] = {
    "1. Words and crops. Free": (
        Step("Writes {pictures}/words.json from the Playground's record of the person. It ends with 1 for people who have their pictures already and for those who are kept back for the final test.",
             ("people draft {pictures} {ws}",), ("words.json",), needs=("workspace/playground/cohort_{pictures}/project.json",)),
        Step("Five minutes: read words.json over and set read_over to true; until then the queue takes nothing. What is named gets drawn, also what is denied. `marks`: only what lies on the face from the front. `arms`: only what lies on the arms.", ("people show {pictures}",), ("words.json#read_over",), eye=True,
             program="nothing.", person="whether these words are the person and no more than that. Everything is drawn from them."),
        Step("Ten head crops and the portrait, in the skin colour of the portrait.", ("crops {pictures}",), ("refs/refs.json",), needs=(J + "/views/front.png",)),
        Step("Where every part of the body lies in every view.", (f"bodyparts {J} {{tag}} {{pictures}}",), ("parts/parts.json",), needs=(J + "/{tag}/surface.npz",), gb=4.5),
    ),
    "2. Bald heads, the head at rest, hair, moods, eyes and teeth, hands and limbs. About 195 pictures, $2.45": (
        Step("Ten heads, drawn sharp over the turnaround's soft ones.", (f"sharpen start {J} --person {{pictures}} --parts head --set head --order 0",), ("job:{pictures}_head_head_front_M1",)),
        Step("Heads at rest and with hair, moods, eyes, teeth. What is built on a choice waits for it by itself, and what has to be cut out of a chosen picture is named as missing: then the same line again after the choice.", ("ask --person {pictures}",), ("job:{pictures}_neutral_s1",)),
        Step("The whole figure from the front, in the grey underwear that everybody wears. person.py takes the camera, the light and much of the skin from it. 4 pictures.", ("whole {pictures} --seeds 0,1,2,3",), ("job:{pictures}_dressed_full_s1",)),
        Step("Neck, ears, arms, hands and legs from every side. About 130 pictures.", (f"sharpen start {J} --person {{pictures}} --parts neck,ear,upper_arm,elbow,forearm,hand,knee,shin,foot --set sharp --order 50",), ("job:{pictures}_sharp_left_hand_front_M1",)),
        Step("The left hand from words alone, as if it held a cup, as a tight fist and hanging at rest: where skin folds when a hand closes. 12 pictures.", ("details hands {pictures} --seeds 0,1",), ("job:{pictures}_left_hand_fist_back",)),
        CARD,
        Step("FIRST CHOICE, five things. The best of three heads at rest: everything else is built on it. The approval brings the skin back to the portrait's colour, because the model makes it redder with every edit.",
             ("approve {pictures}_neutral_s1 {pictures}_neutral --tone",), ("pick:{pictures}_neutral",), eye=True, sheet=("look {pictures} neutral_s",),
             program="leave out heads that are framed wrongly. `moved` says how many of 4096 pixels crown and ears lie from where they should be: over 16 in 1 of 3 tries for Ciara and 2 of 3 for Idris, exactly the ones the eye had left out, and nothing good among them.",
             person="which of the others is this person, with their own marks, and with even skin without shine and make-up."),
        Step("One of each of the ten bald heads. Half an hour: Ciara needed another try for 7 of 10, Henrik for 2.", ("pick_heads keep {pictures} " + " ".join(f"{v}=M1" for v in VIEWS),), tuple(f"head/bald_{v}.png" for v in VIEWS), eye=True, sheet=("pick_heads sheet {pictures}", "look {pictures} head_head_ --beside"),
             program="say how far outline, inner forms and face points lie from the photograph, and `keep` writes it down. All twenty in use lie within .8 mm at the outline and 2 mm inside, in 19 of 20 places. What the others had was not kept, so nobody knows a limit yet that would choose.",
             person="whether it is the same head, only sharper: ears, folds of the neck, the line of the scalp, no new marks.",
             other=(f"sharpen start {J} --person {{pictures}} --parts head --views west --set head --seed 1",)),
        Step("One of four whole figures. Its head becomes the portrait in the same light.", ("whole {pictures} keep {pictures}_dressed_full_s1",), ("master/dressed_full.png", "master/head.png"), eye=True, sheet=("whole {pictures} check", "look {pictures} dressed_full_s --cell 1000"),
             program="refuse a figure without the underwear (`run` never saves one), and say how far the outline of arms and legs lies from the turnaround's front view.",
             person="whether it is this person, face, hair and build, with even skin without shine and make-up, and with ten fingers and ten toes."),
        Step("Every limb. The wrong ones are named with the reason; no name means that all are good.", ("limbs {pictures} --not-good",), ("sharp/not_good.json",), eye=True, sheet=("sharpen check --person {pictures}", "look {pictures} sharp_ --cell 500"),
             program="refuse skin drawn outside the limb (`run` never saves that), and say how far outline and inner forms moved. That finds little else: of the eleven that were wrong for Ciara and Henrik, eight had numbers as good as the right ones.",
             person="whether the point of the elbow is on the right side (9 of those 11), the toes in their order, both halves of a shin in one light, and no veins raised.",
             other=('limbs {pictures} --not-good left_elbow_front="the point of the elbow is on the inner side"',)),
        Step("One of two of each hand.", ("details keep {pictures} " + " ".join(f"{{pictures}}_left_hand_{v}" for v in HANDS),), tuple(f"hands/left_hand_{v}.png" for v in HANDS), eye=True, sheet=("look {pictures} left_hand_",),
             program="count fingers and tell left from right with the hand finder. Not built.", person="whether a hand can do that. Count the fingers: one in twelve had a fifth beside the thumb. Is it seen from the right side, does the thumb lie across the fingers?"),
        Step("Gives the good limbs their names and lists the rest.", ("limbs {pictures}",), ("sharp/index.json#still_to_be_drawn",)),
        Step("What had to wait for the head at rest: the head from the side, the eyes.", ("ask --person {pictures}",), ("job:{pictures}_eye_macro_open",)),
        ON,
        Step("SECOND CHOICE. The better of two heads with hair (the other sides are drawn after it), the heads turned to both sides and by 90 degrees, the best of three pictures with bared teeth, and the six strongest feelings. "
             "The skin of a turned head can be evened with `approve` and a line drawn round the scalp by hand; it may also be taken as it is.",
             ("queue_ pick {pictures}_hair_front_s1 {pictures}_hair_front", "queue_ pick {pictures}_bared_front_free_s1 {pictures}_bared_front",
              "queue_ keep {pictures}_neutral_34_s3 {pictures}_neutral_34r_s1 {pictures}_head_side " + " ".join(f"{{pictures}}_{m}" for m in STRONG)),
             tuple(f"pick:{{pictures}}_{n}" for n in ("hair_front", "bared_front", "neutral_34", "neutral_34r", "head_side", *STRONG)), eye=True, sheet=("look {pictures} hair_front_s bared_front_free neutral_34 head_side", "look {pictures} " + " ".join(STRONG)),
             program="find the heads that did not turn, by the same measure (4 of 10, all left out by the eye as well). Tell from the face points whether a feeling is there and how strong: `shapes` in index.json has the numbers, but nobody has tried a limit.",
             person="hair like the portrait's, teeth that are neither white nor all alike, freckles that did not run together, a feeling one believes."),
        Step("What had to wait for those: the same feelings from three quarters, teeth from the sides and from below.", ("ask --person {pictures}",), ("job:{pictures}_laugh_34",)),
        ON,
        Step("THIRD CHOICE. The feelings from three quarters: laughs and turning films are built on them.", ("queue_ keep " + " ".join(f"{{pictures}}_{m}_34" for m in STRONG),), tuple(f"pick:{{pictures}}_{m}_34" for m in STRONG), eye=True, sheet=("look {pictures} " + " ".join(f"{m}_34" for m in STRONG),),
             program="the same as before.", person="the same as before."),
    ),
    "3. On the chosen ones: hair down to the single strand, face, neck, side faces, arms. 44 pictures and what has to be tried again, 60 cents. Best on the same cards": (
        Step("The approved views with hair, drawn once more, sharp, and the four views nobody has made yet.", ("hair {pictures} views", "hair {pictures} missing --seeds 0,1"), ("job:{pictures}_hair_front_M1", "job:{pictures}_hair_above_new")),
        ON,
        Step("One of each view with hair.", ("hair {pictures} keep " + one_each("hair"),), tuple(f"head/hair_{v}.png" for v in VIEWS), eye=True, sheet=("look {pictures} hair_",),
             program="say how far face and ears lie from the bald head (`keep` writes it into head/index.json) and take the nearer of two tries.", person="whether it is one and the same head of hair in all ten: parting, length, curls, colour."),
        Step("The hair alone, for the groom.", ("hair {pictures} only --ways none --views " + ",".join(VIEWS),), ("job:{pictures}_only_front_none",)),
        Step("Face, four sides, neck and upper arms once more, close: each drawn over the sharp picture of itself, two tries. The words name pores and nothing else. Every mark has to be one that the picture shows.",
             ("second --person {pictures} " + " ".join(CLOSE) + " --seeds 0,1",), tuple(f"job:{{pictures}}_second_{p}_A" for p in CLOSE)),
        ON,
        Step("The check that decides, in place of an eye: the close-up brought down to the size of its picture has to show the same skin, square by square. Freckles to a square centimetre and darkest spots within a third, colour within 2 L and 1.5 a and b, outlines within .6 mm. "
             "The best that passes gets its final name, in the colour of its picture and with a map of its own marks; no marks are carried from one picture to another. Where none passes, two more are asked for, and after six it stops and says what was wrong (master/second/agrees.json).",
             ("agrees {pictures} take " + " ".join(CLOSE),), tuple(f"master/second/{p}_pigment.png" for p in CLOSE), gb=3),
        Step("Painted hairs would end up in colour and relief. A minute for each arm.", ("hairless {pictures} " + " ".join(ARMS),), tuple(f"master/second/{a}_filled.png" for a in ARMS), when="hairy", gb=3),
        Step("The hair alone, one of each view.", ("hair {pictures} keep " + one_each("only", "none"),), tuple(f"head/only_{v}.png" for v in VIEWS), eye=True, sheet=("look {pictures} only_",),
             program="say how many locks lie where they lie on the head (`hair {pictures} same`), and whether any skin is left.", person="nothing more, if those numbers are good."),
    ),
    "4. After the body with these pictures and its first wrap (person.py): what no picture has shown yet. 6 pictures, 17 cents with the start of a card": (
        Step("The flat skin of the whole head as the wrap laid it, and where it may be trusted.", (f"flat prepare {{pictures}} {W}/flat.png {W}/trust.png {W}/sheet.png --mm {W}/mm.npy --even 0",), ("flat/start/flat.png",), needs=tuple(f"{W}/{f}" for f in ("flat.png", "trust.png", "sheet.png", "mm.npy"))),
        Step("Drawn once more without gaps and seams.", ("flat draw {pictures} --seeds 0,1",), ("job:{pictures}_flat_free",)),
        Step("The inner sides of the lower legs, which no camera of the turnaround sees because the other leg stands in the way.", ("inner {pictures} draw --tag {tag} --ws {ws} --seeds 0,1",), ("job:{pictures}_inner_leg_left",), needs=(J + "/{tag}/detail_rest.npy",), gb=4),
        ON,
        Step("One skin with the freckles of the photographs: {pictures}/flat/head.png. Then the wrap once more.", ("flat paint {pictures} {pictures}_flat_free",), ("flat/head.png",), eye=True, sheet=("flat check {pictures} {pictures}_flat_free", "look {pictures} flat_free"),
             program="count the freckles that kept their place, and choose by that.", person="that no nose, no brow and no wrinkled skin was drawn on the sheet."),
        Step("The better try of each leg.", ("inner {pictures} keep left={pictures}_inner_leg_left right={pictures}_inner_leg_right",), ("master/inner/leg_left.png", "master/inner/leg_right.png"), eye=True, sheet=("look {pictures} inner_leg_",),
             program="refuse an outline that is more than 2.5 mm off (`keep` does that), and find brownish patches by their colour (not built).", person="that no veins were raised."),
    ),
    "5. Films: the truth for mouth, teeth, folds and the movement of the face. 7 to 20 cents each. This list asks for 22, and one for every recording": (
        Step("Look at the first pictures before any film is asked for: a film costs ten times as much as a picture. Talking and listening: the recordings come first (`python -m thrum_pipeline.sculpt.joint.speech film {pictures}`), then the lips follow that very sound, to 1 or 2 pictures; without one the model gives the "
             "person a voice of its own. Then laughs that reach the eyes, on stills of a laugh. Then one expression at full strength, held while the head turns from one side to the other: the same folds from all sides, so that their shape can be measured. A movement has to be asked for as a rhythm, or it comes out in slow motion (ways.py).",
             ("talk {pictures} add", "talk {pictures} laugh", "talk {pictures} turn"), ("job:{pictures}_clip_laugh_in", "job:{pictures}_turn_smile"), eye=True, sheet=("talk {pictures} first",),
             program="nothing yet.", person="whether head, shirt and light are right in the three first pictures."),
        Step("A card for films: --films brings the video model with it (2 more minutes).", ('pods up 1 --minutes 120 --gpu "NVIDIA A40" --films', "run --idle-minutes 10"), paid=True),
        Step("Look at every film, and write beside it what was seen.", ('talk {pictures} judge {pictures}_say_<line> "good: <why>"',), ("judged",), eye=True,
             sheet=("follows {pictures}_say_<line> workspace/studies/speech/say/{pictures}_say_<line>.json", "listens {pictures}_hear_<line>_quiet workspace/studies/speech/say/{pictures}_hear_<line>_quiet.json"),
             program="say whether the lips follow the sound (`follows`; `heard` for a film with a voice of its own), whether a listener's mouth stays shut and the brows answer (`listens`), whether the camera stood still and how far the head turned. A film more than 2 pictures late can be refused without looking.",
             person="eyes, teeth, and whether one believes the feeling."),
        Step("In films in which both speak the other one's voice goes under the picture again.", ("talk {pictures} sound",), ("sounded",)),
        Step("Teeth and gums as sharp as a portrait: two pictures of the film with the held smile, from the front and from three quarters, drawn once more at 16 megapixels.", ("details smile {pictures} --seeds 0,1",), ("job:{pictures}_mouth_front",)),
        ON,
        Step("The better try of each. `keep` bends the teeth back to where the film has them and gives the picture the film's colours.", ("details keep {pictures} {pictures}_mouth_front {pictures}_mouth_three_quarters",), ("hands/smile_front.png", "hands/smile_three_quarters.png"), eye=True,
             sheet=("details check {pictures}", "look {pictures} mouth_ --beside"), program="choose: the outlines of the teeth may lie .3 mm from the film's.", person="that nothing is rougher than in the film, and what the picture made up where the film shows only a blur."),
    ),
    "6. Done": (Step("Nothing of all this is done again for this person.", ("people done {pictures}",), ("words.json#done",)),),
}
BODY = (  # tools of the sculpt, so a dot before them; person.py runs them by itself
    Step("Where the close face was taken from, found by its own points. Needs the face finders, which a rented computer does not have. Half a minute.", (f".wrap {J} --tag {{tag}} --pictures workspace/studies/pictures/{{pictures}} --cameras",), gb=4),
    Step("The head as one flat map, taken from all these pictures.", (f".wrap {J} --tag {{tag}} --pictures workspace/studies/pictures/{{pictures}}",), gb=10),
    Step("Arms, then legs. With --size 2048 half the memory and a quarter of the time.", (f".wrap_limbs {J} --tag {{tag}} --pictures workspace/studies/pictures/{{pictures}}",), gb=10),
    Step("After the portrait step: how far the map lies from the portrait, freckle by freckle. {skin}: the skin's folder on the page. For Ciara half of them lie within 0.12 mm, nine in ten within 0.16.",
         (f"sits {J}/{{tag}} {{skin}} {{pictures}}_sits.jpg --person {{pictures}} --ws {{ws}} --tag {{tag}}",), eye=True, gb=3),
)
OPEN = (  # what somebody has to know who does this for a third person
    "What has been drawn of whom: heads at rest and turned of four people. Hair, moods, eyes, teeth, ten sharp heads, limbs, polarised faces, arms and talking films of Ciara and Henrik. Everything else only of Ciara: the hair once more and alone, the flat skin, the inner legs, hands, laughs, turning films, "
    "the held smile. The rehearsal shows that every tool finds its files, and says nothing about how good a drawing is.",
    "Dark skin: `pigment` tells skin by its colour, with limits set on two fair people. Not tried on anybody darker. Patches lighter than the skin (vitiligo) are not marks to it at all.",
    "Hundreds of freckles (`freckled` in words.json): only Ciara so far. Her face and neck have a way of their own, over her portrait laid into the full-length picture (portrait.py); her sides went the way of everybody.",
    "Every still drawn before 30 December, 20:54, has the model's own lattice in it: squares of about 1050 pixels in which the fine texture of the skin is up to twice as strong as beside them. Since then even.py takes it out on the card before a picture is decoded. The same seed draws the same "
    "picture without it.",
    "Relief: no picture with raking lamps can give it. Every lamp picture is invented for itself, and all of them exaggerate the skin.",
    "`hair` finds hair by its colour. That has only been tried on red and on grey hair.",
)
AGAIN = Step("Nothing has to be done to the pictures. The step `freckles` of person.py (`sides {{pictures}} again`) painted the marks of the front into the side faces, where each new body had them. Now every close-up keeps the marks of the picture it was drawn over, "
             "and `agrees {{pictures}} take` in part 3 takes the place of that step. The line below is for people whose side faces still come from the old way (`laid_on_body` in master/second/index.json: only Henrik); for everybody else it says so and ends.",
             ("sides {pictures} again --ws {ws} --tag {tag}",), gb=4.5)


def command(line: str, gb: float = 0) -> str:
    tool, _, rest = line.partition(" ")
    start = f"{TURN} --gb {gb:g} --name pictures -- " if gb else ""
    free = "" if tool in ("pods", "run") else "THRUM_OFFLINE=1 "
    full = f"{HERE.rpartition('.')[0]}{tool}" if tool.startswith(".") else f"{HERE}.{tool}"
    return f"{start}{'env ' if start or not free else ''}{free or '-u THRUM_OFFLINE '}.venv/bin/python -W ignore -m {full} {rest}".rstrip()


def text(names: dict[str, str] | None = None) -> str:
    """The table for reading and copying: commands as they are, everything else behind a #. What needs an eye or money stands behind a # as well, so that no list of commands runs into it."""
    say = lambda what, by=1: textwrap.wrap(what.replace("{{", "{").replace("}}", "}"), 190, initial_indent=f"#{' ' * by}", subsequent_indent=f"#{' ' * (by + 2)}", break_long_words=False, break_on_hyphens=False)
    out = [*say(f"Pictures and films: everything of a person that is drawn by MiniMax H3 on a rented card, and the maps of freckles and moles found in it. All of it lands in workspace/studies/pictures/{{pictures}}/. Written by `python -m {HERE}`: "
                "change the table in its steps.py, not this list. Every tool explains itself in its first lines, and ways.py says how H3 draws best."),
           *say("This does all that is free, one step after the other. It stops with 3 when somebody has to choose, with 4 when pictures wait for a card, with 5 when it waits for the body or the wrap; each time it says what comes next. Then the same line again. It ends with 0 when everything is there. "
                "--to 3: only as far as part 3, which is what the body needs."),
           command("go {pictures} --ws {ws} --tag {tag}"),
           *say(f"After a change to the tools: `.venv/bin/python -m {HERE}.rehearse <empty folder>` runs all of it in about a minute for somebody invented, without a card."), ""]

    def add(title: str, steps: tuple[Step, ...]) -> None:
        out.append(f"# ---- {title}")
        for s in steps:
            out.extend(say(("LOOK. " if s.eye else "PAID, only with the owner's yes. " if s.paid else f"Only if `{s.when}` is true in words.json. " if s.when else "") + s.what))
            out.extend(f"#     to look at  {command(line)}" for line in s.sheet)
            out.extend(line for who, does in (("A program could", s.program), ("A person says", s.person)) if does for line in say(f"{who}: {does}", 5))
            out.extend((f"#     {'for example  ' if s.eye else ''}" if s.eye or s.paid or s.when else "") + command(line, s.gb) for line in s.run)
            out.extend(f"#     or  {command(line)}" for line in s.other)
        out.append("")

    out.append("# ---- 0. From a name and a description. Tools of the Playground and of the sculpt")
    for what, *lines in BEFORE:
        out += [*say(what), *(f"#     {line}" for line in lines)]
    out.append("")
    [add(title, steps) for title, steps in WAY.items()]
    add("On the body, after every new body or new picture. Free. person.py does it by itself", BODY)
    add("A new body of somebody who has their pictures already", (AGAIN,))
    out += ["# ---- Not general yet", *(line for what in OPEN for line in say(what))]
    t = "\n".join(out)
    for k, v in (names or {}).items():
        t = t.replace("{" + k + "}", v)
    return t

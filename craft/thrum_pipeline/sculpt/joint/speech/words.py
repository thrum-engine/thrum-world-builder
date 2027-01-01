"""What is said, and how it sounds: the CMU dictionary (135,000 words, American), with a few hundred words written by hand where these speakers differ.

A sound in brackets may be missing: "R" after a vowel is spoken in Dublin and not in London. The aligner decides from the recording.
"""

import re
from functools import cache

from ....contract import ROOT

CMU = ROOT / "workspace" / "downloads" / "cmudict" / "cmudict.dict"

VOWELS = "AA AE AH AO AW AX AY EH ER EY IH IY OW OY UH UW".split()
CONSONANTS = "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split()
SOUNDS = VOWELS + CONSONANTS

# Read by every voice, so the aligner hears each sound many times.
PRACTICE = """The boy took a long look at the old book.
She sells fish and chips by the harbour.
A thin cat sat on the warm stove.
Choose a job that gives you joy.
The judge heard the voice of a young child.
Put the green coat on the chair by the door.
We usually measure the beige rug twice.
How now, said the brown cow.
The ship left the shore with a loud noise.
Both of them thought about the weather.
Watch the water rush under the bridge.
Good food should smell good.
He would rather read than write.
Zoe has a dozen zebras in the zoo.
Thank you for the pure white paper.
The king rang the gong all morning.
Vera gave Dave a very heavy vase.
Peter picked a pound of purple plums.
Mum made more jam for Sam.
Bob and Abby rob the cupboard.
The first bird turned and heard a word.
Why did you hide behind the fire?
Go home slowly, the road is closed.
Our house is down the hill, near the church.
Do two shoes move you?
Let Ted get the red bed ready.
I like my ice white and bright.
The toy makes a noise the boys enjoy.
Catch that black cab back to the flat.
Seven of us live above the river.
Lucky duck, run and jump in the mud.
Father parked the car in the dark yard.
Four more doors and a floor of straw.
She sees these three trees each week.
Which witch has the rich dish?
Open your hand and throw the yellow ball.
The north wind blew, and the sun was warm.
Keep the key in the deep green sea.
He wished for a fresh brush and a sharp axe.
Eight grey snakes played in the rain.
Give him a cup of tea, and a big cake.
What time will the train from London leave?
I think the thing is worth nothing.
Somebody bumped the lamp on the table.
Philip found half a loaf of rough bread.
They were pleased with the treasure.
Look, the cook could push the full cart.""".split("\n")

SAY = {
    w: tuple(s.split())
    for w, s in (
        line.split(None, 1)
        for line in """
a AX
abby AE1 B IY
about AX B AW1 T
above AX B AH1 V
all AO1 L
and AE N (D)
at AE T
axe AE1 K S
back B AE1 K
ball B AO1 L
bed B EH1 D
beer B IH1 AX (R)
before B IH F AO1 (R)
beginning B IH G IH1 N IH NG
behind B IH HH AY1 N D
beige B EY1 ZH
believe B IH L IY1 V
better B EH1 T AX (R)
big B IH1 G
bird B ER1 D
black B L AE1 K
blew B L UW1
boat B OW1 T
bob B AA1 B
book B UH1 K
both B OW1 TH
boxes B AA1 K S IH Z
boy B OY1
boys B OY1 Z
brave B R EY1 V
bread B R EH1 D
bridge B R IH1 JH
bright B R AY1 T
brother B R AH1 DH AX (R)
brought B R AO1 T
brown B R AW1 N
brush B R AH1 SH
built B IH1 L T
bumped B AH1 M P T
by B AY1
cab K AE1 B
cake K EY1 K
came K EY1 M
can K AE N
car K AA1 (R)
cart K AA1 (R) T
cat K AE1 T
catch K AE1 CH
chair CH EH1 (R)
child CH AY1 L D
chips CH IH1 P S
choose CH UW1 Z
church CH ER1 CH
closed K L OW1 Z D
coat K OW1 T
cook K UH1 K
could K UH1 D
cow K AW1
cup K AH1 P
cupboard K AH1 B AX (R) D
dark D AA1 (R) K
dave D EY1 V
deep D IY1 P
did D IH1 D
dish D IH1 SH
do D UW1
don't D OW1 N T
door D AO1 (R)
doors D AO1 (R) Z
down D AW1 N
dozen D AH1 Z AX N
duck D AH1 K
each IY1 CH
eight EY1 T
enjoy EH N JH OY1
enough IH N AH1 F
even IY1 V AX N
every EH1 V R IY
fable F EY1 B AX L
father F AA1 DH AX (R)
fire F AY1 AX (R)
first F ER1 S T
fish F IH1 SH
five F AY1 V
flat F L AE1 T
floor F L AO1 (R)
food F UW1 D
for F AO (R)
forgot F AX (R) G AA1 T
found F AW1 N D
four F AO1 (R)
fresh F R EH1 SH
friday F R AY1 D EY
friend F R EH1 N D
from F R AH M
full F UH1 L
gave G EY1 V
get G EH1 T
gets G EH1 T S
give G IH1 V
gives G IH1 V Z
go G OW1
gong G AO1 NG
good G UH1 D
green G R IY1 N
grey G R EY1
ha HH AA1
half HH AE1 F
hand HH AE1 N D
harbour HH AA1 (R) B AX (R)
has HH AE1 Z
he HH IY
heard HH ER1 D
heavy HH EH1 V IY
help HH EH1 L P
hide HH AY1 D
hill HH IH1 L
him (HH) IH M
home HH OW1 M
horn HH AO1 (R) N
house HH AW1 S
how HH AW1
hurt HH ER1 T
i AY
ice AY1 S
in IH N
is IH Z
it IH T
jam JH AE1 M
job JH AA1 B
joy JH OY1
judge JH AH1 JH
jump JH AH1 M P
keep K IY1 P
key K IY1
king K IH1 NG
lamp L AE1 M P
leave L IY1 V
left L EH1 F T
let L EH1 T
like L AY1 K
live L IH1 V
loaf L OW1 F
london L AH1 N D AX N
long L AO1 NG
look L UH1 K
loud L AW1 D
lucky L AH1 K IY
made M EY1 D
make M EY1 K
makes M EY1 K S
mam M AE1 M
maybe M EY1 B IY
me M IY1
measure M EH1 ZH AX (R)
men M EH1 N
more M AO1 (R)
morning M AO1 (R) N IH NG
move M UW1 V
moved M UW1 V D
mud M AH1 D
mum M AH1 M
my M AY
near N IH1 AX (R)
never N EH1 V AX (R)
nobody N OW1 B AH D IY
noise N OY1 Z
north N AO1 (R) TH
nothing N AH1 TH IH NG
now N AW1
of AX V
old OW1 L D
on AA N
one W AH1 N
open OW1 P AX N
our AW1 AX (R)
packed P AE1 K T
paper P EY1 P AX (R)
parked P AA1 (R) K T
peter P IY1 T AX (R)
philip F IH1 L IH P
phoned F OW1 N D
picked P IH1 K T
played P L EY1 D
please P L IY1 Z
pleased P L IY1 Z D
plums P L AH1 M Z
pound P AW1 N D
promised P R AA1 M IH S T
pure P Y UH1 AX (R)
purple P ER1 P AX L
push P UH1 SH
put P UH1 T
rain R EY1 N
rang R AE1 NG
rather R AE1 DH AX (R)
read R IY1 D
ready R EH1 D IY
red R EH1 D
rich R IH1 CH
river R IH1 V AX (R)
road R OW1 D
rob R AA1 B
rough R AH1 F
rug R AH1 G
run R AH1 N
rush R AH1 SH
said S EH1 D
sam S AE1 M
sat S AE1 T
sea S IY1
sees S IY1 Z
sells S EH1 L Z
seven S EH1 V AX N
sharp SH AA1 (R) P
she SH IY1
ship SH IH1 P
shoes SH UW1 Z
shore SH AO1 (R)
should SH UH1 D
show SH OW1
single S IH1 NG G AX L
sit S IH1 T
slowly S L OW1 L IY
smell S M EH1 L
snakes S N EY1 K S
somebody S AH1 M B AH D IY
stove S T OW1 V
straw S T R AO1
sun S AH1 N
table T EY1 B AX L
tea T IY1
ted T EH1 D
than DH AX N
thank TH AE1 NG K
thanked TH AE1 NG K T
that DH AE1 T
the DH AX
them DH EH M
these DH IY1 Z
they DH EY1
thin TH IH1 N
thing TH IH1 NG
think TH IH1 NG K
this DH IH1 S
thought TH AO1 T
three TH R IY1
throw TH R OW1
time T AY1 M
to T AX
told T OW1 L D
took T UH1 K
touch T AH1 CH
toy T OY1
train T R EY1 N
treasure T R EH1 ZH AX (R)
trees T R IY1 Z
truth T R UW1 TH
turned T ER1 N D
twice T W AY1 S
two T UW1
under AH1 N D AX (R)
us AH1 S
usually Y UW1 ZH AX L IY
valley V AE1 L IY
vase V AA1 Z
vera V IH1 AX R AX
very V EH1 R IY
voice V OY1 S
warm W AO1 (R) M
was W AX Z
watch W AA1 CH
water W AO1 T AX (R)
we W IY1
weather W EH1 DH AX (R)
week W IY1 K
welcome W EH1 L K AX M
were W ER
what W AH1 T
which W IH1 CH
white W AY1 T
why W AY1
will W IH1 L
wind W IH1 N D
wished W IH1 SH T
witch W IH1 CH
with W IH DH
word W ER1 D
worth W ER1 TH
would W UH1 D
write R AY1 T
yard Y AA1 (R) D
years Y IH1 AX (R) Z
yellow Y EH1 L OW
you Y UW1
you'd Y UW1 D
young Y AH1 NG
your Y AO (R)
zebras Z EH1 B R AX Z
zoe Z OW1 IY
zoo Z UW1
""".strip().split("\n")
    )
}


@cache
def dictionary() -> dict[str, tuple[str, ...]]:
    """The CMU dictionary in the notation used here: first way of saying a word only."""
    out = {}
    for line in CMU.read_text().splitlines() if CMU.is_file() else ():
        fields = line.partition("#")[0].split()
        if len(fields) < 2:
            continue
        w, *sounds = fields
        if "(" in w:
            continue
        new = []
        for k, q in enumerate(sounds):
            after = sounds[k + 1][:2] if k + 1 < len(sounds) else ""
            if q == "AH0":
                new.append("AX")
            elif q == "ER0":
                new += ["AX", "R" if after in VOWELS else "(R)"]
            elif q == "R" and k and sounds[k - 1][:2] in VOWELS and after not in VOWELS:
                new.append("(R)")
            else:
                new.append(q.rstrip("02"))
        out[w] = tuple(new)
    return out


def sounds_of(word: str) -> tuple[str, ...]:
    w = word.lower().strip("'")
    if w in SAY:
        return SAY[w]
    if w in (cmu := dictionary()):
        return cmu[w]
    if not CMU.is_file():
        raise FileNotFoundError(f"Cannot pronounce “{w}” without the CMU pronunciation dictionary at {CMU}")
    raise KeyError(f"Neither the dictionary nor words.py knows how to say “{w}”. Add it to words.py.")


def spell(text: str) -> list[tuple[str, int, tuple[str, ...]]]:
    """Each word of a text with where it starts and how it sounds."""
    return [(m[0], m.start(), sounds_of(m[0])) for m in re.finditer(r"[A-Za-zÀ-ÿ'’]+", text.replace("’", "'")) if m[0].strip("'")]


if __name__ == "__main__":
    from collections import Counter

    n = Counter(re.sub(r"[()\d]", "", s) for t in PRACTICE for _, _, ss in spell(t) for s in ss)
    print(len(SAY), "words;", {s: n[s] for s in SOUNDS})
    assert set(n) <= set(SOUNDS), set(n) - set(SOUNDS)
    bare = lambda q: tuple(re.sub(r"[()012]", "", s) for s in q)
    other = [w for w in SAY if w in dictionary() and bare(SAY[w]) != bare(dictionary()[w])]
    print(len(dictionary()), "words in the dictionary; written by hand and different:", len(other), "of", len(SAY), *(f"{w}: {' '.join(SAY[w])} | {' '.join(dictionary()[w])}" for w in other[:12]), sep="\n")

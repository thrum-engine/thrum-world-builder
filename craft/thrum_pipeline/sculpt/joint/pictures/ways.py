"""How MiniMax H3 draws best. The one place where that is written down; every tool takes it from here.

Found on 30 December 2026: the same words and seeds drawn in some sixty ways, and the skin compared at full size.

    from words and a seed alone (WORDS)      Euler, six steps, 16 megapixels, a plain grey picture in the slot for reference pictures
    from a picture that has to hold (SHOWN)  the same, but the soft picture is shown to the model as <Picture 1>, and the new one is drawn from nothing but noise

What was worse: LCM, the sampler of MiniMax's own example, wipes freckles and pores away, with any number of steps. Euler with twelve steps, or er_sde, makes the skin hard and
crusted. An empty slot instead of the grey picture gives coloured blotches and a coarser grain. The old picture covered with noise and drawn over keeps its old smooth skin, however
much noise. More megapixels show the same pores, only larger: for more detail go closer. A second pass at 36 megapixels, the weights in full precision (twice the time) and Pruna's
version of the model brought nothing or did harm.

What it puts into every large picture by itself, and what is done about it:

    squares       The fine texture of the skin changes along straight lines, four squares to the longer side, probably learned from pictures that were taken in tile by tile. The same seed
                  gives the same squares. even.py takes them out on the card, for every still, before it is decoded. Decoding in larger tiles, or whole, is no remedy: the decoder knows tiles of 256 pixels, and
                  from larger ones it builds a wall of 16-pixel bricks (2.3 to 3.5 times as much fine detail)
    redder skin   with every edit, by 1 to 2 in a and b of Lab
    threads       faint straight lines eight or nine pixels apart, .3 to .9 per cent of the light. agrees.py undoes both, on skin only
    more marks    A close-up gets freckles that its picture does not have as soon as the words describe them. So the words describe none, and agrees.py counts

One exception: neutral heads, moods, eyes and mouths (ask.py) are edits of one picture into another. All that exist were drawn with LCM (run.edit_graph), and their skin is as smooth as
that makes it. Hair on a bald head is an edit too, and there SHOWN works. For a changed expression nobody has tried it: `ask --person <name> --euler` asks for them that way.

Words. What is named gets drawn, also what is denied: "no veins" raises veins. So say mildly what is there, and only what can be seen from that side. Two words too many about yellow
canines and red gums, and both came out like a caricature.

Films (run.clip_graph), found on the same day with Ciara:

    a feeling     From a first picture alone the mouth moves and the eyes hardly do. A still of the feeling as the last picture brings the eyes along. Pinned to a picture in the middle
                  (`at`, talk.TURNS) it is there at full strength from then on, and stays while the head turns
    a voice       The lips follow a recording to one or two pictures. A second voice in it is put into the same mouth, so take that out first and lay it under the finished film (talk.py)
    natural speed Something that happens once comes out in slow motion, whatever the words say: two single jumps were 2.6 and 3.1 times too slow in the air, and "never in slow motion" changed
                  nothing. Ask for a rhythm instead. "Three times in a row in a quick, even, bouncing rhythm, one jump in every second" gave real speed, or up to an eighth too quick, and five
                  hops instead of three; jumping jacks do the same. The fall tells it: with g the acceleration that is measured in the film, its time runs sqrt(9.81 / g) times as long as it should
    how long      On an A40: 158 pictures of 896 x 896 take 11 minutes and 12 cents, 141 of 832 x 1248 take 13 minutes and 13 cents, 243 of them 34 minutes and 34 cents. A still takes 1 to 2 minutes
"""

import os

SIDE = int(os.environ.get("THRUM_PICTURE_SIDE") or 4096)  # smaller only for a rehearsal, which draws nothing real
SQUARE, TALL, LONG, WIDE = ([round(SIDE * w / 32), round(SIDE * h / 32)] for w, h in ((32, 32), (28, 35), (26, 39), (39, 26)))  # 16 megapixels in four shapes
STEPS, SAMPLER = 6, "euler"
WORDS = {"sampler": SAMPLER, "steps": STEPS, "clean": True}
SHOWN = {"sampler": SAMPLER, "steps": STEPS, "guide": True, "from_noise": True}  # further sources are shown as <Picture 2> and so on

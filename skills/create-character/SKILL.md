---
name: create-character
description: Takes a Thrum character from the picture they were cast with to a finished, moving person, by running the character pipeline, judging the result beside that picture and mending the step that went wrong. Use when making or rebuilding a character, or when a character's shape, face, skin, eyes, hair, expressions, speech or movement looks wrong. Not for writing image prompts or setting up the image model (minimax-h3-image), or for other 3D models (inspect-3d).
---

# Create a character

The aim is a person a player would believe in, at every distance and while they move, and who is recognisably the one
that was cast. A pipeline builds them, and it has to work for the next character too. So there is no sculpting or
painting by hand, and no setting for one person. When something looks wrong, find the step that brought it in and mend
that step, or get a better picture for it. A correction added further along hides the fault here and leaves it for
everybody else.

## The way from a picture to a person

Run everything from `world-builder/craft` with `.venv/bin/python`. Set `THRUM_OFFLINE=1` for all of it except pictures
somebody has agreed to pay for.

1. **Cast and draw.** The character studio (`-m thrum_pipeline.playground`, on `http://127.0.0.1:5210`) turns the
   casting picture into sheets that show the person from all sides, with normals and depth. Its checks decide what is
   accepted. The person decides who is cast. If the pictures are drawn with MiniMax, load `minimax-h3-image` before you
   change how. Try changes to the studio itself with `-m thrum_pipeline.playground.trial`, which costs nothing.
2. **Build.** `-m thrum_pipeline.sculpt.joint.from_studio <who>` makes the sculpt, skin, eyes and hair from the accepted
   sheets and publishes the character as `<who>-new-v1`. `--list` says what is missing or out of date. Most steps look at
   the character on the page, so start it first: `npm run dev -- --port 5173 --strictPort`.
3. **Bring to life.** `-m thrum_pipeline.sculpt.joint.person workspace/joint/<who>-new --tag v1 --id <who>-new-v1
   --animate --performer <recorded library> --sheets <accepted sheets>` adds the rig, expressions, mouth, soft body,
   movement and clothes. [The animation guide](../../craft/docs/animation-library.md) covers the recordings and speech.

Both commands run only what has changed, and `--from <step>` runs a step and everything that builds on it. Go through
them even for a small change, because later steps write into the files of earlier ones, and a step run alone undoes
their work. Anything heavy you start yourself goes through the queue that all sessions on this Mac share:
`python3 thrum_pipeline/sculpt/joint/turn.py --gb 6 --name <what> -- <command>`.

## Judge it beside the casting picture

Every other picture of the person was drawn again from the casting picture, and each time the colour shifted, freckles
faded and features moved a little. So the face, skin and hair colour are judged against the casting picture only. The
other sheets supply what it can't show, such as the back of the head.

Look at the whole person first and last. Every part can pass by itself while the face belongs to somebody else. Where
the sheet they were cast with shows the head from the side too, check both views: a face can agree from the front and
still have the wrong nose, chin and jaw. Put page and picture over each other through the same camera and in the same
light, and bend neither to fit. Then look at them in a light they were never fitted to, from other sides and in
motion. Give them nothing stronger than the picture shows: too much pore, freckle or shine looks wrong sooner than too
little.

- `…joint.whole <id>` puts the portraits beside the page and swaps one part after another, which shows the part that
  gives the character away.
- `…joint.close_ups <id>` does the same for each area of the head, with the maps it was drawn from underneath.
- `…joint.finished <workspace> --tag <tag> --id <id>` measures the likeness against limits.

What you see beside the picture outranks the numbers. For the shape, the joints and the cost of the finished model,
use `inspect-3d` as for any other asset.

## Mend the step that caused it

Follow the fault back from the page through the maps and the sculpt to the pictures, until you reach the first place
where it shows. If the picture already has it, the picture is what needs replacing. Before you change a step, test that
it is the cause: switch off that one thing and see whether the fault goes. Afterwards, check that what was right before
still is, run the pipeline on from that step, and add a test for the rule you changed.

Carry on while each pass brings the person visibly closer. When one doesn't, stop and say what is left, what causes it
and what it would take. Some of it lies in the pictures, and no amount of tuning further on will mend that.

- Read [references/head.md](references/head.md) when the face, skin, eyes or hair differ from the picture. It says which
  step makes which fault.
- Read [references/shape.md](references/shape.md) when the body, hands or ears came out wrong in the sculpt.
- Read [references/motion.md](references/motion.md) when a fault appears in expressions, speech or movement.

## Limits

- **Bare renders.** Never open, show, copy or send a bare render from the character studio. The programs read them by
  themselves. Use the dressed copies, the heads, or a check that prints only numbers. Bare clay, normals and depth are
  fine to look at. Tell any agent you hand work to the same. Nothing bare goes into a public repository.
- **Adults only.** Characters are adults and are described in plain, technical words.
- **Cost.** Ask before you rent a machine or order pictures, and say how many.
- **Held-out people.** `sanaa`, `lev`, `holdout_unseen_a` and `holdout_unseen_b` are there to show that the pipeline
  works on people it was not tuned on. Leave them alone while you develop.

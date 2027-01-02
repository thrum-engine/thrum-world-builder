# When a fault shows in movement

A movement can pass every collision check and still be wrong: a cheek that stays still in a smile, a foot that slides, the
wrong teeth showing. Watch the whole action first, at speed, and follow it through the body. A smile reaches the lids and
temples, and a reach moves the collarbone and the other foot.

`person.py … --list` names the steps and `--checks` runs only the checks. `…joint.fold_check` compares the folds of each
expression with the person's own pictures, and `…joint.mocap.verify` tests the finished animation files. For one layer
alone, run `node web/lab/<expressions|speech|softbody|presence>/check.mjs <id>`. Each says at the top what it measures.

## Find the layer

Look at rest first. An error in the resting face is easily taken for a wrong movement, and an exaggerated movement can
hide one. Then compare the movement with the recording or picture of the same action, seen from the same side, and
switch off one layer at a time: bones, expression, soft body, clothes.

Skull, teeth and eyeballs don't change shape or drift against each other. If they seem to, suspect the camera or the
picture before the character. Two drawn views of one expression can contradict each other, and then no shape can satisfy
both. Light can do the same: a fold that vanishes when the light moves to the other side was shade and not form.

A recording says what the performer did. Where this character's feet, hands and lips meet something has to be fitted to
their own body.

## Before you call it mended

- **Look between the poses.** Two clean poses can have a crossing between them. Go through the whole path, out and back,
  and through actions that happen together, such as speaking while blinking.
- **Look from the side and from below.** A mouth that is shut from the front can show teeth from there.
- **Look at the file the game loads,** at each level of detail. Export and interpolation can bring in faults the source
  doesn't have.
- **Hidden is not still.** If something was covered or couldn't be tracked, say that it is unknown.

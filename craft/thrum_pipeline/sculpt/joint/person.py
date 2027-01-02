"""Everything between the ten views of a person and the finished, moving character, in the right order. One command for anybody.

    python -m thrum_pipeline.sculpt.joint.person workspace/joint/ciara2 --tag v8 --id ciara-v8 --pictures ciara            build what is out of date
    python -m thrum_pipeline.sculpt.joint.person workspace/joint/ciara2 --tag v8 --id ciara-v8 --pictures ciara --list     only say what that would be
    … --only skin,portrait        these steps          … --from wrap      this step and everything that builds on it
    … --animate --performer NAME      fit bones, motion, soft tissue and fitted clothes to a finished studio sculpt
    … --animate --sheets DIRECTORY    also read approved dental and expression sheets
    … --only motion --performer NAME   measure this performer's films and solve them on this actor's rig
    … --checks                    only the checks      … --as-built       take everything as it stands now for up to date
    … --orphans                   files of this person that no step makes
    … --here 1 --there 2          how many steps at once on this Mac and on the rented machine

Every step names what it reads and what it makes. It runs when something it reads has other content than the last time it ran, or when something it makes is
missing, so a new ear costs minutes and a new body costs the whole way. Steps that do not wait for each other run at the same time. A step that fails stops only
what builds on it. The checks come last: each looks at the finished character and says how it stands beside the person's photographs or beside what a body can do.
What was done, when and how it ended is written to <ws>/<tag>/person/. Every program a step starts is watched there (watched/): what it opened without the step naming it stands at the end of
the step's log, because such a file is not noticed when it changes, does not reach the rented machine, and is missing for somebody new.

There is nothing about any one person in here, and nothing to set by hand. What a new person needs first are their pictures and films: see NEEDS.
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import hashlib
import json
import os
import re
import shlex
import subprocess as sp
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE, WATCH = "python -m thrum_pipeline.sculpt.joint.", "thrum_pipeline/sculpt/joint/watched"
NEEDS = """A new person needs, before the first run:
  a few lines about them          in scripts/cohort_h3_manifest.py
  {W}/views/                      ten views of the same body, from the Playground's turnaround
  workspace/studies/motion/       a multi-view library under {performer}/ or a legacy films.json entry
Pictures cost money and somebody has to look at them, so twice this stops and says what is wanted: for the sharp pictures the body needs, and for the skin that no
picture shows. workspace/studies/lead/person/pictures.txt has every choice and what to look at. {P}/ fills by that; talking films are asked for by "film wishes"."""


class Away(str):
    """A command that may run on the rented machine: no Blender, no Rust. It gets what its step reads and what the commands before it have made."""


class Page(Away):
    """One that looks at the page: the page of this person is sent along and drawn there. Only for a command that does not write what the page shows while it looks:
    it is served from a copy there."""


@dataclass(frozen=True)
class Step:
    name: str
    after: tuple[str, ...]  # steps whose results it reads
    reads: tuple[str, ...]  # files, folders or patterns; {W} workspace, {V} version, {P} pictures, {id}, {A} published character, {L} what the page loads
    makes: tuple[str, ...]  # a pattern stands for as many as there are, also none
    run: tuple[str, ...]
    gb: float = 1.0
    check: bool = False
    rounds: tuple[str, ...] = ()  # earlier steps that have read what this one makes over again: it closes a loop, so what it writes is no news for them

    local_gb: tuple[float, ...] = ()  # per command, for steps with both cheap and expensive parts

    incomplete: Callable[[dict], str] | None = None  # validate outputs discovered via a generated index

    checks_only: tuple[str, ...] = ()  # validation code which does not generate any of these outputs

    def reservations(self) -> tuple[float, ...]:
        if self.local_gb and len(self.local_gb) != len(self.run):
            raise ValueError(f"{self.name} needs a queue reservation for each command")
        return self.local_gb or (self.gb,) * len(self.run)


# What several steps read alike.
VIEWS = ("{W}/views/*.png", "{W}/cameras.json", "{W}/maps/*.png", "{W}/maps/*.json", "{W}/maps/*_depth.npy", "{W}/maps/closeup")
STAND = ("{V}/surface.npz", "{V}/detail_rest.npy", "{V}/refined_rest.json")
MASTER = ("{W}/match/master", "{P}/master/dressed_full.png")
SHARP = ("{P}/master/second/index.json", "{P}/master/second/*.png")
HEADS = ("{P}/head/index.json", "{P}/head/*.png")
BODY = ("{A}/character.glb", "{A}/actor.json")
SKINS = tuple("web/public/lab/skin/" + n for n in ("model.npz", "model.json", "camera.json", "shared.json"))  # what all skins share
NOTES = "workspace/studies/skin/"
SKIN = ("{L}/skin/{id}/skin.json", "{L}/skin/{id}/[!l]*.webp", "{L}/skin/{id}/*.gz")  # limbs.webp beside them belongs to "hand lines"
TONES = (NOTES + "parts_{who}_{tag}.json", NOTES + "places_{who}_{tag}.npz")  # what a baked skin still lacks beside the photographs, see "settle"
FLAT = ("{V}/wrap.npz", "{V}/wrap_arms.npz", "{V}/wrap_legs.npz")
BAKE = (*STAND, *VIEWS, *MASTER, *SHARP, "{P}/master/*.png", "{P}/head/index.json", "{P}/head/bald_*.png", "{P}/{pictures}_hand_back.png", "{P}/{pictures}_neutral.png", "{V}/actor/albedo.png", "{V}/creases.npz", "{V}/folded.png", *FLAT, *SKINS)
BAKED = (*SKIN, NOTES + "close_{who}.json", NOTES + "freckles_{who}.json", NOTES + "origin_{who}_{tag}.npz")

# After every `living person`, which writes own.json anew: the finest folds of each expression from its own photograph, and those that films have shown, where there are films.
FOLDS = (HERE + "fine_folds {id}", "test ! -f workspace/filmed/{id}_furrows.npz || " + HERE + "furrows page --id {id}")

STEPS = (
    Step("maps", (), ("{W}/views",), ("{W}/maps/front_normal.png", "{W}/cameras.json"), (Away(HERE + "maps {W}"),), 7),
    Step("face points", ("maps",), ("{W}/views", "{W}/maps/*_mask.png"), ("{W}/landmarks.pt",), (HERE + "landmarks {W}",), 5),
    # Somebody new has no sharp pictures yet, and those need a body to be framed by: a first fit without fine detail is enough. `pictures.go` does what is free, rents nothing, and
    # stops here (as a failed step) when somebody has to choose or a card has to draw; its log says what. For whoever has all their pictures it ends at once.
    Step("first body", ("face points",), ("{W}/landmarks.pt",), ("{V}/surface.npz",), ("test -e {V}/surface.npz || " + HERE + "run {W} --tag {tag} --to settle",), 8),
    Step("pictures for the body", ("first body",), ("{P}/words.json", "{P}/choices.json"), ("{P}/head/index.json",), (HERE + "pictures.go {pictures} --ws {ws} --tag {tag} --to 3",), 1),
    Step("closeups", ("maps", "pictures for the body"), ("{W}/views", "{P}/head/index.json", "{P}/head/bald_*.png", "{P}/sharp/*.png", "{P}/closeup/*.png"), ("{W}/maps/closeup",), (Away(HERE + "closeup {W} {P}"),), 7),
    Step("sculpt", ("face points", "closeups"), ("{W}/views", "{W}/cameras.json", "{W}/maps/*.png", "{W}/maps/*.json", "{W}/maps/*_depth.npy", "{W}/maps/closeup", "{W}/landmarks.pt", "{P}/head/bald_*.png", "{P}/sharp/*.png", "{P}/closeup/*.png"), ("{V}/ears_rest.npy", "{V}/nails_rest.npy", "{V}/nails.npz", "{V}/creases_rest.npy", "{V}/creases.npz", "{V}/detail_rest.npy", "{V}/surface.npz", "{V}/sculpt.glb", "{V}/scores.json"), (Away(HERE + "run {W} --tag {tag}"),), 8),
    Step("actor", ("sculpt",), ("{V}/detail_rest.npy", "{V}/surface.npz", "{V}/nails.npz", "{V}/creases.npz", *VIEWS, "{W}/views_colour/*.png", "{W}/snapshot.json"), ("{A}/character.glb", "{A}/actor.json", "{A}/flesh.*", "{V}/actor/albedo.png"),
         ("rm -f {V}/actor/albedo.png && " + HERE + 'actor {W} --tag {tag} --publish "{name}"', HERE + "publish {W} --tag {tag} --id {who} --name {Who}"), 5),
    Step("expressions", ("actor",), ("{A}/character.glb", "{P}/*_neutral.png", "{P}/*_34*.png", "{P}/*_smile_*.png", "{P}/*_laugh*.png", "{P}/*_surprise*.png"), ("{L}/expressions/{id}", "{V}/folded.png"),
         (HERE + "expressions build {W} --tag {tag} --name {id} --pictures {P}", HERE + "folds folded {W} --tag {tag} --name {id} --pictures {P}"), 4),
    # Of the close-ups drawn after her portraits, the one that shows the same freckles, no more and no fewer, in the same places. Where none does, it stops and asks for two more seeds.
    Step("close-ups agree", ("sculpt",), ("{P}/words.json", "{P}/head/bald_*.png", "{P}/master/dressed_full.png", "{W}/views/*.png", "{P}/master/second/drafts/*.png"),
         ("{P}/master/second/index.json", "{P}/master/second/agrees.json"), ("python -W ignore -m thrum_pipeline.sculpt.joint.pictures.agrees {pictures} take face face_front_west face_front_east face_west face_east neck",), 3, rounds=("closeups",)),
    Step("master", ("sculpt",), ("{V}/detail_rest.npy", "{V}/surface.npz", "{P}/master/dressed_full.png"), ("{W}/match/master/pose.npz", "{W}/match/master"), (HERE + "match {W} --tag {tag} --picture {P}/master/dressed_full.png --as master",), 5),
    # What the face looks like without the light that fell on it. It takes a rented card and a network that is not fetched unasked: without them this stops and says so.
    Step("delight", ("master", "close-ups agree"), (*STAND, "{V}/refined_rest.npy", *VIEWS, *MASTER, *SHARP, *HEADS), ("{W}/maps/delight.npz",), (HERE + "delight crops {W} --tag {tag} --pictures {P}", Away("test -d /root/opendelight || ( echo 'This machine lacks the network: 478 MB from its authors (delight.py, fetch). Somebody has to want that download; nothing was fetched.'; exit 1 ) && " + HERE + "delight run {W}")), 6,
         rounds=("closeups", "sculpt", "actor", "limbs", "delight")),
    # Where each close picture of the face was taken from needs the face finders of this Mac; after that the head's colour can be laid out on the rented machine.
    Step("cameras", ("delight",), (*STAND, *VIEWS, *MASTER, *SHARP, *HEADS), ("{W}/match/*.json",), ("rm -f {W}/match/*.json && " + HERE + "wrap {W} --tag {tag} --pictures {P} --cameras",), 6),
    Step("wrap", ("actor", "cameras"), (*STAND, *VIEWS, *MASTER, *SHARP, *HEADS, "{W}/match/*.json", "{W}/maps/delight.npz", "{V}/actor/albedo.png", "web/public/lab/skin/model.npz", "web/public/lab/skin/camera.json"),
         ("{V}/wrap.npz", "{V}/wrap.json", "{V}/wrap"), (Away(HERE + "wrap {W} --tag {tag} --pictures {P}"),), 10),
    Step("limbs", ("master", "close-ups agree"), (*STAND, "{W}/views/*.png", "{W}/cameras.json", "{W}/maps/*_mask.png", "{W}/maps/*_normal.png", *MASTER, "{P}/master/second/index.json", "{P}/master/second/*_half.png", "{P}/master/second/*_pigment.png",
          "{P}/master/inner/index.json", "{P}/master/inner/*_half.png", "{P}/sharp/index.json", "{P}/sharp/*_half.png", "{P}/sharp/*_mask.png", "web/public/lab/skin/camera.json"),
         ("{V}/wrap_arms.npz", "{V}/wrap_legs.npz"), (Away(HERE + "wrap_limbs {W} --tag {tag} --pictures {P}"),), 10),
    Step("skin", ("wrap", "limbs", "expressions"), (*BAKE, *TONES), BAKED, (Away(HERE + "skin_person {W} --tag {tag} --as {id} --pictures {P}"),), 6),
    Step("hand lines", ("sculpt",), ("{V}/creases.npz", "{V}/detail_rest.npy"), ("{L}/skin/{id}/limbs.webp", "{L}/skin/{id}/limbs.json"), (HERE + "creases {W} --tag {tag} --page {L}/skin/{id}",), 1.5),
    Step("portrait", ("skin",), (*STAND, "{V}/actor/albedo.png", *SKIN, *SKINS, "{P}/master/head.png", "{P}/head/hair_front*.png", "{P}/{pictures}_neutral.png", "{P}/master/second/face.png"), ("{A}/targets.json", "{A}/targets"),
         (HERE + "portrait {W} --tag {tag} --id {id} {portraits}",), 4),
    Step("skin again", ("portrait",), (*BAKE, *BAKED, *TONES, "{A}/targets.json", "{A}/targets"), (*SKIN, NOTES + "truth_{id}.npz"), (Away(HERE + "skin_person {W} --tag {tag} --as {id} --pictures {P} --steps truth,bake"),), 6, rounds=("portrait",)),
    # Lids take their colour from the finished skin, and hair hides the brows that are painted on a body as long as there is no such skin: both come after it.
    Step("eyes", ("actor", "skin again"), (*BODY, *STAND, "{P}/master/second/face.png", "{P}/{pictures}_neutral.png", "{P}/{pictures}_eye_macro_open.png", "{P}/{pictures}_eye_macro_profile.png", "{P}/{pictures}_eyes_*.png", *SKIN),
         ("{L}/eyes/{id}/lids.bin", "{L}/eyes/{id}", "{L}/hair/{id}/face.bin", "{L}/hair/{id}/face.json"), (HERE + "eyes_make {id}",), 6),
    Step("hair", ("actor", "skin"), (*BODY, "{P}/master/head.png", "{P}/master/dressed_full.png", "{P}/master/second/face.png", "{P}/head/index.json", "{P}/head/hair_*.png", "workspace/playground/cohort_{pictures}/project.json", "{L}/skin/{id}/skin.json"),
         ("{L}/hair/{id}/hair.bin", "{L}/hair/{id}/hair.json"), (HERE + "hair {id}",), 6),
    Step("mouth", ("actor",), ("{A}/character.glb", "{V}/surface.npz", "{P}/{pictures}_bared_*_half.png", "{P}/{pictures}_open_*_half.png", "{P}/*_cast.png", "thrum_pipeline/sculpt/joint/mouth_lips.py"), ("{L}/mouth/{id}", "workspace/studies/mouth/real/{id}/joint.npz"),
         (HERE + "mouth_fit {id}={ws}/{tag}", HERE + "mouth_moods {id}={ws}/{tag}", HERE + "mouth_lips {id} {P}", HERE + "mouth_data {id}={ws}/{tag}:workspace/studies/mouth/real/{id}/joint.npz"), 4),
    Step("motion", ("actor", "expressions"), ("workspace/studies/motion/{performer}/*.mp4", "workspace/studies/motion/films.json#{performer}",
         "workspace/studies/motion/{performer}/*.json", "workspace/studies/motion/{performer}/*.performance.npz", *BODY,
         "thrum_pipeline/sculpt/joint/mocap/*.py", ".cache/body83/*landmarker*.task", ".cache/face_landmarker.task",
         "{L}/expressions/{id}/pictures/Calm.jpg", "{L}/expressions/{id}/pictures/Smile.jpg", "{L}/expressions/{id}/pictures/SmileTeeth.jpg"),
         ("{L}/motion/{id}/clips.json", "{L}/motion/{id}"), (HERE + "mocap.fit {id} look --performer {performer}", HERE + "mocap.fit {id} --performer {performer}", HERE + "mocap.span {id}"), 6),
    Step("flesh", ("actor",), ("{A}/character.glb", "thrum_pipeline/sculpt/joint/softbody/*.py", "thrum_pipeline/sculpt/joint/playground.py"),
         ("{L}/softbody/{id}/flesh.bin", "{L}/softbody/{id}", "{L}/playground/tissue-{id}.bin"), (HERE + "softbody {id}",), 3),
    Step("clothing", ("flesh", "motion"), ("{A}/character.glb", "{L}/softbody/{id}/flesh.bin", "{L}/motion/{id}/clips.json"), ("{L}/clothing/{id}/outfit.bin", "{L}/clothing/{id}/under.bin", "{L}/clothing/{id}"),
         tuple(HERE + "clothing {W} --tag {tag} --publish {id} --only " + k for k in ("under", "sport", "outfit", "light", "dress", "portrait")), 3),  # half an hour to 45 minutes with the trials in all clips
    Step("voice", ("actor",), ("thrum_pipeline/sculpt/joint/speech/cast.json#cast/{who}", "workspace/downloads/cmudict/cmudict.dict",
         "workspace/studies/speech/aligner.pkl", "workspace/studies/speech/learned.npz"),
         ("{L}/speech/{who}/speech.json", "{L}/speech/{who}"), (HERE + 'speech person {id} "{about}"',), 3),
    # Teeth and gum with the sizes a dentist would measure, each tooth where the pictures of her open mouth show it. The packed mouth is made once more from them.
    Step("crowns", ("mouth",), ("workspace/studies/mouth/real/{id}/joint.npz", "workspace/studies/mouth/real/{id}/views.json", "{P}/{pictures}_bared_*.png", "workspace/studies/mouth/real/{id}/seen/moments.npz",
         "thrum_pipeline/sculpt/joint/dental_observations.py", "workspace/studies/teeth/real/{id}/films.json",
         "workspace/studies/teeth/real/{id}/film/moments.npz", "workspace/studies/teeth/real/{id}/film/*_film.jpg"),
         ("workspace/studies/mouth/real/{id}/crowns.json", "{L}/mouth/{id}"),
         (HERE + "dental_observations {id}={ws}/{tag} workspace/studies/mouth/real/{id}/seen --films", HERE + "mouth_teeth {id}",
          HERE + "mouth_data {id}={ws}/{tag}:workspace/studies/mouth/real/{id}/joint.npz"), 4.5, rounds=("mouth",)),
    # What nobody has filmed yet is wished for here; the films themselves cost money and somebody has to look at them. Without any, a person speaks and moves by what others' films have taught.
    Step("film wishes", ("voice",), ("thrum_pipeline/sculpt/joint/speech/cast.json#cast/{who}",), (), ("python -W ignore -m thrum_pipeline.sculpt.joint.speech wishes {who}",), 1),
    Step("talking films", ("film wishes",), ("thrum_pipeline/sculpt/joint/speech/aperture.py",
         "{P}/{who}_say_*.mp4", "{P}/{who}_hear_*.mp4", "{P}/{who}_two_*.mp4", "workspace/filmed/{who}_*_aperture.npz"),
         ("workspace/filmed/{who}_*_clean.npz", "workspace/filmed/{who}_*_aperture.npz"),
         ("python -W ignore -m thrum_pipeline.sculpt.joint.speech films {who}",), 0.3, rounds=("voice",)),
    Step("films followed", ("sculpt", "talking films"), ("{P}/{pictures}_*.mp4", "workspace/filmed/{who}_*_clean.npz", "{V}/detail_rest.npy"), ("workspace/filmed/{who}_*_dense.npz",),
         (Away(HERE + "dense read {W} {P}/{pictures}_*.mp4 --tag {tag}"),), 8),
    Step("film shapes", ("expressions", "films followed"), ("workspace/filmed/{who}_*_dense.npz", "workspace/filmed/{who}_*_clean.npz", "{V}/detail_rest.npy", "{L}/expressions/space.json", "{L}/expressions/{id}/face.json"), (),
         (HERE + "dense_beside {W} --tag {tag} --id {id}",), 4),
    Step("living", ("film shapes", "skin"), ("{L}/expressions/{id}", "{L}/skin/{id}/skin.json"), ("{L}/living/{id}",), (HERE + "living poses {id}", HERE + "living person {id} --pictures {pictures}", *FOLDS), 4),
    Step("page", ("actor",), ("{A}/character.glb",), (), (HERE + "playground {id}",), 3),
    Step("whole portrait", ("skin again", "master"), (*STAND, "{V}/actor/albedo.png", *SKIN, *SKINS, *MASTER), ("{A}/controls.json",), (HERE + "portrait {W} --tag {tag} --id {id} --book controls.json --whole dressed_full {P}/master/dressed_full.png",), 6),
    # The light of the portraits is read from the skin, so it is read once more from the finished one; and what colour all of it has in common belongs to the skin (white.py).
    Step("lamps", ("skin again", "hair", "clothing", "page"), (*SKIN, "{L}/hair/{id}/hair.bin", "{P}/head/hair_front*.png", "{P}/master/head.png"), ("{A}/targets.json",), (HERE + "skin_light_page {id} {portraits} --apply",), 3.5, rounds=("skin again",)),
    # Down is brought to the strength it has in the portrait by drawing the page beside it, twice, so it needs the portrait's lamp.
    Step("down", ("lamps", "limbs"), (*BODY, *STAND, "{A}/targets.json", "{L}/hair/{id}/hair.bin", *SHARP, "{P}/sharp/index.json", "{P}/sharp/*_arm_*.png"), ("{L}/hair/{id}/down.bin", "{L}/hair/{id}/down.json", "{V}/down_field.npz"),
         (HERE + "down {W} --tag {tag} --id {id} --pictures {P} --rounds 2",), 6),
    # The single hairs that fly round the outline: counted in all pictures, then the page drawn beside the portraits, in their light, until as many fly there.
    Step("loose hairs", ("lamps",), (*BODY, "{A}/targets.json", "{L}/hair/{id}/hair.bin", "{L}/hair/{id}/hair.json", "{P}/master/head.png", "{P}/master/dressed_full.png", "{P}/head/index.json", "{P}/head/hair_*.png"),
         ("{L}/hair/{id}-stray/stray.json", "workspace/studies/hair/{pictures}/stray.json"), (HERE + "hair_stray {id}", Page(HERE + "hair_stray {id} --beside")), 4),
    Step("whole lamp", ("lamps", "whole portrait"), (*SKIN, "{P}/master/dressed_full.png"), ("{A}/controls.json",), (HERE + "skin_light_page {id} dressed_full --book controls --figure --apply",), 3.5),
    Step("white", ("lamps", "whole lamp"), (*SKIN, "{A}/targets.json", "{A}/controls.json"), ("{A}/white.json",), (HERE + "white {id}",), 1, rounds=("portrait", "skin again", "whole portrait", "lamps", "whole lamp", "down", "white")),
    Step("rest", ("white", "down", "eyes", "mouth", "hair", "living", "clothing", "page"), ("{A}/targets.json", "{A}/targets/head.jpg", "{L}/expressions/{id}/face.json"), ("{L}/expressions/{id}/rest.json",), (HERE + "rest_pose {id} --photo head",), 3, rounds=("wrap", "cameras")),
    # A skin baked from pictures alone still differs from the photographs by what the page adds to it. The finished page is laid beside them and says what is missing; then the skin is baked again. Twice.
    Step("settle", ("rest",), (*BAKE, *BAKED, NOTES + "truth_{id}.npz", "{A}/targets.json", "{A}/controls.json", "{L}/expressions/{id}/rest.json", "{L}/hair/{id}"), (*SKIN, *TONES),
         (HERE + "skin_settle {W} --tag {tag} --id {id} --pictures {P}", Away(HERE + "skin_person {W} --tag {tag} --as {id} --pictures {P} --steps bake")) * 2, 6,
         rounds=("skin", "portrait", "skin again", "whole portrait", "lamps", "whole lamp", "white", "living")),
    Step("mouth line", ("settle",), ("{L}/expressions/{id}/rest.json", *SKIN, "{A}/targets.json"), ("{L}/mouth/{id}/portrait.json",), (HERE + "mouth_portrait {id}",), 3.5),
    Step("living again", ("mouth line",), ("{L}/expressions/{id}/rest.json", "{L}/skin/{id}/face.webp", "{L}/mouth/{id}/portrait.json"), ("workspace/studies/living/poses/{id}_deeper.npz",),
         (HERE + "line_depth {id} --pictures {pictures} --body {ws}/{tag}", HERE + "living person {id} --pictures {pictures}", *FOLDS), 4),
    Step("films laid", ("mouth line", "talking films"), ("{A}/character.glb", "{L}/skin/{id}/pigment.webp", "{L}/hair/{id}/hair.bin", "workspace/filmed/{who}_say_*_clean.npz"), ("{A}/filmed*.json", "{A}/filmed"), (HERE + "filmed person {W} --tag {tag} --id {id} --pictures {pictures}",), 4),
    # The lips' depth and tint belong to the skin they were measured on: after every new skin this runs again, or the page leaves them out.
    Step("lips", ("mouth line", "films laid"), ("{L}/skin/{id}/skin.json", "{A}/filmed*.json", "{A}/targets.json"), ("{L}/mouth/{id}/portrait.json",), (HERE + "mouth_section {id}",), 3.5),
    # ---- checks: each ends with 0 or says what is wrong
    Step("check: lids", ("expressions",), (), (), ("node web/lab/expressions/check.mjs {id}",), 1, check=True),
    Step("check: lips", ("mouth", "expressions", "voice", "lips"), (), (), ("node web/lab/speech/check.mjs {id}",), 2.5, check=True),
    Step("check: lines", ("films laid",), (), (), ("python -W ignore -m thrum_pipeline.sculpt.joint.speech beside {id}",), 2, check=True),
    Step("check: talking", ("films laid", "lips"), (), (), (HERE + "filmed check {id}",), 4, check=True),
    Step("check: folds", ("living again",), (), (), (HERE + "fold_check {id} --pictures {pictures} --draw",), 4, check=True),
    Step("check: films", ("film shapes",), (), (), (HERE + "dense judge --id {id}",), 1, check=True),
    Step("check: body language", ("motion", "voice", "clothing"), (), (), ("node web/lab/presence/check.mjs {id} 5 --talk --top",), 1, check=True),
    Step("check: flesh", ("flesh", "motion", "clothing"), (), (), ("node web/lab/softbody/check.mjs {id}",), 1, check=True),
    Step("check: eyes", ("eyes", "living again"), (), (), (HERE + "eyes_check {id}",), 3, check=True),
    Step("check: skin", ("living again", "whole portrait"), (), (), (HERE + "skin_even {id}",), 3.5, check=True),
    Step("check: skin settled", ("living again", "settle"), (), (), (HERE + "skin_settle {W} --tag {tag} --id {id} --pictures {P} --check",), 6, check=True),
    Step("check: hair", ("living again", "whole portrait"), (), (), (HERE + "hair_even {id}",), 3.5, check=True),
    Step("check: loose hairs", ("loose hairs", "living again"), ("workspace/studies/hair/{pictures}/stray.json", "{A}/targets.json"), (), (Page(HERE + "hair_stray {id} --check"),), 4, check=True),
    Step("check: down", ("down", "living again"), (), (), (HERE + "down {W} --tag {tag} --id {id} --pictures {P} --check",), 5, check=True),
    Step("check: likeness", ("mouth line", "living again", "whole portrait"), (), (), (HERE + "finished {W} --tag {tag} --id {id} --whole dressed_full",), 3.5, check=True),
)


class Book:
    """What was read when a step last ran, by content."""

    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.lock = folder, threading.Lock()
        self.done = json.loads((folder / "state.json").read_text()) if (folder / "state.json").is_file() else {}
        self.known = json.loads((folder / "hashes.json").read_text()) if (folder / "hashes.json").is_file() else {}

    def content(self, f: Path) -> str:
        s = f.stat()
        key, stamp = str(f), [s.st_size, s.st_mtime_ns, s.st_ctime_ns]
        with self.lock:
            old = self.known.get(key)
        if old and old[:-1] == stamp:
            return old[-1]
        h = hashlib.sha1()
        with f.open("rb") as r:
            for part in iter(lambda: r.read(1 << 22), b""):
                h.update(part)
        with self.lock:
            self.known[key] = [*stamp, h.hexdigest()]
        return self.known[key][-1]

    def reading(self, paths: list[str]) -> dict[str, str]:
        """Every file that these stand for, by content. `book.json#name` stands for one entry of a file that many people share."""
        out = {}
        for p in paths:
            p, _, part = p.partition("#")
            for g in sorted(glob.glob(str(ROOT / p))):
                g = Path(g)
                if part:
                    contents = json.loads(g.read_text())
                    entry = contents.get(part)
                    if part.startswith("cast/"):
                        # The cast is nested. Include only the referenced voices,
                        # lines and their directions from the shared dictionaries.
                        actor = contents["cast"].get(part[5:]) or {}
                        lines = {k: contents["lines"][k] for k in actor.get("lines", [])}
                        voices = {k: contents["voices"][k] for k in actor.get("voices", [])}
                        moods = {line["mood"]: contents["moods"][line["mood"]] for line in lines.values()}
                        entry = [actor, lines, voices, moods]
                    out[f"{g.relative_to(ROOT)}#{part}"] = hashlib.sha1(json.dumps(entry, sort_keys=True).encode()).hexdigest()
                    continue
                for f in [g] if g.is_file() else sorted(q for q in g.rglob("*") if q.is_file() and not q.name.startswith(".")):
                    out[str(f.relative_to(ROOT))] = self.content(f)
        return out

    def knows(self, name: str, reads: list[str], written: list[str]) -> None:
        """A later step has made some of what `name` read over again, as the table wants it."""
        old = self.done.get(name)
        if old and old["ok"] and isinstance(old["read"], dict):
            now = self.reading(reads)
            fresh = {k: v for k, v in now.items() if k in old["read"] and k.partition("#")[0] in written}
            self.note(name, **{**old, "read": {**old["read"], **fresh}})

    def note(self, name: str, **facts) -> None:
        with self.lock:
            self.done[name] = facts
            (self.folder / "state.json").write_text(json.dumps(self.done, indent=1))
            (self.folder / "hashes.json").write_text(json.dumps(self.known))


def words(ws: Path, tag: str, who: str, pictures: str, about: str, performer: str | None = None) -> dict[str, str]:
    subject = re.sub(r"-v\d+$", "", who)
    p = f"workspace/studies/pictures/{pictures}"
    shots = [f"{p}/master/head.png", *sorted(str(Path(f).relative_to(ROOT)) for f in glob.glob(str(ROOT / p / "head/hair_front*.png")) if "_half" not in f and "pigment" not in f), f"{p}/{pictures}_neutral.png", f"{p}/master/second/face.png"]
    return {"W": str(ws), "V": f"{ws}/{tag}", "ws": ws.name, "tag": tag, "id": who, "who": subject, "Who": subject.title(), "performer": performer or subject, "name": who.replace("-", " ").capitalize(), "pictures": pictures, "P": p,
            "A": f"web/public/actors/{who}", "L": "web/public/lab", "about": about, "portraits": " ".join(s for s in shots if (ROOT / s).is_file())}


def there(path: str) -> bool:
    return "*" in path or (ROOT / path.partition("#")[0]).exists()


def idle(step: Step, w: dict) -> bool:
    """Whether a step that works through as many files as there are, films above all, finds none. Its first entry says which."""
    first = step.reads[0].format(**w) if step.reads else ""
    return "*" in first and not glob.glob(str(ROOT / first))


def orphans(w: dict) -> list[str]:
    """What the pages load for this person and no step says it makes: it would be missing on anybody new."""
    made = [p.format(**w) for s in STEPS for p in s.makes]
    out = []
    for root in [ROOT / w["A"], *sorted((ROOT / w["L"]).glob(f"*/{w['id']}")), ROOT / w["L"] / "speech" / w["who"]]:
        for f in sorted(q for q in root.rglob("*") if q.is_file() and not q.name.startswith(".")):
            r = str(f.relative_to(ROOT))
            if not any(r == m or r.startswith(m.rstrip("/") + "/") or fnmatch.fnmatch(r, m) for m in made):
                out.append(r)
    return out


def stale(step: Step, w: dict, book: Book) -> str:
    """Why a step has to run, or nothing."""
    gone = [p for p in step.makes if not there(p.format(**w))]
    if gone and not idle(step, w):
        return "missing: " + ", ".join(p.format(**w) for p in gone)
    old = book.done.get(step.name)
    if not old:
        return "never ran through this command"
    if not old["ok"]:
        return "failed the last time"
    if not isinstance(old["read"], dict):
        return "noted by an older form of this command; --as-built takes it as it is"
    now = book.reading([p.format(**w) for p in step.reads])
    news = sorted(f for f in {*now, *old["read"]} if f not in step.checks_only and now.get(f) != old["read"].get(f))
    if not news:
        return step.incomplete(w) if step.incomplete else ""
    return "changed: " + ", ".join(news[:3]) + (f" and {len(news) - 3} more" if len(news) > 3 else "")


def among(path: str, named: list[str]) -> bool:
    return any(path == m or path.startswith(m.rstrip("/") + "/") or fnmatch.fnmatch(path, m) for m in named)


def existing(patterns) -> list[str]:
    return sorted({str(Path(f).relative_to(ROOT)) for p in patterns for f in glob.glob(str(ROOT / p))})


def opened(files: Path) -> dict[str, list[str]]:
    """What the programs of a step have read (r), written (w) and looked for in vain (?), see watched/."""
    out: dict[str, dict[str, None]] = {"r": {}, "w": {}, "?": {}}
    for line in files.read_text().splitlines() if files.is_file() else ():
        kind, _, path = line.partition(" ")
        if kind in out and path.startswith(("workspace/", "web/public/", ".cache/gnm/prediction_models/")) and not path.endswith(("turns.json", ".new")) and "/person/" not in path:
            out[kind][path] = None
    return {k: list(v) for k, v in out.items()}


def unnamed(step: Step, w: dict, files: Path, far: list[str] = ()) -> dict[str, list[str]]:
    """What the table does not say about a step. A step that says too little is not run again when it should be, and lacks files on the rented machine."""
    did, reads, makes = opened(files), [p.format(**w) for p in step.reads], [p.format(**w) for p in step.makes]
    made, reads = set(did["w"]), [p.partition("#")[0] for p in reads]
    return {"reads, and the step does not name it": [f for f in did["r"] if f not in made and not among(f, reads + makes) and (ROOT / f).is_file()],
            "makes, and the step does not name it": [f for f in did["w"] if not among(f, makes) and (ROOT / f).is_file()],
            "made on the rented machine and not brought back, because the step does not name it": [f for f in far if not among(f, makes) and not (ROOT / f).is_file()],
            "looked for in vain": [f for f in did["?"] if f not in made and not (ROOT / f).exists() and not among(f, makes)]}


def commands(step: Step) -> list[tuple[type, list[str]]]:
    """The commands of a step in order, those together that may follow each other on the rented machine: str is one for this Mac, else Away or Page."""
    out: list[tuple[type, list[str]]] = []
    for line in step.run:
        if type(line) is not str and out and out[-1][0] is type(line):
            out[-1][1].append(line)
        else:
            out.append((type(line), [line]))
    return out


ROOM = {True: threading.Semaphore(3), False: threading.Semaphore(3)}  # steps at once on the rented machine and here


def launch(command: list[str], out, files: Path) -> int:
    out.write(f"$ {shlex.join(command)}\n")
    out.flush()
    env = {**os.environ, "THRUM_OFFLINE": "1", "PYTHONUNBUFFERED": "1", "PYTHONPATH": f"{ROOT / WATCH}{os.pathsep}{ROOT}", "THRUM_WATCH": str(files), "THRUM_WATCH_TOP": str(ROOT),
           "NODE_OPTIONS": f"--require={ROOT / WATCH}/watched.cjs"}
    return sp.run(command, cwd=ROOT, stdout=out, stderr=sp.STDOUT, env=env).returncode


def perform(step: Step, w: dict, book: Book, machine: bool) -> bool:
    log = book.folder / f"{step.name.replace(': ', '_').replace(' ', '_')}.log"
    files, brought, where, worked, far_made = log.with_suffix(".files"), log.with_suffix(".there"), [], 0.0, []
    reads, makes = ([p.format(**w) for p in q] for q in (step.reads, step.makes))
    now = lambda: time.strftime("%Y-%m-%d %H:%M")
    if idle(step, w):
        log.write_text(f"nothing to work on: there is no {reads[0]}\n")
        book.note(step.name, ok=True, read=book.reading(reads), seconds=0, when=now() + " nothing to work on")
        return True
    files.unlink(missing_ok=True)

    def ended(code: int) -> bool:
        book.note(step.name, ok=False, code=code, read="", seconds=round(worked), where=" and ".join(dict.fromkeys(where)), when=now())
        return False

    budget = iter(step.reservations())
    with log.open("w") as out:
        for far, lines in commands(step):
            memory = [next(budget) for _ in lines]
            code, said = 75, [line.format(**w) for line in lines]
            if far is not str and machine:
                here = existing([*(p.partition("#")[0] for p in reads), *opened(files)["w"]])
                back = [*makes, str(brought.relative_to(ROOT))]  # as many of these as there are: a pattern may stand for none
                watch = f"mkdir -p {brought.parent.relative_to(ROOT)} && rm -f {back[-1]} && export THRUM_WATCH=$PWD/{back[-1]} THRUM_WATCH_TOP=$PWD PYTHONPATH=$PWD/{WATCH}:$PWD"
                with ROOM[True]:
                    began = time.time()
                    code = launch(["python3", "thrum_pipeline/sculpt/joint/away.py", *(["--page", w["id"]] if far is Page else []), "--with", *here, "--get", f"$(ls -d {' '.join(back)} 2>/dev/null)", "--", " && ".join([watch, *said])], out, Path(os.devnull))
                if code != 75:
                    worked += time.time() - began
                    where.append(os.environ.get("THRUM_POD", "rented machine"))
                if brought.is_file():
                    far_made += opened(brought)["w"]
                    with files.open("a") as f:
                        f.write(brought.read_text())
                    brought.unlink()
            if code == 75:  # it belongs here, or no machine is up
                where.append("here")
                for c, gb in zip(said, memory, strict=True):
                    c = re.sub(r"(^|\|\| |&& )python ", r"\1.venv/bin/python ", c)
                    with ROOM[False]:
                        began = time.time()
                        code = launch(["python3", "thrum_pipeline/sculpt/joint/turn.py", "--gb", str(gb), "--name", f"person {w['id']}", "--", "sh", "-c", c], out, files)
                    worked += time.time() - began
                    if code:
                        break
            if code:
                return ended(code)
        if gone := [p for p in makes if not there(p)]:
            out.write(f"\n[person] it ended well, but there is no {', '.join(gone)}\n")
            return ended(1)
        out.flush()
        waited = sum(int(n) for n in re.findall(r"^\[turn\] waited (\d+) s", log.read_text(errors="replace"), re.M))
        for what, some in unnamed(step, w, files, far_made).items():
            if some:
                out.write(f"\n[person] {len(some)} times {what}:\n" + "\n".join(f"  {f}" for f in some[:200]) + "\n")
    book.note(step.name, ok=True, read=book.reading(reads), seconds=round(worked - waited), waited=waited, where=" and ".join(dict.fromkeys(where)), when=now())
    written = {*existing(makes), *opened(files)["w"]}
    for s in STEPS:
        if s.name in step.rounds:
            book.knows(s.name, [p.format(**w) for p in s.reads], written)
    return True


def animation_steps(w: dict, sheets: Path | None, *, voice: bool = False) -> tuple[Step, ...]:
    """Local continuation of a studio sculpt. Reuse its fitted surface and approved colour.

    Keep a separate build record. This graph has no provider or rented-machine
    commands and does not change the studio sheets, hair, portraits or light.
    """
    from dataclasses import replace

    original = {s.name: s for s in STEPS}
    source = "thrum_pipeline/sculpt/joint/"
    fitted = "workspace/studies/mouth/real/{id}"
    # The published cheeks can differ from the bald calibration surface.
    # Record both paths so adding or retiring a portrait fit invalidates the run.
    final = "{V}/form_rest.npy"
    rest = final if there(final.format(**w)) else "{V}/detail_rest.npy"
    steps = [
        Step("rig", (), ("{V}/detail_rest.npy", final, "{V}/surface.npz", "{V}/actor/albedo.png",
                         "{V}/nails.npz", "{V}/creases.npz", "{W}/basewear.txt", "{W}/snapshot.json",
                         source + "actor.py", source + "form.py", source + "softbody/subject.py", "thrum_pipeline/export/*.py",
                         "thrum_pipeline/cast/motion.py"), BODY,
             (HERE + 'actor {W} --tag {tag} --publish "{name}" --fit-rig',), 5),
        replace(original["flesh"], after=("rig",), reads=(*BODY, source + "softbody/*.py", source + "playground.py", "web/lab/softbody/flesh.rs")),
    ]
    lid_steps = ()
    if sheets is not None:
        from .performance_refs import layout, selected

        folders = selected(sheets)
        dest, record, mapping = layout(w["who"], folders, ROOT / "workspace/performance/refs")
        w["sheets"] = shlex.quote(str(sheets))
        w["reference"] = str(dest.relative_to(ROOT))
        inputs = tuple(str((v / f).relative_to(ROOT)) for k, v in folders.items()
                       for f in (k + ".png", "order_" + k + ".json", k + "_check.json"))
        ref = "{reference}/{who}"
        frames = tuple(ref + "/{who}_" + mapping[s][k] + tail for s in record for k in record[s]["boxes"]
                       for tail in (".png", "_half.png"))
        neutral = "{P}/{who}_neutral.png"
        cast = "{P}/{pictures}_cast.png"
        if there(cast.format(**w)):
            shut = "{P}/{pictures}_eyes_closed.png"
            lid_steps = ("fitted lids",)
            steps.append(Step(
                "fitted lids", ("rig",),
                (*BODY, *STAND, final, cast, shut, "{V}/onto_cast.json", "{V}/lids_short.json",
                 "{V}/nails.npz", "{L}/skin/{id}/skin.json", "{L}/skin/{id}/pigment.webp",
                 "{L}/skin/model.npz", source + "animation_lids.py", source + "eyelids.py"),
                ("{L}/eyes/{id}/lids.bin", "{L}/eyes/{id}/lids.json"),
                (HERE + "animation_lids {W} {tag} {id} " + cast + " " + shut,), 6))
        # A sharper redraw may be a different mouth. Use the same casting
        # for the line, pigment boundary, creases, corners and brightness.
        portraits = cast if there(cast.format(**w)) else " ".join(
            [ref + "/{who}_neutral.png", *([neutral, "--portrait", neutral] if there(neutral.format(**w)) else [])])
        steps.extend([
            Step("performance pictures", (), (*inputs, source + "performance_refs.py"),
                 ("{reference}/observations.json", "{reference}/picks.json", *frames),
                 (HERE + "performance_refs {who} {sheets}",), 4),
            Step("expressions", ("rig", "performance pictures"),
                 (*BODY, *STAND, final, *frames, source + "expressions.py", source + "folds.py",
                 source + "lips_in.py", source + "expression_library.py"),
                 ("{L}/expressions/{id}/face.bin", "{L}/expressions/{id}/face.json", "{L}/expressions/{id}/pictures"),
                 (HERE + "expressions build {W} --tag {tag} --name {id} --pictures " + ref,), 8),
            Step("mouth", ("rig", "performance pictures"), (*BODY, *STAND, final, *frames, neutral, cast, source + "mouth*.py", source + "lip_boundary.py", source + "teeth.py", source + "film.py"),
                 (fitted + "/joint.npz", fitted + "/moods.json", fitted + "/lips.png", fitted + "/lips.json", fitted + "/views.json"),
                 (HERE + "mouth_fit {id}={ws}/{tag} --pictures {reference}",
                  HERE + "mouth_moods {id}={ws}/{tag} --pictures {reference}",
                  HERE + "mouth_lips {id} " + portraits), 4),
            Step("crowns", ("mouth",), (fitted + "/joint.npz", fitted + "/moods.json", fitted + "/lips.png",
                 fitted + "/lips.json", fitted + "/views.json", source + "dental_observations.py",
                 *(source+"mouth"+name+".py" for name in (
                     "", "_teeth", "_anatomy", "_contact", "_gum", "_occlusion", "_data", "_tongue",
                     "_scatter", "_binding"))),
                 (fitted + "/crowns.json", "{L}/mouth/{id}/fitted.bin", "{L}/mouth/{id}/fitted.json",
                 fitted + "/seen/base_mesh.npz", fitted + "/seen/base_open.npz", fitted + "/seen/base.json"),
                 (HERE + "dental_observations {id}={ws}/{tag} " + fitted + "/seen",
                  HERE + "mouth_teeth {id} --without {who}_smile_teeth",
                  HERE + "mouth_data {id}={ws}/{tag}:" + fitted + "/joint.npz"), 5),
            Step("living", ("expressions",), ("{L}/expressions/{id}/face.bin", "{L}/expressions/{id}/face.json",
                 "{L}/skin/{id}/skin.json", source + "living.py", source + "fine_folds.py"),
                 ("{L}/living/{id}/own.bin", "{L}/living/{id}/own.json", "{L}/living/{id}/moods.webp", "{L}/living/{id}/lines.webp"),
                 (HERE + "living poses {id}", HERE + "living person {id} --pictures " + ref,
                  HERE + "fine_folds {id}"), 4)
        ])
    # A signed capture library supplies the original rehearsal recordings.
    # Rebuilding those voices would invalidate the films' exposure clocks.
    from .speech import capture
    folder = capture.library(w["who"], ROOT / "workspace/studies/speech")
    archive = str(folder.parent.relative_to(ROOT) / "{who}")
    captured = (folder / "takes.json").is_file()
    if captured:
        if sheets is None:
            raise ValueError("A captured performance needs the actor's face and expression sheets (--sheets)")
        # Staleness and --from visit steps in order. The capture must be
        # visited before the crown fit which consumes its observations.
        idx = next(i for i,s in enumerate(steps) if s.name == "crowns")
        from .speech import binding, comparison
        from .speech.replay import pending
        movies = comparison.outputs(folder)
        cold = pending(w["who"], folder, ROOT / "workspace/filmed")
        # A recorded performance can carry the original pair that supplied
        # its first frame. Use those exact pixels throughout the build.
        manifest = json.loads((folder / "takes.json").read_text())
        originals = ()
        if "master" in manifest:
            from .speech.capture import safe
            pair = archive + "/master/" + safe(manifest["master"])
            originals = (pair + "/head.png", pair + "/profile.png")
            mouth = next(i for i, step in enumerate(steps) if step.name == "mouth")
            before = steps[mouth]
            steps[mouth] = replace(before, reads=(*before.reads, *originals),
                                   run=tuple(HERE + "mouth_lips {id} " + originals[0]
                                             if c.startswith(HERE + "mouth_lips ") else c for c in before.run))
        # Give the next job in the shared queue a turn between films.
        # Each measurement exits before the next loads the GPU models.
        ids = sorted(Path(m).stem for m in movies) if cold is None else sorted(cold)
        measure = tuple(HERE + "speech.replay {who} --measure " + key for key in ids)
        performance = Step(
            "captured speech", ("expressions",),
            (*(archive + "/*." + suffix for suffix in ("json", "wav", "mp4")),
             archive+"/observations/*.npz", archive+"/observations/index.json", *originals,
             "{V}/detail_rest.npy", final, source+"speech/*.py", source+"lip_boundary.py", source+"film_reader.py",
             source+"face_reader.py", source+"filmed.py", source+"mouth_edges.py", source+"mocap/recording.py"),
            ("{L}/speech/{id}/speech.json", "{L}/speech/{id}", "web/.local-reference/{id}/index.json",
             *("web/.local-reference/{id}/" + name for name in movies)),
            (*measure, HERE + "speech.replay {who} --actor {id} --rest " + rest + " --measured-only",
             HERE + "speech.comparison {who} --actor {id}"),
            17 if measure else 5, local_gb=(*([17] * len(measure)), 5, 1),
            # These commands produce the reviewed inputs. Frozen films
            # and transcripts already carry their own fingerprints.
            checks_only=(source+"speech/archive.py", source+"speech/direct.py"),
            incomplete=lambda v: binding.incomplete(
                ROOT / v["L"] / "speech" / v["id"], v["id"], ROOT / rest.format(**v), folder, ROOT / "workspace/filmed"))
        # The mouth solve in turn uses only labelled exposures whose identity
        # and calibration were checked by that recording step.
        old = steps[idx]
        steps.insert(idx, performance)
        commands = []
        for command in old.run:
            if command.startswith(HERE + "mouth_teeth "):
                command += " --edge-library {id}"
            if originals and command.startswith(HERE + "mouth_data "):
                command += " --master-library " + archive
            commands.append(command)
        portrait = ("{L}/mouth/{id}/portrait.json",) if originals else ()
        # A rebuilt surface may have an unchanged transcript and clock.
        # Track the material measurement and the two-view solver here,
        # since these modules only run when binding the finished bite.
        lip_fit = tuple(source+name+".py" for name in (
            "mouth_master", "mouth_registration", "mouth_seating", "mouth_field", "mouth_closure", "mouth_meter",
            "mouth_membrane", "mouth_patch", "mouth_motion", "mouth_folds", "mouth_roll", "mouth_performance",
            "speech/lip_prior", "speech/lip_flow", "speech/lip_capture", "speech/lip_colour",
        )) if originals else ()
        steps[idx+1] = replace(old, after=(*old.after, "captured speech"),
                              reads=(*old.reads, "{L}/speech/{id}/speech.json", source+"mouth_edges.py",
                                     source+"mouth_calibration.py", source+"mouth_incisal.py", source+"mouth_margin.py",
                                     *originals, *lip_fit, *(("{A}/targets.json",) if originals else ())),
                              makes=(*old.makes, *portrait), run=tuple(commands))
    elif voice:
        steps.append(replace(original["voice"], after=("rig",),
                             run=(HERE + "speech person {id} " + shlex.quote(w["about"]).replace("{", "{{").replace("}", "}}"),)))
    if sheets is not None:
        idx = next(i for i, step in enumerate(steps) if step.name == "living")
        lines = steps[idx]
        sources = " --sources speech" if captured else " --sources photos"
        lines = replace(lines, run=tuple(c + sources if c.startswith(HERE + "living ") else c for c in lines.run))
        if captured:
            # Compression near the nose while articulating is different
            # from a held expression. Measure both on this actor's face.
            spoken = "workspace/studies/expressions/folds/{id}_films.npz"
            steps.insert(idx, Step(
                "speech folds", ("captured speech",),
                ("{L}/speech/{id}/speech.json", "{L}/expressions/{id}/face.bin", "{L}/expressions/{id}/face.json",
                 rest, source+"folds.py", source+"speech/creases.py"),
                (spoken,), (HERE + "speech.creases {W} {tag} {id}",), 8))
            lines = replace(lines, after=(*lines.after, "speech folds"), reads=(*lines.reads, spoken))
            idx += 1
        steps[idx] = lines
    from .mocap import library, verify
    motion = original["motion"]
    # Both mocap.fit look and fit bypass the browser calibration when
    # every take has an archived track. Keep tracking the actual films,
    # tracks, cameras, pose solver, seat and fitted body in either case.
    calibration = ("web/lab/motion/tools/film.mjs", "web/lab/motion/tools/look.mjs",
                   "web/lab/motion/tools/viewer.mjs", "web/lab/motion/known.js", "web/lab/motion/known.html")
    checks = tuple(source + "mocap/" + tool + ".py" for tool in ("verify", "receipt", "comparison", "check", "showcase"))
    recordings = ROOT / "workspace/studies/motion"
    if (recordings / w["performer"] / "takes.json").is_file():
        _, films = library.recordings(recordings, w["id"], w["performer"])
        if films and all("track_sha256" in row for row in films.values()):
            checks += calibration
    # The seat uses the fitted tissue height. A grip poses the fingers
    # with the same solver, vertex supports and corrective shapes as the page.
    steps += [
        replace(motion, after=("rig", "flesh") + (("expressions",) if sheets is not None else ()),
                checks_only=checks,
                incomplete=lambda v: verify.incomplete(ROOT, v["id"], v["performer"]),
                reads=(*motion.reads, "{L}/softbody/{id}/flesh.json", "{L}/softbody/{id}/flesh.bin",
                       "{L}/softbody/body.json", "{L}/softbody/body.bin", "web/lab/softbody/flesh.rs",
                       "web/lab/motion/tools/seat.mjs", *calibration)),
        Step("clothing", ("flesh", "motion"), (*BODY, "{L}/softbody/{id}/flesh.bin",
             "{L}/motion/{id}/clips.json", source + "clothing/*.py"),
             tuple("{L}/clothing/{id}/" + f for f in ("wardrobe.json", "base.bin", "base.json", "sport.bin", "sport.json")),
             tuple(HERE + "clothing {W} --tag {tag} --publish {id} --only " + k for k in ("base", "sport")), 4),
        Step("check: animation files", ("clothing",) + lid_steps + (("crowns", "living") if sheets else ())
             + (("voice",) if voice and not captured else ()), (),
             ("{V}/person/animation/receipt.json",) + (("{L}/speech/lips.json",) if captured or voice else ()),
             (HERE + "mocap.verify {id} {performer}" + (" --performance" if sheets else "")
              + (" --captured --rest " + rest if captured else " --voice" if voice else "")
              + " --receipt {V}/person/animation/receipt.json",),
             3, check=True),
    ]
    return tuple(steps)


def before(name: str, plan=None) -> set[str]:
    """Every step that has to be through first."""
    by, out, todo = {s.name: s for s in (STEPS if plan is None else plan)}, set(), [name]
    while todo:
        for k in by[todo.pop()].after:
            if k not in out:
                out.add(k)
                todo.append(k)
    return out


def builds_on(name: str, plan=None) -> set[str]:
    out = {name}
    for s in STEPS if plan is None else plan:
        if out & set(s.after):
            out.add(s.name)
    return out


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ws", type=Path)
    a.add_argument("--tag", required=True)
    a.add_argument("--id", required=True, help="the name under which the pages know the character")
    a.add_argument("--animate", action="store_true", help="Build a rig and animations from an existing studio sculpt, entirely locally")
    a.add_argument("--sheets", type=Path, help="Together with --animate, an accepted studio sheets folder or frozen face/ and expressions/ folders")
    a.add_argument("--performer", help="Use this recorded motion library for the body. Pictures, expressions and speech still belong to the actor.")
    a.add_argument("--pictures", help="the person's folder in workspace/studies/pictures; it has to be called like the person, and is if this is left out")
    a.add_argument("--about", default="", help="the person in one sentence, for a voice; only for somebody who has none yet")
    a.add_argument("--only")
    a.add_argument("--from", dest="start")
    a.add_argument("--list", action="store_true")
    a.add_argument("--checks", action="store_true")
    a.add_argument("--as-built", action="store_true")
    a.add_argument("--orphans", action="store_true", help="list what the pages load for this person and no step makes")
    a.add_argument("--here", type=int, default=3, help="steps at once on this Mac")
    a.add_argument("--there", type=int, default=3, help="steps at once on the rented machine")
    o = a.parse_args()
    if not re.fullmatch(r"[a-z0-9_]+(?:-[a-z0-9_]+)*-v\d+", o.id):
        raise SystemExit(f"{o.id}: an id is the person and a version, such as nora-v1. Pictures, films and voice go by the name of the person")
    subject = o.id.rsplit("-", 1)[0]
    if o.pictures and o.pictures != subject:
        raise SystemExit(f"the pictures of {o.id} have to lie in workspace/studies/pictures/{subject}")
    o.pictures = subject
    if o.sheets and not o.animate:
        a.error("--sheets requires --animate")
    if o.animate and not o.performer:
        o.performer = subject
    if o.performer is not None:
        if not re.fullmatch(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", o.performer):
            a.error("use a motion performer name from a capture directory or films.json")
        motion = ROOT / "workspace/studies/motion"
        from .mocap.library import available

        try:
            available(motion, o.id, o.performer)
        except (ValueError, KeyError, OSError) as exc:
            a.error(str(exc))
    ws = o.ws.resolve().relative_to(ROOT) if o.ws.is_absolute() else o.ws
    w, book = words(ws, o.tag, o.id, o.pictures, o.about, o.performer), Book(ROOT / ws / o.tag / "person")
    plan = STEPS
    if o.animate:
        if ws != Path("workspace/joint") / subject or o.id != f"{ws.name}-{o.tag}":
            a.error("--animate needs workspace/joint/<subject> and the corresponding <subject>-<tag> id")
        book = Book(book.folder / "animation")
        sheets = o.sheets.resolve() if o.sheets else None
        if sheets and not sheets.is_relative_to(ROOT):
            a.error("The sheet archive must be in this craft workspace")
        try:
            plan = animation_steps(w, sheets, voice=bool(o.about))
        except (ValueError, KeyError, OSError) as exc:
            a.error(str(exc))
    if o.orphans:
        left = orphans(w)
        print("\n".join(left) or "every file has a step that makes it")
        return int(bool(left))
    names = [s.name for s in plan]
    asked = {k.strip() for k in o.only.split(",")} if o.only is not None else builds_on(o.start, plan) if o.start else set(names)
    if asked - set(names):
        raise SystemExit(f"no such step: {', '.join(sorted(asked - set(names)))}. There are {', '.join(names)}")
    steps = [s for s in plan if s.name in asked and (s.check or not o.checks)]
    if not steps:
        raise SystemExit("No steps match this selection. Use --list to see the available checks.")
    if o.as_built:
        for s in steps:
            if not s.check:
                book.note(s.name, ok=all(there(p.format(**w)) for p in s.makes), read=book.reading([p.format(**w) for p in s.reads]), seconds=0, when=time.strftime("%Y-%m-%d %H:%M") + " as it stood")
        return 0
    why = {s.name: ("asked for" if o.only or o.start else "a check") if s.check or o.only or o.start else stale(s, w, book) for s in steps}
    for s in plan:  # what builds on something that runs, runs too
        if s.name in why and not why[s.name] and any(why.get(k) for k in s.after):
            why[s.name] = "builds on " + ", ".join(k for k in s.after if why.get(k))
    for s in steps:
        print(f"{s.name:<22} {why[s.name] or 'up to date'}")
    if o.list:
        if not (o.animate or o.only or o.start or o.checks):
            print("\n" + NEEDS.format(**w))
        return 0
    if o.animate and "rig" in why and why["rig"]:
        for required in ("{V}/surface.npz", "{V}/detail_rest.npy", "{V}/actor/albedo.png"):
            if not there(required.format(**w)):
                a.error(f"Finish the studio sculpt before animation. Missing {required.format(**w)}")
    ROOM.update({True: threading.Semaphore(o.there), False: threading.Semaphore(o.here)})
    machine = not o.animate and any((ROOT / "workspace/joint").glob("pod*.json"))
    todo, ended, running = {s.name: s for s in steps if why[s.name]}, {}, {}
    with ThreadPoolExecutor(len(plan)) as pool:
        while todo or running:
            for s in list(todo.values()):
                first = [k for k in names if why.get(k) and k in before(s.name, plan)]  # also through steps that nobody asked for
                if any(k in ended and not ended[k] for k in first):
                    ended[s.name] = None
                    todo.pop(s.name)
                    print(f"{s.name}: left out, because {', '.join(k for k in first if ended.get(k) is False)} failed", flush=True)
                elif all(ended.get(k) for k in first):
                    running[pool.submit(perform, s, w, book, machine)] = s
                    todo.pop(s.name)
                    print(f"{time.strftime('%H:%M:%S')} {s.name} …", flush=True)
            if not running:
                for s in todo.values():
                    ended[s.name] = None
                    print(f"{s.name}: left out")
                break
            for f in wait(running, return_when=FIRST_COMPLETED).done:
                s = running.pop(f)
                ended[s.name] = f.result()
                took = book.done[s.name]["seconds"]
                print(f"{time.strftime('%H:%M:%S')} {s.name}: {'done' if ended[s.name] else 'FAILED'} after {took} s" + ("" if ended[s.name] else f", see {book.folder.relative_to(ROOT)}/{s.name.replace(': ', '_').replace(' ', '_')}.log"), flush=True)
    bad = [k for k, v in ended.items() if not v]
    if bad:
        print(f"not right yet: {', '.join(bad)}")
    elif o.only or o.start or o.checks or o.animate:
        print(f"selected steps finished successfully ({len(steps)} of {len(plan)})")
    else:
        print("everything is built and every check passed")
    # A step that is out of date right after all have run would run at every call: something that comes later in the table writes what it reads.
    for s in plan:
        if not s.check and ended.get(s.name) and (still := stale(s, w, book)):
            print(f"{s.name} is out of date again already: {still}")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())

"""Does everything in steps.py that is free and needs nobody, one step after the other, and says what comes next. Run the same line again after every choice, every card and every new body.

    go <person> --ws <folder in workspace/joint> --tag <fit> [--to 3]

It ends with
    0   when everything is there; --to 3: everything up to part 3, which is what the body needs
    3   when somebody has to look and choose. It lays out what there is to look at and gives an example of the command
    4   when pictures or films wait for a rented card. It says how many and what they cost, and rents nothing itself
    5   when it waits for something that is not made here: the turnaround, the body, the wrap

Whether a step has been done shows in what it left behind (`leaves` in steps.py), so nothing is done twice, and nothing that was made with one choice is made again after another one: then run the
tools themselves. It takes its own turn on this computer for each step that needs one.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess as sp
import sys

from . import CRAFT, PICTURES, found, pods, steps
from . import queue_ as q

STILL, FILM = .0125, .14  # dollars on an A40


def unseen(film: dict) -> bool:
    return film.get("verdict", "not looked at yet") == "not looked at yet"


class Seen:
    """What there is of a person by now."""

    def __init__(self, person: str):
        self.home, mine = PICTURES / person, lambda e: e["person"] == person
        self.jobs = {n: j for n, j in q.read(q.JOBS, {}).items() if mine(j)}
        self.picks = q.read(q.PICKS, {})
        self.films = {e["name"]: e for e in q.read(q.INDEX, {"pictures": []})["pictures"] if mine(e) and e.get("kind") == "clip"}
        self.words = q.read(self.home / "words.json", {})

    def waiting(self) -> list[dict]:
        """What a card could draw now. The rest waits for a choice."""
        return [j for j in self.jobs.values() if j["state"] in ("new", "sent") and all(n in self.picks for n in q.needs(j))]

    def has(self, sign: str) -> bool:
        """`sign`: a file in the person's folder; file.json#key, which must not be false; pick:<name>, that is chosen; job:<name>, that is asked for; judged: every film that was asked for is
        there and somebody has looked at it; sounded: it has its whole sound."""
        kind, _, name = sign.partition(":")
        if name:
            return name in (self.picks if kind == "pick" else self.jobs)
        films = {n: self.films.get(n, {}) for n, j in self.jobs.items() if j.get("kind") == "clip" and j["state"] != "failed"}
        if sign == "judged":
            return all(e and not unseen(e) for e in films.values())
        if sign == "sounded":
            return all(e.get("whole_track") for n, e in films.items() if self.jobs[n].get("track_after"))
        file, _, key = sign.partition("#")
        return (self.home / file).is_file() and (not key or q.read(self.home / file, {}).get(key) not in (None, False))


def next_up(names: dict[str, str], to: int = 9) -> tuple[str, list[steps.Step]]:
    """("do", one free step), ("choose", everything that can be looked at now), ("card", one step), ("wait", one step whose files somebody else makes), or ("done", nothing)."""
    now, choices, card = Seen(names["pictures"]), [], None
    for title, way in steps.WAY.items():
        if int(title[0]) > to:
            break
        for s in way:
            if choices and not s.eye:
                return "choose", choices
            if s.paid:
                card = s if now.waiting() else None
            elif s.when and not now.words.get(s.when):
                continue
            elif all(now.has(sign.format(**names)) for sign in s.leaves):
                card = None  # we were past that card already: what waits now was asked for later
            elif card:
                return "card", [card]
            elif s.eye:
                choices.append(s)
            else:
                return ("do" if all(found(f.format(**names)).is_file() for f in s.needs) else "wait"), [s]
    return ("choose", choices) if choices else ("card", [card]) if card else ("done", [])


def each_film(line: str, person: str) -> list[str]:
    """A command with <line> in it, once for every film that it fits and that nobody has judged yet."""
    if "<line>" not in line:
        return [line]
    name, now = re.compile(re.escape(line.split()[1]).replace("<line>", "(.+)")), Seen(person)
    out = [line.replace("<line>", m[1]) for n, e in now.films.items() if unseen(e) and (m := name.fullmatch(n))]
    return [c for c in out if all(found(a).is_file() for a in c.split()[2:])]


def do(line: str, gb: float) -> None:
    tool, *rest = shlex.split(line)
    turn = ["python3", str(CRAFT / "thrum_pipeline/sculpt/joint/turn.py"), "--gb", f"{gb:g}", "--name", "pictures", "--"] if gb else []
    env = os.environ | {"THRUM_OFFLINE": "1", "PYTHONPATH": os.pathsep.join(filter(None, [str(CRAFT), os.environ.get("PYTHONPATH")]))}
    print(f"  {line[:170]}", flush=True)
    if code := sp.run([*turn, sys.executable, "-W", "ignore", "-m", f"{steps.HERE}.{tool}", *rest], env=env).returncode:
        raise SystemExit(code)


def main() -> None:
    a = argparse.ArgumentParser(prog=f"python -m {steps.HERE}.go", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("pictures", help="the person's folder in studies/pictures")
    a.add_argument("--ws", required=True, help="their folder in workspace/joint")
    a.add_argument("--tag", required=True, help="which fit of their body")
    a.add_argument("--to", type=int, default=9, help="the last part of steps.py that has to be there")
    names = vars(a.parse_args())
    to, person = names.pop("to"), names["pictures"]
    if q.read(PICTURES / person / "words.json", {}).get("done"):
        print(f"{person} is done: so says words.json. Without `done` in it, this looks for what steps.py has and {person} has not")
        return
    say = lambda what: print(what.format(**names))

    def for_a_card() -> str:
        todo = Seen(person).waiting()
        films = sum(j.get("kind") == "clip" for j in todo)
        return f"pictures: {len(todo) - films}, films: {films}. About ${(len(todo) - films) * STILL + films * FILM:.2f} on an A40, and 10 cents for the start of each card" if todo else ""

    while (up := next_up(names, to))[0] == "do":
        step = up[1][0]
        say(step.what)
        for line in step.run:
            do(line.format(**names), step.gb)
        if next_up(names, to) == up:
            raise SystemExit(f"that has run, but it did not leave {', '.join(step.leaves).format(**names)}")
    why, some = up
    lost = [f"  {n}: {j.get('error', '')[:160]}" for n, j in Seen(person).jobs.items() if j["state"] == "failed"]
    if lost:
        print("\nCould not be drawn, look why:", *lost, sep="\n")
    if why == "done":
        print(f"\nEverything {'up to part ' + str(to) if to < 9 else 'of ' + person} is there")
    elif why == "wait":
        print("\nWAITING for", ", ".join(f for f in (f.format(**names) for f in some[0].needs) if not found(f).is_file()), "\nThe next step would be:")
        say(some[0].what)
        raise SystemExit(5)
    elif why == "card":
        print(f"\nFOR A CARD, only with the owner's yes. {for_a_card()}")
        say(some[0].what)
        first = () if some[0].run[0].startswith("pods") or any(not p.get("ended") for p in pods.pods().values()) else steps.CARD.run[:1]
        print(*(f"    {steps.command(line)}" for line in first + some[0].run), sep="\n")
        raise SystemExit(4)
    else:
        for step in some:
            print()
            say(f"LOOK. {step.what}")
            print(f"A program could {step.program}\nA person says {step.person}".format(**names))
            for line in (c for line in step.sheet for c in each_film(line.format(**names), person)):
                do(line, 0)
            print("For example", *(f"    {steps.command(line.format(**names))}" for line in step.run + step.other), sep="\n", flush=True)
        if more := for_a_card():
            print(f"\nMeanwhile a card could draw what is waiting: {more}\n    {steps.command(steps.ON.run[0])}")
        raise SystemExit(3)


if __name__ == "__main__":
    main()

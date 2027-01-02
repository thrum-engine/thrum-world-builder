"""The sheets' order of work and its guards, without a card, a model or the internet."""

from __future__ import annotations

import io
import json
import subprocess as sp
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from thrum_pipeline.contract import ROOT
from thrum_pipeline.playground.models import GenerationRecord
from thrum_pipeline.playground.server import create_app
from thrum_pipeline.playground.sheet_routes import card_is_free
from thrum_pipeline.playground.sheet_studio import Sheets, Stopped, display_picture, master_picture
from thrum_pipeline.playground.storage import PlaygroundStore


@dataclass
class Sheet:
    id: str
    title: str
    needs: list = field(default_factory=list)
    what_for: str = "tests"
    fields: tuple = ("a", "b")
    single: bool = False
    sizes: dict = field(default_factory=lambda: {"draft": (64, 64), "final": (128, 128)})
    holds: bool = False


def png(colour, size=(64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    return buf.getvalue()


class Killed(BaseException):
    """The studio is ended: nothing catches this, as nothing catches the end of a process."""


class SheetStudioTests(unittest.TestCase):
    """The fake model draws green (good), red (a check fails) or black (not covered), in the order of `self.colours`; then green."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = PlaygroundStore(Path(self.tmp.name) / "playground")
        self.colours: list[str] = []
        self.drawn: list[dict] = []
        self.map_ok = self.figure_ok = True
        self.figures, self.slow, self.settings = 0, False, {}
        self.often = 6
        engine = SimpleNamespace(SHEETS={"body": Sheet("body", "Body"), "hair": Sheet("hair", "Hair", needs=["body"]), "skin": Sheet("skin", "Skin", needs=["body"], single=True)}, tries=lambda sheet: (self.often, "Measured."))
        self.sheets = Sheets(self.store, engine=engine, draw=self.fake_draw, run=self.fake_run)
        self.client = TestClient(create_app(store=self.store, sheets=self.sheets))
        proj = self.store.create("Test", preset_id="blank_slate", dna_override={"frame": "female"})
        self.id, self.url = proj.id, f"/api/projects/{proj.id}/sheets"
        self.add_roll("gen-aaaaaa01", "minimal_neutral_cover", hero=False)
        self.add_roll("gen-aaaaaa02", "unobstructed_anatomy", hero=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def add_roll(self, gid: str, coverage: str, *, hero: bool, pair: str = "pair-1") -> None:
        proj = self.store.load(self.id)
        path = self.store.resolve_asset_path(self.id, f"generations/explore/front_{gid}.png")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png("white"))
        proj.generations.append(GenerationRecord(gid, self.id, "explore", "full_body", "front", "minimax_h3", "m", 1, True, 64, 64, "draft", "", "", "", "", coverage, None, [], None,
                                                 f"generations/explore/front_{gid}.png", "", pair_id=pair))
        if hero:
            proj.hero_front_id = gid
        self.store.save(proj)

    def fake_draw(self, order: dict, say, stop) -> tuple[bytes, float]:
        if self.slow:
            while not stop():
                time.sleep(0.01)
            raise RuntimeError("the card was interrupted")
        self.drawn.append(dict(order))
        return png({"good": "lime", "bad": "red", "bare": "black"}[self.colours.pop(0) if self.colours else "good"], (order["width"], order["height"])), 3.0

    def fake_run(self, args: list[str], say) -> None:
        step, at, rest = args[0], Path(args[1]), args[2:]
        if step == "figure":
            self.figures += 1
            at.parent.mkdir(parents=True, exist_ok=True)
            at.write_bytes(b"figure")
            at.with_suffix(".json").write_text(json.dumps({"ok": self.figure_ok, "outline_mm": 1.5 if self.figure_ok else 9.0, "normal_deg": 5.5, "widths_pct": 2.0}))
        elif step == "order":
            sheet, size, seed = rest
            w, h = self.sheets.engine.SHEETS[sheet].sizes[size]
            inputs = json.loads((at / "inputs.json").read_text())
            self.given = inputs
            for i, name in enumerate(("one", "two") if self.sheets.engine.SHEETS[sheet].single else ("sheet",)):
                (at / f"order_{name}.json").write_text(json.dumps({"sheet": sheet, "name": name, "place": i, "width": w, "height": h, "seed": int(seed), "prompt": "words", "settings": {"steps": 6, **self.settings},
                                                                   "references": [{"label": "Her", "path": inputs["master"], "why": "who she is"}], "fields": [{"id": "a", "x": 0, "y": 0, "w": 8, "h": 8}]}))
        elif step == "check":
            r, g, b = Image.open(at / f"{rest[0]}.png").convert("RGB").getpixel((5, 5))
            checks = [{"id": "bare", "title": "Bare skin (no clothing)", "field": "a", "value": 0 if (r or g) else 0.5, "limit": 0.04, "ok": bool(r or g), "meaning": "."}, {"id": "light", "title": "Light", "field": None, "value": r, "limit": 9, "ok": g > 9, "meaning": "."}]
            (at / f"{rest[0]}_check.json").write_text(json.dumps({"ok": all(c["ok"] for c in checks), "checks": checks}))
        elif step == "put_back":
            self.laid_back = [*getattr(self, "laid_back", []), (rest[0], (at / f"{rest[0]}.png").is_file(), (at / f"{rest[0]}_check.json").is_file())]
        elif step == "grey_order":
            name, size, seed, how = rest
            self.greys = [*getattr(self, "greys", []), how]
            (at / f"grey_{name}.json").write_text(json.dumps({"name": f"{name}_grey", "width": 64, "height": 64, "seed": int(seed), "references": [{"path": str(at / f"{name}.png")}]}))
        elif step == "grey":
            good = Image.open(at / f"{rest[0]}_grey_drawn.png").convert("RGB").getpixel((5, 5)) == (0, 255, 0)
            if good:
                for end in ("grey.png", "grey_look.jpg"):
                    (at / f"{rest[0]}_{end}").write_bytes(b"dressed")
            (at / f"{rest[0]}_grey.json").write_text(json.dumps({"ok": good, "checks": []}))
        else:
            out = at / "maps" / rest[0]
            out.mkdir(parents=True, exist_ok=True)
            (out / "maps.json").write_text(json.dumps({"ok": self.map_ok, "checks": [], "seconds": 1}))

    def wait(self, reply) -> dict:
        self.assertEqual(reply.status_code, 200, reply.text)
        job = reply.json()["job"]["id"]
        for _ in range(400):
            got = self.client.get(f"/api/jobs/{job}").json()["job"]
            if got["status"] in ("done", "error", "cancelled"):
                return got
            time.sleep(0.02)
        self.fail("the job never ended")

    def row(self, sheet: str) -> dict:
        return next(s for s in self.client.get(self.url).json()["sheets"] if s["id"] == sheet)

    def finish(self, sheet: str) -> str:
        for size in ("draft", "final"):
            self.assertEqual(self.wait(self.client.post(f"{self.url}/{sheet}/draw", json={"size": size}))["status"], "done")
        run = self.row(sheet)["runs"][0]["id"]
        self.assertEqual(self.client.post(f"{self.url}/{sheet}/runs/{run}/accept").status_code, 200)
        return run

    def die_at(self, place: str, nth: int) -> None:
        """The studio is ended at the nth call of the fake card ("draw") or of a step on the Mac ("check", "maps"), before it says anything."""
        self.gone = threading.Event()
        seen, draw, run = [0], self.sheets.draw_one, self.sheets.run

        def count() -> None:
            seen[0] += 1
            if seen[0] == nth:
                self.gone.set()
                raise Killed

        def drawing(order, say, stop):
            if place == "draw":
                count()
            return draw(order, say, stop)

        def stepping(args, say):
            if args[0] == place:
                count()
            return run(args, say)
        self.sheets.draw_one, self.sheets.run = drawing, stepping

    def restart(self) -> None:
        self.sheets = Sheets(self.store, engine=self.sheets.engine, draw=self.fake_draw, run=self.fake_run)
        self.client = TestClient(create_app(store=self.store, sheets=self.sheets))

    def killed(self, reply) -> dict:
        """Start a job and wait until the studio is gone in the middle of it."""
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertTrue(self.gone.wait(5))
        time.sleep(0.05)
        return reply

    def test_a_restart_at_any_moment_loses_nothing(self) -> None:
        for place, nth in (("draw", 1), ("draw", 2), ("draw", 4), ("check", 1), ("check", 2), ("maps", 1), ("grey", 1), ("order", 2)):
            with self.subTest(place=place, nth=nth):
                self.tearDown()
                self.setUp()
                threading.excepthook, old = lambda a: None, threading.excepthook
                try:
                    self.colours = ["good", "bad", "good"]  # the draft passes, the first full size fails, the second passes
                    self.die_at(place, nth)
                    reply = self.killed(self.client.post(f"{self.url}/draw-all", json={"tries": 3}))
                finally:
                    threading.excepthook = old
                self.restart()
                got = self.wait(reply)  # under its old number
                self.assertEqual(got["status"], "done", got)
                body = self.row("body")
                self.assertTrue(body["accepted"])
                self.assertEqual([r["status"] for r in body["runs"]].count("done"), 2)  # one draft, one full size, neither begun twice
                seeds = [o["seed"] for o in self.drawn if o.get("sheet") == "body" and o["width"] == 128]
                self.assertEqual(len(seeds), len(set(seeds)))  # no seed was paid for twice
                self.assertFalse((self.store.root / "_sheet_jobs.json").exists())

    def test_a_stopped_job_stays_stopped_after_a_restart(self) -> None:
        self.slow = True
        job = self.client.post(f"{self.url}/body/draw", json={}).json()["job"]["id"]
        queued = self.client.post(f"{self.url}/body/draw", json={}).json()["job"]["id"]
        for one in (queued, job):
            self.client.delete(f"/api/jobs/{one}")
        self.slow = False
        self.restart()
        self.assertEqual(self.client.get("/api/jobs").json()["jobs"], [])

    def test_the_master_is_the_bare_picture_of_the_locked_roll(self) -> None:
        self.assertEqual(master_picture(self.store, self.store.load(self.id))[0].id, "gen-aaaaaa02")
        self.assertEqual(display_picture(self.store, self.store.load(self.id))[0].id, "gen-aaaaaa01")
        self.wait(self.client.post(f"{self.url}/body/draw", json={}))
        self.assertIn("gen-aaaaaa02", self.drawn[0]["references"][0]["path"])
        proj = self.store.load(self.id)
        proj.generations = [g for g in proj.generations if g.id != "gen-aaaaaa02"]
        proj.candidates = []
        self.store.save(proj)
        self.assertIsNone(master_picture(self.store, self.store.load(self.id)))
        self.assertIn("bare", self.client.post(f"{self.url}/body/draw", json={}).json()["detail"].lower())

    def test_small_before_large_and_one_sheet_after_the_other(self) -> None:
        self.assertEqual(self.client.post(f"{self.url}/body/draw", json={"size": "final"}).status_code, 409)
        self.assertIn("Body", self.client.post(f"{self.url}/hair/draw", json={}).json()["detail"])
        self.wait(self.client.post(f"{self.url}/body/draw", json={}))
        draft = self.row("body")["runs"][0]
        self.assertTrue(draft["ok"])
        self.assertEqual(self.client.post(f"{self.url}/body/runs/{draft['id']}/accept").status_code, 409)
        self.finish("body")
        self.assertEqual(self.row("hair")["waits_for"], "")

    def test_the_proportions_are_read_once_from_the_locked_picture(self) -> None:
        for _ in range(2):
            self.wait(self.client.post(f"{self.url}/body/draw", json={}))
        self.assertEqual(self.figures, 1)
        self.assertTrue(self.given["figure"].endswith("sheets/figure/gen-aaaaaa02.npz"))
        self.assertTrue(self.client.get(self.url).json()["figure"]["ok"])

    def test_nothing_is_drawn_from_proportions_that_were_read_badly(self) -> None:
        self.figure_ok = False
        got = self.wait(self.client.post(f"{self.url}/body/draw", json={}))
        self.assertEqual((got["status"], self.drawn), ("error", []))
        self.assertIn("proportions", got["errors"][0])

    def test_a_reading_that_is_kept_goes_by_the_limits_of_today(self) -> None:
        from thrum_pipeline.playground.sheets.figure import beyond

        read = {"outline_mm": 2.9, "normal_deg": 6.6, "widths_pct": 4.4}
        self.assertEqual(list(beyond(read)), ["widths_pct"])
        three = {**read, "sides_mm": {"front": 2.9, "side": 2.9, "back": 1.5}}
        self.assertEqual(beyond(three), {})
        self.assertEqual(list(beyond({**three, "widths_pct": 6.5, "outline_mm": 7.0})), ["outline_mm", "widths_pct"])
        self.wait(self.client.post(f"{self.url}/body/draw", json={}))
        kept = next((self.store.root / self.id / "sheets/figure").glob("*.json"))
        kept.write_text(json.dumps({**three, "ok": False}))
        self.assertTrue(self.client.get(self.url).json()["figure"]["ok"])

    def test_a_failed_check_cannot_be_accepted(self) -> None:
        self.wait(self.client.post(f"{self.url}/body/draw", json={}))
        self.colours = ["bad"]
        self.wait(self.client.post(f"{self.url}/body/draw", json={"size": "final"}))
        run = self.row("body")["runs"][0]
        self.assertEqual((run["ok"], run["failed"]), (False, 1))
        self.assertEqual(self.client.post(f"{self.url}/body/runs/{run['id']}/accept").status_code, 409)
        self.assertFalse(self.client.get(f"{self.url}/body/runs/{run['id']}").json()["may_accept"])

    def test_bad_pictures_are_drawn_again_and_the_good_one_stays(self) -> None:
        self.colours = ["bad", "bad", "good"]
        self.wait(self.client.post(f"{self.url}/body/draw", json={"tries": 4, "seed": 70}))
        run = self.client.get(f"{self.url}/body/runs/{self.row('body')['runs'][0]['id']}").json()
        self.assertEqual([o["seed"] for o in self.drawn], [70, 71, 72])
        self.assertEqual((run["ok"], run["orders"][0]["seed"], len(run["orders"][0]["attempts"])), (True, 72, 3))
        at = self.sheets.folder(self.id, "body", run["id"])
        self.assertEqual(Image.open(at / "sheet.png").getpixel((3, 3)), (0, 255, 0))
        self.assertEqual(json.loads((at / "order_sheet.json").read_text())["seed"], 72)
        self.assertEqual(sorted(p.name for p in at.glob("*.png")), ["sheet.png", "sheet_try1.png", "sheet_try2.png"])  # what was not chosen stays, to be compared

    def test_a_sheet_is_drawn_again_by_itself_only_where_that_was_measured_to_help(self):
        from unittest import mock

        from thrum_pipeline.playground.sheets import sheets as real

        with mock.patch.dict(real.RIGHT, {"a": (9, 10), "b": (5, 8), "c": (3, 7)}, clear=True):
            self.assertEqual([real.tries(s)[0] for s in "abcd"], [2, 3, 1, 1])
            self.assertIn("3 of 7", real.tries("c")[1])
        # What was counted while all nine heads were drawn says nothing about a sheet that holds two of them.
        for holds, often in ((False, 2), (True, 1)):
            with mock.patch.object(real.SHEETS["hair"], "holds", holds):
                self.assertEqual(real.tries("hair")[0], often)

    def test_portraits_that_are_held_are_laid_back_in_before_the_check(self) -> None:
        self.finish("body")
        self.assertNotIn("hold", self.given)
        self.assertFalse(hasattr(self, "laid_back"))
        self.sheets.engine.SHEETS["hair"].holds = True
        self.settings, self.colours = {"held": {"picture": "own.png", "mask": "mask.png", "soft": "soft.png", "places": {"a": {}}}}, ["bad", "good"]
        self.wait(self.client.post(f"{self.url}/hair/draw", json={"tries": 2}))
        self.assertTrue(self.given["hold"])
        self.assertEqual(self.laid_back, [("sheet", True, False), ("sheet", True, True)], "after every try: the picture is there, its check is not or is the one of the try before")

    def test_it_is_said_why_portraits_are_drawn_anew(self) -> None:
        said, self.settings = [], {"not_held": "The two portraits are drawn anew: there is no portrait in profile."}
        with patch("builtins.print") as log:
            rec = self.sheets.draw(self.store.load(self.id), "body", "draft", say=said.append)
        self.assertTrue(rec["ok"])
        self.assertIn(self.settings["not_held"], said)
        log.assert_called_once_with(f"[playground] {self.id}, sheet “body”: {self.settings['not_held']}", flush=True)

    def test_another_try_can_be_taken_and_all_go_once_one_is_accepted(self) -> None:
        self.finish("body")
        self.colours = ["bad", "bad"]
        self.wait(self.client.post(f"{self.url}/body/draw", json={"size": "final", "tries": 2, "seed": 5}))
        run = self.row("body")["runs"][0]["id"]
        at, take = self.sheets.folder(self.id, "body", run), lambda n: self.client.post(f"{self.url}/body/runs/{run}/tries/sheet/{n}").status_code
        first, other = (at / "sheet.png").read_bytes(), (at / "sheet_try2.png").read_bytes()
        self.assertEqual(take(2), 200)
        self.assertEqual(((at / "sheet.png").read_bytes(), (at / "sheet_try1.png").read_bytes()), (other, first))
        now = self.client.get(f"{self.url}/body/runs/{run}").json()
        self.assertEqual((now["orders"][0]["seed"], now["ok"]), (6, False))
        self.assertEqual((take(1), take(3), take(0)), (200, 404, 404))
        self.assertEqual((at / "sheet.png").read_bytes(), first)
        self.finish("body")
        self.assertEqual(list((self.sheets.top(self.id) / "body").glob("*/*_try*.png")), [])

    def test_who_it_shows_comes_before_how_well_it_is_drawn(self) -> None:
        self.colours, run = ["good", "bad"], self.sheets.run

        def judged(args, say):
            run(args, say)
            if args[0] == "check":  # the first try has one fault of light and is somebody else, the second has two faults and is her
                n = len(self.drawn)
                at = Path(args[1])
                fault = {"id": "light", "title": "Light", "field": None, "value": 1, "limit": 9, "ok": False, "meaning": "."}
                (at / f"{args[2]}_check.json").write_text(json.dumps({"ok": False, "checks": [fault] * n}))
                (at / f"{args[2]}_identity.json").write_text(json.dumps({"views": [{"field": "a", "beside": None, "lines": [], "level": "lost" if n == 1 else "ok"}]}))

        with patch.object(self.sheets, "run", judged):
            self.wait(self.client.post(f"{self.url}/body/draw", json={"tries": 2, "seed": 40}))
        got = self.client.get(f"{self.url}/body/runs/{self.row('body')['runs'][0]['id']}").json()["orders"][0]
        self.assertEqual((got["seed"], [t["person"] for t in got["attempts"]], got["sent"][0]["label"]), (41, ["lost", "ok"], "Her"))

    def test_a_clothed_body_sheet_fails_bare_check_and_cannot_be_accepted(self) -> None:
        self.colours = ["bare", "bare"]
        self.wait(self.client.post(f"{self.url}/body/draw", json={"tries": 2}))
        run = self.client.get(f"{self.url}/body/runs/{self.row('body')['runs'][0]['id']}").json()
        self.assertFalse(run["ok"])
        self.assertFalse(run["may_accept"])
        self.assertEqual(self.client.post(f"{self.url}/body/runs/{run['id']}/accept").status_code, 409)

    def test_a_sheet_goes_out_of_date_with_what_it_was_drawn_from(self) -> None:
        self.finish("body")
        self.finish("hair")
        self.assertFalse(self.row("hair")["stale"])
        self.wait(self.client.post(f"{self.url}/body/draw", json={"size": "final"}))
        self.client.post(f"{self.url}/body/runs/{self.row('body')['runs'][0]['id']}/accept")
        self.assertTrue(self.row("hair")["stale"])
        self.assertFalse(self.row("hair")["draft_passed"])

    def test_stopping_ends_a_drawing_that_is_under_way(self) -> None:
        self.slow = True
        job = self.client.post(f"{self.url}/body/draw", json={"tries": 3}).json()["job"]["id"]
        time.sleep(0.1)
        with patch("requests.post", side_effect=AssertionError("a test never speaks to the card")) as sent:
            self.assertEqual(self.client.delete(f"/api/jobs/{job}").status_code, 200)
        sent.assert_not_called()
        for _ in range(200):
            if self.row("body")["runs"][0]["status"] != "drawing":
                break
            time.sleep(0.02)
        self.assertEqual((self.row("body")["runs"][0]["status"], self.drawn), ("stopped", []))

    def test_stop_ends_only_its_own_picture_on_the_card(self) -> None:
        from thrum_pipeline.playground import providers as P
        sent = []

        def post(url, json=None, **_):
            sent.append((url.rsplit("/", 1)[1], json))
            return SimpleNamespace(status_code=200, ok=True, raise_for_status=lambda: None, json=lambda: {"prompt_id": "mine"})
        order = P.GenerationJobInput(prompt="p", negative_prompt="", framing="full_body", quality_tier="draft", seed=1, extra_params={"stop": lambda: True, "graph": lambda names: {}})
        with patch.dict("os.environ", {"THRUM_OFFLINE": "0"}), patch.object(P.requests, "post", post), patch.object(P, "get_h3_gpu_telemetry", lambda ep: {}):
            with self.assertRaises(P.ProviderError):
                P.PROVIDERS["minimax_h3"].generate(order, {"endpoint_url": "http://127.0.0.1:9"})
        self.assertEqual(sent[1:], [("queue", {"delete": ["mine"]}), ("interrupt", {"prompt_id": "mine"})])

    def draw_on_a_card(self, answers: list, **extra):
        """One picture on a card that gives these answers, one a poll: a number of pictures before it, "off" for no connection, "done". The last one stays. Clock and card are not real."""
        from thrum_pipeline.playground import providers as P
        now, sent, said = [0.0], [], []

        def answer(status=200, **body):
            return SimpleNamespace(status_code=status, ok=True, content=png("lime"), raise_for_status=lambda: None, json=lambda: body)

        def post(url, json=None, **_):
            sent.append((url.rsplit("/", 1)[1], json))
            return answer(prompt_id="mine")

        def get(url, **_):
            state = answers[0]
            if "/view" in url:
                return answer()
            if state == "off":
                answers.pop(0) if len(answers) > 1 else None
                raise P.requests.ConnectionError("no connection")
            if "/history" in url:
                if state == "done":
                    return answer(mine={"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]}}})
                if self.running and len(answers) > 1:
                    answers.pop(0)
                return answer()
            answers.pop(0) if len(answers) > 1 else None
            self.running = state == 0
            return answer(queue_running=[[1, "mine" if state == 0 else "theirs"]], queue_pending=[] if state == 0 else [[k, "theirs"] for k in range(2, state + 1)] + [[90, "mine"], [91, "later"]])

        self.running = False
        clock = SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
        order = P.GenerationJobInput(prompt="p", negative_prompt="", framing="full_body", quality_tier="draft", seed=1, progress_cb=said.append, extra_params={"graph": lambda names: {}, **extra})
        with patch.dict("os.environ", {"THRUM_OFFLINE": "0"}), patch.object(P.requests, "post", post), patch.object(P.requests, "get", get), patch.object(P, "time", clock), \
                patch.object(P, "get_h3_gpu_telemetry", lambda ep: {"reachable": True, "gpu_name": "A40", "vram_pct": 98}), patch.object(P, "reset_h3_vram", lambda ep, interrupt=False: sent.append(("free", None))):
            try:
                return P.PROVIDERS["minimax_h3"].generate(order, {"endpoint_url": "http://127.0.0.1:9"}), sent, said, now[0]
            except P.ProviderError as exc:
                return exc, sent, said, now[0]

    def test_waiting_behind_other_pictures_is_not_a_stall(self) -> None:
        got, sent, said, took = self.draw_on_a_card([2] * 400 + [1] * 200 + [0] * 20 + ["done"])
        self.assertGreater(took, 800)
        self.assertLess(got.duration_s, 60)
        self.assertEqual([k for k, _ in sent], ["prompt"])
        self.assertIn("Waiting for 2 other pictures on the GPU", said)
        self.assertIn("Waiting for 1 other picture on the GPU", said)

    def test_a_drawing_that_hangs_is_ended_and_a_full_queue_is_left(self) -> None:
        got, sent, _, took = self.draw_on_a_card([0], timeout_s=100)
        self.assertEqual((got.code, [k for k, _ in sent]), ("vram_stall", ["prompt", "queue", "interrupt", "free"]))
        self.assertLess(took, 110)
        got, sent, _, _ = self.draw_on_a_card([3])
        self.assertEqual((got.code, sent[1:]), ("gpu_busy", [("queue", {"delete": ["mine"]}), ("interrupt", {"prompt_id": "mine"})]))

    def test_a_short_loss_of_the_connection_does_not_lose_the_picture(self) -> None:
        got, sent, _, _ = self.draw_on_a_card([0, "off", "off", "off", 0, "done"])
        self.assertEqual((getattr(got, "code", ""), [k for k, _ in sent]), ("", ["prompt"]))
        got, _, _, took = self.draw_on_a_card([0, "off"])
        self.assertLess(took, 120)
        self.assertIsInstance(got, Exception)

    def test_a_run_that_a_closed_studio_left_behind_can_be_deleted(self) -> None:
        self.wait(self.client.post(f"{self.url}/body/draw", json={}))
        run = self.row("body")["runs"][0]["id"]
        p = self.sheets.folder(self.id, "body", run) / "run.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), "status": "drawing", "orders": []}))
        self.assertEqual(self.row("body")["runs"][0]["status"], "drawing")
        self.sheets.since = "2999"
        self.assertEqual(self.row("body")["runs"][0]["status"], "stopped")
        self.assertEqual(self.client.delete(f"{self.url}/body/runs/{run}").status_code, 200)

    def test_single_pictures_are_tried_one_by_one(self) -> None:
        self.finish("body")
        self.drawn, self.colours = [], ["good", "bad", "good"]
        self.wait(self.client.post(f"{self.url}/skin/draw", json={"tries": 2}))
        self.assertEqual([o["name"] for o in self.drawn], ["one", "two", "two"])
        self.assertTrue(self.row("skin")["runs"][0]["ok"])

    def test_checking_again_takes_a_sheet_back_that_no_longer_passes(self) -> None:
        run = self.finish("body")
        (self.sheets.folder(self.id, "body", run) / "sheet.png").write_bytes(png("red", (128, 128)))
        self.assertEqual(self.client.delete(f"{self.url}/body/runs/{run}").status_code, 409)
        self.wait(self.client.post(f"{self.url}/body/runs/{run}/check"))
        self.assertIsNone(self.row("body")["accepted"])
        self.assertEqual(self.client.delete(f"{self.url}/body/runs/{run}").status_code, 200)

    def test_maps_wait_for_the_pictures_the_card_is_drawing(self) -> None:
        said, busy = [], [True, True, False]
        self.assertTrue(card_is_free(lambda: busy.pop(0), said.append, lambda: False, pause=0))
        self.assertEqual((len(said), busy), (2, []))
        self.assertFalse(card_is_free(lambda: True, said.append, lambda: False, most=0.01, pause=0.002))
        with self.assertRaises(Stopped):
            card_is_free(lambda: True, said.append, lambda: True, pause=0)

    def test_a_bare_sheet_gets_a_dressed_twin_that_is_only_looked_at(self) -> None:
        run = self.finish("body")
        url = f"{self.url}/body/runs/{run}"
        self.assertTrue(self.client.get(url).json()["wants_grey"])
        self.assertEqual(self.row("body")["runs"][0]["grey"], "")
        self.colours = ["bad", "good"]  # the first drawing leaves something bare and is drawn again
        self.assertIn("ready", self.wait(self.client.post(f"{url}/grey"))["progress_detail"])
        self.assertEqual(self.greys, ["shown", "told"])  # the clothing on clay figures first, then words alone
        rec = self.client.get(url).json()
        self.assertEqual((rec["orders"][0]["grey"]["ok"], rec["wants_grey"], rec["orders"][0]["picture"]), (True, False, "sheet.png"))
        self.assertTrue(self.row("body")["runs"][0]["grey"].endswith("sheet_grey_look.jpg"))
        self.assertEqual(self.drawn[-1]["references"], [{"path": str(self.sheets.folder(self.id, "body", run) / "sheet.png")}])
        self.colours = ["bad", "bad"]  # a twin that does not come out is not shown
        self.assertIn("again", self.wait(self.client.post(f"{url}/grey"))["progress_detail"])
        self.assertEqual(self.client.get(url).json()["orders"][0]["grey"]["look"], "")
        self.finish("hair")
        self.assertNotIn("grey", str(self.given))  # no later sheet is drawn from it
        self.assertEqual(self.client.post(f"{self.url}/hair/runs/{self.row('hair')['accepted']}/grey").status_code, 409)

    def test_everything_at_once(self) -> None:
        self.assertEqual(self.wait(self.client.post(f"{self.url}/draw-all", json={"tries": 2}))["status"], "done")
        over = self.client.get(self.url).json()["sheets"]
        self.assertTrue(all(s["accepted"] and not s["stale"] for s in over))
        self.assertEqual([bool((s["runs"][0]["maps"] or {}).get("ok")) for s in over], [True, False, False])  # pores are read by the skin itself, hair by the hair
        self.assertEqual([bool(s["runs"][0]["grey"]) for s in over], [True, False, False])
        self.assertEqual(self.client.post(f"{self.url}/draw-all").status_code, 409)

    def test_everything_at_once_makes_a_grey_version_that_did_not_come_out_again(self) -> None:
        self.colours = ["good", "good", *["bad"] * 2]  # draft and full size of the first sheet; then its grey twin twice
        self.wait(self.client.post(f"{self.url}/draw-all", json={"tries": 2}))
        first = self.row("body")["runs"][0]
        self.assertEqual((first["grey"], len(self.row("body")["runs"])), ("", 2))
        drawn = len(self.drawn)
        self.assertEqual(self.wait(self.client.post(f"{self.url}/draw-all", json={"tries": 2}))["status"], "done")
        self.assertEqual((bool(self.row("body")["runs"][0]["grey"]), len(self.drawn) - drawn), (True, 1), "only the grey version, no new sheet")
        self.assertEqual(self.client.post(f"{self.url}/draw-all").status_code, 409)

    def test_everything_at_once_leaves_one_sheet_open_and_goes_on(self) -> None:
        self.colours = ["good", "good", "good", "bad", "bad"]  # draft, full size and grey twin of the first sheet; then no draft of the hair passes
        got = self.wait(self.client.post(f"{self.url}/draw-all", json={"tries": 2}))
        self.assertEqual(got["status"], "error")
        self.assertIn("Everything else is done", got["errors"][0])
        self.assertIn("Hair", got["errors"][0])
        self.assertEqual([bool(self.row(s)["accepted"]) for s in ("body", "hair", "skin")], [True, False, True])

    def test_everything_at_once_stops_at_what_does_not_pass_and_at_the_limit(self) -> None:
        self.colours = ["good", "bad", "bad"]
        got = self.wait(self.client.post(f"{self.url}/draw-all", json={"tries": 2}))
        self.assertEqual(got["status"], "error")
        self.assertIn("full size", got["errors"][0])
        self.assertIsNone(self.row("body")["accepted"])
        self.assertEqual(len(self.drawn), 3)
        got = self.wait(self.client.post(f"{self.url}/draw-all", json={"most_usd": 0.0001}))
        self.assertIn("limit", got["errors"][0])
        self.assertEqual(len(self.drawn), 3)
        self.map_ok = False
        got = self.wait(self.client.post(f"{self.url}/draw-all"))
        self.assertIn("normals", got["errors"][0])


class StepTests(unittest.TestCase):
    def test_a_step_outlives_the_studio_and_is_not_begun_twice(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            top = Path(tmp)
            (top / "turn.py").write_text(f"import time\nopen({str(top / 'begun')!r}, 'a').write('x')\nprint('[maps] first', flush=True)\ntime.sleep(2.5)\nprint('[maps] second', flush=True)\n")
            studio = ("import sys; from pathlib import Path; from thrum_pipeline.playground import sheet_studio as S\n"
                      f"S.TURN, S.STEPS = Path({str(top / 'turn.py')!r}), Path({str(top / 'steps')!r})\n"
                      "S.run_program(['maps', 'a', 'b', 'mac'], lambda s: print(s, flush=True))")
            first = sp.Popen([sys.executable, "-c", studio], cwd=ROOT, stdout=sp.PIPE, text=True)
            self.assertEqual(first.stdout.readline().strip(), "First")
            first.kill()
            first.wait()
            first.stdout.close()
            second = sp.run([sys.executable, "-c", studio], cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual((second.returncode, second.stdout.split()), (0, ["First", "Second"]), second.stderr)
            self.assertEqual((top / "begun").read_text(), "x")
            self.assertEqual(list((top / "steps").iterdir()), [])


if __name__ == "__main__":
    unittest.main()

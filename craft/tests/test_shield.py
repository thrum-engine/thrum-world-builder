"""The cover of the SFW view: what is not known to be dressed is covered, and no way of asking gets round it. The figures here are drawn, grey shapes on white."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from thrum_pipeline.playground import shield
from thrum_pipeline.playground.models import GenerationRecord
from thrum_pipeline.playground.server import create_app
from thrum_pipeline.playground.storage import PlaygroundStore

SKIN = (190, 140, 115)


def figure(size=(600, 900), at=(300, 30), tall=840) -> Image.Image:
    """A head, a trunk, two arms held away and two legs."""
    im = Image.new("RGB", size, "white")
    d, (x, y) = ImageDraw.Draw(im), at
    box = lambda a, b, c, e: d.rectangle((x + a * tall, y + b * tall, x + c * tall, y + e * tall), fill=SKIN)
    box(-.05, 0, .05, .15), box(-.09, .14, .09, .52), box(-.09, .5, -.01, 1), box(.01, .5, .09, 1), box(-.2, .18, -.08, .22), box(.08, .18, .2, .22)
    return im


def rec(coverage: str, framing: str = "full_body", view: str = "front", **more) -> SimpleNamespace:
    return SimpleNamespace(coverage_mode=coverage, framing=framing, view=view, parent_id=None, pair_id=None, **more)


class ShieldTests(unittest.TestCase):
    def test_only_what_is_known_to_be_dressed_goes_without_a_cover(self) -> None:
        at = "generations/explore/front_gen-1.png"
        self.assertEqual(shield.kind(at, None), shield.ALL)
        self.assertEqual(shield.kind(at, rec("clothed_turnaround", prompt="in her birthday suit")), "figure")  # words prove nothing
        self.assertEqual(shield.kind(at, rec("minimal_neutral_cover")), "dressed")  # looked at before it is believed
        for bare in ("sheets/body/r/body.png", "sheets/body/r/body_look.jpg", "sheets/body/r/maps/body/normal.png", "sheets/body/r/maps/body/depth.png"):
            self.assertEqual(shield.kind(bare), "sheet")
        for bare in ("sheets/body/r/her.png", "sheets/body/r/maps/body/body_front_picture.png", "sheets/body/r/body_grey_drawn.png", "sheets/figure/gen-1.jpg", "sheets/skin/r/body_front.png",
                     "sheets/something_new/r/a.png", "turnaround_contact_sheet.png", "native_48mp/a.png"):
            self.assertEqual(shield.kind(bare), shield.ALL, bare)
        for fine in ("sheets/body/r/body_grey.png", "sheets/hair/r/hair.png", "sheets/body/r/run.json", "guides/stick_front.png"):
            self.assertEqual(shield.kind(fine), "", fine)

    def test_bars_lie_over_chest_and_hips_and_leave_the_rest(self) -> None:
        with patch.object(shield, "_joints", return_value=[]):
            boxes = shield._figure(np.asarray(figure()))
        out = np.asarray(shield.paint(figure(), boxes))
        row = lambda share: tuple(out[int(30 + share * 840), 300])
        for share in (.18, .25, .33, .41, .50, .58):
            self.assertEqual(row(share), shield.BLACK, share)
        for share in (.05, .37):
            self.assertEqual(row(share), SKIN, share)  # the face and the waist stay visible
        self.assertEqual(tuple(out[int(30 + .9 * 840), 270]), SKIN)

    def test_a_try_that_failed_its_checks_is_covered_by_what_it_shows_itself(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "sheets/body/r"
            run.mkdir(parents=True)
            for name in ("run.json", "order_body.json"):
                (run / name).write_text('{"fields": ["said"]}')
            for name in ("body.png", "body_try1_look.jpg"):
                figure().save(run / name)
            self.assertEqual(shield.kind("sheets/body/r/body_try1_look.jpg"), "sheet")
            self.assertEqual(shield._order_of(run / "body_try1_look.jpg"), (run / "body_try1_look.jpg", {"fields": ["said"]}), "its figures stand a little elsewhere than those of the sheet that was kept")

    def test_several_figures_or_none_are_blanked_as_a_whole(self) -> None:
        two = Image.new("RGB", (1200, 900), "white")
        two.paste(figure(), (0, 0)), two.paste(figure(), (600, 0))
        with patch.object(shield, "_joints", return_value=[]):
            self.assertIsNone(shield._figure(np.asarray(two)))
            self.assertIsNone(shield._figure(np.full((900, 600, 3), 255, np.uint8)))
        self.assertLess(len(shield.paint(figure(), shield.ALL).getcolors(1 << 20)), 200)

    def test_the_server_sends_no_bare_picture_unless_it_is_asked_for(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(shield, "_joints", return_value=[]):
            store = PlaygroundStore(Path(tmp) / "playground")
            client = TestClient(create_app(store=store))
            proj, rel = store.create("Test", preset_id="blank_slate"), "generations/explore/front_gen-aaaaaa01.png"
            path = store.resolve_asset_path(proj.id, rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            figure().save(path)
            url = f"/api/files/{proj.id}/{rel}"
            middle = lambda reply: np.asarray(Image.open(io.BytesIO(reply.content)).convert("RGB"))[int(30 + .5 * 840), 300]
            self.assertEqual(client.get(url).headers["x-covered"], "1")  # not in the project: nobody knows what it shows
            proj.generations.append(GenerationRecord("gen-aaaaaa01", proj.id, "explore", "full_body", "front", "minimax_h3", "m", 1, True, 600, 900, "draft", "", "", "", "", "unobstructed_anatomy", None, [], None, rel, ""))
            store.save(proj)
            for asked in (url, f"{url}?w=1100", url.replace("/explore/", "/explore/%2e/"), f"/api/files/{proj.id}/refs/%2e%2e/{rel}"):
                got = client.get(asked)
                self.assertEqual(got.headers.get("x-covered"), "1", asked)
                self.assertLess(int(middle(got).max()), 40, asked)
            self.assertGreater(int(middle(client.get(f"{url}?bare=1")).max()), 150)
            with patch.object(shield, "covered", side_effect=OSError):
                self.assertEqual(client.get(url).status_code, 503)  # rather no picture than a bare one


if __name__ == "__main__":
    unittest.main()

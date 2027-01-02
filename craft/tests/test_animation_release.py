"""One checked local build for the showcase. The studio files stay put."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint import animation_pool as pool
from thrum_pipeline.sculpt.joint.mocap import showcase


class LocalViewer(unittest.TestCase):
    def setUp(self):
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.root = Path(cache.name)
        self.build, self.studio = self.root/"build", self.root/"studio"
        self.member = pool.Member("sample", "v4", "workspace/sheets", True)
        self.actor = self.member.actor
        self.web = self.build/"web"
        self.directory = self.studio/"web/.local-reference/showcase"
        self.source = "public/lab/motion/sample-v4/move.bin"
        self.movie = ".local-reference/sample-v4/motion/compare.mp4"
        for root, product in ((self.studio, b"studio"), (self.build, b"fitted")):
            folder = root/self.member.work/self.member.tag
            folder.mkdir(parents=True)
            for name in ("surface.npz", "detail_rest.npy"):
                (folder/name).write_bytes(b"same sculpt")
            char = root/"web/public/actors"/self.actor
            char.mkdir(parents=True)
            (char/"character.glb").write_bytes(product)
            self.sha = showcase.digest(char/"character.glb")
            (char/"actor.json").write_text(json.dumps(dict(sha256=self.sha, vertices=42, wears="base")))
        self.files = {}
        for name in (self.source, self.movie):
            f = self.web/name
            f.parent.mkdir(parents=True)
            f.write_bytes(b"first")
            self.files[name] = showcase.digest(f)
        (self.web/self.movie).with_name("rejected.mp4").write_bytes(b"leave me")
        self.report = dict(verified=dict(actor=self.actor, body=self.sha, transfers={"Wave":{"track":"a"*64}},
                                         captures=1, readings=1), wardrobe=[dict(id="sport", file="top")])

    def publish(self):
        with patch.object(showcase, "paths", return_value=self.files):
            return showcase.publish(self.build, self.studio, [self.member], [self.report])

    def test_only_selected_files_and_verified_outfits_are_published_locally(self):
        index = self.publish()
        self.assertEqual(self.publish(), index)
        release = self.directory/index["release"]
        self.assertEqual((release/"films/sample-v4/motion/compare.mp4").read_bytes(), b"first")
        self.assertFalse(any(release.rglob("rejected.mp4")))
        self.assertEqual((self.studio/"web/public/actors/sample-v4/character.glb").read_bytes(), b"studio")
        book = json.loads((release/"lab/clothing/sample-v4/wardrobe.json").read_text())
        self.assertEqual(book["sets"], self.report["wardrobe"])
        row = json.loads((release/"films/pool.json").read_text())["members"][0]
        self.assertEqual(row["recordings"], {"Wave":"a"*64})
        self.assertTrue(row["speech"])
        self.assertNotEqual(row["studio"], row["body"])

    def test_offline_comparison_actor_cannot_leak_into_the_showcase(self):
        from dataclasses import replace
        comparison = replace(self.member, subject="comparison", showcase=False)
        with patch.object(showcase, "paths", return_value=self.files) as checked:
            index = showcase.publish(self.build, self.studio, [comparison, self.member], [{}, self.report])
        checked.assert_called_once_with(self.web, self.report)
        self.assertEqual([x["id"] for x in index["members"]], [self.actor])
        with self.assertRaisesRegex(ValueError, "No actors selected"):
            showcase.publish(self.build, self.studio, [comparison], [{}])
        self.assertEqual(json.loads((self.directory/"index.json").read_text()), index)

    def test_changed_files_abort_without_replacing_the_last_version(self):
        first = self.publish()
        (self.web/self.source).write_bytes(b"second")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.publish()
        self.assertEqual(json.loads((self.directory/"index.json").read_text()), first)
        self.files[self.source] = showcase.digest(self.web/self.source)
        second = self.publish()
        self.assertNotEqual(first, second)
        for tag, expected in ((first, b"first"), (second, b"second")):
            file = self.directory/tag["release"]/"lab/motion/sample-v4/move.bin"
            self.assertEqual(file.read_bytes(), expected)
        file.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "Damaged"):
            self.publish()

    def test_a_fresh_but_unreviewed_rig_cannot_replace_the_reviewed_build(self):
        old = self.publish()
        with patch.object(showcase, "paths", return_value=self.files):
            def promote():
                return showcase.publish(self.build, self.studio, [self.member], [self.report], reviewed=old["release"])

            self.assertEqual(promote(), old)
            (self.web/self.source).write_bytes(b"new")
            self.files[self.source] = showcase.digest(self.web/self.source)
            with self.assertRaisesRegex(ValueError, "changed since review"):
                promote()
        self.assertEqual(json.loads((self.directory/"index.json").read_text()), old)
        self.assertEqual({p.name for p in self.directory.iterdir()}, {"index.json", old["release"]})

    def test_publication_requires_the_same_face_calibration_but_allows_other_studies(self):
        def set_light(root, strength, hair):
            (root/"web/public/actors"/self.actor/"targets.json").write_text(json.dumps({
                "sample_cast": {"camera": "front", "lamp": strength}, "hair": hair}))
        set_light(self.studio, 1, "new")
        set_light(self.build, 1, "previous")
        old = self.publish()
        set_light(self.studio, 2, "new")
        with self.assertRaisesRegex(ValueError, "face calibration"):
            self.publish()
        self.assertEqual(json.loads((self.directory/"index.json").read_text()), old)

    def test_sculpt_changes_require_a_new_binding_before_install(self):
        with self.assertRaisesRegex(ValueError, "separately"):
            showcase.publish(self.build, self.build, [], [])
        folder = self.studio/self.member.work/self.member.tag
        (folder/"form_rest.npy").write_bytes(b"new face")
        with self.assertRaisesRegex(ValueError, "form_rest"):
            self.publish()
        self.assertFalse((self.directory/"index.json").exists())
        (self.build/self.member.work/self.member.tag/"form_rest.npy").write_bytes(b"new face")
        (self.studio/"web/public/actors/sample-v4/character.glb").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "dressed"):
            self.publish()

    def test_file_boundaries_exclude_sources_and_external_links(self):
        secret = self.root/"outside"
        secret.write_bytes(b"outside")
        (self.web/"public/link").symlink_to(secret)
        for invalid in ("film.mp4", "../outside", "public/../../outside", str(secret), "public/link"):
            with self.assertRaises(ValueError):
                showcase.copy_item(self.web, self.root/"target", invalid, showcase.digest(secret))

    def test_fitted_lids_need_real_anchors_and_complete_arrays(self):
        binary = self.root/"lids.bin"
        binary.write_bytes(gzip.compress(bytes(35)))
        report = dict(nearest_mm=.01, gap_when_shut_mm=0., folded_open_mm2=0.,
                      folded_shut_mm2=0., turned_mm2=0., kink_mm=.05)
        eyes = [dict(side=s, report=report) for s in ("left", "right")]
        meta = dict(body=self.sha, vertices=1, fit=[[0,0.,0.,0.]], eyes=eyes,
                    arrays=dict(normal=dict(count=1, at=0, wide=3, planes=1),
                                lid=dict(count=1, at=3, wide=32, planes=1)))
        positions = np.zeros((3, 3))
        showcase.check_lids(meta, binary, positions, self.sha)
        for bad in (dict(fit=[]), dict(body="different"), dict(fit=[[-1,0,0,0]]),
                    dict(fit=[[0,0.,0.,.00031]]), dict(fit=[[1,np.nan,0,0]]), dict(vertices=3)):
            with self.assertRaises(ValueError):
                showcase.check_lids(meta | bad, binary, positions, self.sha)
        for changed in ({}, report | dict(turned_mm2=.7), report | dict(kink_mm=float('nan'))):
            with self.assertRaisesRegex(ValueError, "geometry check"):
                showcase.check_lids(meta | dict(eyes=[eyes[0], eyes[1] | dict(report=changed)]),
                                    binary, positions, self.sha)
        with self.assertRaisesRegex(ValueError, "Both eyelids"):
            showcase.check_lids(meta | dict(eyes=[eyes[1]]*2), binary, positions, self.sha)
        binary.write_bytes(gzip.compress(bytes(34)))
        with self.assertRaisesRegex(ValueError, "Damaged"):
            showcase.check_lids(meta, binary, positions, self.sha)

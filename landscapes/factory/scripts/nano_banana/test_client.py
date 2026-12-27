"""Offline tests. Never read credentials or call Google."""
import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
import client
import generate

TOKEN = "fixture_" + "x" * 24
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIW2NgYGD4DwABBAEAHnOcQAAAAABJRU5ErkJggg==")


class TestNano(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.recipe = self.root / "recipe.json"
        self.recipe.write_text(json.dumps({"prompt":"test","transparent":True}))
        self.cache = self.root / "out"
        self.getkey = self.enterContext(patch.object(client, "credential", return_value=TOKEN))
        self.conn = self.enterContext(patch.object(client.http.client,"HTTPSConnection")).return_value
        self.resp = self.conn.getresponse.return_value
        self.resp.status = 200
        self.resp.read.return_value = json.dumps({"steps":[{"type":"model_output",
            "content":[{"type":"image","data":base64.b64encode(PNG).decode()}]}]}).encode()

    def test_check_is_get_only(self):
        self.resp.read.return_value = json.dumps({"name":"models/"+client.MODEL}).encode()
        client.check(TOKEN)
        self.conn.request.assert_called_once_with("GET", "/v1beta/models/"+client.MODEL,
                                                  headers={"x-goog-api-key":TOKEN})

    def test_dry(self):
        self.assertIn("Dry run", generate.generate(self.recipe, self.cache))
        self.assertFalse(self.cache.exists())
        self.getkey.assert_not_called()
        self.conn.request.assert_not_called()

    def test_cache_integrity_and_request(self):
        source = self.root / "reference.png"
        source.write_bytes(PNG)
        def run():
            return generate.generate(self.recipe, self.cache, source, submit=True)
        output = run()
        self.assertEqual(run(), output)
        self.assertEqual(output.read_bytes(), PNG)
        for path in output.parent.iterdir():
            self.assertNotIn(TOKEN.encode(), path.read_bytes())
        method, path, body, headers = self.conn.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1beta/interactions"))
        self.assertEqual(headers["Api-Revision"], client.REVISION)
        job = json.loads(body)
        self.assertFalse(job["store"])
        self.assertEqual(job["response_format"]["background"], "transparent")
        self.assertEqual(job["input"][0]["type"], "image")
        output.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            run()
        self.assertEqual(self.conn.request.call_count, 1)

    def test_timeout_blocks_duplicate(self):
        self.conn.request.side_effect = TimeoutError()
        for message in ["No automatic retry", "Unresolved"]:
            with self.assertRaisesRegex(client.SetupError, message):
                generate.generate(self.recipe, self.cache, submit=True)
        self.assertEqual(self.conn.request.call_count, 1)

    def test_payment_rejection_does_not_retry(self):
        self.resp.status = 402
        self.resp.read.return_value = b'{"error":{"status":"RESOURCE_EXHAUSTED"}}'
        with self.assertRaisesRegex(client.SetupError, "402.*Prepay"):
            generate.generate(self.recipe, self.cache, submit=True)
        with self.assertRaisesRegex(client.SetupError, "Unresolved"):
            generate.generate(self.recipe, self.cache, submit=True)
        self.assertEqual(self.conn.request.call_count, 1)

    def test_reject_redirect(self):
        self.resp.status = 307
        with self.assertRaisesRegex(client.SetupError,"HTTP 307"):
            client.check(TOKEN)
        self.assertEqual(self.conn.request.call_count, 1)

    def test_auth_failure_only_shows_known_reasons(self):
        self.resp.status = 401
        for reason in ("ACCESS_TOKEN_TYPE_UNSUPPORTED", TOKEN, None):
            self.resp.read.return_value = json.dumps({"error":{
                "message":TOKEN, "details":[{"reason":reason, "metadata":{"key":TOKEN}}]}}).encode()
            with self.assertRaises(client.KeyRejected) as caught:
                client.check(TOKEN)
            self.assertNotIn(TOKEN, str(caught.exception))
            self.assertIn("401", str(caught.exception))
            if reason == "ACCESS_TOKEN_TYPE_UNSUPPORTED":
                self.assertIn(reason, str(caught.exception))

    def test_retry_only_saves_accepted_key(self):
        self.enterContext(patch.object(client.sys, "argv", ["client.py", "setup"]))
        self.enterContext(patch.object(client.sys.stdin, "isatty", return_value=True))
        self.enterContext(patch("builtins.print"))
        prompt = self.enterContext(patch.object(client.getpass, "getpass", side_effect=[TOKEN, TOKEN+"y"]))
        save = self.enterContext(patch.object(client, "save"))
        denied = Mock(status=401)
        denied.read.return_value = b"{}"
        self.resp.read.return_value = json.dumps({"name":"models/"+client.MODEL}).encode()
        self.conn.getresponse.side_effect = [denied, self.resp]
        client.main()
        self.assertEqual(prompt.call_count, 2)
        save.assert_called_once_with(TOKEN+"y")
        self.assertEqual([call.args[0] for call in self.conn.request.call_args_list], ["GET","GET"])

    def test_keychain_secret_is_not_an_argument(self):
        with patch.object(client.sys,"platform","darwin"), patch.object(client,"keychain",return_value=TOKEN), \
             patch.object(client.subprocess,"run",return_value=Mock(returncode=0)) as run:
            client.save(TOKEN)
            self.assertNotIn(TOKEN, str(run.call_args.args))
            with self.assertRaises(client.SetupError):
                client.save(TOKEN+"\nhelp")
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()

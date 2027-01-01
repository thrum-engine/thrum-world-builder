"""How the studio gets into a rented machine. No machine, no internet."""

import unittest
from pathlib import Path
from unittest.mock import patch

from thrum_pipeline.playground import runpod_client


class Door(unittest.TestCase):
    def test_a_machine_is_known_by_its_own_number_and_not_by_an_address_that_others_had(self) -> None:
        with patch.object(runpod_client, "ensure_ssh_key", lambda: (Path("key"), "pub")):
            one, two = (runpod_client._ssh_args_for_pod({"id": i, "ssh": {"direct": {"host": "10.0.0.1", "port": 22}}}) for i in ("aaa", "bbb"))
        self.assertIn("HostKeyAlias=runpod-aaa", one[0])
        self.assertIn("HostKeyAlias=runpod-bbb", two[1])
        self.assertIn("StrictHostKeyChecking=accept-new", one[0], "the same machine with another key is still refused")

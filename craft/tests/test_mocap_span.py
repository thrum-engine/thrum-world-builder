"""An installed performance library plays without importing the studio sculpt tools."""
from unittest import TestCase
import subprocess
import sys


class RangeImports(TestCase):
    def test_motion_range_needs_no_script_checkout(self):
        # A fresh interpreter cannot reuse another test's loaded sculpt modules.
        subprocess.run([sys.executable, "-c", """
import sys
sys.modules['scripts'] = None
from thrum_pipeline.sculpt.joint.mocap import span
assert 'thrum_pipeline.sculpt.joint.actor' not in sys.modules
"""], check=True)

"""The studio takes up changed code between two runs, never during one, and never code that does not start."""

import threading
import time
import unittest

from thrum_pipeline.playground.__main__ import watch


class Restart(unittest.TestCase):
    def setUp(self) -> None:
        self.files, self.drawing, self.fault, self.times, self.said, self.held = {"a.py": 1}, False, "", 0, [], []
        self.thread = threading.Thread(target=watch, args=(lambda: self.drawing, self.again), daemon=True,
                                       kwargs={"seen": lambda: dict(self.files), "wrong": lambda: self.fault, "pause": 0.02, "note": self.said.append, "hold": self.held.append})
        self.thread.start()

    def again(self) -> None:
        self.times += 1

    def after(self, what, most: float = 2.0) -> bool:
        until = time.time() + most
        while time.time() < until and not what():
            time.sleep(0.01)
        return bool(what())

    def test_only_once_the_run_is_through(self) -> None:
        self.drawing = True
        time.sleep(0.05)
        self.files["a.py"] = 2
        time.sleep(0.3)
        self.assertEqual((self.times, self.held[-1]), (0, True), "what nobody asked for does not begin meanwhile")
        self.drawing = False
        self.assertTrue(self.after(lambda: self.times == 1))

    def test_nothing_changed_nothing_happens(self) -> None:
        time.sleep(0.3)
        self.assertEqual(self.times, 0)

    def test_code_that_does_not_start_is_left_and_the_next_change_is_taken(self) -> None:
        time.sleep(0.05)
        self.fault = "SyntaxError: invalid syntax"
        self.files["a.py"] = 2
        self.assertTrue(self.after(lambda: self.said))
        self.assertEqual((self.times, "SyntaxError" in self.said[0], self.held[-1]), (0, True, False))
        self.fault = ""
        self.files["a.py"] = 3
        self.assertTrue(self.after(lambda: self.times == 1))


if __name__ == "__main__":
    unittest.main()

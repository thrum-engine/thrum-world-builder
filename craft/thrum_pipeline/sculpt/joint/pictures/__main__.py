"""What to do in which order, from a few words about somebody to finished pictures and films: see steps.py."""

import argparse

from . import steps

if __name__ == "__main__":
    a = argparse.ArgumentParser(prog="python -m thrum_pipeline.sculpt.joint.pictures", description=__doc__)
    a.add_argument("pictures", nargs="?", help="the person's folder in studies/pictures; without it the names stay open")
    a.add_argument("--ws", help="their folder in workspace/joint")
    a.add_argument("--tag", help="which fit of their body")
    print(steps.text({k: v for k, v in vars(a.parse_args()).items() if v}))

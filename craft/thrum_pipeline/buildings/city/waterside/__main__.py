"""Compile a waterside lot for review, or verify and reuse a previous job."""

import argparse
import json
from pathlib import Path

from .compile import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("brief", type=Path)
    parser.add_argument("job", type=Path)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--draft", action="store_true", help="Run geometry checks and omit the preview and release receipt")
    args = parser.parse_args()
    record = build(**vars(args))
    print(json.dumps(dict(output=str(args.job), **{k: v for k, v in record.items() if k != "files"}), indent=2))


if __name__ == "__main__":
    main()

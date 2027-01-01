"""Plant families also use a reviewed bark map unless the plant lacks woody parts."""
import json


def stock(build):
    bark = json.loads((build / "plant-study.json").read_bytes())["bark"]
    return {bark["file"].removesuffix(".png"): bark["sha256"]} if bark else {}

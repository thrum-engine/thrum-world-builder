"""What the picture program (ComfyUI with MiniMax H3) is sent for an order. The same for everybody who draws a sheet: the studio's page and the trials.

`graph(order, names, held)`: `names` are the uploaded pictures, in the order of `order["references"]`; `held` the picture and the mask of `order["settings"]["held"]`, where a part of the sheet is not
drawn but stays as it was laid in (hold.py).

A full size is drawn in one go, all steps at that size. Enlarging an accepted draft and drawing only the last steps large keeps the woman, but not the detail: below one
millimetre it has half the contrast of a photograph, and every outline gets a grey rim.
"""
from __future__ import annotations


def graph(order: dict, names: list[str], held: list[str] | None = None) -> dict:
    from ..providers import MiniMaxH3RunPodProvider
    s = order["settings"]
    if s.get("held") and not held:
        raise ValueError("A part of this sheet is held. The picture and the mask for it have to be sent with the references.")
    if "grown_from" in s:
        from . import grow
        return grow.graph(order, names[0])
    return MiniMaxH3RunPodProvider._build_api_graph(None, prompt_text=order["prompt"], uploaded_names=names, width=order["width"], height=order["height"], seed=order["seed"], steps=s["steps"],
                                                    sampler_kind=s.get("sampler", "lcm"), s_noise=s.get("s_noise", 1.1), s_noise_end=s.get("s_noise_end", .9), scheduler=s.get("scheduler", "simple"), **({"held": held} if s.get("held") else {}))

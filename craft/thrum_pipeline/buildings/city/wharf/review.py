"""Reload the actual staged GLBs before rendering the family inspection sheet."""

from ..static_family import Frame


def panels(plan):
    views = [
        ("counter", [("stall", (0, 0, 0))], (1.971, -4.6, 1.85), (0, 0, 1.177), 44),
        ("catch", [("stall", (0, 0, 0))], (-0.552, -1.244, 1.751), (-0.345, -0.19, 1.014), 42),
        ("cargo", [("crate", (-0.357, 0, 0)), ("crate", (-0.357, 0, 0.49)), ("keg", (0.405, 0.052, 0))],
         (1.424, -2.626, 1.731), (0, 0, 0.442), 55),
        ("berth", [("mooring", (0, 0, 0)), ("fender", (0.319, 0, 0.852))],
         (1.324, -2.282, 1.368), (0.106, 0, 0.468), 71),
        ("hawser", [("rope", (0, 0, 0))], (-0.65, -1.01, 1.145), (0, 0, 0.046), 64),
        ("light", [("lantern", (0, 0, 0.868))], (0.763, -1.553, 0.611), (0, 0, 0.553), 76),
    ]
    if plan.variants:
        trio = [("stall" if not key else "stall-" + key, ((i - 1) * 2.756, 0, 0))
                for i, key in enumerate(["", *sorted(plan.variants)[:2]])]
        views[0] = ("market", trio, (1.031, -9.121, 3.698), (0, 0, 1.232), 33)
        if {"tea", "sailcloth"} <= plan.variants.keys():
            views[1] = ("tea", [("stall-tea", (0, 0, 0))], (1.06, -4.18, 1.51), (0, 0, 1.212), 42)
            views[4] = ("sailcloth", [("stall-sailcloth", (0, 0, 0))], (-1.6, -4.24, 1.763), (0, 0, 1.192), 44)
            views[2][1].append(("rope", (0.413, -.422, 0)))
    if plan.water_history:
        keys = ["mooring", *["mooring-" + key for key in sorted(plan.water_history["columns"])[:2]]]
        group = [(key, ((i - (len(keys) - 1) / 2) * .88, 0, 0)) for i, key in enumerate(keys)]
        group.append(("fender", (group[-1][1][0] + .319, 0, .852)))
        views[3] = ("berth", group, (1.39, -3.27, 1.05), (.093, 0, .48), 43)
    return [Frame(*view, dusk=view[0] == "light") for view in views]

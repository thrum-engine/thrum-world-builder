"""Render the published GLBs from above the roofs and a pedestrian's eye."""
from ..static_family import Frame


def views(p):
    start = [(p.id, 0)]
    if p.profile == "tower":
        return [
            ("plaza", start, (12, -30, 7.1), (0, 0, 9.91), 47),
            ("reverse", start, (-17, 26, 13), (0, 0, 9.91), 47),
            ("skyline", start, (-20, -14, 23), (0, 0, 11.6), 43),
            ("clock", start, (1.07, -7.52, 8.29), (0, -2.186, 9.17), 49),
            ("bell", start, (-1.659, -7.021, 11.713), (0, -.54, 12.882), 42),
            ("portal", start, (-2.67, -9.065, 1.64), (0, -2.855, 1.898), 41)
        ]
    end = [(next(iter(p.variants), p.id), 0)]
    pair = [(p.id, -p.a - .145), (end[0][0], p.a + .145)]
    return [
        ("gallery", start, (7.5, -17.95, 4.12), (0, -.3, 5.29), 43),
        ("customs", end, (-6.77, -16.543, 4.93), (0, 0, 4.427), 46),
        ("lane", pair, (9.282, -22.145, 1.62), (0, -.285, 4.627), 41),
        ("roofline", pair, (-9, 20, 17.45), (0, .35, 5.7), 45),
        ("balcony", start, (3.458, -9.651, 4.315), (.526, -3.231, 4.173), 46),
        ("counter", end, (-3.265, -9.849, 1.627), (-.664, -3.001, 2.344), 41)
    ]


def panels(p):
    return [Frame(name, [(key, (x, 0, 0)) for key, x in instances], eye, target, lens,
                  sun=(.56, -.92, -.84) if eye[1] > 0 else (-.63, .92, -.84))
            for name, instances, eye, target, lens in views(p)]

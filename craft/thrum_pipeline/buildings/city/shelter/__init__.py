"""Reusable wall instruments, wet weather equipment and counter fittings."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

from ...surfaces import MATERIALS
from ..geometry import Lot
from ..static_family import Frame, build_family, vector
from .counter import radio, tea
from .soft import bedroll, mat, rail
from .wall import barometer, dispatch, hood, refuge


@dataclass(frozen=True)
class Plan:
    id: str
    label: str
    enamel: str
    pressure_hpa: int
    radio_channel: int
    lamp_cd: int
    seed: int

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,24}", self.id) or not self.label.strip():
            raise ValueError("Provide a shelter id and label")
        if self.enamel not in {"Sounding", "Pine", "Oxblood", "Marine", "Indigo", "Navy"}:
            raise ValueError("Unknown marine enamel")
        for field, low, high in (("pressure_hpa", 945, 1045), ("radio_channel", 1, 99),
                                 ("lamp_cd", 10, 800), ("seed", 0, 2147483647)):
            value = getattr(self, field)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{field} must be an integer from {low} to {high}")


# Wall pieces face +Z and sit on their back face. Every support lists
# witnesses for a post-export fit test. Bench and desktop pieces use Y=0.
AMBER = (1, .691, .404)
LAMP_OFFSET = (0, -.169, .574)
FITTINGS = {
    "board-light": (hood, "wall", "light"),
    "barometer": (barometer, "wall", "weather"),
    "dispatch": (dispatch, "wall", "office"),
    "vest-rail": (rail, "wall", "rescue"),
    "refuge": (refuge, "wall", "wayfinding"),
    "radio": (radio, "ground", "office"),
    "tea": (tea, "ground", "office"),
    "bedroll": (bedroll, "ground", "rescue"),
    "mat": (mat, "ground", "entrance"),
}


def author(p, batch):
    MATERIALS.update({
        "Sounding": ("24505a", .28, .22, "stone"),
        "Rescue": ("ff6a1e", .46, .06, "stone"),
        "Wax": ("f1a134", .43, .04, "stone"),
        "Canvas": ("688579", .91, 0, "stone"),
        "Steel": ("8b948a", .38, .82, "stone"),
        "Coffee": ("4a2816", .19, 0, None),
        "Mud": ("61452f", .33, .0, "stone"),
    })
    members = {}
    for key, (generate, pivot, zone) in FITTINGS.items():
        s = Lot(p)
        s.level = key
        bearings = generate(s)
        model = batch.export(key, s, limit=5400, pbr=True)
        low, high = model.low, model.high
        if abs(low[2 if pivot == "wall" else 1]) > .0001:
            raise ValueError(f"{key} lost its {pivot} pivot")
        members[key] = dict(**model.facts(), pivot=pivot, zone=zone, bearings_m=bearings,
                            centre_m=vector((low + high) / 2), clearance_radius_m=model.radius)
    members["board-light"].update(
        point_light=dict(position=LAMP_OFFSET, intensity=p.lamp_cd, range=4.8, color=AMBER),
        sockets=dict(diffuser=[0, -.051, .443]))
    members["barometer"]["dial_hpa"] = p.pressure_hpa
    members["radio"]["channel"] = p.radio_channel
    return dict(forward="+Z", units="metres", up="+Y", members=members)


def panels(p):
    x, y, z = LAMP_OFFSET
    lights = (((x, -z, .936 + y), AMBER, p.lamp_cd / 5.2),)
    return [
        Frame("weather", [("barometer", (0, 0, .35))], (.205, -1.02, .506), (0, 0, .334), 60, wall=True),
        Frame("service", [("radio", (-.197, 0, 0)), ("tea", (.19, -.046, 0))],
              (.293, -1.17, .495), (-.032, 0, .222), 48),
        Frame("ready", [("vest-rail", (0, 0, .935))], (-.84, -2.565, .955), (0, -.132, .574), 66, wall=True),
        Frame("bedding", [("bedroll", (0, 0, .017)), ("mat", (0, -.117, 0))],
              (-.76, -1.5, 1.53), (0, -.097, .08), 39),
        Frame("watch", [("board-light", (0, 0, .936)), ("dispatch", (0, 0, .453))],
              (.75, -1.79, .683), (0, -.242, .605), 43, dusk=True, wall=True, lights=lights),
        Frame("refuge", [("refuge", (0, 0, .53))], (.281, -1.935, .7), (0, 0, .53), 52, wall=True),
    ]


def build(brief, job, **options):
    plan = Plan(**json.loads(brief.read_text()))
    folder = Path(__file__).parent
    return build_family(plan, job, command="shelter", kind="family", biome="wetland", entry="vest-rail.glb",
                        source="Original Thrum relief supplies and office equipment with reviewed Grove driftwood.",
                        dependencies=list(folder.glob("*.py")), author=author, panels=panels, **options)

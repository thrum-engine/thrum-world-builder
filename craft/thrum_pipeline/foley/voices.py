"""The stock instrument list. Extend a local mapping to add a game-specific voice."""

from . import activity, field, objects, wildlife

VOICES = {
    "water": field.water,
    "wind": field.wind,
    "rain": field.rain,
    "insects": wildlife.insects,
    "frog": wildlife.frog,
    "heron": wildlife.heron,
    "colony": wildlife.colony,
    "skiff": activity.skiff,
    "cart": activity.cart,
    "workyard": activity.workyard,
    "bell": objects.bell,
    "creak": objects.creak,
    "rope": objects.rope,
    "door": objects.door,
    "latch": objects.latch,
    "ratchet": objects.ratchet,
    "foot": objects.foot,
}

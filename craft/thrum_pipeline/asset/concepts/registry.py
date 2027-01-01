"""Only trusted in-tree modules can register a family. Studio data never contains module paths.

An unrelated new builder must not invalidate previously checked private packages.
"""

PLUGINS = {
    "turned": "turned",
    "frontage": "frontage",
    "architecture": "architecture",
    "flora": "flora",
    "hull": "hull",
}

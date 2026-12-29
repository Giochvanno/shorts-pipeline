"""The rooms drawn stories happen in, by name, so a storyboard can say where a shot is.

    living_room   the couch, the window with the moon, the doorway to the hall
    hallway       a long hall to the front door, lit from outside; knocks, feet under it
    bedroom       the bed, a lamp, the door ajar, a wardrobe that creeps open

Each is drawn in code with the same ink as the characters, so a scene is one picture, not a
photo with a cartoon pasted on. Options change how a room looks for a video; state changes
it from frame to frame. See base.py.
"""

from typing import Any

from pipeline.animate.places.base import Place, Spot, State
from pipeline.animate.places.bedroom import Bedroom
from pipeline.animate.places.hallway import Hallway
from pipeline.animate.places.living_room import LivingRoom

PLACES: dict[str, type[Place]] = {p.name: p for p in (LivingRoom, Hallway, Bedroom)}


def place(name: str, **options: Any) -> Place:
    """The place called name, with these options (its dataclass fields)."""
    try:
        cls = PLACES[name]
    except KeyError:
        raise ValueError(f"no place {name!r}; there are: {', '.join(sorted(PLACES))}") from None
    return cls(**options)


__all__ = ["PLACES", "Bedroom", "Hallway", "LivingRoom", "Place", "Spot", "State", "place"]

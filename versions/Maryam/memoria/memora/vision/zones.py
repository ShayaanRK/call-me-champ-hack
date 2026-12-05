"""Predefined areas of the home (desk, table, shelf, entrance...) as normalized rectangles."""
from __future__ import annotations

from dataclasses import dataclass

UNMARKED = "an unmarked area"


@dataclass
class Rect:
    name: str
    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def from_cfg(cls, d: dict) -> "Rect":
        x1, y1, x2, y2 = d["rect"]
        return cls(d["name"], min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    def contains(self, nx: float, ny: float) -> bool:
        return self.x1 <= nx <= self.x2 and self.y1 <= ny <= self.y2

    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def to_pixels(self, w: int, h: int) -> tuple[int, int, int, int]:
        return int(self.x1 * w), int(self.y1 * h), int(self.x2 * w), int(self.y2 * h)


class ZoneMap:
    def __init__(self, zones: list[Rect]):
        # Smaller zones win when they overlap (e.g. a "key hook" inside the "entrance").
        self.zones = sorted(zones, key=lambda z: z.area())

    @classmethod
    def from_cfg(cls, cfg: dict | None) -> "ZoneMap":
        return cls([Rect.from_cfg(z) for z in (cfg or {}).get("zones", [])])

    def zone_for_bbox(self, bbox: tuple[float, float, float, float], w: int, h: int) -> str:
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        for z in self.zones:
            if z.contains(cx, cy):
                return z.name
        return UNMARKED

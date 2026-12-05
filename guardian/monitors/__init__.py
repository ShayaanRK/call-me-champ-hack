from .objects import ObjectMonitor
from .pills import PillMonitor

REGISTRY = {
    "pills": PillMonitor,
    "objects": ObjectMonitor,
}

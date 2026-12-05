from .fall import FallMonitor
from .night_exit import NightExitMonitor
from .objects import ObjectMonitor
from .pills import PillMonitor
from .stove import StoveMonitor

REGISTRY = {
    "pills": PillMonitor,
    "objects": ObjectMonitor,
    "stove": StoveMonitor,
    "night_exit": NightExitMonitor,
    "door": NightExitMonitor,
    "fall": FallMonitor,
}

"""Task constraints on the motion label already supplied by the scene graph."""

import re


def target_motion(target: str, action: str = "") -> str:
    if re.search(r"正在行驶|行驶中|开动的|移动中|行驶的|moving\b", target, re.I):
        return "dynamic"
    if re.search(
        r"停着|停放|静止|已停稳|停靠的|停在[^，。]{1,12}的(?:那辆|这辆)|parked|stationary",
        target,
        re.I,
    ):
        return "static"
    # Parking beside a vehicle needs a fixed reference. A pedestrian is a landmark.
    parking = action == "停车" or re.search(r"停在|停车|停一下|停到|停进", target)
    if (
        parking
        and re.search(r"车|SUV", target)
        and not re.search(r"行人|跟车|跟着|跟随", target)
    ):
        return "static"
    return "any"

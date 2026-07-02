from __future__ import annotations

from typing import Any, Dict, List


ACTION_SPACES: Dict[str, List[Dict[str, object]]] = {
    "bucket7": [
        {"label": "coast", "controls": {"up": False, "right": False, "down": False, "left": False}},
        {"label": "throttle", "controls": {"up": True, "right": False, "down": False, "left": False}},
        {"label": "throttle_left", "controls": {"up": True, "right": False, "down": False, "left": True}},
        {"label": "throttle_right", "controls": {"up": True, "right": True, "down": False, "left": False}},
        {"label": "brake", "controls": {"up": False, "right": False, "down": True, "left": False}},
        {"label": "brake_left", "controls": {"up": False, "right": False, "down": True, "left": True}},
        {"label": "brake_right", "controls": {"up": False, "right": True, "down": True, "left": False}},
    ],
    "bucket9": [
        {"label": "coast", "controls": {"up": False, "right": False, "down": False, "left": False}},
        {"label": "throttle", "controls": {"up": True, "right": False, "down": False, "left": False}},
        {"label": "throttle_left", "controls": {"up": True, "right": False, "down": False, "left": True}},
        {"label": "throttle_right", "controls": {"up": True, "right": True, "down": False, "left": False}},
        {"label": "brake", "controls": {"up": False, "right": False, "down": True, "left": False}},
        {"label": "brake_left", "controls": {"up": False, "right": False, "down": True, "left": True}},
        {"label": "brake_right", "controls": {"up": False, "right": True, "down": True, "left": False}},
        {"label": "left", "controls": {"up": False, "right": False, "down": False, "left": True}},
        {"label": "right", "controls": {"up": False, "right": True, "down": False, "left": False}},
    ],
}


def get_action_space(name: str) -> List[Dict[str, object]]:
    return ACTION_SPACES.get(name, ACTION_SPACES["bucket9"])


CONTINUOUS_ACTION_DIMS: Dict[str, int] = {
    "continuous3": 3,
}


def is_continuous_action_space(name: str) -> bool:
    return name in CONTINUOUS_ACTION_DIMS


def get_action_dim(name: str) -> int:
    if is_continuous_action_space(name):
        return CONTINUOUS_ACTION_DIMS[name]
    return len(get_action_space(name))


def continuous_action_to_controls(action: Any) -> Dict[str, object]:
    values = list(action) if isinstance(action, (list, tuple)) else []
    steer_raw = float(values[0]) if len(values) > 0 else 0.0
    throttle_raw = float(values[1]) if len(values) > 1 else 0.0
    brake_raw = float(values[2]) if len(values) > 2 else -1.0
    steer = max(-1.0, min(1.0, steer_raw))
    throttle = max(0.0, min(1.0, (throttle_raw + 1.0) * 0.5))
    brake = max(0.0, min(1.0, (brake_raw + 1.0) * 0.5))
    if throttle >= brake:
        brake = 0.0
    else:
        throttle = 0.0
    return {
        "analog": True,
        "steer": steer,
        "throttle": throttle,
        "brake": brake,
        # Fallback booleans keep the current browser runtime compatible.
        "up": throttle > 0.2,
        "right": steer > 0.2,
        "down": brake > 0.2,
        "left": steer < -0.2,
    }


def action_to_controls(action_space_name: str, action: Any) -> Dict[str, object]:
    if is_continuous_action_space(action_space_name):
        return continuous_action_to_controls(action)
    action_space = get_action_space(action_space_name)
    index = max(0, min(len(action_space) - 1, int(action)))
    return dict(action_space[index]["controls"])


def launch_action(action_space_name: str) -> Any:
    if is_continuous_action_space(action_space_name):
        return [0.0, 0.8, -0.8]
    for index, action in enumerate(get_action_space(action_space_name)):
        if action.get("label") == "throttle":
            return index
    return 0


def action_label(action_space_name: str, action: Any) -> str:
    if is_continuous_action_space(action_space_name):
        controls = continuous_action_to_controls(action)
        return f"S{controls['steer']:+.2f} T{controls['throttle']:.2f} B{controls['brake']:.2f}"
    action_space = get_action_space(action_space_name)
    index = max(0, min(len(action_space) - 1, int(action)))
    return str(action_space[index]["label"])

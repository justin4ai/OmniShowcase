EXTENDED = [
    ("Arc-Up",
     "The camera circles partway around the object, rising from eye level to look down on it while moving closer, ending in front.",
     ["arc_up_1", "arc_up_2"]),
    ("Arc-Down",
     "The camera starts high above the object and comes down to eye level while circling partway around and moving closer, ending in front.",
     ["arc_down_1", "arc_down_2", "arc_down_3"]),
    ("Arc-In",
     "The camera stays at eye level and circles partway around the object while moving closer, ending in a tight front view.",
     ["arc_in_1", "arc_in_2", "arc_in_3", "arc_in_4", "arc_in_5", "arc_in_6"]),
    ("Truck",
     "The camera glides sideways past the object at eye level, holding its distance as the object sweeps through the frame.",
     ["truck_1", "truck_2", "truck_3"]),
    ("Dolly-In",
     "The camera moves straight toward the object without circling, filling the frame.",
     ["dolly_in"]),
    ("Dolly-Out",
     "The camera moves straight back from the object without circling, revealing the space around it.",
     ["dolly_out"]),
    ("Zoom-In",
     "The camera stays in place and zooms in, narrowing the field of view.",
     ["zoom_in"]),
    ("Zoom-Out",
     "The camera stays in place and zooms out, widening the field of view.",
     ["zoom_out"]),
]
EXTENDED_MODES = [m for _, _, ms in EXTENDED for m in ms]

_SIDE_BEG = {"L": "the left of the frame", "R": "the right of the frame"}
_SIDE_END = {"L": "the left", "C": "the center", "R": "the right"}
FRAME_COMBOS = [("L", "C"), ("L", "R"), ("R", "C"), ("R", "L")]
FRAMING_PHRASE = {}
for _a, _b in FRAME_COMBOS:
    _v = "settling into" if _b == "C" else "drifting across to"
    FRAMING_PHRASE[(_a, _b)] = f"the object starting on {_SIDE_BEG[_a]} and {_v} {_SIDE_END[_b]}"
FRAMING_PHRASE[("C", "C")] = "the object held at the center of the frame throughout"
for _s in ("L", "R"):
    FRAMING_PHRASE[(_s, _s)] = f"the object held on {_SIDE_BEG[_s]} throughout"
for _e in ("L", "R"):
    FRAMING_PHRASE[("C", _e)] = f"the object starting at the center of the frame and drifting across to {_SIDE_END[_e]}"


def motion_of(mode):
    for name, _, modes in EXTENDED:
        if mode in modes:
            return name
    return None


def _extended_sentence(mode, frame_start, frame_end):
    sentence = next(s for name, s, modes in EXTENDED if mode in modes)
    ph = FRAMING_PHRASE.get((frame_start, frame_end))
    return f"{sentence.rstrip('.')}, with {ph}." if ph else sentence


_SWEEP = {90: "a quarter of the way around", 180: "halfway around",
          270: "three-quarters of the way around", 360: "all the way around"}
_ORBIT_TAIL = {"orbit": "", "helix_in": " while moving closer",
               "helix_up": " while rising", "helix_down": " while descending"}
ORBIT_SENTENCE = {f"{m}_{a}": f"The camera circles {_SWEEP[a]} the object{tail}."
                  for m, tail in _ORBIT_TAIL.items() for a in _SWEEP}
ORBIT_MODES = list(ORBIT_SENTENCE)
ALLOWED_CAM_MODES = set(ORBIT_MODES) | set(EXTENDED_MODES)


def caption_phrase(cam_mode, frame_start="", frame_end=""):
    if motion_of(cam_mode):
        return _extended_sentence(cam_mode, frame_start, frame_end)
    if cam_mode in ORBIT_SENTENCE:
        return ORBIT_SENTENCE[cam_mode]
    raise KeyError(f"no trajectory sentence for cam_mode={cam_mode!r}")


def assert_allowed(cam_mode):
    if cam_mode not in ALLOWED_CAM_MODES:
        raise ValueError(f"unknown cam_mode {cam_mode!r}")
    return cam_mode


_ORBIT_NAME = {"orbit": "Orbit", "helix_in": "Helix-In", "helix_up": "Helix-Up", "helix_down": "Helix-Down"}


def trajectory_label(cam_mode, frame_start="", frame_end=""):
    if cam_mode in ORBIT_SENTENCE:
        family, amount = cam_mode.rsplit("_", 1)
        return "orbit", _ORBIT_NAME[family], f"{_ORBIT_NAME[family]} {amount}"
    motion = motion_of(cam_mode)
    return "extended", motion, f"{motion} {frame_start}->{frame_end}"

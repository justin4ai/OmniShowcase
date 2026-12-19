import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
LOCATIONS = json.load(open(os.path.join(HERE, "scene_bank.json")))
CAT_TYPES = json.load(open(os.path.join(HERE, "category_types.json")))


def cat_type(category):
    return CAT_TYPES.get(category)


def compatible_locations(category):
    t = cat_type(category)
    if t is None:
        return list(LOCATIONS)
    return [loc for loc, v in LOCATIONS.items() if t in v["welcomes"]]


def assemble(loc_name, uid_seed):
    L_ = LOCATIONS[loc_name]
    h = int(hashlib.md5(str(uid_seed).encode()).hexdigest(), 16)
    def pick(lst, salt): return lst[(h // (7 ** salt)) % len(lst)]
    def pick2(lst, salt):
        i = (h // (7 ** salt)) % len(lst); j = (i + 1 + (h // (11 ** salt)) % (len(lst) - 1)) % len(lst)
        return lst[i], lst[j]
    surface = pick(L_["surface"], 1)
    p1, p2 = pick2(L_["props"], 2)
    light = pick(L_["lighting"], 3)
    depth = pick(L_["depth"], 4)
    sep = ", " if " and " in p1 else " and "
    return f"{surface} with {p1}{sep}{p2}, {light}, {depth}"


def assign_scene(category, uid):
    locs = sorted(compatible_locations(category))
    if not locs:
        return None
    h = int(hashlib.md5(f"{category}{uid}".encode()).hexdigest(), 16)
    loc = locs[h % len(locs)]
    return {"scene": loc, "concrete_bg": assemble(loc, f"{category}{uid}")}

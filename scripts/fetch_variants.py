"""Fetch pinned LIBERO-Plus data only. Keep source and third-party assets outside Git."""

import hashlib
import json
import urllib.request
from pathlib import Path

REV = "4976dc30028e805ff8094b55501d532c48fec182"
url = f"https://raw.githubusercontent.com/sylvestf/LIBERO-plus/{REV}/libero/libero/"
root = Path(".variants")
root.mkdir(exist_ok=True)


def fetch(key, name):
    data = urllib.request.urlopen(url + key, timeout=60).read()
    (root / name).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


fetch("benchmark/task_classification.json", "tasks.json")
meta = json.loads((root / "tasks.json").read_text())["libero_spatial"]
for i in (1726, 1727, 1728):
    r = meta[i - 1]
    name = r["name"]
    assert (
        r["id"] == i
        and r["category"] == "Objects Layout"
        and name.startswith(
            "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_add_"
        )
        and name.replace("_", "").isalnum()
    )
    r["bddl"] = fetch("bddl_files/libero_spatial/" + name + ".bddl", f"{i}.bddl")
    r["init"] = fetch(
        "init_files/libero_newobj/libero_spatial/" + name + ".pruned_init", f"{i}.init"
    )
    print(json.dumps(r))

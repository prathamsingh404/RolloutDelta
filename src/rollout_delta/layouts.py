"""Use three LIBERO-Plus object layouts with the installed hf-libero simulator."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .bundle import digest

HASHES = {
    1726: (
        "4b5180cf46aed81349fc4b371db3303618f9358526ec92c96e350eb8e4b73809",
        "3f7da83735b62de529ff54fbbf07f2bfed81807a0d8e07b43eefd17b7e54e8eb",
    ),
    1727: (
        "4fd40d025c6b4b86084f13254fcf7745d0b41e24f4d573a5e9d9318ecae8edb1",
        "c58e95fa9951010bc66901971ae0f645fd8fed60f5262bbf2dcf9b7b974d1a27",
    ),
    1728: (
        "b70cb5ea731d852bec09c5b000aeac1b77542fab99bded07bb07d61714e6c3e0",
        "e1e790201a944e96a962a6e52b639c391d3f3fa947a98dffaddf1185ef239bf5",
    ),
}
OBJECTS = {
    1726: {"box_of_yogurt__1": "jkemqc", "box_of_shampoo__1": "bclpiq"},
    1727: {"bottle_of_aspirin": "psvktc", "bag_of_yeast": "ibvtik"},
    1728: {
        "box_of_vegetable_juice__1": "jsnnlv",
        "bottle_of_barbecue_sauce__2": "nkqvex",
    },
}


def object_factory(category, key):
    from robosuite.models.objects import MujocoXMLObject

    class Distractor(MujocoXMLObject):
        def _get_object_subtree(self):
            # The Plus XML files put the root body directly under worldbody.
            obj = self.worldbody.find("./body[@name='object']")
            if obj is None:
                return super()._get_object_subtree()
            self.worldbody.remove(obj)
            wrapper = ET.SubElement(self.worldbody, "body")
            wrapper.append(obj)
            try:
                return super()._get_object_subtree()
            finally:
                self.worldbody.remove(wrapper)
                self.worldbody.append(obj)

        def __init__(self, name):
            xml = Path(".variants") / key / (key + ".xml")
            super().__init__(
                str(xml.resolve()),
                name=name,
                joints=[dict(type="free", damping="0.0005")],
                obj_type="all",
                duplicate_collision_geoms=False,
            )
            self.category_name = category
            self.object_properties = {"vis_site_names": {}}
            self.rotation = {
                k: (a, a) for k, a in zip("xyz", [-np.pi / 2, -np.pi, np.pi])
            }
            self.rotation_axis = None

    return Distractor


def layout(variant):
    from libero.libero.envs.base_object import OBJECTS_DICT

    paths = tuple(
        Path(".variants") / f"{variant}.{suffix}" for suffix in ("init", "bddl")
    )
    if tuple(map(digest, paths)) != HASHES[variant]:
        raise ValueError("layout digest")
    for category, key in OBJECTS[variant].items():
        OBJECTS_DICT.setdefault(category, object_factory(category, key))
    return paths

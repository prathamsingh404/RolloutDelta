"""Fetch data files only. No executable model code."""

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

snapshot_download(
    "lerobot/smolvla_libero",
    revision="1611e7bf8e0769ca05e39c7604fdee32a96dd82d",
    allow_patterns=["config.json", "policy*.json", "*.safetensors"],
    local_dir=".weights",
)
snapshot_download(
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    revision="4cde9d208e19519c36917aa170fffc7e381aa0ad",
    allow_patterns=["*.json", "*.txt"],
    local_dir=".processor",
)


snapshot_download(
    "lerobot/libero-assets",
    repo_type="dataset",
    local_dir=Path(sys.prefix)
    / (
        "Lib/site-packages"
        if sys.platform == "win32"
        else f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )
    / "libero/libero/assets",
    revision="0b3ea86be5fe169d0fd036ae63d1070ec09e90f6",
)

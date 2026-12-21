"""Fetch data files only. No executable model code."""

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

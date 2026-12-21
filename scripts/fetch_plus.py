"""Download only the pinned data files for the second policy."""

import hashlib
import shutil
import urllib.request
from pathlib import Path

root = Path(".plusweights")
root.mkdir(exist_ok=True)
for file in (
    "config.json",
    "policy_postprocessor.json",
    "policy_preprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    "model.safetensors",
):
    url = (
        "https://huggingface.co/lerobot/smolvla_libero_plus/resolve/bb424c8a430f483a7e9aafb24a1a47f5c951eae5/"
        + file
    )
    with (
        urllib.request.urlopen(url, timeout=120) as response,
        (root / file).open("wb") as f,
    ):
        shutil.copyfileobj(response, f)
    with (root / file).open("rb") as f:
        print(file, hashlib.file_digest(f, "sha256").hexdigest(), flush=True)

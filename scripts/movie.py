"""Render recorded actions in the simulator and verify both camera streams before encoding."""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import numpy as np
from blocks import jobs
from PIL import Image, ImageDraw

from rollout_delta.bundle import digest, dump
from rollout_delta.robot import libero


def generate(root, out):
    report = {}
    arms = []
    for key in ("00-clean", "00-full", "00-delay"):
        stem = root / "blocks" / key
        s = dict(jobs())[key]
        row = json.loads(stem.with_suffix(".json").read_text())
        if (
            row["sha256"] != digest(stem.with_suffix(".npz"))
            or s.identity != row["identity"]
        ):
            raise ValueError(key)
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
            video = []
            ep = libero(s, z["applied"], video=video)
            fields = [
                "image_hash",
                "state",
                "q",
                "obs",
                "geometry",
                "contacts",
                "applied",
            ]
            match = {k: bool(np.array_equal(z[k], ep.arrays[k])) for k in fields}
            diff = np.flatnonzero(
                np.any(z["image_hash"] != ep.arrays["image_hash"], axis=1)
            ).tolist()
            report[key] = dict(
                steps=len(video), match=match, outcome=ep.outcome, changed_frames=diff
            )
            if (
                not all(match[k] for k in fields if k != "image_hash")
                or ep.outcome != row["outcome"]
            ):
                raise ValueError(report)
        arms.append(video)
    n = max(map(len, arms))
    w, h = 1536, 336
    writer = ffmpeg.write_frames(str(out), (w, h), fps=20, codec="libx264", quality=8)
    writer.send(None)
    try:
        for i in range(n):
            img = Image.new("RGB", (w, h), "#101b2b")
            draw = ImageDraw.Draw(img)
            for j, (title, frames) in enumerate(
                zip(("Clean", "Full stress", "Observation delay only"), arms)
            ):
                x = 512 * j
                draw.text((x + 14, 10), title, fill="#78e8ce", font_size=19)
                if list(report.values())[j]["changed_frames"]:
                    draw.text(
                        (x + 300, 12), "Re-render differs", fill="#ffc973", font_size=16
                    )
                img.paste(Image.fromarray(frames[min(i, len(frames) - 1)]), (x, 40))
                label = f"{min(i + 1, len(frames))} / {len(frames)}     front + wrist"
                if i >= len(frames) - 1:
                    label += "     " + list(report.values())[j]["outcome"]
                draw.text((x + 14, 306), label, fill="#f3f7ff", font_size=16)
            writer.send(img.tobytes())
    finally:
        writer.close()
    decoded = ffmpeg.count_frames_and_secs(str(out))
    if decoded[0] != n:
        raise ValueError(decoded)
    dump(
        out.with_suffix(".json"),
        dict(
            streams=report,
            sha256=digest(out),
            frames=n,
            seconds=decoded[1],
            width=w,
            height=h,
            fps=20,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    generate(a.root, a.out)

"""Local targeted checks. Print object IDs and paths only, never matching contents."""

import re
import subprocess
import sys
from pathlib import PurePosixPath


def check():
    rules = re.compile(
        rb"(?:gh[pousr]_[a-zA-Z0-9]{32,}|github_pat_[a-zA-Z0-9_]{50,}|hf_[a-zA-Z0-9]{28,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|sk-[a-zA-Z0-9_-]{36,})"
    )
    entries = (
        subprocess.check_output(["git", "rev-list", "--objects", "--all"])
        .decode()
        .splitlines()
    )
    blobs = {k: p for k, _, p in (r.partition(" ") for r in entries) if p}
    issues = []
    total = 0
    proc = subprocess.Popen(
        ["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    try:
        for sha, path in blobs.items():
            proc.stdin.write((sha + "\n").encode())
            proc.stdin.flush()
            _, kind, size = proc.stdout.readline().split()
            raw = proc.stdout.read(int(size) + 1)
            if kind == b"blob":
                total += 1
                if (
                    rules.search(raw)
                    or PurePosixPath(path).suffix
                    in {".safetensors", ".pt", ".pth", ".ckpt", ".dll", ".exe"}
                    or PurePosixPath(path).name
                    in {".env", "id_rsa", "credentials.json"}
                ):
                    issues.append([sha, path])
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("git cat-file failed")
    print("blobs inspected", total, "flags", len(issues))
    for item in issues:
        print(*item)
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(check())

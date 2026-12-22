"""Range-read only six object directories from the pinned upstream archive."""

import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://huggingface.co/datasets/Sylvest/LIBERO-plus/resolve/dd2bd61b7d9a6fef1abc52d606e983b41886a149/assets.zip"
SIZE = 6395849578
ROOT = Path(".variants")


class Remote(io.RawIOBase):
    pos = 0

    def seekable(self):
        return True

    def seek(self, n, whence=0):
        self.pos = [0, self.pos, SIZE][whence] + n
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = SIZE - self.pos
        if n == 0:
            return b""
        result = self.span(self.pos, min(self.pos + n, SIZE))
        self.pos += len(result)
        return result

    def span(self, a, b):
        cache = ROOT / f"{a}-{b}.part"
        if not cache.exists():
            for attempt in range(4):
                try:
                    req = urllib.request.Request(
                        URL, headers={"Range": f"bytes={a}-{b - 1}"}
                    )
                    with urllib.request.urlopen(req, timeout=90) as r:
                        if r.status != 206:
                            raise IOError("Range unavailable")
                        data = r.read()
                        if len(data) != b - a:
                            raise IOError("truncated")
                        cache.write_bytes(data)
                        break
                except OSError:
                    if attempt == 3:
                        raise
        return cache.read_bytes()

    def prefetch(self, a, b):
        buf = Remote().span(a, b)
        self.span = lambda i, j: buf[i - a : j - a]
        self.pos = a


def extract(entries):
    a = min(i.header_offset for i in entries)
    b = min(SIZE, max(i.header_offset + i.compress_size for i in entries) + 65536)
    if b - a > 200_000_000:
        raise ValueError((a, b))
    remote.prefetch(a, b)
    if entries:
        for i in entries:
            dest = (
                ROOT
                / i.filename.split("/usd/MJCF/")[0].split("/")[-1]
                / i.filename.split("/usd/MJCF/")[1]
            )
            if (
                not dest.resolve().is_relative_to(ROOT.resolve())
                or i.file_size > 100_000_000
            ):
                raise ValueError(i)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(i))
        print(len(entries), b - a)


if __name__ == "__main__":
    remote = Remote()
    with zipfile.ZipFile(remote) as z:
        tasks = []
        for key in ("jkemqc", "bclpiq", "psvktc", "ibvtik", "jsnnlv", "nkqvex"):
            files = [
                i
                for i in z.infolist()
                if f"/{key}/" in i.filename
                and not i.is_dir()
                and "/usd/MJCF/" in i.filename
            ]
            print(key, len(files), [i.filename for i in files][:2])
            if files:
                tasks.append(files)
        for entries in tasks:
            extract(entries)

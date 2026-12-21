"""Render the technical report using reportlab 5.1.3."""

from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen.canvas import Canvas

folder = Path("output/pdf")
folder.mkdir(parents=True, exist_ok=True)
doc = Canvas(str(folder / "RolloutDelta.pdf"), pagesize=(612, 792))
doc.setTitle("RolloutDelta | What survives a replay?")
navy = "#13314a"
teal = "#007a73"


def ink(color):
    doc.setFillColor(HexColor(color))


def paragraph(value, y, size=11, font="Helvetica", color=navy):
    ink(color)
    doc.setFont(font, size)
    for line in simpleSplit(value, font, size, 516):
        doc.drawString(48, y, line)
        y -= size * 1.36
    return y - 10


for i, page in enumerate(
    Path("docs/REPORT.md").read_text(encoding="utf8").split("\n## ")[1:], 1
):
    ink(teal)
    doc.rect(48, 740, 516, 3, fill=1, stroke=0)
    doc.setFont("Helvetica-Bold", 9)
    doc.drawString(
        48,
        720,
        "ROLLOUTDELTA     /     RESEARCH NOTE                                        SIMULATION     /     0.1.0",
    )
    title, body = page.split("\n", 1)
    y = paragraph(title, 682, 21, "Helvetica-Bold")
    for entry in body.strip().split("\n\n"):
        if entry.startswith("### "):
            y = paragraph(entry[4:], y - 4, 13, "Helvetica-Bold", teal)
        elif entry.startswith("!["):
            img = ImageReader(str(Path("docs") / entry.split("](")[1][:-1]))
            w, h = img.getSize()
            scale = min(516 / w, (y - 60) / h)
            assert scale > 0
            doc.drawImage(
                img,
                306 - w * scale / 2,
                y - h * scale,
                width=w * scale,
                height=h * scale,
            )
            y -= h * scale
        else:
            y = paragraph(entry, y)
    print(i, round(y))
    assert y > 48
    ink(teal)
    doc.setFont("Helvetica", 9)
    doc.drawString(
        48, 34, "Pratham Singh     /     github.com/prathamsingh404/RolloutDelta"
    )
    doc.drawRightString(564, 34, f"{i:02d}    /    04")
    doc.showPage()
doc.save()

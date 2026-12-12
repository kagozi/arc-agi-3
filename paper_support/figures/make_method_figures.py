"""Build editable draw.io diagrams and matching vector PDFs for the paper."""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

SOURCE_DIR = Path(__file__).resolve().parent
PDF_DIR = SOURCE_DIR.parents[1] / "paper" / "figures"
INK = "#17283E"
GRAY = ("#F2F5F9", "#53667A")
BLUE = ("#EAF2FC", "#27588A")
TEAL = ("#E5F5EF", "#156D59")
AMBER = ("#FFF2DB", "#895615")
WHITE = ("#FFFFFF", "#B9C7D5")

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})


class Diagram:
    def __init__(self, name, width, height):
        self.name = name
        self.fig = plt.figure(figsize=(width / 72, height / 72))
        self.ax = self.fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
        self.ax.set_axis_off()
        self.file = ET.Element("mxfile", host="app.diagrams.net")
        page = ET.SubElement(self.file, "diagram", id=name, name=name.replace("_", " ").title())
        model = ET.SubElement(page, "mxGraphModel", grid="1", gridSize="5", page="0",
                              pageWidth=str(width), pageHeight=str(height))
        self.root = ET.SubElement(model, "root")
        ET.SubElement(self.root, "mxCell", id="0")
        ET.SubElement(self.root, "mxCell", id="1", parent="0")
        self.count = 1

    def cell(self, **attrs):
        self.count += 1
        return ET.SubElement(self.root, "mxCell", id=str(self.count), parent="1", **attrs)

    @staticmethod
    def geometry(cell, x, y, w, h):
        return ET.SubElement(cell, "mxGeometry", x=str(x), y=str(y), width=str(w),
                             height=str(h), attrib={"as": "geometry"})

    def label(self, x, y, value, size=12, color=INK, bold=False, width=160):
        self.ax.text(x, y, value, ha="center", va="center", fontsize=size, color=color,
                     fontweight="bold" if bold else "normal", linespacing=1.25)
        height = size * 1.3 * len(value.splitlines())
        cell = self.cell(value=value, vertex="1", style=(
            "text;html=0;align=center;verticalAlign=middle;resizable=1;"
            f"fontFamily=DejaVu Sans;fontColor={color};fontSize={size};fontStyle={int(bold)};"
        ))
        self.geometry(cell, x - width / 2, y - height / 2, width, height)

    def shape(self, x, y, w, h, palette, kind="rounded", line=1):
        fill, stroke = palette
        if kind == "ellipse":
            patch = Circle((x+w/2, y+h/2), w/2)
            style = "ellipse;"
        elif kind == "rect":
            patch = Rectangle((x, y), w, h)
            style = "rounded=0;"
        else:
            patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=6")
            style = "rounded=1;absoluteArcSize=1;arcSize=12;"
        patch.set(facecolor=fill, edgecolor=stroke, linewidth=line)
        self.ax.add_patch(patch)
        cell = self.cell(vertex="1", style=(
            f"{style}fillColor={fill};strokeColor={stroke};strokeWidth={line};"
            "container=0;recursiveResize=0;"
        ))
        self.geometry(cell, x, y, w, h)

    def box(self, x, y, w, h, title, detail="", palette=GRAY, size=12):
        self.shape(x, y, w, h, palette)
        self.label(x+w/2, y+(h/2-9 if detail else h/2), title, size, bold=True, width=w)
        if detail:
            self.label(x+w/2, y+h/2+10, detail, size-1, color=palette[1], width=w)

    def path(self, *points, color=GRAY[1], arrow=True, dashed=False, line=1.2):
        self.ax.plot(*zip(*points), color=color, linewidth=line, zorder=1,
                     linestyle="--" if dashed else "-")
        if arrow:
            (x0, y0), (x, y) = points[-2:]
            length = math.hypot(x-x0, y-y0)
            dx, dy = (x-x0)/length, (y-y0)/length
            self.ax.add_patch(Polygon([(x, y), (x-7*dx+3*dy, y-7*dy-3*dx),
                                       (x-7*dx-3*dy, y-7*dy+3*dx)],
                                      color=color, linewidth=0, zorder=1))
        cell = self.cell(edge="1", style=(
            f"endArrow={'block' if arrow else 'none'};endFill=1;endSize=6;"
            f"strokeColor={color};strokeWidth={line};dashed={int(dashed)};"
        ))
        geo = ET.SubElement(cell, "mxGeometry", relative="1", attrib={"as": "geometry"})
        for name, (x, y) in (("sourcePoint", points[0]), ("targetPoint", points[-1])):
            ET.SubElement(geo, "mxPoint", x=str(x), y=str(y), attrib={"as": name})
        if points[1:-1]:
            waypoints = ET.SubElement(geo, "Array", attrib={"as": "points"})
            for x, y in points[1:-1]:
                ET.SubElement(waypoints, "mxPoint", x=str(x), y=str(y))

    def save(self):
        self.fig.savefig(PDF_DIR / f"{self.name}.pdf", metadata={"CreationDate": None})
        plt.close(self.fig)
        ET.indent(self.file, space="  ")
        ET.ElementTree(self.file).write(SOURCE_DIR / f"{self.name}.drawio",
                                        encoding="utf-8", xml_declaration=True)


def methodology():
    d = Diagram("methodology_architecture", 400, 237)
    d.box(10, 10, 174, 52, "RE-ARC family", "Generator + verifier", BLUE)
    d.box(216, 10, 174, 52, "Task at fixed depth", "Demo pairs + test pair", BLUE)
    d.box(10, 94, 174, 52, "Baseline", "Frozen Qwen2.5-7B")
    d.box(216, 94, 174, 52, "Per-task TTT", "Fit LoRA on task demos", TEAL)
    d.shape(10, 171, 380, 56, BLUE)
    d.label(200, 184, "Shared evaluation", bold=True)
    d.label(200, 200, "Generate from 8 views → invert and deduplicate grids", 11, width=370)
    d.label(200, 215, "PoE rescoring → top 2 grids → exact match", 11, width=370)
    d.path((184, 36), (216, 36))
    d.path((303, 62), (303, 78), (97, 78), (97, 94))
    d.path((303, 78), (303, 94))
    d.path((97, 146), (97, 171))
    d.path((303, 146), (303, 171))
    d.save()


def lora():
    d = Diagram("ttt_lora", 400, 352)
    d.box(10, 8, 182, 49, "Task demonstration pairs", "Leave-one-out + augmentation", BLUE)
    d.box(208, 8, 182, 49, "Training sequence", "Loss on held-out output only", AMBER)
    d.path((192, 32), (208, 32))
    d.path((246, 57), (246, 67), (78, 67), (78, 78))
    d.shape(10, 78, 136, 228, GRAY)
    d.label(78, 96, "Qwen2.5-7B", 13, bold=True, width=136)
    d.label(78, 114, "4-bit frozen backbone", 10, width=136)
    for y, title in ((130, "Transformer block"), (198, "Transformer block"), (260, "Transformer block")):
        d.box(21, y, 114, 32, title, palette=BLUE if y == 198 else WHITE, size=10)
    d.path((78, 260), (78, 230))
    d.path((78, 198), (78, 162))
    d.label(80, 246, "⋮", 14, color=GRAY[1], width=20)
    d.shape(171, 78, 219, 228, WHITE)
    d.label(280, 96, "Inside a target projection", 13, bold=True, width=219)
    d.label(280, 115, "Attention Q, V and MLP gate, up, down", 10, width=216)
    d.path((135, 214), (171, 214), color=BLUE[1], dashed=True, arrow=False)
    d.path((345, 57), (345, 68), (395, 68), (395, 232), (236, 232), (236, 237),
           color=AMBER[1], dashed=True)
    d.path((304, 232), (304, 237), color=AMBER[1], dashed=True)
    d.label(219, 137, "Input activations", 10, width=96)
    d.label(331, 137, "Frozen W", 11, bold=True, color=BLUE[1], width=100)
    for y in (160, 174, 188):
        for out_y in (160, 174, 188):
            d.path((224, y), (326, out_y), color="#879EB7", arrow=False, line=0.55)
        d.shape(219, y-5, 10, 10, BLUE, "ellipse")
        d.shape(326, y-5, 10, 10, BLUE, "ellipse")
    d.path((336, 174), (357, 174), (357, 251), color=BLUE[1])
    d.path((215, 174), (197, 174), (197, 251), (212, 251), color=TEAL[1])
    d.label(282, 219, "Trainable adapter", 11, color=TEAL[1], bold=True, width=145)
    d.box(212, 237, 48, 28, "A", palette=TEAL)
    d.box(280, 237, 48, 28, "B", palette=TEAL)
    d.path((260, 251), (280, 251), color=TEAL[1])
    d.path((328, 251), (345, 251), color=TEAL[1])
    d.shape(345, 239, 24, 24, BLUE, "ellipse")
    d.label(357, 250, "+", 14, bold=True, width=24)
    d.path((369, 251), (383, 251), color=BLUE[1])
    d.label(282, 285, "Rank 128 · adapter branch scaled by α/r", 10, width=211)
    d.label(200, 326, "Train for 2 epochs · Evaluate on the test input · Discard adapter", 11, width=390)
    d.save()


def depth():
    d = Diagram("rearc_depth_checkpoints", 400, 172)
    d.label(200, 16, "RE-ARC verifier for task 1e0a9b12", 13, bold=True, width=380)
    d.label(200, 37, "Each assignment can end a verifier prefix", 11, width=380)
    grid_steps = (2, 8, 9)
    for step in range(1, 10):
        x = 12 + (step-1)*42
        d.box(x, 56, 32, 29, str(step), palette=TEAL if step in grid_steps else GRAY)
        if step < 9:
            d.path((x+32, 70.5), (x+42, 70.5), line=.85)
    d.label(70, 101, "Shallow", 11, color=TEAL[1], bold=True, width=90)
    d.label(364, 101, "Deep", 11, color=TEAL[1], bold=True, width=62)
    d.box(12, 124, 170, 34, "Grid output · 3 checkpoints", palette=TEAL, size=10)
    d.box(192, 124, 196, 34, "Non-grid intermediate value", palette=GRAY, size=10)
    d.save()


def selection():
    d = Diagram("poe_candidate_selection", 400, 251)
    d.box(12, 10, 376, 36, "Generate → invert view → collect distinct grids", palette=BLUE)
    d.label(200, 61, "Illustrative three-view example", 11, width=380)
    columns = (52, 126, 187, 248, 335)
    d.shape(12, 75, 376, 110, WHITE)
    d.shape(15, 151, 370, 29, TEAL, "rect", line=0)
    for x, label in zip(columns, ("Grid", "View 1", "View 2", "View 3", "Sum")):
        d.label(x, 89, label, 11, bold=True, width=58)
    for y, row in ((113, ("A", "−1", "−4", "−4", "−9")),
                   (139, ("B", "−3", "−1", "−3", "−7")),
                   (165, ("C", "−2", "−2", "−1", "−5"))):
        for x, value in zip(columns, row):
            d.label(x, y, value, 12, bold=x in (52, 335), width=58)
    d.label(200, 199, "Each view scores every grid by teacher-forced log likelihood", 10, width=384)
    d.box(12, 216, 177, 28, "Voting · one vote each", palette=AMBER, size=11)
    d.box(201, 216, 187, 28, "Product-of-Experts · C, then B", palette=TEAL, size=10)
    d.save()


if __name__ == "__main__":
    methodology()
    lora()
    depth()
    selection()

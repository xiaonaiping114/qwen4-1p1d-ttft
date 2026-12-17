"""Extend the original report's SVGs with later TTFT records."""
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

DOCS = Path(__file__).resolve().parent
NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)
# Each item is a record low after the original endpoint. Alternate label heights
# to keep the report's staggered layout. The last point uses the trophy card.
C1 = [
    ("43", "Exp 43·FastMeta", "GDN 元数据复用", 120),
    ("45", "Exp 45·取图", "流式 HTTP + MRoPE", 226),
    ("46", "Exp 46·ViT", "BSND + INT8 Norm", 476),
    ("51", "Exp 51·异步", "OpCommand 下发", 294),
    ("53", "Exp 53·LPT v2", "40 层专家重排", 120),
    ("009", "🏆 009·C=1", "V2.15 BF16 + 4 KiB 对齐", 474),
]
C16 = [
    ("43", "Exp 43·FastMeta", "GDN 元数据复用", 218),
    ("51", "Exp 51·异步", "OpCommand 下发", 148),
    ("52", "Exp 52·QSA", "QSA 图试验", 218),
    ("009", "🏆 009·C=16", "V2.15 BF16 + 4 KiB 对齐", 386),
]


def read_results():
    rows = {}
    for line in (DOCS / "experiments.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("| "):
            row = [v.strip() for v in line.strip("|").split("|")]
            if row[0] == "V0" or row[0].isdigit():
                rows[row[0]] = (float(row[2]), float(row[3]))
    return rows


def move(elements, dx, dy=0):
    for node in elements:
        for key in ("x", "x1", "x2", "cx", "y", "y1", "y2", "cy"):
            if key in node.attrib:
                delta = dx if key.startswith("x") or key == "cx" else dy
                node.set(key, f"{float(node.get(key)) + delta:g}")


def render(single, rows):
    name = "ttft-c1.svg" if single else "ttft-c16.svg"
    original = (DOCS / name).read_bytes().decode("utf-8")
    root = ET.fromstring(original)
    nodes = C1 if single else C16
    column = 0 if single else 1
    step, zero, scale = (60, 545, 0.23) if single else (82, 468, 0.024)
    base, last = rows["V0"][column], rows[nodes[-1][0]][column]
    percent = 100 * (1 - last / base)
    extra = step * len(nodes)
    _, _, width, height = map(int, root.get("viewBox").split())
    # The entire original SVG is embedded verbatim at its own intrinsic size.
    # Only generate elements for the continuation, reusing the original defs.
    dots = root.findall("svg:circle", {"svg": NS})
    extension = ET.Element("g")
    for line in root.findall("svg:line", {"svg": NS}):
        if line.get("x2") != line.get("x1"):
            grid = deepcopy(line)
            grid.set("x1", line.get("x2"))
            grid.set("x2", str(int(line.get("x2")) + extra))
            extension.append(grid)

    # Reuse the original card, connector, marker, delta pill and trophy.
    def card(dot):
        start = list(root).index(dot) - 1
        return root[start:start + 8]

    highlight, normal = card(dots[-1]), card(dots[-2])
    x0 = int(dots[-1].get("cx"))
    y0 = float(dots[-1].get("cy"))
    old_key = "42" if single else "38"
    previous = rows[old_key][column]
    labels = ET.Element("g")
    points = []
    for i, (key, title, detail, top) in enumerate(nodes, 1):
        value = rows[key][column]
        assert value < previous, key
        x, y = x0 + i * step, round(zero - value * scale, 1)
        points.append(f"{x},{y:.1f}")
        final = i == len(nodes)
        group = deepcopy(highlight if final else normal)
        connector, dot, box, label, number, note, pill, delta = group
        move(group, x - int(dot.get("cx")))
        move(group[2:6], 0, top - int(box.get("y")))
        pill_y = (350 if single else 302) if i % 2 else (370 if single else 282)
        move(group[6:], 0, pill_y - float(pill.get("y")))
        dot.set("cy", f"{y:.1f}")
        distance = 9 if final else 6
        connector.set("y1", f"{y + (distance if top > y else -distance):.1f}")
        connector.set("y2", str(top if top > y else top + int(box.get("height"))))
        label.text, note.text = title, detail
        number.text = f"{value:,.2f}ms" + (f"·↓{percent:.1f}%" if final else "")
        delta.text = f"↓{previous - value:.2f}ms"
        labels.extend(group)
        previous = value

    area = deepcopy(root.findall("svg:path", {"svg": NS})[-1])
    curve = deepcopy(root.findall("svg:polyline", {"svg": NS})[-1])
    start = f"{x0},{y0}"
    area.set("d", f"M{start} L" + " L".join(points) + f" L{x},{zero} L{x0},{zero} Z")
    # Keep the fill off the existing trophy card and start at the marker rim.
    box = highlight[2]
    right = int(box.get("x")) + int(box.get("width")) + 2
    top = int(box.get("y")) - 2
    bottom = top + int(box.get("height")) + 4
    area.set("d", area.get("d").replace(
        f"L{x0},{zero} Z", f"L{x0},{zero} V{bottom} H{right} V{top} H{x0} Z"))
    curve.set("points", " ".join([f"{x0+10},{y0}", *points]))
    extension.extend([area, curve, labels])
    heading = deepcopy(root[2])
    heading.set("x", str(width + extra // 2))
    heading.text = f"Exp {old_key} → 009 · {last:,.2f} ms"
    badge, caption = deepcopy(root[-2:])
    move([badge, caption], width + extra / 2 - float(caption.get("x")))
    caption.text = f"009 较 V0 降低 {percent:.1f}%（↓{base-last:,.1f} ms）"
    extension.extend([heading, badge, caption])

    bg = root[1].get("fill")
    svg = (
        f'<svg xmlns="{NS}" viewBox="0 0 {width+extra} {height}" font-family="{root.get("font-family")}">\n'
        f'<rect x="{width-12}" width="{extra+12}" height="{height}" rx="12" fill="{bg}"/>\n'
        f'<svg width="{width}" height="{height}">\n'
        + original + '</svg>\n'
        + ET.tostring(extension, encoding="unicode") + '\n</svg>\n'
    )
    ET.fromstring(svg)
    (DOCS / name.replace(".svg", "-009.svg")).write_bytes(svg.encode("utf-8"))


if __name__ == "__main__":
    results = read_results()
    render(True, results)
    render(False, results)

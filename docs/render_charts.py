"""Append Wave TTFT and TPOT measurements to the unmodified 009 charts."""
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

DOCS = Path(__file__).resolve().parent
NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)
WAVES = ("W1", "W3", "W4", "W5", "W6")
LABELS = ("小批量", "ASGI", "JPEG", "HCCS", "调度融合")


def read_results():
    rows = {}
    lines = (DOCS / "experiments.md").read_text(encoding="utf-8").splitlines()
    tpot16 = float(next(line for line in lines if line.startswith("| TPOT C1 / C16")).split("|")[2].split("/")[1])
    for line in lines:
        if line.startswith("| "):
            row = [v.strip() for v in line.strip("|").split("|")]
            if row[0] in WAVES:
                rows[row[0]] = tuple(float(x) for x in row[2:6])
            elif row[0] == "009":
                rows["009"] = (float(row[2]), float(row[3]), float(row[4]), tpot16)
            elif row[0] == "V0":
                rows[row[0]] = (float(row[2]), float(row[3]))
    return rows


def move(elements, dx, dy=0):
    for node in elements:
        for key in ("x", "x1", "x2", "cx", "y", "y1", "y2", "cy"):
            if key in node.attrib:
                delta = dx if key.startswith("x") or key == "cx" else dy
                node.set(key, f"{float(node.get(key)) + delta:g}")


def render(single, rows):
    name = "ttft-c1-009.svg" if single else "ttft-c16-009.svg"
    original = (DOCS / name).read_bytes().decode("utf-8")
    frame = ET.fromstring(original)
    root = frame[-1]
    cards = root.find("svg:g", {"svg": NS})
    levels = (120, 226, 476, 294, 474) if single else (148, 218, 148, 218, 386)
    column = 0 if single else 1
    step, zero, scale = (74, 545, 0.23) if single else (86, 468, 0.024)
    base, last = rows["V0"][column], rows["W6"][column]
    percent = 100 * (1 - last / base)
    extra = step * len(WAVES) + 64
    _, _, width, height = map(int, frame.get("viewBox").split())
    # The entire original SVG is embedded verbatim at its own intrinsic size.
    # Only generate elements for the continuation, reusing the original defs.
    dots = cards.findall("svg:circle", {"svg": NS})
    extension = ET.Element("g")
    for line in root.findall("svg:line", {"svg": NS}):
        if line.get("x2") != line.get("x1"):
            grid = deepcopy(line)
            grid.set("x1", line.get("x2"))
            grid.set("x2", str(int(line.get("x2")) + extra))
            extension.append(grid)

    # Reuse the original card, connector, marker, delta pill and trophy.
    def card(dot):
        start = list(cards).index(dot) - 1
        return cards[start:start + 8]

    highlight, normal = card(dots[-1]), card(dots[-2])
    x0 = int(dots[-1].get("cx"))
    y0 = float(dots[-1].get("cy"))
    previous = rows["009"][column]
    labels = ET.Element("g")
    points = []
    for i, (key, title, top) in enumerate(zip(WAVES, LABELS, levels), 1):
        value = rows[key][column]
        x, y = x0 + 64 + i * step, round(zero - value * scale, 1)
        points.append(f"{x},{y:.1f}")
        final = key == "W6"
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
        label.text = ("🏆 " if final else "") + f"{key}·{title}"
        note.text = f"TPOT {rows[key][column+2]:.2f} ms/tok"
        number.text = f"{value:,.2f}ms" + (f"·↓{percent:.1f}%" if final else "")
        delta.text = f"{'↑' if value > previous else '↓'}{abs(previous - value):.2f}ms"
        if value > previous:
            pill.attrib.update(fill="#fff7ed", stroke="#d97706")
            delta.set("fill", "#b45309")
        labels.extend(group)
        previous = value

    area = deepcopy(root.findall("svg:path", {"svg": NS})[-1])
    curve = deepcopy(root.findall("svg:polyline", {"svg": NS})[-1])
    start = f"{x0+11},{y0}"
    area.set("d", f"M{start} L" + " L".join(points) + f" L{x},{zero} L{x0},{zero} Z")
    # Keep the fill off the existing trophy card and start at the marker rim.
    box = highlight[2]
    right = int(box.get("x")) + int(box.get("width")) + 2
    top = int(box.get("y")) - 2
    bottom = top + int(box.get("height")) + 4
    area.set("d", area.get("d").replace(
        f"L{x0},{zero} Z", f"L{x0},{zero} V{bottom} H{right} V{top} H{x0} V{y0+11} Q{x0+11},{y0+11} {x0+11},{y0} Z"))
    curve.set("points", " ".join([f"{x0+10},{y0}", *points]))
    extension.extend([area, curve, labels])
    heading = deepcopy(root[-3])
    heading.set("x", str(width + extra // 2))
    heading.text = f"009 → Wave 6 · TTFT {last:,.2f} ms"
    badge, caption = deepcopy(root[-2:])
    move([badge, caption], width + extra / 2 - float(caption.get("x")))
    tpot = rows["W6"][column + 2]
    earlier = rows["009"][column + 2]
    caption.text = f"TPOT {earlier:.2f} → {tpot:.2f} ms/tok（↓{100*(1-tpot/earlier):.1f}%）"
    extension.extend([heading, badge, caption])

    bg = frame[0].get("fill")
    svg = (
        f'<svg xmlns="{NS}" viewBox="0 0 {width+extra} {height}" font-family="{frame.get("font-family")}">\n'
        f'<rect x="{width-12}" width="{extra+12}" height="{height}" rx="12" fill="{bg}"/>\n'
        f'<svg width="{width}" height="{height}">\n'
        + original + '</svg>\n'
        + ET.tostring(extension, encoding="unicode") + '\n</svg>\n'
    )
    ET.fromstring(svg)
    (DOCS / name.replace("-009.svg", "-wave6.svg")).write_bytes(svg.encode("utf-8"))


if __name__ == "__main__":
    results = read_results()
    render(True, results)
    render(False, results)

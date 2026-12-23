"""Append Wave 7 milestones to the unmodified Wave 6 charts."""
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

DOCS = Path(__file__).resolve().parent
NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)
WAVES = (
    ("W7.1", "本地 MoE"), ("W7.2", "Argmax"), ("W7.3", "验证融合"),
    ("W7.4", "QSA"), ("W7.6C", "MTP K=2"), ("W7.7B", "图捕获"),
    ("W7.8", "双卡 Q/O"), ("W7.9", "ViT"), ("W7.10", "绑核与重叠"),
)


def read_results():
    rows = {}
    keys = {key for key, _ in WAVES} | {"W6"}
    for line in (DOCS / "experiments.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("| "):
            row = [v.strip() for v in line.strip("|").split("|")]
            if row[0] in keys:
                rows[row[0]] = tuple(float(x) for x in row[2:6])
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
    name = "ttft-c1-wave6.svg" if single else "ttft-c16-wave6.svg"
    original = (DOCS / name).read_bytes().decode("utf-8")
    frame = ET.fromstring(original)
    root = frame[-1]
    cards = root.find("svg:g", {"svg": NS})
    levels = ([226, 294] if single else [148, 218]) * 4 + [484 if single else 398]
    assert len(levels) == len(WAVES)
    last_key = WAVES[-1][0]
    column = 0 if single else 1
    step, zero, scale = (74, 545, 0.23) if single else (86, 468, 0.024)
    base, last = rows["V0"][column], rows[last_key][column]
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
    previous = rows["W6"][column]
    labels = ET.Element("g")
    points = []
    for i, ((key, title), top) in enumerate(zip(WAVES, levels), 1):
        value = rows[key][column]
        x, y = x0 + 64 + i * step, round(zero - value * scale, 1)
        points.append(f"{x},{y:.1f}")
        final = key == last_key
        group = deepcopy(highlight if final else normal)
        connector, dot, box, label, number, note, pill, delta = group
        move(group, x - int(dot.get("cx")))
        move(group[2:6], 0, top - int(box.get("y")))
        pill_y = (350 if single else 302) if i % 2 == 0 else (370 if single else 282)
        move(group[6:], 0, pill_y - float(pill.get("y")))
        dot.set("cy", f"{y:.1f}")
        distance = 9 if final else 6
        connector.set("y1", f"{y + (distance if top > y else -distance):.1f}")
        connector.set("y2", str(top if top > y else top + int(box.get("height"))))
        if not final:
            label.set("font-size", "9.2")
        label.text = ("🏆 " if final else "") + f"{key}·{title}"
        note.text = f"TPOT {rows[key][column+2]:.2f} ms/tok"
        number.text = f"{value:,.2f}ms" + (f"·↓{percent:.1f}%" if final else "")
        if single and abs(previous - value) >= 10:
            delta.set("font-size", "7.5")
        delta.text = f"{'↑' if value > previous else '↓'}{abs(previous - value):.2f}ms"
        if value > previous:
            pill.attrib.update(fill="#fff7ed", stroke="#d97706")
            delta.set("fill", "#b45309")
        else:
            pill.attrib.update(fill="#dcfce7", stroke="#16a34a")
            delta.set("fill", "#15803d")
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
    heading.text = f"Wave 6 → Wave 7.10 · TTFT {last:,.2f} ms"
    badge, caption = deepcopy(root[-2:])
    move([badge, caption], width + extra / 2 - float(caption.get("x")))
    tpot = rows[last_key][column + 2]
    earlier = rows["W6"][column + 2]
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
    (DOCS / name.replace("-wave6.svg", "-wave710.svg")).write_bytes(svg.encode("utf-8"))


if __name__ == "__main__":
    results = read_results()
    render(True, results)
    render(False, results)

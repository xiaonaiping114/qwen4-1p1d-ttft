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
            if row[0] in ("V0", "V4", "009 复测") or row[0].isdigit():
                rows[row[0]] = (float(row[2]), float(row[3]), float(row[5]))
    return rows


def move(elements, dx, dy=0):
    for node in elements:
        for key in ("x", "x1", "x2", "cx", "y", "y1", "y2", "cy"):
            if key in node.attrib:
                delta = dx if key.startswith("x") or key == "cx" else dy
                node.set(key, f"{float(node.get(key)) + delta:g}")


def render(single, rows):
    name = "ttft-c1.svg" if single else "ttft-c16.svg"
    root = ET.parse(DOCS / "history" / name).getroot()
    nodes = C1 if single else C16
    column = 0 if single else 1
    step, zero, scale = (60, 545, 0.23) if single else (82, 468, 0.024)
    base, last = rows["V0"][column], rows[nodes[-1][0]][column]
    retest = rows["009 复测"][column]
    percent = 100 * (1 - last / base)
    extra = step * len(nodes)
    _, _, width, height = map(int, root.get("viewBox").split())
    root.set("viewBox", f"0 0 {width + extra} {height}")
    root[1].set("width", str(width + extra))
    move(root[2:4], extra / 2)
    root[2].text = root[2].text.split("→")[0] + f"→ 009 {last:,.2f}ms！）"
    dots = root.findall("svg:circle", {"svg": NS})
    count = len(dots) + len(nodes)
    root[3].text = (
        f"单并发平均 TTFT (ms) · 共 {count} 个 1P1D 里程碑 · 绿色实线 = 主线 · 青色虚线 = 过渡探索"
        if single else
        f"16 并发平均 TTFT (ms) · 共 {count} 个 1P1D 里程碑 · 4 轮 × 16 条请求，含首轮"
    )
    for line in root.findall("svg:line", {"svg": NS}):
        if line.get("x2") != line.get("x1"):
            line.set("x2", str(int(line.get("x2")) + extra))

    # Reuse the original card, connector, marker, delta pill and trophy.
    def card(dot):
        start = list(root).index(dot) - 1
        return root[start:start + 8]

    # Clear the tick label behind the V0 card, without moving the point.
    baseline = card(dots[0])
    move(baseline[2:6], 0, 72)
    baseline[0].set("y2", baseline[2].get("y"))
    trophy = card(dots[-1])
    highlight = deepcopy(trophy)
    normal = card(dots[-2])
    x0 = int(dots[-1].get("cx"))
    previous = rows["42" if single else "38"][column]
    trophy[3].text = "Exp 42·C=1" if single else "Exp 38·GDN"
    trophy[4].text = f"{previous:,.1f}ms"
    trophy[5].text = "C++17 epoll + ASGI" if single else "稳态 4,159ms · 522 tok/s"
    footer = root[-7:]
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
        root[-7:-7] = group
        previous = value

    area = root.findall("svg:path", {"svg": NS})[-1]
    curve = root.findall("svg:polyline", {"svg": NS})[-1]
    curve.set("points", curve.get("points") + " " + " ".join(points))
    end = f"L{x0},{zero}"
    area.set("d", area.get("d").replace(end, "L" + " L".join(points) + f" L{x},{zero}"))
    footer[0].set("width", str(int(footer[0].get("width")) + extra))
    move(footer[3:], extra)
    stats = "P50 422.56 / Min 419.94 / Max 438.11 ms" if single else "稳态 4,088.33 ms，吞吐 536.85 tok/s"
    footer[2].text = f"V0 {base:,.1f} ms → 009 {last:,.2f} ms（{stats}） · 冷启动复测 {retest:,.2f} ms"
    footer[4].text = f"↓ {base-last:,.1f} ms (降幅 {percent:.1f}%)"
    if single:
        ratio = rows["V4"][0] / last
        footer[6].text = f"较 V4 降低 {100*(1-1/ratio):.1f}% ({ratio:.2f}×)"
    else:
        speed = rows["009"][2]
        footer[6].text = f"吞吐 291.8 → {speed:.2f} (+{100*(speed/rows['V0'][2]-1):.1f}%)"
    (DOCS / name).write_text(ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")


if __name__ == "__main__":
    results = read_results()
    render(True, results)
    render(False, results)

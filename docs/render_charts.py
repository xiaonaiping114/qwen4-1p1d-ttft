"""Render the README charts from the public experiment tables, using stdlib only."""
from pathlib import Path
from xml.etree import ElementTree as ET

DOCS = Path(__file__).resolve().parent
STAGES = ("V0", "V4", "8", "12", "22", "28", "38", "43", "45", "51", "53", "009")
rows = {}
for line in (DOCS / "experiments.md").read_text(encoding="utf-8").splitlines():
    if line.startswith("| "):
        cells = [v.strip() for v in line.strip("|").split("|")]
        if cells[0] in (*STAGES, "009 复测"):
            rows[cells[0]] = (float(cells[2]), float(cells[3]))


def render(index, title, accent, upper):
    values = [rows[key][index] for key in STAGES]
    reduction = 100 * (1 - values[-1] / values[0])
    points = [(105 + 86 * i, 306 - 192 * v / upper) for i, v in enumerate(values)]
    path = " ".join(f"{x},{y:.2f}" for x, y in points)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1156" height="430" viewBox="0 0 1156 430" '
        'font-family="system-ui,Segoe UI,PingFang SC,Microsoft YaHei,sans-serif" fill="#162b43">',
        f'<title>{title}，V0 至 009 平均 TTFT 降低 {reduction:.1f}%</title>',
        f'<defs><linearGradient id="fill" x2="0" y2="1"><stop stop-color="{accent}" stop-opacity=".20"/>'
        f'<stop offset="1" stop-color="{accent}" stop-opacity=".02"/></linearGradient></defs>',
        '<rect x="1" y="1" width="1154" height="428" rx="18" fill="#f8fafc" stroke="#dce4ed"/>',
    ]

    def label(x, y, value, size=18, color="#495f76", weight=500, align="middle"):
        svg.append(f'<text x="{x}" y="{y:.1f}" text-anchor="{align}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{value}</text>')

    label(34, 46, title + " · 平均 TTFT（ms）", 27, "#132e46", 700, "start")
    label(1115, 46, f"较 V0 降低 {reduction:.1f}%", 26, accent, 700, "end")
    for tick in range(5):
        y = 306 - 48 * tick
        svg.append(f'<path d="M88 {y} H1108" stroke="#d9e2ea" stroke-dasharray="5 5"/>')
        label(74, y + 6, f"{upper*tick//4:,}", 16, align="end")
    svg.extend([f'<polygon points="105,306 {path} 1051,306" fill="url(#fill)"/>',
                f'<polyline points="{path}" stroke="{accent}" stroke-linejoin="round" '
                'stroke-width="4" fill="none"/>'])
    for i, ((x, y), key, v) in enumerate(zip(points, STAGES, values)):
        end = key == "009"
        color = accent if end else "#19344d"
        svg.append(f'<circle cx="{x}" cy="{y:.1f}" r="{8 if end else 6}" '
                   f'fill="{accent}" stroke="white" stroke-width="2.5"/>')
        offset = 34 if end or i < 3 else 21
        label(x, y - offset, f"{v:,.2f}" if end or key == "28" else f"{v:,.1f}",
              23 if end else 17, color, 700 if end else 600)
        label(x, 340, key if key.startswith("V") or end else "Exp " + key,
              19 if end else 17, color, 700 if end else 500)
    svg.append('<path d="M34 364 H1122" stroke="#dae3ec"/>')
    label(34, 404, "20 条串行请求" if not index else "4 轮 × 16 条并发请求，含首轮",
          20, align="start")
    label(1115, 404, f"009  冷启动复测   {rows['009 复测'][index]:,.2f} ms",
          21, accent, 650, "end")
    result = "\n".join(svg + ["</svg>", ""])
    ET.fromstring(result)
    (DOCS / ("ttft-c16.svg" if index else "ttft-c1.svg")).write_text(result, encoding="utf-8")


if __name__ == "__main__":
    render(0, "单并发", "#036e68", 2000)
    render(1, "16 并发", "#2359b5", 16000)

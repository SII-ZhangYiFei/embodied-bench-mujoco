"""Plot measured two-hand normal loads on matched fold commands. No model assets."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(folder):
    report = json.loads((folder / "judge.json").read_text())
    with np.load(folder / "metrics.npz", allow_pickle=False) as samples:
        t = samples["time_s"]
        force = samples["left_fingers_N"] + samples["right_fingers_N"]
    np.testing.assert_allclose(t, np.arange(35680) * 0.0005, atol=1e-7, rtol=0)
    if not np.isfinite(force).all():
        raise ValueError("Nonfinite load")
    return report["replay"], force


def plot(left, right, out):
    a, before = load(left)
    b, after = load(right)
    if (
        not a["snag_hold"]
        or b["snag_hold"]
        or a["actions_sha256"] != b["actions_sha256"]
    ):
        raise ValueError("Expected matched held and recovered runs")
    (event,) = b["snag_events"]
    start, clear = event["recovery_s"], event["cleared_s"]
    if not 15.2 <= start < clear < 17.84:
        raise ValueError("Expected withdrawal during the last 2.64 seconds")

    def x(t):
        return 72 + 884 * (t - 15.2) / 2.64

    def y(f):
        return 284 - 74 * f

    ink = "#15334b"
    colors = ("#b85016", "#007664")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 350" width="1000" height="350" role="img">',
        "<title>Dual-arm cloth release, sum of finger normal forces in newtons</title>",
        '<rect width="1000" height="350" rx="16" fill="#f6f9fc"/>',
        '<g font-family="system-ui, sans-serif" font-size="16" fill="#40596d">',
    ]

    def text(px, py, s, style=""):
        svg.append(f'<text x="{px:.1f}" y="{py:.1f}" {style}>{s}</text>')

    text(32, 40, "Finger load (N)", f'fill="{ink}" font-size="23" font-weight="700"')
    svg.append(
        f'<rect x="{x(start):.1f}" y="64" width="{x(clear) - x(start):.1f}" height="220" fill="#d8efeb"/>'
    )
    text(
        (x(clear) + x(start)) / 2,
        86,
        f"Release maneuver · {clear - start:.3f} s",
        'text-anchor="middle" font-weight="600" fill="#12675e"',
    )
    for n in (0, 1, 2):
        text(54, y(n) + 5, n, 'text-anchor="end"')
        svg.append(f'<path d="M72 {y(n)}H956" stroke="#bfd0dc"/>')
    for t in np.arange(15.2, 17.81, 0.4):
        text(x(t), 314, f"{t:.1f}", 'text-anchor="middle"')
    text(954, 335, "Time (s)", 'text-anchor="end"')
    for j, (label, data, color) in enumerate(
        zip(("Hold", "Recover"), (before, after), colors, strict=True)
    ):
        # Bin only for display. A 10 ms mean is twenty consecutive solver samples.
        series = data[30400:].reshape(-1, 20).mean(axis=1)
        if max(series) > 2.6:
            raise ValueError("Adjust plot scale")
        points = " ".join(
            f"{x(15.205 + i * 0.01):.1f},{y(f):.1f}" for i, f in enumerate(series)
        )
        svg.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3.5" stroke-linejoin="round"/>'
        )
        text(
            539 + 205 * j,
            39,
            f"{label} · {series[-1]:.2f} N at end",
            f'fill="{color}" font-size="18" font-weight="600"',
        )
    svg += ["</g>", "</svg>"]
    out.write_text("\n".join(svg) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("left", "right", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    plot(args.left, args.right, args.out)

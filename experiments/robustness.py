"""How robust is photo -> netlist to camera angle, image quality and detector errors?

SYNTHETIC experiment: no real photos are used. Each correct design from
benchmarks/designs is drawn top-down, warped into a "photo" with a chosen
perspective, optionally blurred and noised, and given detections derived from the
true part positions with simulated detector errors. The pipeline then rebuilds the
circuit, which is scored against the design (netlist_metrics).

What this measures: the geometry part of the pipeline (board finding, warping, hole
mapping, pin estimation) and how detector errors propagate into the netlist.
What it does NOT measure: the YOLO detector itself, real lighting, glare, cluttered
backgrounds or real wire shapes. Those need the real dataset.

    pip install -e ".[experiments]"
    python experiments/robustness.py            # writes results/robustness.csv + .png
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from circuit_debugger.benchmark import load_designs
from circuit_debugger.components import PowerSupply
from circuit_debugger.evaluate import netlist_metrics
from circuit_debugger.io import circuit_from_dict
from circuit_debugger.vision.board import transform_points
from circuit_debugger.vision.detect import Detection
from circuit_debugger.vision.grid import HoleGrid
from circuit_debugger.vision.pipeline import circuit_from_photo
from circuit_debugger.vision.render import render_circuit

ROOT = Path(__file__).resolve().parent.parent
CANVAS = (1600, 900)

SWEEPS = {
    "keystone": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],  # top edge shorter by this fraction
    "rotation": [0, 5, 10, 15, 20, 30],  # degrees, in the image plane
    "box_jitter": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],  # std of box edges, in hole pitches
    "missed": [0.0, 0.05, 0.1, 0.2, 0.3],  # fraction of parts the detector misses
    "blur": [0, 2, 4, 6, 8],  # Gaussian blur sigma, pixels
}
LABELS = {
    "keystone": "Perspective (top edge shortened by)",
    "rotation": "Board rotation (degrees)",
    "box_jitter": "Detector box error (std, hole pitches)",
    "missed": "Detector misses (fraction of parts)",
    "blur": "Blur (sigma, pixels)",
}
DEFAULTS = {"keystone": 0.15, "rotation": 5, "box_jitter": 0.1, "missed": 0.0, "blur": 1}


def photo_corners(size, keystone, rotation):
    w, h = size
    scale = 0.8 * min(CANVAS[0] / w, CANVAS[1] / h)
    bw, bh = w * scale, h * scale
    inset = bw * keystone / 2
    pts = np.array(
        [[-bw / 2 + inset, -bh / 2], [bw / 2 - inset, -bh / 2], [bw / 2, bh / 2], [-bw / 2, bh / 2]]
    )
    a = np.deg2rad(rotation)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (pts @ rot.T + np.array(CANVAS) / 2).astype(np.float32)


def make_case(design: dict, rng: np.random.Generator, keystone, rotation, box_jitter, missed, blur):
    circuit = circuit_from_dict(design)
    grid = HoleGrid(circuit.board)
    top, boxes = render_circuit(circuit, grid)
    w, h = grid.size
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, photo_corners((w, h), keystone, rotation))
    bg = np.full((CANVAS[1], CANVAS[0], 3), (45, 55, 50), np.uint8)
    warped = cv2.warpPerspective(top, H, CANVAS)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, CANVAS)
    bg[mask > 0] = warped[mask > 0]
    if blur:
        bg = cv2.GaussianBlur(bg, (0, 0), blur)
    noise = rng.normal(0, 6, bg.shape)
    photo = np.clip(bg.astype(np.float64) + noise, 0, 255).astype(np.uint8)

    detections = []
    for cid, (x1, y1, x2, y2) in boxes.items():
        if rng.random() < missed:
            continue
        x1, y1, x2, y2 = np.array([x1, y1, x2, y2]) + rng.normal(0, box_jitter * grid.px, 4)
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        p = transform_points(H, corners)
        kind = circuit.component(cid).kind
        box = (*p.min(axis=0).tolist(), *p.max(axis=0).tolist())
        detections.append(Detection(kind, box, 0.9))
    supply = next(c for c in circuit.components if isinstance(c, PowerSupply))
    return circuit, photo, detections, (supply.pins["+"], supply.pins["-"])


def run(repeats: int = 5, seed: int = 0) -> list[dict]:
    designs = load_designs(ROOT / "benchmarks" / "designs")
    rows = []
    for sweep, values in SWEEPS.items():
        for value in values:
            params = dict(DEFAULTS, **{sweep: value})
            f1s, exact, failed = [], [], 0
            for r in range(repeats):
                for k, (name, design) in enumerate(sorted(designs.items())):
                    rng = np.random.default_rng([seed, r, k])
                    truth, photo, dets, supply = make_case(design, rng, **params)
                    try:
                        got = circuit_from_photo(photo, dets, supply=supply).circuit
                        s = netlist_metrics(truth, got)
                        f1s.append(s.f1)
                        exact.append(s.exact)
                    except Exception as e:  # noqa: BLE001 - a crash counts as a total miss
                        print(f"  {sweep}={value} {name}: {type(e).__name__}: {e}", file=sys.stderr)
                        f1s.append(0.0)
                        exact.append(False)
                        failed += 1
            rows.append(
                {
                    "sweep": sweep,
                    "value": value,
                    "connection_f1": round(float(np.mean(f1s)), 4),
                    "exact_match": round(float(np.mean(exact)), 4),
                    "failures": failed,
                    "runs": len(f1s),
                }
            )
            print(
                f"{sweep:<11}{value:>6}  F1={rows[-1]['connection_f1']:.3f}  "
                f"exact={rows[-1]['exact_match']:.0%}  failures={failed}"
            )
    return rows


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, text, muted, grid_c = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    sweeps = list(SWEEPS)
    fig, axes = plt.subplots(1, len(sweeps), figsize=(3.2 * len(sweeps), 3.3), sharey=True)
    for ax, sweep in zip(axes, sweeps, strict=True):
        rs = [r for r in rows if r["sweep"] == sweep]
        xs = [r["value"] for r in rs]
        ax.plot(
            xs,
            [r["connection_f1"] for r in rs],
            color=blue,
            lw=2,
            marker="o",
            ms=5,
            label="Connection F1",
        )
        ax.plot(
            xs,
            [r["exact_match"] for r in rs],
            color=orange,
            lw=2,
            marker="o",
            ms=5,
            label="Exact netlist match",
        )
        ax.set_title(LABELS[sweep], fontsize=9, color=text, loc="left", wrap=True)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color=grid_c, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(muted)
        ax.tick_params(colors=muted, labelsize=8, length=0)
    axes[0].set_ylabel("Score (0-1)", color=muted, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncol=2)
    fig.suptitle(
        "Synthetic photos: netlist recovery vs. image and detector conditions",
        x=0.01,
        ha="left",
        fontsize=11,
        color=text,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150, facecolor="white")


def main() -> None:
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    rows = run()
    with open(out / "robustness.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, out / "robustness.png")
    print(f"wrote {out / 'robustness.csv'} and {out / 'robustness.png'}")


if __name__ == "__main__":
    main()

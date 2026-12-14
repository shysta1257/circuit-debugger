# Results

All numbers here come from **generated** data, not real photos. Real-photo results (detector mAP, netlist accuracy on photos) need the dataset; see `DATASET.md`.

## Bug-detection benchmark

`circuit-debugger benchmark benchmarks/designs --out results/bug_benchmark.json`

106 mistakes generated from 6 correct circuits (7 mistake types, seed 0).

- **Rule checker alone:** 88% caught (75% before the direction-aware LED checks), 0 false alarms on the correct circuits.
- **With the expected design (`compare`):** 100% caught.
- Everything the checker still misses is in the NE555 circuit, because the chip's behaviour is not modelled.

![benchmark](bug_benchmark.png)

Caveat: the same person wrote the mistakes and the rules, so this favours mistakes the rules already know about.

## Robustness on synthetic photos

`python experiments/robustness.py`

Circuits are drawn, warped into a "photo" and given simulated detector boxes. Default conditions are 15% perspective, 5° rotation, 0.1-pitch box error and blur 1. Each point is 6 circuits × 5 runs, so read it as a rough trend.

- At default conditions: connection F1 0.94, exact netlist match 83% (the NE555 is the miss). Straight-on photos: F1 0.97–1.0.
- Run on the project's real board layout (row j at the top, measured from a photo), with the grid fitted to the visible holes.
- Main weak points: heavy blur (sigma ≥ 6 px), tilt beyond about 10°, and detector misses.
- This tests the geometry (board finding, hole mapping, pin estimation), not YOLO, real lighting or glare.

![robustness](robustness.png)

`robustness_before_pin_fix.csv` is the first run (F1 0.21 at default conditions). This experiment found three pipeline bugs, now fixed: leg positions taken from the warped box overshoot on tilted photos, rail stripes merged separate parts into one blob, and inexact board corners.

"""Evaluation metrics: how good is the detector, and how good is the recovered netlist?

**Detection** (``detection_metrics``): standard object-detection scores computed from
YOLO-format files, so any model can be scored the same way.

* A prediction is a true positive if it overlaps an unmatched ground-truth box of the
  same class with IoU >= threshold (greedy, highest confidence first).
* AP = area under the precision-recall curve (all-point interpolation, as in
  PASCAL VOC 2010+). mAP50 uses IoU 0.5; mAP50-95 averages IoU 0.50, 0.55, ..., 0.95
  (the COCO metric).

**Netlist** (``netlist_metrics``): what actually matters for debugging is whether the
right pins end up connected. A circuit is turned into the set of *pin pairs that share
a net* (after matching components, see compare.py); precision/recall/F1 are computed on
those pairs. Wires do not appear in pairs: only which pins are joined counts.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

from .compare import _Matcher, compare
from .netlist import Circuit

# --- detection -----------------------------------------------------------------------

Box = tuple[float, float, float, float]  # cx, cy, w, h (normalised, YOLO style)


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """All-point interpolated AP: area under the monotone precision envelope."""
    r = np.concatenate(([0.0], recall, [1.0]))
    p = np.concatenate(([1.0], precision, [0.0]))
    p = np.maximum.accumulate(p[::-1])[::-1]
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


@dataclass
class ClassScore:
    name: str
    gt: int
    ap50: float
    ap50_95: float
    precision: float  # at the confidence threshold
    recall: float


@dataclass
class DetectionReport:
    classes: list[ClassScore]

    @property
    def map50(self) -> float:
        scored = [c.ap50 for c in self.classes if c.gt]
        return float(np.mean(scored)) if scored else 0.0

    @property
    def map50_95(self) -> float:
        scored = [c.ap50_95 for c in self.classes if c.gt]
        return float(np.mean(scored)) if scored else 0.0

    def format(self) -> str:
        lines = [f"{'class':<14}{'GT':>6}{'P':>7}{'R':>7}{'AP50':>8}{'AP50-95':>9}"]
        for c in self.classes:
            lines.append(
                f"{c.name:<14}{c.gt:>6}{c.precision:>7.3f}{c.recall:>7.3f}"
                f"{c.ap50:>8.3f}{c.ap50_95:>9.3f}"
            )
        lines.append(f"{'all':<14}{'':>20}{self.map50:>8.3f}{self.map50_95:>9.3f}")
        return "\n".join(lines)


def _match(preds, gts, thr):
    """preds: [(image, conf, box)], gts: {image: [box]} -> (conf array, tp array)."""
    preds = sorted(preds, key=lambda p: -p[1])
    used = {img: [False] * len(boxes) for img, boxes in gts.items()}
    tp = np.zeros(len(preds))
    for k, (img, _, box) in enumerate(preds):
        best, best_j = thr, -1
        for j, g in enumerate(gts.get(img, [])):
            if not used[img][j] and (o := iou(box, g)) >= best:
                best, best_j = o, j
        if best_j >= 0:
            used[img][best_j] = True
            tp[k] = 1
    return np.array([p[1] for p in preds]), tp


def detection_metrics(
    predictions: dict[str, list[tuple[int, Box, float]]],
    ground_truth: dict[str, list[tuple[int, Box]]],
    class_names: list[str],
    conf_threshold: float = 0.25,
) -> DetectionReport:
    """predictions/ground_truth: image id -> boxes. Images missing from predictions
    count as 'nothing detected'."""
    scores = []
    for c, name in enumerate(class_names):
        gts = {img: [b for k, b in boxes if k == c] for img, boxes in ground_truth.items()}
        n_gt = sum(len(v) for v in gts.values())
        preds = [(img, conf, b) for img, ps in predictions.items() for k, b, conf in ps if k == c]
        aps = []
        p_at, r_at = 0.0, 0.0
        for thr in np.arange(0.5, 0.96, 0.05):
            confs, tp = _match(preds, gts, float(thr))
            if n_gt == 0 or len(tp) == 0:
                aps.append(0.0)
                continue
            ctp = np.cumsum(tp)
            recall = ctp / n_gt
            precision = ctp / np.arange(1, len(tp) + 1)
            aps.append(average_precision(recall, precision))
            if abs(thr - 0.5) < 1e-9:
                keep = confs >= conf_threshold
                if keep.any():
                    p_at = float(tp[keep].sum() / keep.sum())
                    r_at = float(tp[keep].sum() / n_gt)
        scores.append(ClassScore(name, n_gt, aps[0], float(np.mean(aps)), p_at, r_at))
    return DetectionReport(scores)


def read_yolo_dir(directory: str | Path, with_conf: bool) -> dict:
    """Read a folder of YOLO .txt files: 'cls cx cy w h [conf]' per line."""
    out = {}
    for path in sorted(Path(directory).glob("*.txt")):
        rows = []
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            want = 6 if with_conf else 5
            if len(parts) != want:
                raise ValueError(f"{path}:{lineno}: expected {want} numbers, got {len(parts)}")
            cls, *box = parts[:5]
            box_t = tuple(float(v) for v in box)
            rows.append((int(cls), box_t, float(parts[5])) if with_conf else (int(cls), box_t))
        out[path.stem] = rows
    return out


# --- netlist -------------------------------------------------------------------------


def _pairs(net_of: dict[tuple[str, str], str]) -> set[frozenset]:
    by_net = defaultdict(list)
    for key, net in net_of.items():
        by_net[net].append(key)
    return {frozenset(p) for keys in by_net.values() for p in combinations(sorted(keys), 2)}


@dataclass
class NetlistScore:
    tp: int
    fp: int
    fn: int
    components_expected: int
    components_found: int
    components_matched: int
    exact: bool  # no differences at all (ignoring component values)
    differences: list[str] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def netlist_metrics(expected: Circuit, actual: Circuit) -> NetlistScore:
    exp_nl, act_nl = expected.build_netlist(), actual.build_netlist()
    m = _Matcher(exp_nl, act_nl)
    m.run()
    exp_net_of = {
        (cid, pin): exp_nl.net_of(cid, pin) for cid, c in m.exp_parts.items() for pin in c.pins
    }
    act_net_of = {}
    for aid, a in m.act_parts.items():
        for pin in a.pins:
            if aid in m.comp_map:
                key = (m.comp_map[aid], m.pin_map[aid].get(pin, pin))
            else:
                key = (f"?{aid}", pin)  # unmatched part: its connections can never be right
            act_net_of[key] = act_nl.net_of(aid, pin)
    want, got = _pairs(exp_net_of), _pairs(act_net_of)
    diffs = [i for i in compare(expected, actual) if i.rule != "value-mismatch"]
    return NetlistScore(
        tp=len(want & got),
        fp=len(got - want),
        fn=len(want - got),
        components_expected=len(m.exp_parts),
        components_found=len(m.act_parts),
        components_matched=len(m.comp_map),
        exact=not diffs,
        differences=[i.message for i in diffs],
    )


@dataclass
class NetlistReport:
    scores: dict[str, NetlistScore]

    def totals(self) -> dict[str, float]:
        tp = sum(s.tp for s in self.scores.values())
        fp = sum(s.fp for s in self.scores.values())
        fn = sum(s.fn for s in self.scores.values())
        n = len(self.scores)
        p = tp / (tp + fp) if tp + fp else 1.0
        r = tp / (tp + fn) if tp + fn else 1.0
        return {
            "circuits": n,
            "precision": p,
            "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "exact_match": sum(s.exact for s in self.scores.values()) / n if n else 0.0,
        }

    def format(self) -> str:
        lines = [f"{'circuit':<24}{'P':>7}{'R':>7}{'F1':>7}  exact"]
        for name, s in sorted(self.scores.items()):
            ex = "yes" if s.exact else "no"
            lines.append(f"{name:<24}{s.precision:>7.3f}{s.recall:>7.3f}{s.f1:>7.3f}  {ex}")
        t = self.totals()
        lines.append(
            f"{'all (micro)':<24}{t['precision']:>7.3f}{t['recall']:>7.3f}{t['f1']:>7.3f}"
            f"  {t['exact_match']:.0%}"
        )
        return "\n".join(lines)

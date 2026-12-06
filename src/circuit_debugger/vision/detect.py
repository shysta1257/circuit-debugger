"""Component detections: from a YOLO model, or from a JSON file.

A JSON file of detections lets the rest of the pipeline be run and tested without a
trained model, and lets a user fix a wrong detection by hand:

    {"detections": [{"class": "resistor", "conf": 0.91, "box": [x1, y1, x2, y2]}, ...]}

Boxes are in photo pixels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Detection:
    cls: str
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in photo pixels
    conf: float = 1.0

    @property
    def centre(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


def load_detections(path: str | Path) -> list[Detection]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data["detections"] if isinstance(data, dict) else data
    out = []
    for i, d in enumerate(items):
        try:
            box = tuple(float(v) for v in d["box"])
            if len(box) != 4:
                raise ValueError
            out.append(Detection(str(d["class"]), box, float(d.get("conf", 1.0))))
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                f"{path}: detections[{i}] needs 'class' and 'box': [x1, y1, x2, y2]"
            ) from None
    return out


def save_detections(detections: list[Detection], path: str | Path) -> None:
    items = [{"class": d.cls, "conf": round(d.conf, 4), "box": list(d.box)} for d in detections]
    Path(path).write_text(json.dumps({"detections": items}, indent=2) + "\n")


class YoloDetector:
    """Thin wrapper around an Ultralytics YOLO model (``pip install -e ".[yolo]"``)."""

    def __init__(self, weights: str | Path, conf: float = 0.25):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                'YOLO needs the ultralytics package: pip install -e ".[yolo]"'
            ) from None
        self.model = YOLO(str(weights))
        self.conf = conf

    def __call__(self, image) -> list[Detection]:
        result = self.model.predict(image, conf=self.conf, verbose=False)[0]
        names = result.names
        return [
            Detection(names[int(c)], tuple(float(v) for v in xyxy), float(p))
            for xyxy, c, p in zip(
                result.boxes.xyxy.tolist(),
                result.boxes.cls.tolist(),
                result.boxes.conf.tolist(),
                strict=True,
            )
        ]

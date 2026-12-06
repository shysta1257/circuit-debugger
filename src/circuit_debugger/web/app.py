"""Web demo: upload a photo (or a circuit JSON), see the board with clickable problems.

Run locally:   circuit-debugger serve            (http://127.0.0.1:5000)
Model:         set CIRCUIT_DEBUGGER_MODEL=/path/to/best.pt to detect parts in photos.
               Without a model, upload a detections JSON next to the photo.

Uploads are processed in memory and never written to disk.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from ..compare import compare
from ..io import circuit_from_dict, circuit_to_dict
from ..netlist import Circuit
from ..rules import Issue, Severity, check
from ..vision.detect import Detection, YoloDetector
from ..vision.grid import HoleGrid
from ..vision.pipeline import circuit_from_photo, soften_polarity
from ..vision.render import render_circuit

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_EXAMPLES = Path(__file__).resolve().parents[3] / "examples"


class InputError(ValueError):
    """Something wrong with what the user uploaded; shown to them as-is."""


def _png_data_url(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def _issue_dict(i: Issue) -> dict:
    return {
        "rule": i.rule,
        "severity": i.severity.value,
        "message": i.message,
        "explanation": i.explanation,
        "components": list(i.components),
        "holes": list(i.holes),
    }


def _read_json(upload, what: str) -> dict:
    try:
        return json.loads(upload.read().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise InputError(f"{what}: not valid JSON ({e})") from None


def _detections(data) -> list[Detection]:
    items = data["detections"] if isinstance(data, dict) else data
    try:
        return [
            Detection(str(d["class"]), tuple(map(float, d["box"])), float(d.get("conf", 1)))
            for d in items
        ]
    except (KeyError, TypeError, ValueError):
        raise InputError("detections: each item needs 'class' and 'box'") from None


def analyse(app: Flask, files, form) -> dict:
    upload = files.get("file")
    if upload is None or not upload.filename:
        raise InputError("choose a photo or a circuit JSON file")
    suffix = Path(upload.filename).suffix.lower()
    notes: list[str] = []
    guessed: set[str] = set()

    if suffix == ".json":
        circuit = circuit_from_dict(_read_json(upload, upload.filename))
        image, boxes = render_circuit(circuit)
        source = "json"
    elif suffix in IMAGE_TYPES:
        image = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise InputError(f"{upload.filename}: not a readable image")
        det_file = files.get("detections")
        if det_file and det_file.filename:
            dets = _detections(_read_json(det_file, "detections"))
        elif app.config.get("DETECTOR"):
            dets = app.config["DETECTOR"](image)
        else:
            raise InputError(
                "no detection model is loaded on this server: add a detections JSON "
                "for the photo, or upload a circuit JSON instead"
            )
        supply = tuple(form.get("supply", "T+1,T-1").split(","))
        if len(supply) != 2:
            raise InputError("supply must be two holes, e.g. T+1,T-1")
        result = circuit_from_photo(image, dets, supply=supply)
        circuit, image, boxes = result.circuit, result.warped, result.boxes
        notes = result.notes + [f"skipped a {d.cls}: {why}" for d, why in result.skipped]
        guessed = result.guessed_polarity
        source = "photo"
    else:
        raise InputError("upload a .json circuit or a photo (.jpg, .png)")

    design = files.get("design")
    if design and design.filename:
        expected = circuit_from_dict(_read_json(design, "design"))
        issues = compare(expected, circuit)
        mode = "compare"
    else:
        issues = check(circuit.build_netlist())
        mode = "check"
    issues = soften_polarity(issues, guessed)
    issues.sort(key=lambda i: (i.severity != Severity.ERROR, i.rule))

    h, w = image.shape[:2]
    return {
        "source": source,
        "mode": mode,
        "image": _png_data_url(image),
        "width": w,
        "height": h,
        "components": [
            {
                "id": cid,
                "kind": circuit.component(cid).kind,
                "description": circuit.component(cid).describe(),
                "box": [round(v, 1) for v in box],
                "holes": circuit.component(cid).pins,
            }
            for cid, box in boxes.items()
        ],
        "holes": _hole_positions(circuit, issues),
        "issues": [_issue_dict(i) for i in issues],
        "notes": notes,
        "circuit": circuit_to_dict(circuit),
    }


def _hole_positions(circuit: Circuit, issues: list[Issue]) -> dict[str, list[float]]:
    grid = HoleGrid(circuit.board)
    holes = {h for i in issues for h in i.holes}
    return {h: [round(v, 1) for v in grid.hole_xy(h)] for h in sorted(holes)}


def create_app(model: str | None = None, examples: str | Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    model = model or os.environ.get("CIRCUIT_DEBUGGER_MODEL")
    app.config["DETECTOR"] = YoloDetector(model) if model else None
    examples_dir = Path(examples) if examples else DEFAULT_EXAMPLES

    @app.get("/")
    def index():
        return render_template("index.html", has_model=app.config["DETECTOR"] is not None)

    @app.get("/api/examples")
    def list_examples():
        if not examples_dir.is_dir():
            return jsonify([])
        out = []
        for p in sorted(examples_dir.glob("*.json")):
            name = json.loads(p.read_text(encoding="utf-8")).get("name", p.stem)
            out.append({"id": p.stem, "name": name})
        return jsonify(out)

    @app.get("/api/examples/<name>")
    def get_example(name: str):
        path = examples_dir / f"{name}.json"
        if not name.replace("_", "").isalnum() or not path.is_file():
            return jsonify(error="no such example"), 404
        return app.response_class(path.read_text(encoding="utf-8"), mimetype="application/json")

    @app.post("/api/check")
    def api_check():
        try:
            return jsonify(analyse(app, request.files, request.form))
        except (InputError, ValueError) as e:  # format, circuit and board errors
            return jsonify(error=str(e)), 400

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="file too large (max 16 MB)"), 413

    return app

import io
import json
from pathlib import Path

import cv2
import pytest

from circuit_debugger.io import load_circuit
from circuit_debugger.vision.detect import Detection
from circuit_debugger.vision.grid import HoleGrid
from circuit_debugger.vision.render import render_circuit
from circuit_debugger.web.app import create_app

from .synth import box_between, make_photo

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def client():
    app = create_app(examples=EXAMPLES)
    app.testing = True
    return app.test_client()


def upload(client, **files):
    data = {k: (io.BytesIO(v[1]), v[0]) for k, v in files.items() if k != "form"}
    data.update(files.get("form", {}))
    return client.post("/api/check", data=data, content_type="multipart/form-data")


def example_bytes(name):
    return (EXAMPLES / f"{name}.json").read_bytes()


def test_index_page(client):
    res = client.get("/")
    assert res.status_code == 200 and b"Circuit Debugger" in res.data


def test_examples_api(client):
    names = [e["id"] for e in client.get("/api/examples").get_json()]
    assert "led_ok" in names
    assert client.get("/api/examples/led_ok").get_json()["name"]
    assert client.get("/api/examples/..%2Fpyproject").status_code == 404


def test_check_json_circuit(client):
    res = upload(client, file=("c.json", example_bytes("led_no_resistor")))
    data = res.get_json()
    assert res.status_code == 200
    assert data["source"] == "json" and data["mode"] == "check"
    assert [i["rule"] for i in data["issues"]] == ["led-no-resistor"]
    assert {c["id"] for c in data["components"]} == {"W1", "D1", "W2"}
    assert set(data["holes"]) == {"c14", "c15"}
    assert data["image"].startswith("data:image/png;base64,")


def test_compare_with_design(client):
    res = upload(
        client,
        file=("c.json", example_bytes("led_reversed")),
        design=("d.json", example_bytes("led_ok")),
    )
    data = res.get_json()
    assert data["mode"] == "compare"
    assert "reversed-component" in [i["rule"] for i in data["issues"]]


def test_photo_with_detections(client):
    grid = HoleGrid()
    layout = [
        ("wire", ("T+5", "a10")),
        ("resistor", ("b10", "b14")),
        ("led", ("c14", "c15")),
        ("wire", ("a15", "T-6")),
    ]
    photo, H = make_photo(grid, layout)
    dets = [Detection(c, tuple(box_between(grid, H, *h)), 0.9) for c, h in layout]
    dets_json = json.dumps(
        {"detections": [{"class": d.cls, "box": list(d.box), "conf": d.conf} for d in dets]}
    ).encode()
    ok, png = cv2.imencode(".png", photo)
    res = upload(client, file=("board.png", png.tobytes()), detections=("d.json", dets_json))
    data = res.get_json()
    assert res.status_code == 200, data
    assert data["source"] == "photo" and data["issues"] == []
    assert any("polarity" in n for n in data["notes"])


@pytest.mark.parametrize(
    "files, message",
    [
        ({}, "choose a photo"),
        ({"file": ("x.txt", b"hi")}, "upload a .json"),
        ({"file": ("x.json", b"{nope")}, "not valid JSON"),
        ({"file": ("x.png", b"not an image")}, "not a readable image"),
        ({"file": ("x.json", b'{"version": 1, "components": [{"id": "R1"}]}')}, "unknown type"),
    ],
)
def test_bad_uploads(client, files, message):
    res = upload(client, **files)
    assert res.status_code == 400
    assert message in res.get_json()["error"]


def test_photo_without_model_or_detections(client):
    ok, png = cv2.imencode(".png", make_photo(HoleGrid())[0])
    res = upload(client, file=("board.png", png.tobytes()))
    assert res.status_code == 400 and "no detection model" in res.get_json()["error"]


def test_render_circuit_boxes():
    circuit = load_circuit(EXAMPLES / "ne555_blinker.json")
    image, boxes = render_circuit(circuit)
    assert "V1" not in boxes and "U1" in boxes
    x1, y1, x2, y2 = boxes["U1"]
    assert 0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]

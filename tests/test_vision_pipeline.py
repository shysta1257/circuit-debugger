"""Pin estimation and the full photo -> circuit pipeline, on synthetic photos."""

import json

import cv2
import pytest

from circuit_debugger.cli import EXIT_INPUT_ERROR, EXIT_ISSUES, EXIT_OK, main
from circuit_debugger.compare import compare
from circuit_debugger.io import load_circuit
from circuit_debugger.rules import check
from circuit_debugger.vision.detect import Detection, load_detections, save_detections
from circuit_debugger.vision.grid import HoleGrid
from circuit_debugger.vision.pins import estimate_pins
from circuit_debugger.vision.pipeline import annotate, circuit_from_photo, soften_polarity

from .synth import box_between, draw_top_down, make_photo

GRID = HoleGrid()


def top_down_box(*holes, pad=0.35):
    xs = [GRID.hole_xy(h)[0] for h in holes]
    ys = [GRID.hole_xy(h)[1] for h in holes]
    p = pad * GRID.px
    return (min(xs) - p, min(ys) - p, max(xs) + p, max(ys) + p)


# --- pin estimation --------------------------------------------------------------


def test_horizontal_resistor():
    est = estimate_pins(GRID, "resistor", top_down_box("b10", "b14"))
    assert est.pins == {"1": "b10", "2": "b14"}


def test_vertical_wire():
    est = estimate_pins(GRID, "wire", top_down_box("a5", "e5"))
    assert set(est.pins.values()) == {"a5", "e5"}


@pytest.mark.parametrize("a, b", [("a10", "c12"), ("c10", "a12"), ("T+5", "a10"), ("a15", "T-6")])
def test_diagonal_wire_picks_the_right_diagonal(a, b):
    # Both diagonals of the box land on holes; the pixels decide.
    image = draw_top_down(GRID, [("wire", (a, b))])
    est = estimate_pins(GRID, "wire", top_down_box(a, b), image)
    assert set(est.pins.values()) == {a, b}


def test_led_polarity_is_flagged_as_assumed():
    est = estimate_pins(GRID, "led", top_down_box("c14", "c15"))
    assert est.pins == {"anode": "c14", "cathode": "c15"}
    assert any("polarity" in n for n in est.notes)


def test_ic_across_gap():
    est = estimate_pins(GRID, "ic", top_down_box("e20", "f23"))
    assert est.pins["1"] == "e20" and est.pins["4"] == "e23"
    assert est.pins["5"] == "f23" and est.pins["8"] == "f20"


def test_unknown_class_has_no_pins():
    assert estimate_pins(GRID, "banana", top_down_box("a1", "a3")) is None


# --- full pipeline ---------------------------------------------------------------

LAYOUT = [  # (class, holes the part spans) -- examples/led_ok.json, as seen in a photo
    ("wire", ("T+5", "a10")),
    ("resistor", ("b10", "b14")),
    ("led", ("c14", "c15")),
    ("wire", ("a15", "T-6")),
]


def synthetic(layout=LAYOUT):
    photo, H = make_photo(GRID, layout)
    dets = [Detection(cls, tuple(box_between(GRID, H, *holes)), 0.9) for cls, holes in layout]
    return photo, dets


def test_photo_rebuilds_the_designed_circuit(tmp_path):
    photo, dets = synthetic()
    result = circuit_from_photo(photo, dets)
    expected = load_circuit("examples/led_ok.json")
    issues = [i for i in compare(expected, result.circuit) if i.rule != "value-mismatch"]
    assert issues == []  # (resistor value cannot be read from a photo)
    assert check(result.circuit.build_netlist()) == []
    assert result.skipped == []
    out = annotate(result, [])
    assert out.shape == result.warped.shape


def test_photo_with_missing_resistor_is_caught():
    layout = [("wire", ("T+5", "j10")), ("led", ("i10", "i15")), ("wire", ("j15", "T-6"))]
    photo, dets = synthetic(layout)
    result = circuit_from_photo(photo, dets)
    assert "led-no-resistor" in {i.rule for i in check(result.circuit.build_netlist())}


def test_low_confidence_and_clashes_are_skipped():
    photo, dets = synthetic()
    dets.append(Detection("resistor", dets[1].box, 0.1))  # weak duplicate
    dets.append(Detection("led", dets[2].box, 0.5))  # same holes as D1
    result = circuit_from_photo(photo, dets)
    reasons = [why for _, why in result.skipped]
    assert any("confidence" in r for r in reasons)
    assert any("already used" in r for r in reasons)


def test_board_corner_detections_are_used():
    photo, dets = synthetic()
    from .synth import PHOTO_CORNERS

    s = 8
    corners = [Detection("board_corner", (x - s, y - s, x + s, y + s)) for x, y in PHOTO_CORNERS]
    result = circuit_from_photo(photo, dets + corners)
    assert len(result.circuit.components) == 5


def test_soften_polarity():
    photo, dets = synthetic([LAYOUT[0], LAYOUT[1], ("led", ("c14", "c15")), LAYOUT[3]])
    result = circuit_from_photo(photo, dets)
    led = result.circuit.component("D1")
    led.pins = {"anode": led.pins["cathode"], "cathode": led.pins["anode"]}
    issues = check(result.circuit.build_netlist())
    assert [i.rule for i in soften_polarity(issues, {"D1"})] == ["led-polarity-unknown"]


def test_detections_json_round_trip(tmp_path):
    _, dets = synthetic()
    save_detections(dets, tmp_path / "d.json")
    assert load_detections(tmp_path / "d.json") == dets
    (tmp_path / "bad.json").write_text('{"detections": [{"class": "led"}]}')
    with pytest.raises(ValueError, match="box"):
        load_detections(tmp_path / "bad.json")


# --- CLI -------------------------------------------------------------------------


def write_inputs(tmp_path, layout=LAYOUT):
    photo, dets = synthetic(layout)
    cv2.imwrite(str(tmp_path / "board.png"), photo)
    save_detections(dets, tmp_path / "dets.json")
    return str(tmp_path / "board.png"), str(tmp_path / "dets.json")


def test_cli_check_photo(tmp_path, capsys):
    img, dets = write_inputs(tmp_path)
    args = ["check", img, "--detections", dets, "--json"]
    args += ["--annotate", str(tmp_path / "out.png"), "--save-json", str(tmp_path / "c.json")]
    assert main(args) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["issues"] == []
    assert (tmp_path / "out.png").exists()
    assert len(load_circuit(tmp_path / "c.json").components) == 5


def test_cli_compare_photo_with_design(tmp_path, capsys):
    layout = [LAYOUT[0], LAYOUT[1], ("led", ("c14", "c16")), LAYOUT[3]]  # leg one column off
    img, dets = write_inputs(tmp_path, layout)
    code = main(["compare", img, "examples/led_ok.json", "--detections", dets])
    assert code == EXIT_ISSUES
    assert "missing-connection" in capsys.readouterr().out


def test_cli_photo_needs_detections_or_model(tmp_path, capsys):
    img, _ = write_inputs(tmp_path)
    assert main(["check", img]) == EXIT_INPUT_ERROR
    assert "--model" in capsys.readouterr().err

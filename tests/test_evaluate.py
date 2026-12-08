import json

import numpy as np
import pytest

from circuit_debugger.cli import EXIT_OK, main
from circuit_debugger.components import LED, PowerSupply, Resistor, Wire
from circuit_debugger.evaluate import (
    average_precision,
    detection_metrics,
    iou,
    netlist_metrics,
    read_yolo_dir,
)
from circuit_debugger.io import save_circuit
from circuit_debugger.netlist import Circuit

# --- detection -------------------------------------------------------------------


def test_iou():
    assert iou((0.5, 0.5, 0.2, 0.2), (0.5, 0.5, 0.2, 0.2)) == pytest.approx(1)
    assert iou((0.2, 0.2, 0.1, 0.1), (0.8, 0.8, 0.1, 0.1)) == 0
    # half overlap along x: inter 0.1*0.2, union 2*0.04 - 0.02
    assert iou((0.5, 0.5, 0.2, 0.2), (0.6, 0.5, 0.2, 0.2)) == pytest.approx(0.02 / 0.06)


def test_average_precision_perfect_and_half():
    assert average_precision(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == pytest.approx(1)
    # one correct of two GT, then a false positive
    assert average_precision(np.array([0.5, 0.5]), np.array([1.0, 0.5])) == pytest.approx(0.5)


GT = {
    "img1": [(0, (0.3, 0.3, 0.1, 0.1)), (1, (0.7, 0.7, 0.1, 0.2))],
    "img2": [(0, (0.5, 0.5, 0.2, 0.1))],
}


def test_perfect_predictions():
    preds = {img: [(c, b, 0.9) for c, b in boxes] for img, boxes in GT.items()}
    rep = detection_metrics(preds, GT, ["resistor", "led"])
    assert rep.map50 == pytest.approx(1) and rep.map50_95 == pytest.approx(1)
    assert all(c.precision == 1 and c.recall == 1 for c in rep.classes)


def test_missed_wrong_class_and_false_positive():
    preds = {
        "img1": [
            (0, (0.3, 0.3, 0.1, 0.1), 0.9),
            (0, (0.7, 0.7, 0.1, 0.2), 0.8),
        ],  # 2nd: wrong class
        # img2: nothing detected
    }
    rep = detection_metrics(preds, GT, ["resistor", "led"])
    res, led = rep.classes
    assert res.recall == pytest.approx(0.5) and res.precision == pytest.approx(0.5)
    assert res.ap50 == pytest.approx(0.5)
    assert led.ap50 == 0 and led.gt == 1


def test_loose_box_counts_at_50_not_at_95():
    preds = {"img2": [(0, (0.52, 0.5, 0.2, 0.1), 0.9)]}  # IoU ~0.82
    gt = {"img2": GT["img2"]}
    rep = detection_metrics(preds, gt, ["resistor"])
    assert rep.classes[0].ap50 == pytest.approx(1)
    assert rep.classes[0].ap50_95 < 1


def test_read_yolo_dir(tmp_path):
    (tmp_path / "a.txt").write_text("0 0.5 0.5 0.1 0.1 0.77\n")
    assert read_yolo_dir(tmp_path, with_conf=True) == {"a": [(0, (0.5, 0.5, 0.1, 0.1), 0.77)]}
    with pytest.raises(ValueError, match="expected 5"):
        read_yolo_dir(tmp_path, with_conf=False)


# --- netlist ---------------------------------------------------------------------


def design():
    return Circuit().add(
        PowerSupply("V1", {"+": "T+1", "-": "T-1"}),
        Wire("W1", {"1": "T+5", "2": "a10"}),
        Resistor("R1", {"1": "b10", "2": "b14"}, ohms=220),
        LED("D1", {"anode": "c14", "cathode": "c15"}),
        Wire("W2", {"1": "a15", "2": "T-6"}),
    )


def test_perfect_netlist():
    s = netlist_metrics(design(), design())
    assert (s.precision, s.recall, s.f1, s.exact) == (1, 1, 1, True)
    assert s.tp == 3  # V1+~R1.1, R1.2~D1.anode, D1.cathode~V1-


def test_missing_wire_lowers_recall_only():
    built = Circuit(components=design().components[:-1])
    s = netlist_metrics(design(), built)
    assert s.recall == pytest.approx(2 / 3) and s.precision == 1 and not s.exact


def test_extra_part_lowers_precision():
    built = design().add(Resistor("R9", {"1": "d14", "2": "d20"}, ohms=1))
    s = netlist_metrics(design(), built)
    assert s.recall == 1 and s.precision < 1
    assert s.components_found == 4 and s.components_matched == 3


def test_cli_evaluate(tmp_path, capsys):
    gt, pred = tmp_path / "gt", tmp_path / "pred"
    gt.mkdir()
    pred.mkdir()
    save_circuit(design(), gt / "c01.json")
    save_circuit(design(), pred / "c01.json")
    save_circuit(design(), gt / "c02.json")
    save_circuit(Circuit(components=design().components[:-1]), pred / "c02.json")
    save_circuit(design(), gt / "c03.json")  # no prediction
    assert main(["evaluate", "netlists", str(pred), str(gt), "--json"]) == EXIT_OK
    out = json.loads(capsys.readouterr().out)
    assert out["missing"] == ["c03.json"]
    assert out["totals"]["exact_match"] == 0.5

    labels, preds = tmp_path / "labels", tmp_path / "preds"
    labels.mkdir()
    preds.mkdir()
    (labels / "x.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    (preds / "x.txt").write_text("0 0.5 0.5 0.1 0.1 0.9\n")
    (tmp_path / "classes.txt").write_text("resistor\n")
    args = ["evaluate", "detections", str(preds), str(labels)]
    assert main(args + ["--classes", str(tmp_path / "classes.txt")]) == EXIT_OK
    assert "1.000" in capsys.readouterr().out

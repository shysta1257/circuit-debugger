import json
from pathlib import Path

import pytest

from circuit_debugger.components import IC, Capacitor, Resistor
from circuit_debugger.io import (
    CircuitFormatError,
    circuit_from_dict,
    circuit_to_dict,
    load_circuit,
    parse_value,
    save_circuit,
)
from circuit_debugger.rules import check

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

# Each example file and the rules it is expected to trigger.
EXPECTED = {
    "led_ok.json": set(),
    "led_no_resistor.json": {"led-no-resistor"},
    "led_reversed.json": {"led-reversed"},
    "rail_short.json": {"short-circuit"},
    "ne555_blinker.json": {"ic-power"},
}


@pytest.mark.parametrize(
    ("text", "value"),
    [(220, 220.0), ("220", 220.0), ("4.7k", 4700.0), ("1M", 1e6), ("10u", 1e-5),
     ("100n", 1e-7), ("2.2kΩ", 2200.0), ("9V", 9.0), ("1e3", 1000.0)],
)  # fmt: skip
def test_parse_value(text, value):
    assert parse_value(text) == pytest.approx(value)


@pytest.mark.parametrize("bad", ["abc", "4.7x", "", True])
def test_parse_value_rejects_garbage(bad):
    with pytest.raises(ValueError):
        parse_value(bad)


def test_examples_cover_all_files():
    assert {p.name for p in EXAMPLES.glob("*.json")} == set(EXPECTED)


@pytest.mark.parametrize(("name", "rules"), sorted(EXPECTED.items()))
def test_example_triggers_expected_rules(name, rules):
    circuit = load_circuit(EXAMPLES / name)
    assert {i.rule for i in check(circuit.build_netlist())} == rules


def test_values_parsed_into_components():
    c = load_circuit(EXAMPLES / "ne555_blinker.json")
    r1 = c.component("R1")
    c1 = c.component("C1")
    u1 = c.component("U1")
    assert isinstance(r1, Resistor) and r1.ohms == 1000
    assert isinstance(c1, Capacitor) and c1.polarised and c1.farads == pytest.approx(1e-5)
    assert isinstance(u1, IC) and u1.pin_count == 8 and u1.pin_roles["8"] == "vcc"


def test_round_trip(tmp_path):
    original = load_circuit(EXAMPLES / "ne555_blinker.json")
    out = tmp_path / "copy.json"
    save_circuit(original, out)
    again = load_circuit(out)
    assert circuit_to_dict(again) == circuit_to_dict(original)
    assert json.loads(out.read_text())["version"] == 1


def test_defaults_omitted_when_saving():
    c = circuit_from_dict(
        {"components": [{"id": "W1", "type": "wire", "pins": {"1": "a1", "2": "a2"}}]}
    )
    assert circuit_to_dict(c)["components"][0] == {
        "id": "W1",
        "type": "wire",
        "pins": {"1": "a1", "2": "a2"},
    }


def test_board_settings_loaded():
    c = circuit_from_dict({"board": {"columns": 30, "split_rails": True}, "components": []})
    assert c.board.columns == 30 and c.board.split_rails


def wire(**overrides):
    base = {"id": "W1", "type": "wire", "pins": {"1": "a1", "2": "a2"}}
    base.update(overrides)
    return {"components": [base]}


@pytest.mark.parametrize(
    ("data", "fragment"),
    [
        ([], "top level"),
        ({"components": {}}, "must be a list"),
        ({"components": [], "colour": "red"}, "unknown top-level"),
        ({"components": [], "version": 99}, "version"),
        ({"board": {"rows": 5}, "components": []}, "board"),
        (wire(type="transistor"), "unknown type"),
        (wire(id=""), "missing 'id'"),
        (wire(pins=["a1", "a2"]), "'pins'"),
        (wire(ohms=5), "unknown field"),
        (wire(pins={"1": "a1"}), "missing pin"),
        (
            {"components": [{"id": "R1", "type": "resistor", "pins": {"1": "a1", "2": "a5"},
                             "ohms": "lots"}]},
            "ohms",
        ),
    ],
)  # fmt: skip
def test_format_errors_are_clear(data, fragment):
    with pytest.raises(CircuitFormatError, match=fragment):
        circuit_from_dict(data)


def test_error_message_names_component():
    with pytest.raises(CircuitFormatError, match=r"components\[0\] 'W1'"):
        circuit_from_dict(wire(ohms=5))


def test_invalid_json_reports_line(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{\n  "components": [\n')
    with pytest.raises(CircuitFormatError, match="line"):
        load_circuit(bad)

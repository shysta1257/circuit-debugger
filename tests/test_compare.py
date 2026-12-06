from pathlib import Path

from circuit_debugger.cli import EXIT_ISSUES, EXIT_OK, main
from circuit_debugger.compare import compare
from circuit_debugger.components import IC, LED, PowerSupply, Resistor, Wire
from circuit_debugger.netlist import Circuit

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def design() -> Circuit:
    """5 V -> R1 220 Ω -> D1 -> GND"""
    return Circuit().add(
        PowerSupply("V1", {"+": "T+1", "-": "T-1"}),
        Wire("W1", {"1": "T+5", "2": "a10"}),
        Resistor("R1", {"1": "b10", "2": "b14"}, ohms=220),
        LED("D1", {"anode": "c14", "cathode": "c15"}),
        Wire("W2", {"1": "a15", "2": "T-6"}),
    )


def rules(issues) -> list[str]:
    return [i.rule for i in issues]


def test_identical_circuit_matches():
    assert compare(design(), design()) == []


def test_same_circuit_built_elsewhere_with_other_ids_matches():
    # Different holes, different wires, made-up ids (as a photo would give), resistor
    # turned around: electrically identical, so no differences.
    built = Circuit().add(
        PowerSupply("P", {"+": "B+3", "-": "B-3"}),
        Wire("x", {"1": "B+20", "2": "j40"}),
        Resistor("resistor_0", {"1": "f45", "2": "g40"}, ohms=220),
        LED("led_0", {"anode": "h45", "cathode": "h50"}),
        Wire("y", {"1": "j50", "2": "B-30"}),
    )
    assert compare(design(), built) == []


def test_missing_wire():
    built = Circuit(components=design().components[:-1])  # no ground wire
    assert rules(compare(design(), built)) == ["missing-connection"]
    assert "D1.cathode | V1.-" in compare(design(), built)[0].message


def test_leg_one_column_off():
    built = design()
    built.components[3] = LED("D1", {"anode": "c14", "cathode": "c16"})
    found = rules(compare(design(), built))
    assert found == ["missing-connection"]


def test_leg_in_wrong_column_joins_other_net():
    built = design()
    built.components[3] = LED("D1", {"anode": "c10", "cathode": "c15"})
    found = set(rules(compare(design(), built)))
    assert found == {"missing-connection", "unexpected-connection"}


def test_reversed_led_reported_once():
    built = design()
    built.components[3] = LED("D1", {"anode": "c15", "cathode": "c14"})
    assert rules(compare(design(), built)) == ["reversed-component"]


def test_missing_and_extra_component():
    built = design().add(Resistor("R9", {"1": "a40", "2": "a45"}, ohms=1000))
    built.components = [c for c in built.components if c.id != "D1"]
    found = rules(compare(design(), built))
    assert "missing-component" in found and "extra-component" in found


def test_value_mismatch_outside_tolerance_only():
    built = design()
    built.components[2] = Resistor("R1", {"1": "b10", "2": "b14"}, ohms=221)
    assert compare(design(), built) == []
    built.components[2] = Resistor("R1", {"1": "b10", "2": "b14"}, ohms=10_000)
    assert rules(compare(design(), built)) == ["value-mismatch"]


def test_wrong_ic_part():
    pins = {str(i): h for i, h in enumerate(["e10", "e11", "e12", "e13"], 1)}
    pins |= {str(i): h for i, h in enumerate(["f13", "f12", "f11", "f10"], 5)}
    exp = Circuit().add(PowerSupply("V1", {"+": "T+1", "-": "T-1"}), IC("U1", pins, part="NE555"))
    act = Circuit().add(PowerSupply("V1", {"+": "T+1", "-": "T-1"}), IC("U1", pins, part="LM358"))
    issues = compare(exp, act)
    assert rules(issues) == ["value-mismatch"] and "LM358" in issues[0].message


def test_cli_compare(capsys):
    ok, rev = str(EXAMPLES / "led_ok.json"), str(EXAMPLES / "led_reversed.json")
    assert main(["compare", ok, ok]) == EXIT_OK
    assert "Matches the design." in capsys.readouterr().out
    assert main(["compare", rev, ok]) == EXIT_ISSUES
    assert "reversed-component" in capsys.readouterr().out

"""One passing ("good") and at least one failing ("bad") circuit per rule."""

from circuit_debugger.components import IC, LED, PowerSupply, Resistor, Wire
from circuit_debugger.netlist import Circuit
from circuit_debugger.rules import RULES, Severity, check


def supply():
    return PowerSupply("V1", {"+": "T+1", "-": "T-1"}, volts=5)


def good_led_circuit() -> Circuit:
    """5 V -> R1 220 Ω -> D1 -> GND"""
    return Circuit().add(
        supply(),
        Wire("W1", {"1": "T+5", "2": "a10"}),
        Resistor("R1", {"1": "b10", "2": "b14"}, ohms=220),
        LED("D1", {"anode": "c14", "cathode": "c15"}),
        Wire("W2", {"1": "a15", "2": "T-6"}),
    )


def rules_hit(circuit: Circuit) -> set[str]:
    return {i.rule for i in check(circuit.build_netlist())}


def test_good_circuit_has_no_issues():
    assert check(good_led_circuit().build_netlist()) == []


# --- short circuit ---------------------------------------------------------------


def test_short_circuit_detected():
    c = good_led_circuit().add(Wire("W3", {"1": "T+20", "2": "T-20"}))
    issues = [i for i in check(c.build_netlist()) if i.rule == "short-circuit"]
    assert len(issues) == 1
    assert issues[0].severity is Severity.ERROR
    assert "W3" in issues[0].components


def test_short_via_column():
    # Two wires from + and - rails into the same 5-hole column
    c = good_led_circuit().add(
        Wire("W3", {"1": "T+30", "2": "a40"}), Wire("W4", {"1": "T-30", "2": "b40"})
    )
    assert "short-circuit" in rules_hit(c)


def test_shared_ground_between_supplies_is_fine():
    c = good_led_circuit().add(PowerSupply("V2", {"+": "B+1", "-": "T-40"}, volts=9))
    assert "short-circuit" not in rules_hit(c)


# --- LED without resistor --------------------------------------------------------


def test_led_straight_across_supply():
    c = Circuit().add(
        supply(),
        Wire("W1", {"1": "T+5", "2": "a14"}),
        LED("D1", {"anode": "c14", "cathode": "c15"}),
        Wire("W2", {"1": "a15", "2": "T-6"}),
    )
    assert "led-no-resistor" in rules_hit(c)


def test_two_leds_in_series_without_resistor():
    c = Circuit().add(
        supply(),
        Wire("W1", {"1": "T+5", "2": "a14"}),
        LED("D1", {"anode": "c14", "cathode": "c15"}),
        LED("D2", {"anode": "d15", "cathode": "d16"}),
        Wire("W2", {"1": "a16", "2": "T-6"}),
    )
    issues = [i for i in check(c.build_netlist()) if i.rule == "led-no-resistor"]
    assert {i.components[0] for i in issues} == {"D1", "D2"}


def test_resistor_on_cathode_side_is_fine():
    c = Circuit().add(
        supply(),
        Wire("W1", {"1": "T+5", "2": "a14"}),
        LED("D1", {"anode": "c14", "cathode": "c15"}),
        Resistor("R1", {"1": "d15", "2": "d20"}, ohms=330),
        Wire("W2", {"1": "a20", "2": "T-6"}),
    )
    assert rules_hit(c) == set()


# --- LED reversed ----------------------------------------------------------------


def test_reversed_led():
    c = Circuit().add(
        supply(),
        Wire("W1", {"1": "T+5", "2": "a10"}),
        Resistor("R1", {"1": "b10", "2": "b14"}, ohms=220),
        LED("D1", {"anode": "c15", "cathode": "c14"}),
        Wire("W2", {"1": "a15", "2": "T-6"}),
    )
    assert rules_hit(c) == {"led-reversed"}


# --- shorted component -----------------------------------------------------------


def test_resistor_with_both_legs_in_same_column():
    c = good_led_circuit().add(Resistor("R2", {"1": "a30", "2": "e30"}, ohms=1000))
    assert "shorted-component" in rules_hit(c)


def test_led_legs_in_same_column():
    c = good_led_circuit().add(LED("D2", {"anode": "a40", "cathode": "b40"}))
    issues = [i for i in check(c.build_netlist()) if i.rule == "shorted-component"]
    assert issues and issues[0].severity is Severity.WARNING


# --- floating pin ----------------------------------------------------------------


def test_floating_led_leg():
    # Cathode column 15 has nothing else in it (missing ground wire)
    c = Circuit().add(
        supply(),
        Wire("W1", {"1": "T+5", "2": "a10"}),
        Resistor("R1", {"1": "b10", "2": "b14"}, ohms=220),
        LED("D1", {"anode": "c14", "cathode": "c15"}),
    )
    issues = [i for i in check(c.build_netlist()) if i.rule == "floating-pin"]
    assert len(issues) == 1 and issues[0].holes == ("c15",)


def test_unused_ic_pins_are_not_flagged():
    c = Circuit().add(supply(), dip8())
    assert "floating-pin" not in rules_hit(c)


# --- ICs -------------------------------------------------------------------------


def dip8(**overrides):
    pins = {
        "1": "e10",
        "2": "e11",
        "3": "e12",
        "4": "e13",
        "5": "f13",
        "6": "f12",
        "7": "f11",
        "8": "f10",
    }
    pins.update(overrides)
    return IC("U1", pins, part="NE555", pin_count=8)


def test_ic_straddling_is_fine():
    c = Circuit().add(supply(), dip8())
    assert "ic-not-straddling" not in rules_hit(c)


def test_ic_on_one_side_of_gap():
    c = Circuit().add(supply(), dip8(**{"5": "a13", "6": "a12", "7": "a11", "8": "a10"}))
    assert "ic-not-straddling" in rules_hit(c)


def test_ic_power_pins_connected():
    ic = dip8()
    ic.pin_roles = {"8": "vcc", "1": "gnd"}
    c = Circuit().add(
        supply(),
        ic,
        Wire("W1", {"1": "T+10", "2": "j10"}),
        Wire("W2", {"1": "T-10", "2": "a10"}),
    )
    assert rules_hit(c) == set()


def test_ic_missing_power():
    ic = dip8()
    ic.pin_roles = {"8": "vcc", "1": "gnd"}
    c = Circuit().add(supply(), ic, Wire("W2", {"1": "T-10", "2": "a10"}))
    issues = [i for i in check(c.build_netlist()) if i.rule == "ic-power"]
    assert len(issues) == 1 and "VCC" in issues[0].message


# --- engine ----------------------------------------------------------------------


def test_all_rules_registered():
    assert set(RULES) == {
        "short-circuit",
        "led-no-resistor",
        "led-reversed",
        "shorted-component",
        "floating-pin",
        "ic-not-straddling",
        "ic-power",
        "led-current",
        "led-no-path",
    }


def test_errors_sorted_before_warnings():
    c = good_led_circuit().add(
        Wire("W3", {"1": "T+20", "2": "T-20"}),
        Resistor("R2", {"1": "a30", "2": "e30"}, ohms=1000),
    )
    sev = [i.severity for i in check(c.build_netlist())]
    assert sev == sorted(sev, key=lambda s: s != Severity.ERROR)


def test_only_selected_rules():
    c = good_led_circuit().add(Wire("W3", {"1": "T+20", "2": "T-20"}))
    assert check(c.build_netlist(), only=["led-reversed"]) == []


def test_every_issue_has_explanation():
    c = good_led_circuit().add(Wire("W3", {"1": "T+20", "2": "T-20"}))
    for issue in check(c.build_netlist()):
        assert len(issue.explanation) > 40


# --- LED current (Ohm's law) -----------------------------------------------------


def led_string(ohms, color="red", volts=5.0, extra_led=False):
    parts = [
        PowerSupply("V1", {"+": "T+1", "-": "T-1"}, volts=volts),
        Wire("W1", {"1": "T+5", "2": "a10"}),
        Resistor("R1", {"1": "b10", "2": "b14"}, ohms=ohms),
    ]
    if extra_led:
        parts += [
            LED("D1", {"anode": "c14", "cathode": "c15"}, color=color),
            LED("D2", {"anode": "d15", "cathode": "d16"}, color=color),
            Wire("W2", {"1": "a16", "2": "T-6"}),
        ]
    else:
        parts += [
            LED("D1", {"anode": "c14", "cathode": "c15"}, color=color),
            Wire("W2", {"1": "a15", "2": "T-6"}),
        ]
    return Circuit().add(*parts)


def current_issues(c):
    return [i for i in check(c.build_netlist()) if i.rule == "led-current"]


def test_220_ohm_red_led_is_fine():
    assert current_issues(led_string(220)) == []  # (5 - 2) / 220 = 13.6 mA


def test_too_small_resistor():
    (issue,) = current_issues(led_string(10))
    assert issue.severity is Severity.ERROR
    assert "300 mA" in issue.message and "200 Ω" in issue.explanation


def test_too_large_resistor_is_dim():
    (issue,) = current_issues(led_string(1_000_000))
    assert issue.severity is Severity.WARNING and "dim" in issue.message


def test_supply_too_low_for_two_blue_leds():
    (issue,) = current_issues(led_string(100, color="blue", extra_led=True))
    assert "not enough" in issue.message and "D1, D2" in issue.message


def test_two_leds_in_series_share_one_issue():
    assert len(current_issues(led_string(5, extra_led=True))) == 1


def test_unknown_resistor_value_is_skipped():
    assert current_issues(led_string(0)) == []


# --- direction-aware checks (found by the bug benchmark) ---------------------------


def two_parallel_leds(d1_reversed=False, ground_on_plus=False):
    d1 = {"anode": "c15", "cathode": "c14"} if d1_reversed else {"anode": "c14", "cathode": "c15"}
    return Circuit().add(
        supply(),
        Wire("W1", {"1": "T+5", "2": "a10"}),
        Resistor("R1", {"1": "b10", "2": "b14"}, ohms=220),
        LED("D1", d1),
        Wire("W2", {"1": "a15", "2": "T+6" if ground_on_plus else "T-6"}),
        Wire("W3", {"1": "T+15", "2": "a20"}),
        Resistor("R2", {"1": "b20", "2": "b24"}, ohms=220),
        LED("D2", {"anode": "c24", "cathode": "c25"}),
        Wire("W4", {"1": "a25", "2": "T-16"}),
    )


def test_parallel_leds_are_fine():
    assert rules_hit(two_parallel_leds()) == set()


def test_reversed_led_next_to_a_working_one():
    # Before: the path "backwards" through D2 hid the mistake.
    assert rules_hit(two_parallel_leds(d1_reversed=True)) == {"led-reversed"}


def test_led_with_both_ends_on_plus():
    issues = [i for i in check(two_parallel_leds(ground_on_plus=True).build_netlist())]
    assert [i.rule for i in issues] == ["led-no-path"]
    assert "V1+" in issues[0].explanation


def test_led_driven_by_chip_is_not_flagged():
    ic = dip8()
    c = Circuit().add(
        supply(),
        ic,
        Resistor("R1", {"1": "a12", "2": "a30"}, ohms=330),
        LED("D1", {"anode": "b30", "cathode": "b31"}),
        Wire("W1", {"1": "a31", "2": "T+31"}),
    )
    assert "led-no-path" not in rules_hit(c)

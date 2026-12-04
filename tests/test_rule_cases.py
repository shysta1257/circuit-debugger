"""Pass/fail JSON circuit for every rule, run through the library and the CLI.

tests/circuits/<rule>_pass.json must trigger no issues at all;
tests/circuits/<rule>_fail.json must trigger that rule (and the CLI must agree).
"""

import json
from pathlib import Path

import pytest

from circuit_debugger.breadboard import Breadboard
from circuit_debugger.cli import EXIT_ISSUES, EXIT_OK, main
from circuit_debugger.components import Capacitor, PowerSupply, Wire
from circuit_debugger.io import load_circuit
from circuit_debugger.netlist import Circuit
from circuit_debugger.rules import RULES, Severity, check

CASES = Path(__file__).parent / "circuits"


def case(rule: str, kind: str) -> Path:
    return CASES / f"{rule.replace('-', '_')}_{kind}.json"


def test_every_rule_has_pass_and_fail_case():
    for rule in RULES:
        assert case(rule, "pass").exists(), rule
        assert case(rule, "fail").exists(), rule


@pytest.mark.parametrize("rule", RULES)
def test_pass_case_is_clean(rule):
    assert check(load_circuit(case(rule, "pass")).build_netlist()) == []


@pytest.mark.parametrize("rule", RULES)
def test_fail_case_triggers_rule(rule):
    issues = check(load_circuit(case(rule, "fail")).build_netlist(), only=[rule])
    assert issues and all(i.rule == rule for i in issues)
    assert all(i.message and i.explanation for i in issues)


@pytest.mark.parametrize("rule", RULES)
def test_cli_on_cases(rule, capsys):
    assert main(["check", str(case(rule, "pass"))]) == EXIT_OK
    capsys.readouterr()
    code = main(["check", str(case(rule, "fail")), "--json"])
    issues = json.loads(capsys.readouterr().out)["issues"]
    assert rule in {i["rule"] for i in issues}
    has_error = any(i["severity"] == Severity.ERROR.value for i in issues)
    assert code == (EXIT_ISSUES if has_error else EXIT_OK)


# --- edge cases ------------------------------------------------------------------


def test_split_rail_halves_are_not_a_short():
    # + on the left half and - on the right half of a split rail pair are separate
    board = Breadboard(split_rails=True)
    c = Circuit(board=board).add(
        PowerSupply("V1", {"+": "T+1", "-": "T-1"}),
        Wire("W1", {"1": "T+40", "2": "T-40"}),
    )
    hit = {i.rule for i in check(c.build_netlist())}
    assert "short-circuit" not in hit


def test_same_wire_on_unsplit_rail_is_a_short():
    c = Circuit().add(
        PowerSupply("V1", {"+": "T+1", "-": "T-1"}),
        Wire("W1", {"1": "T+40", "2": "T-40"}),
    )
    assert "short-circuit" in {i.rule for i in check(c.build_netlist())}


def test_decoupling_capacitor_across_rails_is_fine():
    c = Circuit().add(
        PowerSupply("V1", {"+": "T+1", "-": "T-1"}),
        Capacitor("C1", {"+": "T+3", "-": "T-3"}, farads=10e-6, polarised=True),
    )
    assert check(c.build_netlist()) == []

import json
import subprocess
import sys
from pathlib import Path

import pytest

from circuit_debugger import __version__
from circuit_debugger.cli import EXIT_INPUT_ERROR, EXIT_ISSUES, EXIT_OK, main
from circuit_debugger.rules import RULES

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

EXPECTED = {
    "led_ok": [],
    "led_no_resistor": ["led-no-resistor"],
    "led_reversed": ["led-reversed"],
    "rail_short": ["short-circuit"],
    "ne555_blinker": ["ic-power"],
}


@pytest.mark.parametrize("name", EXPECTED)
def test_check_examples_json(name, capsys):
    code = main(["check", str(EXAMPLES / f"{name}.json"), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert [i["rule"] for i in out["issues"]] == EXPECTED[name]
    assert code == (EXIT_ISSUES if EXPECTED[name] else EXIT_OK)


def test_check_text_output(capsys):
    assert main(["check", str(EXAMPLES / "led_no_resistor.json")]) == EXIT_ISSUES
    out = capsys.readouterr().out
    assert "ERROR [led-no-resistor]" in out
    assert "resistor in series" in out
    assert "1 error(s), 0 warning(s)" in out


def test_check_clean_circuit(capsys):
    assert main(["check", str(EXAMPLES / "led_ok.json")]) == EXIT_OK
    assert "No problems found." in capsys.readouterr().out


def test_warnings_only_exit_zero(tmp_path, capsys):
    circuit = {
        "version": 1,
        "components": [
            {"id": "V1", "type": "power", "pins": {"+": "T+1", "-": "T-1"}, "volts": 5},
            {"id": "R1", "type": "resistor", "pins": {"1": "a10", "2": "b10"}, "ohms": "1k"},
        ],
    }
    path = tmp_path / "c.json"
    path.write_text(json.dumps(circuit))
    assert main(["check", str(path)]) == EXIT_OK
    assert "WARNING" in capsys.readouterr().out


def test_rules_option_filters(capsys):
    path = str(EXAMPLES / "rail_short.json")
    assert main(["check", path, "--rules", "led-reversed", "--json"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["issues"] == []


def test_unknown_rule_is_rejected(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["check", str(EXAMPLES / "led_ok.json"), "--rules", "no-such-rule"])
    assert exc.value.code == 2
    assert "unknown rule(s): no-such-rule" in capsys.readouterr().err


def test_netlist_text_and_json(capsys):
    path = str(EXAMPLES / "led_ok.json")
    assert main(["netlist", path]) == EXIT_OK
    assert "V1+:" in capsys.readouterr().out
    assert main(["netlist", path, "--json"]) == EXIT_OK
    nets = json.loads(capsys.readouterr().out)["nets"]
    assert "V1.+" in nets["V1+"]


def test_rules_subcommand_lists_all(capsys):
    assert main(["rules"]) == EXIT_OK
    out = capsys.readouterr().out.split()
    assert "short-circuit" in out and len(out) == len(RULES)


def test_missing_file(capsys):
    assert main(["check", "does-not-exist.json"]) == EXIT_INPUT_ERROR
    err = capsys.readouterr().err
    assert err.startswith("error: cannot read") and "Traceback" not in err


def test_invalid_json(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text("{ not json")
    assert main(["check", str(path)]) == EXIT_INPUT_ERROR
    assert "invalid JSON" in capsys.readouterr().err


def test_invalid_circuit(tmp_path, capsys):
    path = tmp_path / "bad.json"
    comps = [
        {"id": "R1", "type": "resistor", "pins": {"1": "a1", "2": "a2"}, "ohms": 220},
        {"id": "R2", "type": "resistor", "pins": {"1": "a1", "2": "a3"}, "ohms": 220},
    ]
    path.write_text(json.dumps({"version": 1, "components": comps}))
    assert main(["netlist", str(path)]) == EXIT_INPUT_ERROR
    err = capsys.readouterr().err
    assert err.startswith("error:") and "a1" in err


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_runs_as_module():
    result = subprocess.run(
        [sys.executable, "-m", "circuit_debugger.cli", "check", str(EXAMPLES / "led_ok.json")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == EXIT_OK
    assert "No problems found." in result.stdout

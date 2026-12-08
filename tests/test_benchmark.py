import copy
import json
import random

from circuit_debugger import benchmark as bm
from circuit_debugger.cli import EXIT_OK, main
from circuit_debugger.io import circuit_from_dict
from circuit_debugger.rules import check

DESIGNS = bm.load_designs("benchmarks/designs")


def test_designs_are_correct():
    assert bm.false_alarms(DESIGNS) == 0


def test_every_mutation_changes_some_design():
    for name, mutate in bm.MUTATIONS.items():
        changed = [mutate(copy.deepcopy(d), random.Random(0)) for d in DESIGNS.values()]
        assert any(m is not None for m in changed), name


def test_reverse_led_swaps_pins():
    m = bm.reverse_led(copy.deepcopy(DESIGNS["led_ok"]), random.Random(0))
    led = next(c for c in m["components"] if c["type"] == "led")
    assert led["pins"] == {"anode": "c15", "cathode": "c14"}
    assert "led-reversed" in {i.rule for i in check(circuit_from_dict(m).build_netlist())}


def test_benchmark_is_deterministic_and_compare_catches_all():
    a = bm.run_benchmark(DESIGNS, per_design=3, seed=1)
    b = bm.run_benchmark(DESIGNS, per_design=3, seed=1)
    assert [vars(x) for x in a] == [vars(x) for x in b]
    assert all(r.caught_by_compare for r in a)
    summary = bm.summarise(a)
    assert summary["all"]["mutants"] == len(a)


def test_simple_led_circuits_catch_everything():
    # The checker should catch every mistake in circuits without chips.
    simple = {k: v for k, v in DESIGNS.items() if not k.startswith("ne555")}
    results = bm.run_benchmark(simple, per_design=5, seed=0)
    assert results and all(r.caught_by_check for r in results)


def test_cli(tmp_path, capsys):
    out = tmp_path / "r.json"
    args = ["benchmark", "benchmarks/designs", "--per-design", "2", "--out", str(out)]
    assert main(args) == EXIT_OK
    assert "false alarms" in capsys.readouterr().out
    assert json.loads(out.read_text())["false_alarms"] == 0

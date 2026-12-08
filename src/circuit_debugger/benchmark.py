"""Bug-detection benchmark: break correct circuits on purpose, count what is caught.

Each *mutation* makes one typical beginner mistake in a correct circuit (an LED turned
around, a leg one column off, a missing wire, ...). Every mutant is then:

* **checked** with the rule checker alone (no design known), and
* **compared** with the original design (``compare``).

A mutant only counts if it really changes the circuit (``compare`` finds a
difference); moving a leg to another hole of the same column, for example, is not a
mistake and is discarded.

Caveat, to report honestly: the mutations are written by the same author as the
rules, so they are biased towards mistakes the rules know about. Real photos of real
mistakes (task 25 with the dataset) are the stronger test.
"""

from __future__ import annotations

import copy
import json
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .breadboard import Breadboard, InvalidHoleError
from .compare import compare
from .io import circuit_from_dict, circuit_to_dict, load_circuit
from .netlist import CircuitError
from .rules import check

CircuitDict = dict
Mutation = Callable[[CircuitDict, random.Random], CircuitDict | None]
MUTATIONS: dict[str, Mutation] = {}


def mutation(name: str):
    def register(fn: Mutation) -> Mutation:
        MUTATIONS[name] = fn
        return fn

    return register


def _of_type(c: CircuitDict, *types: str) -> list[dict]:
    return [x for x in c["components"] if x["type"] in types]


def _used(c: CircuitDict) -> set[str]:
    return {h for x in c["components"] for h in x["pins"].values()}


_TERMINAL = re.compile(r"^([a-j])(\d+)$")
_RAIL = re.compile(r"^([TB])([+-])(\d+)$")


@mutation("led-reversed")
def reverse_led(c, rng):
    leds = _of_type(c, "led")
    if not leds:
        return None
    led = rng.choice(leds)
    led["pins"]["anode"], led["pins"]["cathode"] = led["pins"]["cathode"], led["pins"]["anode"]
    return c


@mutation("resistor-left-out")
def resistor_to_wire(c, rng):
    """The resistor is replaced by a plain wire (a common shortcut that kills LEDs)."""
    res = _of_type(c, "resistor")
    if not res:
        return None
    r = rng.choice(res)
    r["type"] = "wire"
    r.pop("ohms", None)
    return c


@mutation("leg-one-column-off")
def shift_leg(c, rng):
    parts = _of_type(c, "resistor", "led", "capacitor")
    rng.shuffle(parts)
    used = _used(c)
    board = Breadboard(**c.get("board", {}))
    for part in parts:
        pins = list(part["pins"])
        rng.shuffle(pins)
        for pin in pins:
            m = _TERMINAL.match(part["pins"][pin])
            if not m:
                continue
            for step in rng.sample([-1, 1], 2):
                new = f"{m.group(1)}{int(m.group(2)) + step}"
                if 1 <= int(m.group(2)) + step <= board.columns and new not in used:
                    part["pins"][pin] = new
                    return c
    return None


@mutation("wire-missing")
def remove_wire(c, rng):
    wires = _of_type(c, "wire")
    if not wires:
        return None
    c["components"].remove(rng.choice(wires))
    return c


@mutation("wire-on-wrong-rail")
def wrong_rail(c, rng):
    used = _used(c)
    ends = [(w, p) for w in _of_type(c, "wire") for p in w["pins"] if _RAIL.match(w["pins"][p])]
    rng.shuffle(ends)
    for w, p in ends:
        side, pol, n = _RAIL.match(w["pins"][p]).groups()
        new = f"{side}{'-' if pol == '+' else '+'}{n}"
        if new not in used:
            w["pins"][p] = new
            return c
    return None


@mutation("resistor-too-small")
def low_resistance(c, rng):
    res = [r for r in _of_type(c, "resistor") if "ohms" in r]
    if not res:
        return None
    rng.choice(res)["ohms"] = 10
    return c


@mutation("ic-not-across-gap")
def ic_one_side(c, rng):
    """IC pushed up one row so both rows of legs are on the top half."""
    ics = _of_type(c, "ic")
    if not ics:
        return None
    ic = rng.choice(ics)
    up = {"e": "d", "f": "e"}
    new = {}
    for pin, hole in ic["pins"].items():
        m = _TERMINAL.match(hole)
        if not m or m.group(1) not in up:
            return None
        new[pin] = up[m.group(1)] + m.group(2)
    if set(new.values()) & (_used(c) - set(ic["pins"].values())):
        return None
    ic["pins"] = new
    return c


@dataclass
class MutantResult:
    design: str
    mutation: str
    caught_by_check: bool
    caught_by_compare: bool
    rules: list[str] = field(default_factory=list)


def run_benchmark(
    designs: dict[str, CircuitDict], per_design: int = 10, seed: int = 0
) -> list[MutantResult]:
    rng = random.Random(seed)
    results = []
    for dname, design in sorted(designs.items()):
        original = circuit_from_dict(design)
        for mname, mutate in MUTATIONS.items():
            seen: set[str] = set()
            for _ in range(per_design * 5):
                if len(seen) >= per_design:
                    break
                mutant = mutate(copy.deepcopy(design), rng)
                if mutant is None:
                    break
                key = json.dumps(mutant, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    circuit = circuit_from_dict(mutant)
                    issues = check(circuit.build_netlist())
                    diffs = compare(original, circuit)
                except (CircuitError, InvalidHoleError):
                    continue
                if not diffs:  # not actually a different circuit
                    continue
                results.append(
                    MutantResult(
                        dname,
                        mname,
                        caught_by_check=bool(issues),
                        caught_by_compare=True,
                        rules=sorted({i.rule for i in issues}),
                    )
                )
    return results


def summarise(results: list[MutantResult]) -> dict[str, dict]:
    out = {}
    for mname in MUTATIONS:
        rs = [r for r in results if r.mutation == mname]
        if not rs:
            continue
        rules = Counter(rule for r in rs for rule in r.rules)
        out[mname] = {
            "mutants": len(rs),
            "check_rate": sum(r.caught_by_check for r in rs) / len(rs),
            "compare_rate": sum(r.caught_by_compare for r in rs) / len(rs),
            "top_rules": [k for k, _ in rules.most_common(3)],
        }
    total = len(results)
    out["all"] = {
        "mutants": total,
        "check_rate": sum(r.caught_by_check for r in results) / total if total else 0.0,
        "compare_rate": sum(r.caught_by_compare for r in results) / total if total else 0.0,
        "top_rules": [],
    }
    return out


def format_summary(summary: dict[str, dict], false_alarms: int, designs: int) -> str:
    lines = [f"{'mistake':<22}{'mutants':>8}{'check':>8}{'compare':>9}  most common rules"]
    for name, s in summary.items():
        lines.append(
            f"{name:<22}{s['mutants']:>8}{s['check_rate']:>8.0%}{s['compare_rate']:>9.0%}"
            f"  {', '.join(s['top_rules'])}"
        )
    lines.append(f"\nfalse alarms on the {designs} correct designs: {false_alarms}")
    return "\n".join(lines)


def load_designs(directory: str | Path) -> dict[str, CircuitDict]:
    out = {}
    for p in sorted(Path(directory).glob("*.json")):
        out[p.stem] = circuit_to_dict(load_circuit(p))
    if not out:
        raise ValueError(f"{directory}: no design .json files")
    return out


def false_alarms(designs: dict[str, CircuitDict]) -> int:
    return sum(bool(check(circuit_from_dict(d).build_netlist())) for d in designs.values())

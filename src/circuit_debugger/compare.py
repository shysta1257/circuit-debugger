"""Compare a built circuit with the circuit it was meant to be.

The comparison is **electrical, not physical**: two circuits match if the same component
pins are connected together, no matter which breadboard holes or jumper wires were used.
So the expected design can be written once, and any correct build of it passes.

Steps:

1. Match components of the built circuit to the expected ones: same id and kind first,
   then (for photos, where ids are made up) by kind and how many connections agree.
2. Rename every built pin to its expected name, e.g. built ``R7.1`` -> expected ``R1.2``.
   Resistors and other unpolarised two-pin parts may be turned around, so the pin order
   that agrees best is used.
3. Compare the two partitions of pins into nets: an expected net split over several
   built nets is a **missing connection**; a built net joining pins of several expected
   nets is an **unexpected connection**.
"""

from __future__ import annotations

from collections import defaultdict

from .components import IC, Capacitor, Component, PowerSupply, Resistor, Wire, format_ohms
from .netlist import Circuit, Netlist
from .rules import Issue, Severity

PinKey = tuple[str, str]  # (component id, pin)


def _parts(nl: Netlist) -> dict[str, Component]:
    return {c.id: c for c in nl.circuit.components if not isinstance(c, Wire)}


def _symmetric(c: Component) -> bool:
    return isinstance(c, Resistor) or (isinstance(c, Capacitor) and not c.polarised)


def _swapped(c: Component) -> dict[str, str] | None:
    """The other way round for a two-pin part, or None."""
    if len(c.pins) != 2:
        return None
    a, b = sorted(c.pins)
    return {a: b, b: a}


def _compatible(a: Component, e: Component) -> bool:
    """Same kind of part with the same pins. A photo cannot show capacitor polarity,
    so an unpolarised capacitor (pins 1/2) may stand for a polarised one (+/-)."""
    if a.kind != e.kind:
        return False
    return set(a.pins) == set(e.pins) or (a.kind == "capacitor" and len(a.pins) == len(e.pins))


def _pin_maps(c: Component, e: Component | None = None) -> list[dict[str, str]]:
    """Possible maps from ``c``'s pin names to the expected part's pin names."""
    if e is not None and set(e.pins) != set(c.pins):  # e.g. capacitor 1/2 vs +/-
        (a1, a2), (e1, e2) = sorted(c.pins), sorted(e.pins)
        return [{a1: e1, a2: e2}, {a1: e2, a2: e1}]
    same = {p: p for p in c.pins}
    if _symmetric(c):
        return [same, _swapped(c)]
    return [same]


class _Matcher:
    def __init__(self, expected: Netlist, actual: Netlist):
        self.exp, self.act = expected, actual
        self.exp_parts, self.act_parts = _parts(expected), _parts(actual)
        self.comp_map: dict[str, str] = {}  # actual id -> expected id
        self.pin_map: dict[str, dict[str, str]] = {}  # actual id -> {actual pin: expected pin}
        self.reversed: set[str] = set()  # actual ids of polarised parts put in backwards

    def _agreement(self, a: Component, e: Component, pins: dict[str, str]) -> int:
        """How many pins of ``a`` land on a net that agrees with already-matched parts."""
        score = 0
        for ap, ep in pins.items():
            act_net = self.act.net_of(a.id, ap)
            exp_net = self.exp.net_of(e.id, ep)
            for other, opin in self.act.pins_on(act_net):
                if other in self.comp_map and other != a.id:
                    translated = (self.comp_map[other], self.pin_map[other].get(opin, opin))
                    if translated in self.exp.pins_on(exp_net):
                        score += 1
        return score

    def _accept(self, a: Component, e: Component) -> None:
        self.comp_map[a.id] = e.id
        self.pin_map[a.id] = max(_pin_maps(a, e), key=lambda m: self._agreement(a, e, m))

    def run(self) -> None:
        free_exp = dict(self.exp_parts)
        # 1. same id, same kind
        for aid, a in self.act_parts.items():
            e = free_exp.get(aid)
            if e is not None and _compatible(a, e):
                self._accept(a, e)
                del free_exp[aid]
        # 2. remaining: greedy by kind, best agreement first (power supplies first:
        #    they anchor everything else)
        rest = [a for aid, a in self.act_parts.items() if aid not in self.comp_map]
        rest.sort(key=lambda c: (not isinstance(c, PowerSupply), c.id))
        for a in rest:
            options = [e for e in free_exp.values() if _compatible(a, e)]
            if not options:
                continue
            # ties go to the alphabetically first expected id (deterministic)
            options.sort(key=lambda e: e.id)
            best = max(
                options, key=lambda e: max(self._agreement(a, e, m) for m in _pin_maps(a, e))
            )
            self._accept(a, best)
            del free_exp[best.id]
        # Re-pick the pin order of symmetric parts now that every part is matched.
        for aid, eid in self.comp_map.items():
            a, e = self.act_parts[aid], self.exp_parts[eid]
            self.pin_map[aid] = max(_pin_maps(a, e), key=lambda m: self._agreement(a, e, m))
        # A polarised two-pin part (LED, electrolytic capacitor) that fits perfectly
        # only when turned around is reported once as "backwards", not as four wrong
        # connections.
        for aid, eid in self.comp_map.items():
            a, e = self.act_parts[aid], self.exp_parts[eid]
            swap = _swapped(a)
            if swap is None or _symmetric(a) or set(a.pins) != set(e.pins):
                continue
            same = self._agreement(a, e, self.pin_map[aid])
            if self._agreement(a, e, swap) > same and self._fits(a, e, swap):
                self.pin_map[aid] = swap
                self.reversed.add(aid)

    def _fits(self, a: Component, e: Component, pins: dict[str, str]) -> bool:
        """Every pin of ``a`` agrees with at least one matched neighbour, if it has any."""
        for ap, ep in pins.items():
            neighbours = [
                (o, p)
                for o, p in self.act.pins_on(self.act.net_of(a.id, ap))
                if o in self.comp_map and o != a.id
            ]
            if neighbours and not self._agreement(a, e, {ap: ep}):
                return False
        return True


def _value_issue(a: Component, e: Component) -> Issue | None:
    resistors = isinstance(e, Resistor) and isinstance(a, Resistor) and e.ohms and a.ohms
    # 5% = usual resistor tolerance
    if resistors and abs(a.ohms - e.ohms) > 0.05 * e.ohms:
        return Issue(
            "value-mismatch",
            Severity.WARNING,
            f"{e.id} is {format_ohms(a.ohms)}, the design says {format_ohms(e.ohms)}",
            "Check the colour bands. A wrong value usually still lights an LED, but too "
            "small a resistor lets too much current through and too large makes it dim.",
            (e.id,),
        )
    if isinstance(e, IC) and isinstance(a, IC) and e.part and a.part and e.part != a.part:
        return Issue(
            "value-mismatch",
            Severity.ERROR,
            f"{e.id} is a {a.part}, the design needs a {e.part}",
            "A different chip has different pin functions; swap in the right part.",
            (e.id,),
        )
    return None


def compare(expected: Circuit, actual: Circuit) -> list[Issue]:
    """Differences between a built circuit and its expected design (errors first)."""
    exp_nl, act_nl = expected.build_netlist(), actual.build_netlist()
    m = _Matcher(exp_nl, act_nl)
    m.run()
    issues: list[Issue] = []

    matched_exp = set(m.comp_map.values())
    for eid, e in m.exp_parts.items():
        if eid not in matched_exp:
            issues.append(
                Issue(
                    "missing-component",
                    Severity.ERROR,
                    f"{e.describe()} from the design is not on the board",
                    "The design has a part that the built circuit does not. Add it, or check "
                    "whether a part of the same kind was left out.",
                    (eid,),
                )
            )
    for aid, a in m.act_parts.items():
        if aid not in m.comp_map:
            issues.append(
                Issue(
                    "extra-component",
                    Severity.WARNING,
                    f"{a.describe()} is on the board but not in the design",
                    "This part is not part of the design. Remove it unless you added it on "
                    "purpose.",
                    (aid,),
                    tuple(a.pins.values()),
                )
            )
    for aid in sorted(m.reversed):
        e = m.exp_parts[m.comp_map[aid]]
        issues.append(
            Issue(
                "reversed-component",
                Severity.ERROR,
                f"{e.describe()} is in backwards compared with the design",
                "The part is in the right place but turned around. LEDs and electrolytic "
                "capacitors only work one way: swap its two legs.",
                (e.id,),
                tuple(m.act_parts[aid].pins.values()),
            )
        )
    for aid, eid in m.comp_map.items():
        if issue := _value_issue(m.act_parts[aid], m.exp_parts[eid]):
            issues.append(issue)

    # Translate built pins into expected names, then compare net partitions.
    exp_net_of: dict[PinKey, str] = {}
    act_net_of: dict[PinKey, str] = {}
    hole_of: dict[PinKey, str] = {}
    for aid, eid in m.comp_map.items():
        a = m.act_parts[aid]
        for ap, ep in m.pin_map[aid].items():
            key = (eid, ep)
            exp_net_of[key] = exp_nl.net_of(eid, ep)
            act_net_of[key] = act_nl.net_of(aid, ap)
            hole_of[key] = a.pins[ap]

    def name(key: PinKey) -> str:
        return f"{key[0]}.{key[1]}"

    def groups(net_of: dict[PinKey, str]) -> dict[str, list[PinKey]]:
        out: dict[str, list[PinKey]] = defaultdict(list)
        for key, net in sorted(net_of.items()):
            out[net].append(key)
        return out

    for exp_net, keys in groups(exp_net_of).items():
        parts = groups({k: act_net_of[k] for k in keys})
        if len(parts) > 1:
            pieces = " | ".join(", ".join(name(k) for k in ks) for ks in parts.values())
            issues.append(
                Issue(
                    "missing-connection",
                    Severity.ERROR,
                    f"these should be connected ({exp_nl.label(exp_net)}): {pieces}",
                    "In the design these pins share one net, but on the board they are in "
                    "separate groups (split by '|'). A wire is missing or a leg is in the "
                    "wrong column.",
                    tuple(sorted({k[0] for k in keys})),
                    tuple(hole_of[k] for k in keys),
                )
            )
    for _act_net, keys in groups(act_net_of).items():
        parts = groups({k: exp_net_of[k] for k in keys})
        if len(parts) > 1:
            pieces = " | ".join(", ".join(name(k) for k in ks) for ks in parts.values())
            issues.append(
                Issue(
                    "unexpected-connection",
                    Severity.ERROR,
                    f"these should not be connected: {pieces}",
                    "On the board these pins are joined, but in the design they belong to "
                    "different nets (split by '|'). Look for a leg or wire one hole off, or "
                    "a wire that is not in the design.",
                    tuple(sorted({k[0] for k in keys})),
                    tuple(hole_of[k] for k in keys),
                )
            )
    return sorted(issues, key=lambda i: (i.severity != Severity.ERROR, i.rule, i.message))

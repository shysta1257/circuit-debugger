"""Rule checks that find common breadboard wiring mistakes.

Each rule is a function ``(netlist) -> list[Issue]`` registered with ``@rule``. Rules
work on the netlist graph, so they don't care how the circuit was entered: typed in as
JSON or reconstructed from a photo.

Several rules ask "can current flow from A to B?". That is answered by a breadth-first
search over the bipartite net/component graph, only allowed to pass *through* certain
kinds of components (for example: LEDs only, or anything that conducts DC).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum

from .breadboard import TOP_ROWS
from .components import IC, LED, Component, PowerSupply, Resistor, Wire, format_ohms
from .netlist import Netlist, net_node


class Severity(str, Enum):
    ERROR = "error"  # circuit will not work, or may be damaged
    WARNING = "warning"  # probably a mistake


@dataclass(frozen=True)
class Issue:
    rule: str
    severity: Severity
    message: str  # one line: what is wrong
    explanation: str  # plain English: why it matters and how to fix it
    components: tuple[str, ...] = ()
    holes: tuple[str, ...] = field(default=())

    def __str__(self) -> str:
        return f"[{self.severity.value}] {self.message}"


RuleFn = Callable[[Netlist], list[Issue]]
RULES: dict[str, RuleFn] = {}


def rule(name: str) -> Callable[[RuleFn], RuleFn]:
    def register(fn: RuleFn) -> RuleFn:
        RULES[name] = fn
        return fn

    return register


def check(netlist: Netlist, only: Iterable[str] | None = None) -> list[Issue]:
    """Run all (or selected) rules; errors first, then warnings."""
    names = list(only) if only is not None else list(RULES)
    issues = [issue for name in names for issue in RULES[name](netlist)]
    return sorted(issues, key=lambda i: (i.severity != Severity.ERROR, i.rule))


# --- helpers ---------------------------------------------------------------------


def _supply_terminals(nl: Netlist) -> dict[str, list[tuple[str, str]]]:
    """net -> [(supply id, '+'/'-'), ...]"""
    out: dict[str, list[tuple[str, str]]] = {}
    for comp in nl.circuit.components:
        if isinstance(comp, PowerSupply):
            for pin in ("+", "-"):
                out.setdefault(nl.net_of(comp.id, pin), []).append((comp.id, pin))
    return out


def _polarity_nets(nl: Netlist, polarity: str) -> set[str]:
    return {
        net for net, terms in _supply_terminals(nl).items() if any(p == polarity for _, p in terms)
    }


def _reachable(
    nl: Netlist, start_net: str, through: Callable[[Component], bool], exclude: str
) -> set[str]:
    """Nets reachable from ``start_net`` passing only through components accepted by
    ``through`` (and never through the component ``exclude``)."""
    seen = {start_net}
    queue = deque([start_net])
    while queue:
        net = queue.popleft()
        for comp_key in nl.graph.neighbors(net_node(net)):
            comp: Component = nl.graph.nodes[comp_key]["component"]
            if comp.id == exclude or not through(comp):
                continue
            for nxt in nl.graph.neighbors(comp_key):
                nxt_net = nxt[1]
                if nxt_net not in seen:
                    seen.add(nxt_net)
                    queue.append(nxt_net)
    return seen


def _flow(nl: Netlist, start_net: str, forward: bool, exclude: str) -> set[str]:
    """Nets current can flow to (``forward``) or come from (backward) starting at
    ``start_net``. Resistors conduct both ways; LEDs only from anode to cathode.
    The search stops at supply terminals: a path ends when it reaches + or -."""
    supplies = nl.supply_nets()
    seen = {start_net}
    queue = deque([start_net])
    while queue:
        net = queue.popleft()
        if net in supplies:
            continue
        for comp_key in nl.graph.neighbors(net_node(net)):
            comp: Component = nl.graph.nodes[comp_key]["component"]
            if comp.id == exclude:
                continue
            if isinstance(comp, Resistor):
                exits = [p for p in comp.pins if nl.net_of(comp.id, p) != net]
            elif isinstance(comp, LED):
                entry, exit_ = ("anode", "cathode") if forward else ("cathode", "anode")
                exits = [exit_] if nl.net_of(comp.id, entry) == net else []
            else:
                continue
            for pin in exits:
                nxt = nl.net_of(comp.id, pin)
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
    return seen


def _conducts_dc(comp: Component) -> bool:
    return isinstance(comp, Resistor | LED)


def _only_leds(comp: Component) -> bool:
    return isinstance(comp, LED)


# --- rules -----------------------------------------------------------------------


@rule("short-circuit")
def short_circuit(nl: Netlist) -> list[Issue]:
    issues = []
    for net, terms in _supply_terminals(nl).items():
        plus = [s for s, p in terms if p == "+"]
        minus = [s for s, p in terms if p == "-"]
        if plus and minus:
            ids = tuple(sorted(set(plus + minus)))
            wires = tuple(
                cid for cid, _ in nl.pins_on(net) if isinstance(nl.circuit.component(cid), Wire)
            )
            issues.append(
                Issue(
                    rule="short-circuit",
                    severity=Severity.ERROR,
                    message=f"Short circuit: {', '.join(p + '+' for p in plus)} is connected "
                    f"directly to {', '.join(m + '-' for m in minus)}",
                    explanation=(
                        "The positive and negative sides of the supply are joined with nothing "
                        "in between, so a very large current flows. This can drain or damage the "
                        "battery, overheat wires and reset the circuit. Check the wires on the "
                        "power rails; a common cause is a wire placed one hole off, landing on "
                        "the wrong rail."
                    ),
                    components=ids + tuple(sorted(set(wires))),
                )
            )
    return issues


@rule("led-no-resistor")
def led_without_resistor(nl: Netlist) -> list[Issue]:
    plus, minus = _polarity_nets(nl, "+"), _polarity_nets(nl, "-")
    issues = []
    for led in (c for c in nl.circuit.components if isinstance(c, LED)):
        anode, cathode = nl.net_of(led.id, "anode"), nl.net_of(led.id, "cathode")
        # Follow the current path from each side through other LEDs only. If both ends
        # reach the supply without meeting a resistor, nothing limits the current.
        if _reachable(nl, anode, _only_leds, led.id) & plus and (
            _reachable(nl, cathode, _only_leds, led.id) & minus
        ):
            issues.append(
                Issue(
                    rule="led-no-resistor",
                    severity=Severity.ERROR,
                    message=f"{led.describe()} has no current-limiting resistor",
                    explanation=(
                        "An LED does not limit its own current: connected straight across the "
                        "supply it draws far more than its ~20 mA rating and burns out within "
                        "seconds. Put a resistor in series (e.g. 220-330 Ω for a 5 V supply) "
                        "between the LED and either rail."
                    ),
                    components=(led.id,),
                    holes=tuple(led.pins.values()),
                )
            )
    return issues


@rule("led-reversed")
def led_reversed(nl: Netlist) -> list[Issue]:
    plus, minus = _polarity_nets(nl, "+"), _polarity_nets(nl, "-")
    issues = []
    for led in (c for c in nl.circuit.components if isinstance(c, LED)):
        # Direction matters: other LEDs only conduct one way, so a path that goes
        # "backwards" through another LED does not count.
        anode, cathode = nl.net_of(led.id, "anode"), nl.net_of(led.id, "cathode")
        powered_backwards = plus & _flow(nl, cathode, False, led.id) and minus & _flow(
            nl, anode, True, led.id
        )
        powered_forwards = plus & _flow(nl, anode, False, led.id) and minus & _flow(
            nl, cathode, True, led.id
        )
        if powered_backwards and not powered_forwards:
            issues.append(
                Issue(
                    rule="led-reversed",
                    severity=Severity.ERROR,
                    message=f"{led.describe()} is in backwards",
                    explanation=(
                        "Current only flows through an LED from the anode (longer leg) to the "
                        "cathode (shorter leg, flat edge on the rim). Here the cathode faces "
                        "the positive side, so the LED stays dark. Turn it around."
                    ),
                    components=(led.id,),
                    holes=tuple(led.pins.values()),
                )
            )
    return issues


@rule("led-no-path")
def led_no_path(nl: Netlist) -> list[Issue]:
    """An LED whose circuit touches the supply but offers no + -> LED -> - path, e.g.
    both ends wired to the same rail. Skipped if a chip is involved (it may drive it)."""
    plus, minus = _polarity_nets(nl, "+"), _polarity_nets(nl, "-")
    supply = plus | minus
    issues = []
    for led in (c for c in nl.circuit.components if isinstance(c, LED)):
        anode, cathode = nl.net_of(led.id, "anode"), nl.net_of(led.id, "cathode")
        if nl.degree(anode) < 2 and anode not in supply:
            continue  # floating leg: floating-pin reports it
        if nl.degree(cathode) < 2 and cathode not in supply:
            continue
        up, down = _flow(nl, anode, False, led.id), _flow(nl, cathode, True, led.id)
        if plus & up and minus & down:
            continue  # lights normally
        if plus & _flow(nl, cathode, False, led.id) and minus & _flow(nl, anode, True, led.id):
            continue  # reversed: led-reversed reports it
        near = _reachable(nl, anode, _conducts_dc, led.id) | _reachable(
            nl, cathode, _conducts_dc, led.id
        )
        if not near & supply:
            continue  # not connected to the supply at all
        if any(isinstance(c, IC) for n in near for c in nl.components_on(n)):
            continue  # a chip may switch it; not modelled
        touched = sorted({nl.label(n) for n in near & supply})
        issues.append(
            Issue(
                rule="led-no-path",
                severity=Severity.ERROR,
                message=f"{led.describe()} has no path from + to - and will not light",
                explanation=(
                    f"Its circuit only reaches {', '.join(touched)}, so there is no voltage "
                    "across it. Usually a wire is on the wrong rail (+ instead of -, or the "
                    "other way round). One side of the LED must lead to +, the other to -."
                ),
                components=(led.id,),
                holes=tuple(led.pins.values()),
            )
        )
    return issues


@rule("shorted-component")
def shorted_component(nl: Netlist) -> list[Issue]:
    issues = []
    for comp in nl.circuit.components:
        if isinstance(comp, Wire | IC | PowerSupply) or len(comp.pins) != 2:
            continue
        nets = {nl.net_of(comp.id, p) for p in comp.pins}
        if len(nets) == 1:
            issues.append(
                Issue(
                    rule="shorted-component",
                    severity=Severity.WARNING,
                    message=f"Both legs of {comp.describe()} are on the same connection",
                    explanation=(
                        "Both legs are in holes that are already connected (the same 5-hole "
                        "column, the same rail, or joined by a wire), so current goes around "
                        "the part instead of through it and it does nothing. Move one leg to "
                        "a different column."
                    ),
                    components=(comp.id,),
                    holes=tuple(comp.pins.values()),
                )
            )
    return issues


@rule("floating-pin")
def floating_pin(nl: Netlist) -> list[Issue]:
    supply_nets = set(_supply_terminals(nl))
    issues = []
    for comp in nl.circuit.components:
        if isinstance(comp, Wire | PowerSupply):
            continue
        for pin, hole in comp.pins.items():
            net = nl.net_of(comp.id, pin)
            if isinstance(comp, IC) and pin not in comp.pin_roles:
                continue  # unused IC pins are often fine; only check named ones
            if net in supply_nets or nl.degree(net) > 1:
                continue
            issues.append(
                Issue(
                    rule="floating-pin",
                    severity=Severity.WARNING,
                    message=f"Pin {pin} of {comp.describe()} (hole {hole}) is not connected "
                    "to anything",
                    explanation=(
                        "Nothing else is plugged into this column or joined to it by a wire, "
                        "so no current can flow through this part. Check for a missing wire "
                        "or a leg placed one column off."
                    ),
                    components=(comp.id,),
                    holes=(hole,),
                )
            )
    return issues


@rule("ic-not-straddling")
def ic_not_straddling(nl: Netlist) -> list[Issue]:
    board = nl.circuit.board
    issues = []
    for ic in (c for c in nl.circuit.components if isinstance(c, IC)):
        holes = ic.holes(board)
        half = ic.pin_count // 2
        first = {holes[str(i)].row in TOP_ROWS for i in range(1, half + 1)}
        second = {holes[str(i)].row in TOP_ROWS for i in range(half + 1, ic.pin_count + 1)}
        if any(h.kind != "terminal" for h in holes.values()) or not (
            len(first) == len(second) == 1 and first != second
        ):
            issues.append(
                Issue(
                    rule="ic-not-straddling",
                    severity=Severity.ERROR,
                    message=f"{ic.describe()} does not straddle the centre gap",
                    explanation=(
                        "A chip must sit across the gap in the middle of the breadboard, one "
                        "row of legs on each side. Otherwise opposite pins land in the same "
                        "5-hole column and are shorted together."
                    ),
                    components=(ic.id,),
                    holes=tuple(ic.pins.values()),
                )
            )
    return issues


@rule("ic-power")
def ic_power(nl: Netlist) -> list[Issue]:
    plus, minus = _polarity_nets(nl, "+"), _polarity_nets(nl, "-")
    wanted = {"vcc": (plus, "+"), "gnd": (minus, "-")}
    issues = []
    for ic in (c for c in nl.circuit.components if isinstance(c, IC)):
        for pin, role in ic.pin_roles.items():
            if role not in wanted:
                continue
            nets, sign = wanted[role]
            if nl.net_of(ic.id, pin) not in nets:
                issues.append(
                    Issue(
                        rule="ic-power",
                        severity=Severity.ERROR,
                        message=f"{role.upper()} pin {pin} of {ic.describe()} is not connected "
                        f"to the {sign} supply",
                        explanation=(
                            "A chip does nothing until both its power pins are wired: VCC to "
                            "the positive rail and GND to the negative rail. Check the "
                            "datasheet for which pins those are and add the missing wire."
                        ),
                        components=(ic.id,),
                        holes=(ic.pins[pin],),
                    )
                )
    return issues


# --- electrical check: LED current -------------------------------------------------

#: Typical forward voltage by LED colour (volts). Blue/white are InGaN, ~3 V.
LED_FORWARD_VOLTS = {
    "red": 2.0,
    "orange": 2.0,
    "yellow": 2.1,
    "green": 2.2,
    "blue": 3.0,
    "white": 3.0,
    "uv": 3.3,
}
LED_MAX_MA = 25.0  # most 5 mm LEDs are rated 20 mA continuous; a bit of margin
LED_MIN_MA = 1.0  # below this a standard LED is hard to see


def _series_walk(nl: Netlist, net: str, came_from: str, enter_led_at: str):
    """Follow a simple series path (every net in between has exactly two pins) until a
    supply terminal. Returns (supply net, [parts]) or None if the path branches, hits
    another kind of part, or goes through an LED the wrong way."""
    supplies = nl.supply_nets()
    parts: list[Component] = []
    seen = {came_from}
    while net not in supplies:
        nxt = [
            (cid, pin)
            for cid, pin in nl.pins_on(net)
            if cid not in seen and not isinstance(nl.circuit.component(cid), Wire)
        ]
        if len(nxt) != 1:
            return None
        cid, pin = nxt[0]
        comp = nl.circuit.component(cid)
        if isinstance(comp, LED):
            if pin != enter_led_at:
                return None
        elif not isinstance(comp, Resistor):
            return None
        (other,) = [p for p in comp.pins if p != pin]
        parts.append(comp)
        seen.add(cid)
        net = nl.net_of(cid, other)
    return net, parts


@rule("led-current")
def led_current(nl: Netlist) -> list[Issue]:
    """Ohm's law on simple series strings: I = (V - sum of LED forward voltages) / R."""
    supplies = nl.supply_nets()
    done: set[str] = set()
    issues = []
    for led in (c for c in nl.circuit.components if isinstance(c, LED)):
        if led.id in done:
            continue
        up = _series_walk(nl, nl.net_of(led.id, "anode"), led.id, "cathode")
        down = _series_walk(nl, nl.net_of(led.id, "cathode"), led.id, "anode")
        if up is None or down is None:
            continue
        (top, up_parts), (bottom, down_parts) = up, down
        (s1, p1), (s2, p2) = supplies[top], supplies[bottom]
        if s1 != s2 or (p1, p2) != ("+", "-"):
            continue
        chain = [led, *up_parts, *down_parts]
        leds = [c for c in chain if isinstance(c, LED)]
        resistors = [c for c in chain if isinstance(c, Resistor)]
        done.update(c.id for c in leds)
        ohms = sum(r.ohms for r in resistors)
        if not resistors or ohms <= 0:
            continue  # no resistor: led-no-resistor; unknown value (e.g. from a photo): skip
        volts = nl.circuit.component(s1).volts
        vf = sum(LED_FORWARD_VOLTS.get(x.color.lower(), 2.0) for x in leds)
        names = ", ".join(x.id for x in leds)
        r_names = " + ".join(f"{r.id} {format_ohms(r.ohms)}" for r in resistors)
        holes = tuple(h for c in chain for h in c.pins.values())
        ids = tuple(c.id for c in chain)
        if volts <= vf:
            issues.append(
                Issue(
                    "led-current",
                    Severity.WARNING,
                    f"{volts:g} V is not enough to light {names} (needs about {vf:g} V)",
                    "Each LED drops roughly 2 V (red) to 3 V (blue/white). LEDs in series add "
                    "up, so the supply must be higher than their total. Use fewer LEDs in "
                    "series or a higher supply voltage.",
                    ids,
                    holes,
                )
            )
            continue
        ma = (volts - vf) / ohms * 1000
        calc = f"({volts:g} V - {vf:g} V) / {format_ohms(ohms)} = {ma:.1f} mA"
        if ma > LED_MAX_MA:
            good = (volts - vf) / 0.015
            issues.append(
                Issue(
                    "led-current",
                    Severity.ERROR,
                    f"{names} gets about {ma:.0f} mA, more than the ~20 mA it is rated for",
                    f"Ohm's law: {calc} through {r_names}. That shortens the LED's life or "
                    f"burns it out. Use a larger resistor, about {format_ohms(good)} for "
                    "15 mA.",
                    ids,
                    holes,
                )
            )
        elif ma < LED_MIN_MA:
            issues.append(
                Issue(
                    "led-current",
                    Severity.WARNING,
                    f"{names} gets only {ma:.2f} mA and will be very dim",
                    f"Ohm's law: {calc} through {r_names}. Standard LEDs need a few mA to be "
                    "clearly visible; use a smaller resistor (220-470 Ω at 5 V).",
                    ids,
                    holes,
                )
            )
    return issues

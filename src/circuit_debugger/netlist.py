"""Turn components placed on a breadboard into a netlist.

A **net** is a set of points that are at the same electrical potential. Building nets
takes two steps:

1. Every hole already belongs to a breadboard *node* (a 5-hole column group or a rail).
2. Jumper wires have (ideally) zero resistance, so the nodes at both ends of a wire are
   merged into one net. This is done with a union-find structure.

Every other component (resistor, LED, IC, ...) becomes part of a **bipartite graph**:
one set of graph nodes are nets, the other set are components, and an edge
``component -- net`` labelled with a pin name means "this pin is connected to this net".
A bipartite graph is used rather than "component = edge between two nets" because ICs
have many pins, and because it makes questions like "what is on this net?" or "is
there a path from + to - through this LED?" simple graph queries.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import networkx as nx
from networkx.utils import UnionFind

from .breadboard import Breadboard
from .components import Component, PowerSupply, Wire


class CircuitError(ValueError):
    """Raised when a circuit description is physically impossible."""


@dataclass
class Circuit:
    """A breadboard plus the components placed on it."""

    components: list[Component] = field(default_factory=list)
    board: Breadboard = field(default_factory=Breadboard)

    def add(self, *components: Component) -> Circuit:
        self.components.extend(components)
        return self

    def component(self, component_id: str) -> Component:
        for c in self.components:
            if c.id == component_id:
                return c
        raise KeyError(component_id)

    def build_netlist(self) -> Netlist:
        return Netlist.build(self)


def net_node(net: str) -> tuple[str, str]:
    """Graph node key for a net."""
    return ("net", net)


def component_node(component_id: str) -> tuple[str, str]:
    """Graph node key for a component."""
    return ("component", component_id)


@dataclass
class Netlist:
    circuit: Circuit
    #: net id -> breadboard nodes merged into that net
    nets: dict[str, frozenset[str]]
    #: (component id, pin name) -> net id
    pin_nets: dict[tuple[str, str], str]
    #: bipartite graph of nets and (non-wire) components
    graph: nx.MultiGraph

    @classmethod
    def build(cls, circuit: Circuit) -> Netlist:
        board = circuit.board
        _check_unique_ids(circuit.components)
        pin_nodes = _place_pins(circuit)

        # 1) Merge breadboard nodes joined by wires.
        uf = UnionFind()
        for (_cid, _pin), node in pin_nodes.items():
            uf[node]  # make sure every used node exists in the structure
        for comp in circuit.components:
            if isinstance(comp, Wire):
                uf.union(*(board.node_of(h) for h in comp.pins.values()))

        # 2) Give each group a stable, readable id.
        groups = sorted((sorted(group) for group in uf.to_sets()), key=lambda g: g[0])
        node_to_net: dict[str, str] = {}
        nets: dict[str, frozenset[str]] = {}
        for i, group in enumerate(groups, start=1):
            net_id = f"N{i}"
            nets[net_id] = frozenset(group)
            for node in group:
                node_to_net[node] = net_id

        pin_nets = {key: node_to_net[node] for key, node in pin_nodes.items()}

        # 3) Bipartite graph: nets <-> components (wires are already folded into nets).
        graph = nx.MultiGraph()
        for net_id, nodes in nets.items():
            graph.add_node(net_node(net_id), kind="net", board_nodes=nodes)
        for comp in circuit.components:
            if isinstance(comp, Wire):
                continue
            graph.add_node(component_node(comp.id), kind="component", component=comp)
            for pin in comp.pins:
                graph.add_edge(component_node(comp.id), net_node(pin_nets[(comp.id, pin)]), pin=pin)

        return cls(circuit=circuit, nets=nets, pin_nets=pin_nets, graph=graph)

    # --- queries -----------------------------------------------------------------

    def net_of(self, component_id: str, pin: str) -> str:
        """Net that a component's pin is connected to."""
        return self.pin_nets[(component_id, pin)]

    def pins_on(self, net: str) -> list[tuple[str, str]]:
        """All (component id, pin) pairs on a net, including wire ends."""
        return sorted(key for key, n in self.pin_nets.items() if n == net)

    def components_on(self, net: str) -> list[Component]:
        """Non-wire components with at least one pin on a net."""
        ids = {cid for cid, _ in self.pins_on(net)}
        return [c for c in self.circuit.components if c.id in ids and not isinstance(c, Wire)]

    def degree(self, net: str) -> int:
        """Number of non-wire component pins on a net."""
        return self.graph.degree(net_node(net))

    def supply_nets(self) -> dict[str, tuple[str, str]]:
        """Map net id -> (supply id, ``"+"`` or ``"-"``) for every power supply terminal."""
        out: dict[str, tuple[str, str]] = {}
        for comp in self.circuit.components:
            if isinstance(comp, PowerSupply):
                for pin in ("+", "-"):
                    out[self.net_of(comp.id, pin)] = (comp.id, pin)
        return out

    def label(self, net: str) -> str:
        """Readable net name: ``V1+``/``V1-`` for supply nets, else the net id."""
        if net in (supplies := self.supply_nets()):
            supply, pin = supplies[net]
            return f"{supply}{pin}"
        return net

    def describe(self) -> str:
        """Multi-line text dump, handy for debugging and the CLI."""
        lines = []
        for net in self.nets:
            pins = ", ".join(f"{cid}.{pin}" for cid, pin in self.pins_on(net))
            lines.append(f"{self.label(net)}: {pins}")
        return "\n".join(lines)


def _check_unique_ids(components: list[Component]) -> None:
    seen: set[str] = set()
    for c in components:
        if c.id in seen:
            raise CircuitError(f"duplicate component id {c.id!r}")
        seen.add(c.id)


def _place_pins(circuit: Circuit) -> dict[tuple[str, str], str]:
    """Validate holes, make sure no two pins share a hole, return pin -> board node."""
    occupied: dict[str, tuple[str, str]] = {}
    pin_nodes: dict[tuple[str, str], str] = {}
    for comp in circuit.components:
        for pin, hole in comp.holes(circuit.board).items():
            if hole.name in occupied:
                other_id, other_pin = occupied[hole.name]
                raise CircuitError(
                    f"hole {hole.name} is used by both {other_id}.{other_pin} and {comp.id}.{pin}"
                )
            occupied[hole.name] = (comp.id, pin)
            pin_nodes[(comp.id, pin)] = circuit.board.node_of(hole)
    return pin_nodes


def nets_by_component(netlist: Netlist) -> dict[str, dict[str, str]]:
    """component id -> {pin -> net}. Convenient for printing and for the rule checks."""
    out: dict[str, dict[str, str]] = defaultdict(dict)
    for (cid, pin), net in netlist.pin_nets.items():
        out[cid][pin] = net
    return dict(out)

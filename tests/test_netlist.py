import networkx as nx
import pytest

from circuit_debugger.breadboard import Breadboard
from circuit_debugger.components import IC, LED, PowerSupply, Resistor, Wire
from circuit_debugger.netlist import (
    Circuit,
    CircuitError,
    component_node,
    net_node,
    nets_by_component,
)


def led_circuit() -> Circuit:
    """5 V -> 220 Ω -> red LED -> GND, the classic first breadboard circuit."""
    return Circuit().add(
        PowerSupply("V1", {"+": "T+1", "-": "T-1"}, volts=5),
        Wire("W1", {"1": "T+5", "2": "a10"}),
        Resistor("R1", {"1": "b10", "2": "b14"}, ohms=220),
        LED("D1", {"anode": "c14", "cathode": "c15"}),
        Wire("W2", {"1": "a15", "2": "T-6"}),
    )


def test_wire_merges_rail_and_column():
    nl = led_circuit().build_netlist()
    assert nl.net_of("V1", "+") == nl.net_of("R1", "1")
    assert nl.net_of("V1", "-") == nl.net_of("D1", "cathode")


def test_series_components_share_middle_net():
    nl = led_circuit().build_netlist()
    assert nl.net_of("R1", "2") == nl.net_of("D1", "anode")
    assert nl.net_of("R1", "1") != nl.net_of("R1", "2")


def test_net_count():
    # V+ , R1-D1 junction, GND
    assert len(led_circuit().build_netlist().nets) == 3


def test_supply_labels():
    nl = led_circuit().build_netlist()
    assert nl.label(nl.net_of("R1", "1")) == "V1+"
    assert nl.label(nl.net_of("D1", "cathode")) == "V1-"


def test_components_on_net_excludes_wires():
    nl = led_circuit().build_netlist()
    on_plus = {c.id for c in nl.components_on(nl.net_of("V1", "+"))}
    assert on_plus == {"V1", "R1"}


def test_degree_counts_component_pins():
    nl = led_circuit().build_netlist()
    assert nl.degree(nl.net_of("R1", "2")) == 2  # R1.2 and D1.anode


def test_graph_is_bipartite_and_has_path_through_circuit():
    nl = led_circuit().build_netlist()
    g = nl.graph
    assert nx.is_bipartite(g)
    assert component_node("W1") not in g
    path = nx.shortest_path(g, net_node(nl.net_of("V1", "+")), net_node(nl.net_of("V1", "-")))
    assert component_node("R1") in path or component_node("V1") in path


def test_wires_chain_across_several_nodes():
    c = Circuit().add(
        Wire("W1", {"1": "a1", "2": "a2"}),
        Wire("W2", {"1": "b2", "2": "a3"}),
        Resistor("R1", {"1": "b1", "2": "b20"}, ohms=1000),
        Resistor("R2", {"1": "b3", "2": "b21"}, ohms=1000),
    )
    nl = c.build_netlist()
    assert nl.net_of("R1", "1") == nl.net_of("R2", "1")


def test_split_rails_respected():
    c = Circuit(board=Breadboard(split_rails=True)).add(
        Resistor("R1", {"1": "T+1", "2": "a1"}, ohms=100),
        Resistor("R2", {"1": "T+50", "2": "a2"}, ohms=100),
    )
    nl = c.build_netlist()
    assert nl.net_of("R1", "1") != nl.net_of("R2", "1")


def test_ic_pins_on_separate_nets():
    pins = {
        str(i): h for i, h in enumerate(["e10", "e11", "e12", "e13", "f13", "f12", "f11", "f10"], 1)
    }
    nl = Circuit().add(IC("U1", pins, part="NE555")).build_netlist()
    assert len({nl.net_of("U1", str(i)) for i in range(1, 9)}) == 8
    assert nl.graph.degree(component_node("U1")) == 8


def test_two_pins_in_one_hole_rejected():
    c = Circuit().add(
        Resistor("R1", {"1": "a1", "2": "a5"}, ohms=1),
        Resistor("R2", {"1": "a5", "2": "a9"}, ohms=1),
    )
    with pytest.raises(CircuitError, match="a5"):
        c.build_netlist()


def test_duplicate_ids_rejected():
    c = Circuit().add(
        Wire("W1", {"1": "a1", "2": "a2"}),
        Wire("W1", {"1": "a3", "2": "a4"}),
    )
    with pytest.raises(CircuitError, match="duplicate"):
        c.build_netlist()


def test_nets_are_deterministic():
    a = led_circuit().build_netlist()
    b = led_circuit().build_netlist()
    assert a.pin_nets == b.pin_nets


def test_nets_by_component_and_describe():
    nl = led_circuit().build_netlist()
    assert set(nets_by_component(nl)["D1"]) == {"anode", "cathode"}
    text = nl.describe()
    assert "V1+:" in text and "D1.cathode" in text

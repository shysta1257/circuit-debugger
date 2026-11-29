# Circuit Debugger

[![CI](https://github.com/shysta1257/circuit-debugger/actions/workflows/ci.yml/badge.svg)](https://github.com/shysta1257/circuit-debugger/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/tests-110%20passing-brightgreen)
![Stage](https://img.shields.io/badge/stage-rule%20checker%20working-blue)

When a breadboard project doesn't work, it's often a wrong connection that's really hard to spot by eye.
**Circuit Debugger** takes a photo of a breadboard circuit, works out what's on the board, rebuilds the
connections, and explains in plain English what's likely wrong.

**Current state:** the connection model and rule checker are complete and tested. A circuit can be
described in JSON and checked for 7 common wiring mistakes. The photo (computer vision) side is next.

## How it works

```mermaid
flowchart LR
    A[Photo] --> B[Board detection &<br/>perspective correction]
    B --> C[Component detection<br/>YOLO]
    C --> D[Pin → hole mapping]
    D --> E[Netlist<br/>graph of connections]
    E --> F[Rule checks]
    F --> G[Plain-English report<br/>+ annotated image]

    style E fill:#d4f4dd,stroke:#2e7d32
    style F fill:#d4f4dd,stroke:#2e7d32
    style G fill:#d4f4dd,stroke:#2e7d32
```

<sub>Green = implemented. The vision stages produce the same JSON format the checker already reads.</sub>

| Stage | What it does | Tools | Status |
|---|---|---|---|
| Board detection | Finds the breadboard and warps it to a top-down view | OpenCV | planned |
| Component detection | Locates resistors, LEDs, wires, ICs, power | Ultralytics YOLO | planned |
| Pin mapping | Assigns each component leg to a breadboard hole | OpenCV, NumPy | planned |
| Netlist | Models which holes are electrically connected | NetworkX | ✅ done |
| Rule checks | Flags shorts, LEDs without resistors, reversed polarity, ... | Python | ✅ done |

### The connection model

- **Breadboard:** each numbered column is split by the centre gap into two groups of five
  connected holes (`a`–`e` and `f`–`j`); power rails (`T+`, `T-`, `B+`, `B-`) run the full
  length, with optional split rails.
- **Netlist:** jumper wires merge the groups they join into one *net* (union-find). Nets and
  components then form a **bipartite graph** (NetworkX) where each edge is "this pin is on this
  net". This handles multi-pin ICs naturally and turns circuit questions into graph queries.
- **Rules:** "can current flow from + to − through this LED?" is answered with a breadth-first
  search over the graph, restricted to the kinds of parts current may pass through.

### Checks

| Rule | Severity | Catches |
|---|---|---|
| `short-circuit` | error | Supply + connected directly to − |
| `led-no-resistor` | error | LED (or LED chain) with nothing limiting its current |
| `led-reversed` | error | LED with its cathode facing the positive side |
| `ic-not-straddling` | error | Chip not placed across the centre gap |
| `ic-power` | error | Chip's VCC/GND pins not wired to the supply |
| `shorted-component` | warning | Both legs of a part in already-connected holes |
| `floating-pin` | warning | Leg with nothing else connected to it |

Every issue comes with a plain-English explanation of why it matters and how to fix it.

## Describing a circuit

```json
{
  "name": "LED with resistor",
  "components": [
    {"id": "V1", "type": "power",    "pins": {"+": "T+1", "-": "T-1"}, "volts": 5},
    {"id": "W1", "type": "wire",     "pins": {"1": "T+5", "2": "a10"}},
    {"id": "R1", "type": "resistor", "pins": {"1": "b10", "2": "b14"}, "ohms": "220"},
    {"id": "D1", "type": "led",      "pins": {"anode": "c14", "cathode": "c15"}},
    {"id": "W2", "type": "wire",     "pins": {"1": "a15", "2": "T-6"}}
  ]
}
```

Holes use the labels printed on the board (`a1`–`j63`, rails `T+5`, `B-12`). Supported types:
`power`, `wire`, `resistor`, `led`, `capacitor`, `ic`. Values accept SI prefixes (`"4.7k"`,
`"10u"`). See [`examples/`](examples) for a working circuit and four circuits with mistakes.

## Usage

```python
from circuit_debugger.io import load_circuit
from circuit_debugger.rules import check

netlist = load_circuit("examples/led_reversed.json").build_netlist()
for issue in check(netlist):
    print(issue)
    print("   ", issue.explanation)
```

```
[error] red LED D1 is in backwards
    Current only flows through an LED from the anode (longer leg) to the cathode ...
```

A command-line tool (`circuit-debugger check circuit.json`) is coming next.

## Project structure

```
src/circuit_debugger/
  breadboard.py   # board geometry: holes, column groups, rails
  components.py   # resistor, LED, wire, capacitor, power supply, IC
  netlist.py      # wires -> nets (union-find), net/component graph
  rules.py        # rule engine and the 7 checks
  io.py           # JSON circuit format: load / save / validate
examples/         # sample circuits, each with a known expected result
tests/            # 110 pytest tests, run on Python 3.10-3.12 in CI
```

## Getting started

```bash
git clone https://github.com/shysta1257/circuit-debugger.git
cd circuit-debugger
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Roadmap

- [x] Project setup, tests and CI
- [x] Breadboard + component model and netlist builder
- [x] Rule checks with explanations
- [x] JSON circuit format with example circuits
- [ ] Command-line tool
- [ ] Labelled breadboard dataset
- [ ] Vision pipeline (board detection, YOLO, pin mapping)
- [ ] Evaluation: detection mAP, netlist accuracy, bug-detection rate
- [ ] Web demo

## Known limitations

- Wires are treated as ideal; a loose or broken wire is not detected.
- Checks are structural, not electrical: a resistor that is present but far too small still
  passes `led-no-resistor`. Computing actual currents from component values is planned.

## Results

_Detection and end-to-end results will be added once the vision pipeline and dataset are ready._

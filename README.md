# Circuit Debugger

[![CI](https://github.com/shysta1257/circuit-debugger/actions/workflows/ci.yml/badge.svg)](https://github.com/shysta1257/circuit-debugger/actions/workflows/ci.yml)

Take a photo of a breadboard circuit, detect the components, rebuild the connections and
spot wiring mistakes.

## Done

- [x] Project setup, tests and CI
- [x] Breadboard model (holes, rows, power rails)
- [x] Component models (resistor, LED, wire, capacitor, power supply, IC)
- [x] Netlist builder (which parts are connected to what)
- [x] Rule checks: short circuit, LED without resistor, reversed LED, shorted part,
      floating pin, IC not across the gap, IC not powered
- [x] JSON circuit format with example circuits

## Left

- [ ] Command-line tool
- [ ] Labelled breadboard photo dataset
- [ ] Vision pipeline (board detection, YOLO component detection, pin mapping)
- [ ] Evaluation
- [ ] Web demo

## Getting started

```bash
git clone https://github.com/shysta1257/circuit-debugger.git
cd circuit-debugger
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

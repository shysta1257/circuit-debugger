# Circuit Debugger

[![CI](https://github.com/shysta1257/circuit-debugger/actions/workflows/ci.yml/badge.svg)](https://github.com/shysta1257/circuit-debugger/actions/workflows/ci.yml)

When a breadboard project doesn't work, it's often a wrong connection that's really hard to spot by eye. The idea: take a photo of your circuit, and the tool works out what's on the board, rebuilds the connections, and tells you what's likely wrong.

## Plan
1. **Component detection:** train a YOLO model to detect components on a breadboard (resistors, LEDs, wires, ICs, power), using my own labelled photos
2. **Connection mapping:** map detected parts onto breadboard rows and rails to reconstruct which components are connected ✅ breadboard and connection model built
3. **Checks + advice:** rule-based checks (LED without a resistor, short across rails, reversed polarity) with plain-English explanations ✅ 7 checks built

## Status
The connection model and rule checks are working and tested. Circuits can be described in JSON (see `examples/`) and checked from the command line with `circuit-debugger check circuit.json`. Dataset tools are ready (see `DATASET.md`). Next up: collecting and labelling photos, then YOLO detection.

# Circuit Debugger

[![CI](https://github.com/shysta1257/circuit-debugger/actions/workflows/ci.yml/badge.svg)](https://github.com/shysta1257/circuit-debugger/actions/workflows/ci.yml)

When a breadboard project doesn't work, it's often a wrong connection that's really hard to spot by eye. The idea: take a photo of your circuit, and the tool works out what's on the board, rebuilds the connections, and tells you what's likely wrong.

## Plan
1. **Component detection:** train a YOLO model to detect components on a breadboard (resistors, LEDs, wires, ICs, power), using my own labelled photos ✅ detection pipeline and Colab training notebook built; training waits for the photo dataset
2. **Connection mapping:** map detected parts onto breadboard rows and rails to reconstruct which components are connected ✅ board detection, hole mapping and netlist built (tested on synthetic photos)
3. **Checks + advice:** rule-based checks (LED without a resistor, short across rails, reversed polarity) with plain-English explanations ✅ 8 checks built (incl. LED current by Ohm's law), plus comparison with the expected circuit design

## Status
The whole pipeline runs: `circuit-debugger check photo.jpg` finds the board, maps detected parts onto holes, rebuilds the netlist and checks it, and `circuit-debugger compare photo.jpg design.json` flags differences from the intended circuit. A web demo (`circuit-debugger serve`, or `docker run`) shows the board with clickable problems. On generated mistakes the checker catches 88% on its own and 100% with the design; on synthetic photos the netlist is rebuilt with F1 0.94 (see `results/`). Next up: collecting and labelling real photos (see `DATASET.md`), then training YOLO and measuring accuracy on real data.

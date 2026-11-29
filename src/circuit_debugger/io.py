"""Load and save circuits as JSON.

The format is meant to be easy to write by hand while looking at a real breadboard::

    {
      "board": {"columns": 63, "rail_length": 50, "split_rails": false},
      "components": [
        {"id": "V1", "type": "power", "pins": {"+": "T+1", "-": "T-1"}, "volts": 5},
        {"id": "R1", "type": "resistor", "pins": {"1": "b10", "2": "b14"}, "ohms": "220"},
        {"id": "D1", "type": "led", "pins": {"anode": "c14", "cathode": "c15"}}
      ]
    }

``board`` is optional (defaults to a full-size board). Values such as ``ohms`` or
``farads`` may be numbers or strings with SI prefixes: ``"4.7k"``, ``"10u"``, ``"1M"``.

The same format will be produced by the vision pipeline, so a photo can be turned into
JSON, inspected and corrected by hand, and checked again.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

from .breadboard import Breadboard
from .components import COMPONENT_TYPES, IC, Component, ComponentError
from .netlist import Circuit

FORMAT_VERSION = 1


class CircuitFormatError(ValueError):
    """Raised when a JSON circuit description is invalid. The message says where."""


_SI = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "k": 1e3, "K": 1e3, "M": 1e6}
_VALUE_RE = re.compile(
    r"^\s*([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)\s*([pnuµmkKM]?)\s*(?:Ω|ohm|F|V)?\s*$"
)
_NUMERIC_FIELDS = {"ohms", "farads", "volts"}
_BASE_FIELDS = {"id", "pins"}
# "name" and "description" are free text for humans and are ignored by the loader.
_TOP_LEVEL_FIELDS = {"version", "name", "description", "board", "components"}


def parse_value(value: float | int | str) -> float:
    """``"4.7k"`` -> 4700.0, ``"10u"`` -> 1e-05, ``220`` -> 220.0"""
    if isinstance(value, bool):
        raise ValueError(f"not a number: {value!r}")
    if isinstance(value, int | float):
        return float(value)
    m = _VALUE_RE.match(str(value))
    if not m:
        raise ValueError(f"not a number: {value!r}")
    return float(m.group(1)) * _SI.get(m.group(2), 1.0)


def _extra_fields(cls: type[Component]) -> set[str]:
    return {f.name for f in dataclasses.fields(cls)} - _BASE_FIELDS


def component_from_dict(data: dict[str, Any], where: str = "component") -> Component:
    if not isinstance(data, dict):
        raise CircuitFormatError(f"{where}: expected an object")
    data = dict(data)
    kind = data.pop("type", None)
    if kind not in COMPONENT_TYPES:
        raise CircuitFormatError(
            f"{where}: unknown type {kind!r}; expected one of {sorted(COMPONENT_TYPES)}"
        )
    cls = COMPONENT_TYPES[kind]
    cid = data.pop("id", None)
    if not isinstance(cid, str) or not cid:
        raise CircuitFormatError(f"{where}: missing 'id'")
    where = f"{where} {cid!r}"
    pins = data.pop("pins", None)
    if not isinstance(pins, dict) or not all(isinstance(h, str) for h in pins.values()):
        raise CircuitFormatError(f"{where}: 'pins' must map pin names to hole names")

    allowed = _extra_fields(cls)
    if unknown := set(data) - allowed:
        raise CircuitFormatError(
            f"{where}: unknown field(s) {sorted(unknown)} for {kind}; allowed: {sorted(allowed)}"
        )
    for key in _NUMERIC_FIELDS & set(data):
        try:
            data[key] = parse_value(data[key])
        except ValueError as e:
            raise CircuitFormatError(f"{where}: {key}: {e}") from None
    if cls is IC and "pin_count" not in data:
        data["pin_count"] = len(pins)

    try:
        return cls(id=cid, pins={str(k): v for k, v in pins.items()}, **data)
    except (ComponentError, TypeError) as e:
        raise CircuitFormatError(f"{where}: {e}") from None


def component_to_dict(comp: Component) -> dict[str, Any]:
    out: dict[str, Any] = {"id": comp.id, "type": comp.kind, "pins": dict(comp.pins)}
    for f in dataclasses.fields(comp):
        if f.name in _BASE_FIELDS:
            continue
        value = getattr(comp, f.name)
        default = f.default_factory() if f.default_factory is not dataclasses.MISSING else f.default
        if value != default:
            out[f.name] = value
    return out


def circuit_from_dict(data: dict[str, Any]) -> Circuit:
    if not isinstance(data, dict):
        raise CircuitFormatError("top level must be an object")
    if unknown := set(data) - _TOP_LEVEL_FIELDS:
        raise CircuitFormatError(f"unknown top-level field(s) {sorted(unknown)}")
    if data.get("version", FORMAT_VERSION) != FORMAT_VERSION:
        raise CircuitFormatError(f"unsupported format version {data['version']!r}")
    board_data = data.get("board", {})
    try:
        board = Breadboard(**board_data)
    except (TypeError, ValueError) as e:
        raise CircuitFormatError(f"board: {e}") from None
    comps = data.get("components")
    if not isinstance(comps, list):
        raise CircuitFormatError("'components' must be a list")
    return Circuit(
        components=[component_from_dict(c, f"components[{i}]") for i, c in enumerate(comps)],
        board=board,
    )


def circuit_to_dict(circuit: Circuit) -> dict[str, Any]:
    return {
        "version": FORMAT_VERSION,
        "board": dataclasses.asdict(circuit.board),
        "components": [component_to_dict(c) for c in circuit.components],
    }


def load_circuit(path: str | Path) -> Circuit:
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise CircuitFormatError(f"{path}: invalid JSON at line {e.lineno}: {e.msg}") from None
    try:
        return circuit_from_dict(data)
    except CircuitFormatError as e:
        raise CircuitFormatError(f"{path}: {e}") from None


def save_circuit(circuit: Circuit, path: str | Path) -> None:
    Path(path).write_text(json.dumps(circuit_to_dict(circuit), indent=2, ensure_ascii=False) + "\n")

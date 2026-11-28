"""Components that can be placed on a breadboard.

Every component has an ``id`` (e.g. ``"R1"``), and a mapping from **pin names** to the
breadboard **hole** each pin is plugged into. Pin names carry meaning that the rule
checks rely on, e.g. an LED's ``anode``/``cathode`` or a power supply's ``+``/``-``.

Components only describe *where* they are; working out what is connected to what is
the job of the netlist builder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from .breadboard import Breadboard, Hole


class ComponentError(ValueError):
    """Raised when a component is defined with wrong or missing pins."""


@dataclass
class Component:
    """Base class. Subclasses set ``kind`` and ``PIN_NAMES``."""

    id: str
    pins: dict[str, str]

    kind: ClassVar[str] = "component"
    PIN_NAMES: ClassVar[tuple[str, ...]] = ()
    POLARISED: ClassVar[bool] = False

    def __post_init__(self) -> None:
        expected = set(self.expected_pins())
        given = set(self.pins)
        if missing := expected - given:
            raise ComponentError(f"{self.id}: missing pin(s) {sorted(missing)}")
        if extra := given - expected:
            raise ComponentError(f"{self.id}: unknown pin(s) {sorted(extra)}")

    def expected_pins(self) -> tuple[str, ...]:
        return self.PIN_NAMES

    def holes(self, board: Breadboard) -> dict[str, Hole]:
        """Validated holes for every pin on the given board."""
        return {pin: board.hole(name) for pin, name in self.pins.items()}

    def describe(self) -> str:
        return f"{self.kind} {self.id}"


@dataclass
class Resistor(Component):
    ohms: float = 0.0

    kind: ClassVar[str] = "resistor"
    PIN_NAMES: ClassVar[tuple[str, ...]] = ("1", "2")

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.ohms < 0:
            raise ComponentError(f"{self.id}: resistance cannot be negative")

    def describe(self) -> str:
        return f"resistor {self.id} ({format_ohms(self.ohms)})"


@dataclass
class LED(Component):
    color: str = "red"

    kind: ClassVar[str] = "led"
    PIN_NAMES: ClassVar[tuple[str, ...]] = ("anode", "cathode")
    POLARISED: ClassVar[bool] = True

    def describe(self) -> str:
        return f"{self.color} LED {self.id}"


@dataclass
class Wire(Component):
    """A jumper wire. It has no resistance, it simply joins two holes."""

    color: str = ""

    kind: ClassVar[str] = "wire"
    PIN_NAMES: ClassVar[tuple[str, ...]] = ("1", "2")


@dataclass
class Capacitor(Component):
    farads: float = 0.0
    polarised: bool = False

    kind: ClassVar[str] = "capacitor"

    def expected_pins(self) -> tuple[str, ...]:
        return ("+", "-") if self.polarised else ("1", "2")


@dataclass
class PowerSupply(Component):
    """Battery or bench supply feeding the board."""

    volts: float = 5.0

    kind: ClassVar[str] = "power"
    PIN_NAMES: ClassVar[tuple[str, ...]] = ("+", "-")
    POLARISED: ClassVar[bool] = True

    def describe(self) -> str:
        return f"{self.volts:g} V supply {self.id}"


@dataclass
class IC(Component):
    """A DIP integrated circuit. Pins are numbered ``"1"`` .. ``str(pin_count)``.

    ``pin_roles`` optionally names special pins, e.g. ``{"14": "vcc", "7": "gnd"}``
    for a 7400-series chip, so rules can check they are powered correctly.
    """

    part: str = ""
    pin_count: int = 8
    pin_roles: dict[str, str] = field(default_factory=dict)

    kind: ClassVar[str] = "ic"
    POLARISED: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.pin_count < 2 or self.pin_count % 2:
            raise ComponentError(f"{self.id}: DIP pin_count must be an even number >= 2")
        super().__post_init__()
        if unknown := set(self.pin_roles) - set(self.pins):
            raise ComponentError(f"{self.id}: pin_roles refer to unknown pins {sorted(unknown)}")

    def expected_pins(self) -> tuple[str, ...]:
        return tuple(str(i) for i in range(1, self.pin_count + 1))

    def describe(self) -> str:
        return f"IC {self.id}" + (f" ({self.part})" if self.part else "")


COMPONENT_TYPES: dict[str, type[Component]] = {
    cls.kind: cls for cls in (Resistor, LED, Wire, Capacitor, PowerSupply, IC)
}


def format_ohms(ohms: float) -> str:
    """Human-friendly resistance, e.g. ``220 Ω``, ``4.7 kΩ``, ``1 MΩ``."""
    for factor, prefix in ((1e6, "M"), (1e3, "k")):
        if ohms >= factor:
            return f"{ohms / factor:g} {prefix}Ω"
    return f"{ohms:g} Ω"

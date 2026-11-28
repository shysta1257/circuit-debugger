import pytest

from circuit_debugger.breadboard import Breadboard, Hole, InvalidHoleError
from circuit_debugger.components import (
    COMPONENT_TYPES,
    IC,
    LED,
    Capacitor,
    ComponentError,
    PowerSupply,
    Resistor,
    Wire,
    format_ohms,
)


def test_resistor_pins_and_description():
    r = Resistor("R1", {"1": "a10", "2": "a14"}, ohms=220)
    assert r.describe() == "resistor R1 (220 Ω)"
    assert r.holes(Breadboard())["2"] == Hole("terminal", "a", 14)


def test_led_is_polarised():
    led = LED("D1", {"anode": "c14", "cathode": "c15"}, color="green")
    assert led.POLARISED
    assert led.describe() == "green LED D1"


def test_missing_pin_rejected():
    with pytest.raises(ComponentError, match="missing"):
        LED("D1", {"anode": "c14"})


def test_unknown_pin_rejected():
    with pytest.raises(ComponentError, match="unknown"):
        Wire("W1", {"1": "a1", "2": "a2", "3": "a3"})


def test_negative_resistance_rejected():
    with pytest.raises(ComponentError):
        Resistor("R1", {"1": "a1", "2": "a5"}, ohms=-1)


def test_invalid_hole_detected_on_board():
    w = Wire("W1", {"1": "a1", "2": "z9"})
    with pytest.raises(InvalidHoleError):
        w.holes(Breadboard())


def test_capacitor_pin_names_depend_on_polarity():
    Capacitor("C1", {"1": "a1", "2": "a3"})
    Capacitor("C2", {"+": "a1", "-": "a3"}, polarised=True)
    with pytest.raises(ComponentError):
        Capacitor("C3", {"1": "a1", "2": "a3"}, polarised=True)


def test_power_supply():
    p = PowerSupply("V1", {"+": "T+1", "-": "T-1"}, volts=9)
    assert p.describe() == "9 V supply V1"


def _dip8_pins():
    # Pins 1-4 down the top half, 5-8 back along the bottom half (standard DIP order)
    return {
        "1": "e10",
        "2": "e11",
        "3": "e12",
        "4": "e13",
        "5": "f13",
        "6": "f12",
        "7": "f11",
        "8": "f10",
    }


def test_ic_valid():
    ic = IC("U1", _dip8_pins(), part="NE555", pin_roles={"8": "vcc", "1": "gnd"})
    assert ic.describe() == "IC U1 (NE555)"


def test_ic_odd_pin_count_rejected():
    with pytest.raises(ComponentError, match="even"):
        IC("U1", {"1": "e10"}, pin_count=1)


def test_ic_missing_pin_rejected():
    pins = _dip8_pins()
    del pins["8"]
    with pytest.raises(ComponentError, match="missing"):
        IC("U1", pins)


def test_ic_unknown_role_pin_rejected():
    with pytest.raises(ComponentError, match="pin_roles"):
        IC("U1", _dip8_pins(), pin_roles={"14": "vcc"})


def test_registry_covers_all_kinds():
    assert set(COMPONENT_TYPES) == {"resistor", "led", "wire", "capacitor", "power", "ic"}


@pytest.mark.parametrize(
    ("ohms", "text"),
    [(220, "220 Ω"), (4700, "4.7 kΩ"), (1_000_000, "1 MΩ"), (0, "0 Ω")],
)
def test_format_ohms(ohms, text):
    assert format_ohms(ohms) == text

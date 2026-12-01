"""Unit declarations for the canonical electrochemical data contract."""

from dataclasses import dataclass
from unicodedata import normalize

REQUIRED_FIELDS = ("time", "potential", "current")
METADATA_FIELDS = {
    "scan_rate": "scan_rate_v_s",
    "electrode_area": "electrode_area_cm2",
    "reference_electrode": "reference_electrode",
    "ocp": "ocp_v",
    "uncompensated_resistance": "uncompensated_resistance_ohm",
    "ir_compensation_status": "ir_compensation_status",
}
CANONICAL_UNITS = {
    "time": "s", "potential": "V", "current": "A", "cycle": "1",
    "scan_rate": "V/s", "electrode_area": "cm²", "ocp": "V", "uncompensated_resistance": "Ω",
}

_TIME = {"s": 1.0, "sec": 1.0, "second": 1.0, "seconds": 1.0, "ms": 1e-3,
         "us": 1e-6, "ns": 1e-9, "min": 60.0, "minute": 60.0, "minutes": 60.0, "h": 3600.0}
_VOLTAGE = {"V": 1.0, "v": 1.0, "mV": 1e-3, "mv": 1e-3, "uV": 1e-6, "uv": 1e-6}
_FACTORS = {
    "time": _TIME,
    "potential": _VOLTAGE,
    "current": {"A": 1.0, "a": 1.0, "mA": 1e-3, "ma": 1e-3, "uA": 1e-6, "ua": 1e-6,
                "nA": 1e-9, "na": 1e-9, "pA": 1e-12, "pa": 1e-12},
    "cycle": {"1": 1.0, "cycle": 1.0, "cycles": 1.0, "#": 1.0},
    "scan_rate": {f"{v}/{t}": fv / ft for v, fv in _VOLTAGE.items() for t, ft in _TIME.items()},
    "electrode_area": {"cm2": 1.0, "mm2": 0.01, "m2": 1e4, "um2": 1e-8},
    "ocp": _VOLTAGE,
    "uncompensated_resistance": {"ohm": 1.0, "Ohm": 1.0, "Ω": 1.0, "ω": 1.0,
                                 "kohm": 1e3, "kOhm": 1e3, "kΩ": 1e3, "kω": 1e3,
                                 "Mohm": 1e6, "MOhm": 1e6, "MΩ": 1e6,
                                 "mohm": 1e-3, "mOhm": 1e-3, "mΩ": 1e-3},
}


@dataclass(frozen=True, slots=True)
class InputUnits:
    time: str | None = None
    potential: str | None = None
    current: str | None = None
    cycle: str | None = None
    scan_rate: str | None = None
    electrode_area: str | None = None
    ocp: str | None = None
    uncompensated_resistance: str | None = None

    def __post_init__(self) -> None:
        for name in CANONICAL_UNITS:
            unit = getattr(self, name)
            if unit is not None:
                unit_factor(name, unit)
                object.__setattr__(self, name, unit.strip())


def unit_factor(field: str, unit: str) -> float:
    """Resolve a dimensionally valid unit while retaining SI prefix case."""
    if not isinstance(unit, str):
        raise ValueError(f"unit for {field} must be a string")
    token = normalize("NFKC", unit).replace("μ", "u").replace("−", "-")
    token = "".join(token.split()).replace("^", "")
    if field == "scan_rate":
        token = token.replace("_", "/").replace("·", "").replace("⋅", "").replace(".", "")
        if "/" not in token:
            for symbol in ("seconds", "second", "sec", "min", "ms", "s", "h"):
                if token.endswith(f"{symbol}-1"):
                    token = f"{token[:-len(symbol)-2]}/{symbol}"
                    break
    try:
        return _FACTORS[field][token]
    except KeyError:
        raise ValueError(f"unsupported unit {unit!r} for {field}; canonical unit is {CANONICAL_UNITS[field]}") from None

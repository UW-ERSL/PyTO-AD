"""The GUI's unit systems. Inside PyTO-AD every value is SI (m, N, Pa, kg/m^3, K, W, m/s^2); a unit system only
changes what is typed and shown, and the length unit an STL file is read in."""

# For each kind of value and unit system: (display units per SI unit, label)
UNITS = {
    "length":       {"MKS": (1.0, "m"),       "mmKS": (1e3, "mm"),        "IPS": (1 / 0.0254, "in")},
    "volume":       {"MKS": (1.0, "m³"),      "mmKS": (1e9, "mm³"),       "IPS": (1 / 0.0254 ** 3, "in³")},
    "acceleration": {"MKS": (1.0, "m/s²"),    "mmKS": (1e3, "mm/s²"),     "IPS": (1 / 0.0254, "in/s²")},
    "force":        {"MKS": (1.0, "N"),       "mmKS": (1.0, "N"),         "IPS": (1 / 4.4482216152605, "lbf")},
    "torque":       {"MKS": (1.0, "N·m"),     "mmKS": (1e3, "N·mm"),      "IPS": (1 / (4.4482216152605 * 0.0254), "lbf·in")},
    "stress":       {"MKS": (1.0, "Pa"),      "mmKS": (1e-6, "MPa"),      "IPS": (1 / 6894.757293168, "psi")},
    "density":      {"MKS": (1.0, "kg/m³"),   "mmKS": (1e-9, "kg/mm³"),   "IPS": (0.0254 ** 3 / 0.45359237, "lb/in³")},
    "conductivity": {"MKS": (1.0, "W/(m·K)"), "mmKS": (1e-3, "W/(mm·K)"), "IPS": (0.0254, "W/(in·K)")},
    "heat_flux":    {"MKS": (1.0, "W/m²"),    "mmKS": (1e-6, "W/mm²"),    "IPS": (0.0254 ** 2, "W/in²")},
}
METRES_PER_STL_UNIT = {label: 1 / f for f, label in UNITS["length"].values()}     # {"m": 1, "mm": 0.001, "in": 0.0254}
TEMPERATURES = {"Kelvin": (1.0, 0.0, "K"), "Celsius": (1.0, -273.15, "°C"), "Fahrenheit": (1.8, -459.67, "°F")}


def to_display(kind, si_value, system):
    return si_value * UNITS[kind][system][0]


def to_si(kind, value, system):
    return value / UNITS[kind][system][0]


def from_kelvin(kelvin, unit):
    scale, offset, _ = TEMPERATURES[unit]
    return kelvin * scale + offset


def to_kelvin(value, unit):
    scale, offset, _ = TEMPERATURES[unit]
    return (value - offset) / scale

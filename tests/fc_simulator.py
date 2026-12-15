"""Synthetic CV generator for Fc/Fc⁺ unit and integration tests.

**This module produces simulated data only.** No result derived from it is
evidence about a real electrolyte. It exists so the numerical behaviour of the
analysis can be checked against a known answer.

The electrochemical model is a one-dimensional finite-volume diffusion problem
coupled to Butler–Volmer kinetics at the electrode. That is the same physics
the analytic formulas approximate, so peak heights and separations can be
compared to Randles–Ševčík and to the 2.22 RT/F reference separation without
assuming the result.

Unit conventions match the analysis code: potentials in V, currents returned in
A, and every acquisition is an `ElectrochemData`.
"""

from dataclasses import dataclass, replace

import numpy as np

from echem_screening.io import ElectrochemData, ExperimentMetadata, IRCompensationStatus
from echem_screening.io.models import FloatArray

FARADAY = 96485.33212
GAS = 8.314462618


@dataclass(frozen=True, slots=True)
class Species:
    """One quasi-reversible one-electron redox couple."""

    e0_v: float
    concentration_mm: float
    diffusion_cm2_s: float = 2.0e-5
    k0_cm_s: float = 1.0
    alpha: float = 0.5

    @property
    def concentration_mol_cm3(self) -> float:
        return self.concentration_mm * 1e-6


@dataclass(frozen=True, slots=True)
class Electrode:
    area_cm2: float = 0.0707
    reference_electrode: str = "Ag/Ag+"


@dataclass(frozen=True, slots=True)
class Scan:
    """A triangular potential program starting at `start_v` through `vertex_v`."""

    start_v: float = -0.30
    vertex_v: float = 0.30
    step_v: float = 0.001
    scan_rate_v_s: float = 0.050
    cycles: int = 1
    settle_v: float | None = None

    def program(self) -> FloatArray:
        up = np.arange(self.start_v, self.vertex_v + self.step_v * 0.5, self.step_v)
        down = np.arange(self.vertex_v - self.step_v, self.start_v - self.step_v * 0.5, -self.step_v)
        one = np.r_[up, down]
        return np.tile(one, self.cycles)


def _expanded_grid(duration_s: float, diffusion: float, step_s: float, growth: float = 1.06) -> tuple[FloatArray, FloatArray]:
    """Geometrically growing finite-volume widths plus their control volumes."""
    length = 6.0 * np.sqrt(diffusion * duration_s)
    first = 0.05 * np.sqrt(diffusion * step_s)
    count = int(np.ceil(np.log(1 + length * (growth - 1) / first) / np.log(growth)))
    widths = first * growth ** np.arange(max(count, 2))
    control = np.empty(widths.size + 1)
    control[0] = widths[0] / 2
    control[1:-1] = (widths[:-1] + widths[1:]) / 2
    control[-1] = widths[-1] / 2
    return widths, control


def _solve(species: Species, potential: FloatArray, step_s: float, temperature_k: float) -> FloatArray:
    """Backward-Euler diffusion with Butler–Volmer surface flux."""
    from scipy.linalg import solve_banded

    f_over_rt = FARADAY / (GAS * temperature_k)
    widths, control = _expanded_grid(potential.size * step_s, species.diffusion_cm2_s, step_s)
    nodes = widths.size + 1
    capacity = control / step_s
    capacity[:-1] += species.diffusion_cm2_s / widths
    capacity[1:] += species.diffusion_cm2_s / widths
    band = np.zeros((3, nodes))
    band[0, 1:] = -species.diffusion_cm2_s / widths
    band[2, :-1] = -species.diffusion_cm2_s / widths
    band[2, -2] = 0.0
    bulk = species.concentration_mol_cm3
    concentration = np.full(nodes, bulk)
    current = np.empty(potential.size)
    for index, value in enumerate(potential):
        forward = species.k0_cm_s * np.exp((1 - species.alpha) * f_over_rt * (value - species.e0_v))
        backward = species.k0_cm_s * np.exp(-species.alpha * f_over_rt * (value - species.e0_v))
        band[1] = capacity
        band[1, 0] += forward + backward
        band[1, -1] = 1.0
        rhs = control / step_s * concentration
        rhs[0] += backward * bulk
        rhs[-1] = bulk
        concentration = solve_banded((1, 1), band, rhs)
        current[index] = FARADAY * ((forward + backward) * concentration[0] - backward * bulk)
    return current


def _time_axis(potential: FloatArray, rate: float, start_s: float = 0.0, settle_s: float = 0.0) -> FloatArray:
    """Monotonic time: a quiet hold at the start, then uniform scan steps."""
    increments = np.abs(np.diff(potential)) / rate
    elapsed = np.r_[0.0, np.cumsum(increments)]
    return start_s + settle_s + elapsed


def simulate_cv(
    species: tuple[Species, ...],
    scan: Scan = Scan(),
    electrode: Electrode = Electrode(),
    *,
    temperature_k: float = 298.15,
    capacitance_f_cm2: float = 2.0e-5,
    leakage: tuple[float, float] = (0.0, 0.0),
    noise_ma: float = 0.0,
    noise_seed: int = 0,
    ir_resistance_ohm: float = 0.0,
    ir_status: IRCompensationStatus = IRCompensationStatus.NONE,
    reference: str | None = None,
    settle_s: float = 0.0,
    label: str | None = None,
) -> ElectrochemData:
    """Return one simulated acquisition with an optional constant-potential hold.

    `leakage` adds `a + b * (E - start)` in mA per cm² to every species-free
    trace, which is what a drifting cell looks like without any redox couple.
    `noise_ma` is Gaussian noise in mA per cm² added after everything else.
    """
    program = scan.program()
    step_s = scan.step_v / scan.scan_rate_v_s
    if settle_s > 0:
        hold = np.full(max(int(round(settle_s / step_s)), 2), scan.start_v)
        program = np.r_[hold, program]
    # `_solve` returns a flux in A/cm². Convert once, explicitly, to a density
    # in mA/cm² and then to an absolute current in A on the electrode area.
    density = np.zeros(program.size)
    for item in species:
        density += _solve(item, program, step_s, temperature_k) * 1_000.0
    derivative = np.gradient(program, step_s)
    density += capacitance_f_cm2 * 1_000.0 * derivative
    drift_a, drift_b = leakage
    density += drift_a + drift_b * (program - program[0])
    if noise_ma > 0:
        generator = np.random.default_rng(noise_seed)
        density += generator.normal(0.0, noise_ma, program.size)

    current_a = density * electrode.area_cm2 / 1_000.0
    reference = reference if reference is not None else electrode.reference_electrode
    metadata = ExperimentMetadata(
        scan_rate_v_s=scan.scan_rate_v_s,
        electrode_area_cm2=electrode.area_cm2,
        reference_electrode=reference,
        uncompensated_resistance_ohm=None if ir_resistance_ohm == 0 else ir_resistance_ohm,
        ir_compensation_status=None if ir_resistance_ohm == 0 else ir_status,
    )
    reported = program
    if ir_resistance_ohm and ir_status is IRCompensationStatus.NONE:
        # The instrument exports the applied potential, so an uncompensated
        # cell shows its ohmic drop directly in the potential axis.
        reported = program + current_a * ir_resistance_ohm
    time = _time_axis(program, scan.scan_rate_v_s, settle_s=0.0)
    cycles = None
    if scan.cycles > 1:
        per_cycle = program.size // scan.cycles
        cycles = np.repeat(np.arange(scan.cycles), per_cycle)
        if cycles.size < program.size:
            cycles = np.r_[cycles, np.full(program.size - cycles.size, scan.cycles - 1)]
    return ElectrochemData(time, reported, current_a, cycles, metadata)


def ferrocene(
    *, concentration_mm: float = 1.0, e0_v: float = 0.0, diffusion_cm2_s: float = 2.0e-5, k0_cm_s: float = 1.0,
) -> Species:
    """Fc/Fc⁺ at the given formal potential in the working reference frame."""
    return Species(e0_v, concentration_mm, diffusion_cm2_s, k0_cm_s)


def randles_sevcik_peak(a_cm2: float, concentration_mm: float, diffusion_cm2_s: float, rate_v_s: float,
                        temperature_k: float = 298.15) -> float:
    """Peak **current density** in mA/cm² for a one-electron reversible couple."""
    return 2.690e5 * np.sqrt(diffusion_cm2_s * rate_v_s) * concentration_mm * 1e-6 * 1_000.0


def randles_sevcik_current(a_cm2: float, concentration_mm: float, diffusion_cm2_s: float, rate_v_s: float,
                           temperature_k: float = 298.15) -> float:
    """Peak current in mA for a one-electron reversible couple on `a_cm2`."""
    return randles_sevcik_peak(a_cm2, concentration_mm, diffusion_cm2_s, rate_v_s, temperature_k) * a_cm2


def theoretical_separation_v(temperature_k: float = 298.15) -> float:
    """2.22 RT/F, the reversible one-electron peak separation in volts."""
    return 2.22 * GAS * temperature_k / FARADAY


def with_reference(data: ElectrochemData, reference: str) -> ElectrochemData:
    """Return the acquisition with a different declared reference label."""
    return replace(data, metadata=replace(data.metadata, reference_electrode=reference))

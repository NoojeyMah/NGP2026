#!/usr/bin/env python3
# qtwin.py
# Shared helper library for the CV quantum-compiler digital-twin notebooks.
# One source of truth so each notebook stays short. Import what you need:
#     from qtwin import cost_C, run_qca, monte_carlo_sigma, sanity_checks
#
# Reference experiment: Feldman et al., "Variational Optical Phase Learning on a
# Continuous-Variable Quantum Compiler," PRX Quantum 7, 010358 (2026).
#
# CONVENTIONS (declared once, used everywhere):
#   - hbar = 1.
#   - Vacuum quadrature variance = 1/2. A vacuum or coherent state has
#     Var(X) = Var(P) = 1/2. Squeezing pushes one quadrature below 1/2.
#   - Squeezing parameter r >= 0. Mean photon number per mode N = sinh^2(r).
#   - Phase difference dphi = phi_control - phi_target. The cost is minimized
#     at dphi = 0, where the control unitary matches the target.
#
# Code style: simplest correct version. No premature abstraction. Every
# physics approximation is documented with an ApproximationBundle so the
# regime of validity travels with the model.

import math
import json
import uuid
import pathlib
import datetime as _dt
import numpy as np

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


# ---------------------------------------------------------------------------
# Squeezing bookkeeping
# ---------------------------------------------------------------------------
def N_of_r(r):
    """Mean photon number per mode for squeezing parameter r. N = sinh^2(r)."""
    return np.sinh(r) ** 2


def r_of_N(N):
    """Inverse of N_of_r. r = arcsinh(sqrt(N))."""
    return np.arcsinh(np.sqrt(N))


# ---------------------------------------------------------------------------
# The cost function (paper Eqs. 3-4)
# ---------------------------------------------------------------------------
def A_matrix(r, dphi, eps=1.0, epsp=1.0, NB=0.0):
    """2x2 matrix A from paper Eq. (4). Returns (A11, A22, A12).

    eps  : conjugate-arm transmissivity in [0, 1] (1 = lossless).
    epsp : probe-arm transmissivity in [0, 1].
    NB   : excess (thermal) noise on the seeded probe, photons, >= 0.
    """
    N = N_of_r(r)
    g = np.sqrt(N * (N + 1.0))
    A11 = 1.0 + 2.0 * epsp * (NB + (1.0 + NB) * N)
    A22 = 1.0 + 2.0 * eps * (1.0 + NB) * N
    A12 = -2.0 * np.sqrt(eps * epsp) * (1.0 + NB) * g * np.cos(dphi)
    return A11, A22, A12


def cost_C(r, dphi, eps=1.0, epsp=1.0, NB=0.0):
    """Homodyne cost function C(r, dphi, ...) from paper Eq. (3).

    The minimum sits at dphi = 0. Deeper (more negative) means a better match
    between control and target. Works on scalars or numpy arrays of dphi.
    """
    A11, A22, A12 = A_matrix(r, dphi, eps, epsp, NB)
    trA = A11 + A22
    return -SQRT_2_OVER_PI / (trA + 2.0 * A12)


def cost_norm(r, dphi, **kw):
    """Cost rescaled so the minimum equals -1. Useful for comparing shapes
    across r. cost_norm(r, 0) = -1 for every r."""
    return cost_C(r, dphi, **kw) / abs(cost_C(r, 0.0, **kw))


def f_curvature(N):
    """Paper Eq. (6): f(N) = sqrt(N(N+1)) [2 sqrt(N(N+1)) + (2N+1)].

    This is the curvature scale that sets how sharply the normalized cost
    valley closes around dphi = 0. Larger N (more squeezing) -> narrower
    valley -> more precise phase readout. Verified numerically in NB2: the
    normalized cost obeys cost_norm ~ -1 + f(N) * dphi^2 near the minimum.
    """
    g = np.sqrt(N * (N + 1.0))
    return g * (2.0 * g + (2.0 * N + 1.0))


# ---------------------------------------------------------------------------
# Gradient descent: the variational quantum-compiling algorithm (QCA)
# ---------------------------------------------------------------------------
def wrap_phase(x):
    """Wrap a phase into (-pi, pi]. The cost is 2*pi periodic in dphi, so the
    optimizer should not run off to large phase values."""
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def fd_gradient(r, phic, delta=1e-3, sigma_C=0.0, rng=None, **kw):
    """Central finite-difference gradient of the cost at control phase phic.

    sigma_C > 0 adds Gaussian measurement noise to each cost evaluation, the
    simplest model of shot-noise-limited homodyne readout.
    """
    cp = cost_C(r, wrap_phase(phic + delta), **kw)
    cm = cost_C(r, wrap_phase(phic - delta), **kw)
    if sigma_C > 0.0:
        rng = rng or np.random.default_rng()
        cp = cp + rng.normal(0.0, sigma_C)
        cm = cm + rng.normal(0.0, sigma_C)
    return (cp - cm) / (2.0 * delta)


def run_qca(r, dphi0=3.0, eta=0.12, delta=8e-3, iters=600,
            sigma_C=0.0, rng=None, anneal=True, band_frac=0.02,
            r_schedule=None, record=False, **kw):
    """Run the variational compiler: gradient-descend the control phase to
    learn the target phase (target fixed at 0, so dphi = control phase).

    r_schedule(i, iters) -> r overrides a fixed r, used for adaptive schedules.
    anneal cuts the learning rate by 10x once inside the convergence band, the
    noise-aware step-size strategy from the paper.

    Returns a dict: final phase, iterations to converge, and (if record) the
    full phase and cost histories for plotting.
    """
    rng = rng or np.random.default_rng()
    phic = float(dphi0)
    r_now = r_schedule(0, iters) if r_schedule else r
    Cmin = cost_C(r_now, 0.0, **kw)
    band = band_frac * abs(Cmin)
    n_conv = iters
    converged = False
    phist, chist = [], []

    for i in range(1, iters + 1):
        r_now = r_schedule(i, iters) if r_schedule else r
        Cmin = cost_C(r_now, 0.0, **kw)
        band = band_frac * abs(Cmin)
        g = fd_gradient(r_now, phic, delta=delta, sigma_C=sigma_C, rng=rng, **kw)
        close = abs(cost_C(r_now, phic, **kw) - Cmin) < 0.05 * abs(Cmin)
        step = eta * (0.1 if (anneal and close) else 1.0)
        phic = wrap_phase(phic - step * g)
        if record:
            phist.append(phic)
            chist.append(cost_C(r_now, phic, **kw))
        if not converged and abs(cost_C(r_now, phic, **kw) - Cmin) < band:
            n_conv = i
            converged = True
            # Noiseless runs stop once converged; noisy runs keep going for the
            # full budget so the run-to-run scatter reflects steady-state jitter.
            if sigma_C == 0.0:
                break

    out = {"final_phase": phic, "iters_to_converge": n_conv,
           "converged": converged}
    if record:
        out["phase_history"] = np.array(phist)
        out["cost_history"] = np.array(chist)
    return out


def monte_carlo_sigma(r, n_runs=200, sigma_C=0.01, seed=0, **kw):
    """Run the QCA n_runs times with fresh measurement noise and return the
    mean and standard deviation of the learned phase. sigma_dphi (the std) is
    the run-to-run precision: smaller is better."""
    rng = np.random.default_rng(seed)
    finals = np.array([run_qca(r, sigma_C=sigma_C, rng=rng, **kw)["final_phase"]
                       for _ in range(n_runs)])
    return {"mean_dphi": float(finals.mean()),
            "sigma_dphi": float(finals.std()),
            "samples": finals}


# ---------------------------------------------------------------------------
# Atomic-physics ladder: lab knobs -> gain -> squeezing r  (NB4 stretch)
# ---------------------------------------------------------------------------
def r_from_gain(G):
    """Parametric-amplifier link: cosh(r) = sqrt(G), so r = arccosh(sqrt(G)).
    G is the single-beam power gain of the four-wave-mixing amplifier.
    G = cosh^2(r), and G - 1 = sinh^2(r) = N. Standard nondegenerate
    parametric-amplifier input-output relation. Verify the exact G definition
    against the source before trusting absolute numbers."""
    return np.arccosh(np.sqrt(G))


def gain_from_r(r):
    """Inverse of r_from_gain. G = cosh^2(r)."""
    return np.cosh(r) ** 2


def rb_number_density(T_celsius):
    """Rb vapor number density (atoms / m^3) vs cell temperature.

    Uses the full liquid-Rb vapor-pressure curve (valid above the 39.3 C
    melting point):
        log10(P_torr) = 15.88253 - 4529.635/T - 2.99138*log10(T) + 5.8663e-4*T
    then n = P / (kB T). Steck, "Rubidium 85 D Line Data," vapor-pressure
    section. This rung is genuinely first principles, unlike the fitted gain
    lineshape. At 101 C it gives ~5e18 atoms/m^3 (~5e12 / cm^3), the expected
    order of magnitude. Dropping the log10(T) and linear terms inflates the
    density by orders of magnitude, so keep the full form.
    """
    T = T_celsius + 273.15
    log10_P_torr = (15.88253 - 4529.635 / T
                    - 2.99138 * np.log10(T) + 5.8663e-4 * T)
    P_pa = (10.0 ** log10_P_torr) * 133.322
    kB = 1.380649e-23
    return P_pa / (kB * T)


# ---------------------------------------------------------------------------
# Approximation bookkeeping (mirrors Matthew's governance ApproximationBundle)
# ---------------------------------------------------------------------------
class ApproximationBundle:
    """Documents one physics approximation so its regime of validity travels
    with the model. All fields required and non-empty for is_valid()."""

    def __init__(self, name, justification, regime_metric, regime_bounds,
                 validity_test, failure_consequence):
        self.name = name
        self.justification = justification
        self.regime_metric = regime_metric
        self.regime_bounds = regime_bounds
        self.validity_test = validity_test
        self.failure_consequence = failure_consequence

    def is_valid(self):
        # str(None) is the truthy string "None", so test for emptiness directly.
        return all(v not in (None, "") for v in vars(self).values())

    def to_dict(self):
        return dict(vars(self))


# ---------------------------------------------------------------------------
# Pipeline-ready data export (tidy, self-describing rows)
# ---------------------------------------------------------------------------
def save_run(run, sweep_dir, var_convention="vac_half", model_version="1.0.0"):
    """Append one run dict to runs.csv in sweep_dir. Append-only, never
    overwrites. Stamps each row with units, model version, seed, and time so
    a single row is interpretable on its own. Returns the run_id."""
    import csv
    p = pathlib.Path(sweep_dir)
    p.mkdir(parents=True, exist_ok=True)
    row = dict(run)
    row.setdefault("run_id", str(uuid.uuid4()))
    row.setdefault("meta_timestamp_utc",
                   _dt.datetime.now(_dt.timezone.utc).isoformat())
    row["meta_var_convention"] = var_convention
    row["meta_model_version"] = model_version
    if "inp_r" in row:
        row["inp_N"] = float(N_of_r(row["inp_r"]))
    csv_path = p / "runs.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)
    return row["run_id"]


def load_sweep(sweep_dir):
    """Load runs.csv back into a list of dicts. Pairs with save_run for a
    save -> load round-trip check."""
    import csv
    csv_path = pathlib.Path(sweep_dir) / "runs.csv"
    with open(csv_path) as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# Minimum always-run sanity checks
# ---------------------------------------------------------------------------
def sanity_checks(verbose=True):
    """The short list that should pass in every notebook that touches the cost
    function. Each assert guards one physical fact. Raises AssertionError on
    failure, prints a pass line otherwise."""
    # 1. Symmetry: cost is even in dphi.
    assert np.allclose(cost_C(0.5, 0.3), cost_C(0.5, -0.3)), "cost not symmetric"
    # 2. Minimum value of the normalized cost is -1.
    assert abs(cost_norm(0.5, 0.0) + 1.0) < 1e-12, "normalized min != -1"
    # 3. Minimum sits at dphi = 0.
    grid = np.linspace(-np.pi, np.pi, 4001)
    assert abs(grid[np.argmin(cost_C(0.5, grid))]) < 1e-2, "min not at dphi=0"
    # 4. r -> 0 removes phase dependence (no squeezing, no signal).
    assert abs(cost_C(1e-6, 0.0) - cost_C(1e-6, 1.0)) < 1e-6, "r->0 still phase dep"
    # 5. Curvature grows with squeezing (narrower valley).
    assert f_curvature(N_of_r(0.74)) > f_curvature(N_of_r(0.18)), "curvature not monotonic"
    # 6. Parametric link round-trips.
    assert abs(r_from_gain(gain_from_r(0.74)) - 0.74) < 1e-9, "G<->r round-trip failed"
    if verbose:
        print("sanity_checks passed: symmetry, min=-1, min@0, r->0, "
              "curvature monotonic, G<->r round-trip.")
    return True


if __name__ == "__main__":
    sanity_checks()

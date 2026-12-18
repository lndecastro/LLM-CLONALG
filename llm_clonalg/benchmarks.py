"""Continuous benchmark functions.

The functions follow the definitions of the noiseless BBOB testbed
(Hansen et al., "Real-parameter black-box optimization benchmarking 2009:
Noiseless functions definitions", INRIA RR-6829), with two simplifications
that make the error f(x) - f* directly observable: the optimal value is
f* = 0 and the instance-specific optimum x* and rotations are generated from
a NumPy seed (``instance``) instead of the COCO generator. The search domain
is [-5, 5]^D for every function, as in BBOB.

If the optional package ``coco-experiment`` (module ``cocoex``) is
installed, :func:`make_coco_problem` wraps the official BBOB functions; note
that COCO hides f*, so only raw f values are available in that case.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List

import numpy as np

LOWER, UPPER = -5.0, 5.0


# --------------------------------------------------------------------------
# BBOB transformations
# --------------------------------------------------------------------------
def t_osz(x: np.ndarray) -> np.ndarray:
    """Oscillation transformation T_osz."""
    x = np.asarray(x, dtype=float)
    xhat = np.where(x != 0, np.log(np.abs(x) + (x == 0)), 0.0)
    c1 = np.where(x > 0, 10.0, 5.5)
    c2 = np.where(x > 0, 7.9, 3.1)
    return np.sign(x) * np.exp(xhat + 0.049 * (np.sin(c1 * xhat) + np.sin(c2 * xhat)))


def t_asy(x: np.ndarray, beta: float) -> np.ndarray:
    """Asymmetry transformation T_asy^beta."""
    x = np.asarray(x, dtype=float)
    d = x.size
    i = np.arange(d)
    expo = 1.0 + beta * (i / max(d - 1, 1)) * np.sqrt(np.clip(x, 0, None))
    return np.where(x > 0, np.power(np.clip(x, 0, None), expo), x)


def lambda_diag(alpha: float, d: int) -> np.ndarray:
    """Diagonal of the ill-conditioning matrix Lambda^alpha."""
    i = np.arange(d)
    return alpha ** (0.5 * i / max(d - 1, 1))


def f_pen(x: np.ndarray) -> float:
    return float(np.sum(np.clip(np.abs(x) - 5.0, 0, None) ** 2))


def random_rotation(d: int, rng: np.random.Generator) -> np.ndarray:
    """Orthogonal matrix from the QR decomposition of a Gaussian matrix."""
    a = rng.standard_normal((d, d))
    q, r = np.linalg.qr(a)
    return q * np.sign(np.diag(r))


# --------------------------------------------------------------------------
# Problem container
# --------------------------------------------------------------------------
@dataclass
class Problem:
    """A box-constrained minimization problem with known optimum f* = 0."""

    name: str
    dim: int
    func: Callable[[np.ndarray], float]
    lower: np.ndarray
    upper: np.ndarray
    instance: int = 1
    description: str = ""
    n_evals: int = field(default=0, init=False)

    def __call__(self, x: np.ndarray) -> float:
        self.n_evals += 1
        return float(self.func(np.asarray(x, dtype=float)))

    @property
    def id(self) -> str:
        return f"{self.name}_d{self.dim:02d}_i{self.instance:02d}"


def _make(fid: int, d: int, instance: int) -> tuple[Callable, str, str]:
    rng = np.random.default_rng(10_000 * fid + instance)
    xopt = rng.uniform(-4, 4, d)
    R = random_rotation(d, rng)
    Q = random_rotation(d, rng)
    cond = 10.0 ** (6.0 * np.arange(d) / max(d - 1, 1))
    lam10 = lambda_diag(10.0, d)

    if fid == 1:
        def f(x):
            z = x - xopt
            return np.sum(z ** 2)
        return f, "sphere", "Sphere (separable, unimodal)"
    if fid == 2:
        def f(x):
            z = t_osz(x - xopt)
            return np.sum(cond * z ** 2)
        return f, "ellipsoid", "Separable ellipsoid, condition 1e6"
    if fid == 3:
        def f(x):
            z = lam10 * t_asy(t_osz(x - xopt), 0.2)
            return 10.0 * (d - np.sum(np.cos(2 * np.pi * z))) + np.sum(z ** 2)
        return f, "rastrigin", "Separable Rastrigin (multimodal)"
    if fid == 8:
        xo = rng.uniform(-3, 3, d)
        scale = max(1.0, np.sqrt(d) / 8.0)

        def f(x):
            z = scale * (x - xo) + 1.0
            return np.sum(100.0 * (z[:-1] ** 2 - z[1:]) ** 2 + (z[:-1] - 1.0) ** 2)
        return f, "rosenbrock", "Rosenbrock (non-separable, valley)"
    if fid == 10:
        def f(x):
            z = t_osz(R @ (x - xopt))
            return np.sum(cond * z ** 2)
        return f, "rot_ellipsoid", "Rotated ellipsoid, condition 1e6"
    if fid == 15:
        def f(x):
            z = R @ (lam10 * (Q @ t_asy(t_osz(R @ (x - xopt)), 0.2)))
            return 10.0 * (d - np.sum(np.cos(2 * np.pi * z))) + np.sum(z ** 2)
        return f, "rot_rastrigin", "Rotated Rastrigin (multimodal, non-separable)"
    if fid == 17:
        def f(x):
            z = lam10 * (Q @ t_asy(R @ (x - xopt), 0.5))
            s = np.sqrt(z[:-1] ** 2 + z[1:] ** 2)
            val = np.mean(np.sqrt(s) + np.sqrt(s) * np.sin(50.0 * s ** 0.2) ** 2)
            return val ** 2 + 10.0 * f_pen(x)
        return f, "schaffers", "Schaffers F7 (multimodal, moderate conditioning)"
    if fid == 19:
        scale = max(1.0, np.sqrt(d) / 8.0)
        # optimum at z = 1  <=>  x* = R^T (1 - 0.5) / scale
        xo = R.T @ (np.full(d, 0.5) / scale)

        def f(x):
            z = scale * (R @ (x - xo)) + 1.0
            s = 100.0 * (z[:-1] ** 2 - z[1:]) ** 2 + (z[:-1] - 1.0) ** 2
            return 10.0 * np.mean(s / 4000.0 - np.cos(s)) + 10.0
        return f, "griewank_rosen", "Composite Griewank-Rosenbrock F8F2 (multimodal)"
    raise ValueError(f"Unsupported function id {fid}")


#: Function ids available (BBOB numbering).
FUNCTION_IDS: List[int] = [1, 2, 3, 8, 10, 15, 17, 19]


def make_problem(fid: int, dim: int, instance: int = 1) -> Problem:
    if dim < 2:
        raise ValueError("dim must be >= 2")
    func, name, desc = _make(fid, dim, instance)
    return Problem(
        name=f"f{fid:02d}_{name}",
        dim=dim,
        func=func,
        lower=np.full(dim, LOWER),
        upper=np.full(dim, UPPER),
        instance=instance,
        description=desc,
    )


def make_suite(fids=None, dims=(2, 10), instance: int = 1) -> List[Problem]:
    fids = FUNCTION_IDS if fids is None else fids
    return [make_problem(f, d, instance) for d in dims for f in fids]


def make_coco_problem(fid: int, dim: int, instance: int = 1) -> Problem:  # pragma: no cover
    """Wrap an official BBOB problem from ``cocoex`` (raw f values only)."""
    import cocoex

    suite = cocoex.Suite(
        "bbob", "", f"dimensions:{dim} function_indices:{fid} instance_indices:{instance}"
    )
    prob = next(iter(suite))
    return Problem(
        name=f"bbob_f{fid:02d}",
        dim=dim,
        func=lambda x: prob(x),
        lower=np.asarray(prob.lower_bounds, dtype=float),
        upper=np.asarray(prob.upper_bounds, dtype=float),
        instance=instance,
        description=prob.name,
    )

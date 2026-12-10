"""Utilities for PySR expressions: free-constant re-fitting, protected evaluation
and structural comparison.

PySR's Julia backend protects `log` and `sqrt`:
    log(x)  ->  log(|x| + 1e-9)
    sqrt(x) ->  sqrt(|x|)
We mirror that exactly so that re-fitted constants are evaluated on the same
function the search actually optimised. `exp` is evaluated with its argument
clipped to [-60, 60] so that a free constant driving the exponent cannot turn a
refit residual into an Inf/NaN.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "6")
os.environ.setdefault("JULIA_NUM_THREADS", "6")

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

EPS = 1e-9
EXP_CLIP = 60.0


def _plog(v):
    return np.log(np.abs(v) + EPS)


def _psqrt(v):
    return np.sqrt(np.abs(v))


def _pexp(v):
    return np.exp(np.clip(v, -EXP_CLIP, EXP_CLIP))


_MODS = [{"log": _plog, "sqrt": _psqrt, "abs": np.abs, "exp": _pexp,
          "square": lambda v: np.asarray(v) ** 2,
          "log10": lambda v: np.log10(np.abs(v) + EPS)}, "numpy"]


def parametrize(expr):
    """Replace numeric literals by free symbols.

    Numbers sitting in an exponent position are always kept fixed: a free
    exponent makes the fit ill-conditioned (negative bases give NaN).
    Returns (expr_with_params, params, x0).
    """
    params, x0 = [], []

    def walk(node, as_exponent=False):
        if isinstance(node, sp.Pow):
            base = walk(node.base)
            exp = walk(node.exp, as_exponent=True)
            return base ** exp
        if node.is_Number:
            keep = as_exponent or (node.is_Integer and int(node) in (0, 1))
            if keep:
                return node
            s = sp.Symbol(f"c{len(params)}", real=True)
            params.append(s)
            x0.append(float(node))
            return s
        if node.is_Symbol:
            return node
        if not node.args:
            return node
        return node.func(*[walk(a) for a in node.args])

    pexpr = walk(sp.sympify(expr))
    return pexpr, params, np.asarray(x0, dtype=float)


def make_evaluator(pexpr, variables):
    """Return f(X, theta) -> ndarray, with X (n, d) and theta the free constants."""
    symbols = list(variables) + [sp.Symbol(f"c{i}", real=True)
                                 for i in range(_count_c(pexpr))]
    f = sp.lambdify(symbols, pexpr, modules=_MODS)
    nvar = len(variables)

    def evaluate(X, theta):
        X = np.asarray(X, dtype=float)
        cols = [X[:, j] for j in range(nvar)]
        args = cols + [np.asarray(theta, dtype=float).ravel()[i]
                       for i in range(len(theta))]
        with np.errstate(all="ignore"):
            out = f(*args)
        out = np.asarray(out, dtype=float)
        if out.ndim == 0:
            out = np.full(X.shape[0], float(out))
        return out

    return evaluate


def _count_c(pexpr):
    names = {s.name for s in pexpr.free_symbols if s.name.startswith("c")
             and s.name[1:].isdigit()}
    return len(names)


def structural_key(expr_sympy):
    """Constant-free canonical string of the expression shape."""
    e = sp.sympify(expr_sympy)
    reps = {}
    for a in sorted(e.atoms(sp.Number), key=lambda z: str(z)):
        if not a.is_Integer or int(a) not in (0, 1):
            reps[a] = sp.Symbol("C")
    return str(e.xreplace(reps))


def refit_constants(pexpr, variables, X, y, x0=None, max_nfev=400, n_starts=1,
                    seed=42, extra_starts=None):
    """Least-squares refit of the free constants on (X, y).

    With n_starts > 1 the fit is multi-start: the PySR constants, a unit start
    and random perturbations of the PySR constants are all tried and the set
    with the lowest training SSE is kept (guards against the degenerate local
    minima that ratios and sqrt/exp produce). `extra_starts` lets the caller
    seed the fit with constant sets that are already known to be good (for
    example the per-fold constants from the cross-validation).
    """
    ev = make_evaluator(pexpr, variables)
    npar = _count_c(pexpr)
    if x0 is None:
        x0 = np.ones(npar)
    x0 = np.asarray(x0, dtype=float).ravel()
    if x0.size != npar:
        x0 = np.ones(npar)

    def resid(theta):
        p = ev(X, theta)
        p = np.nan_to_num(p, nan=1e6, posinf=1e6, neginf=-1e6)
        return np.clip(p - y, -1e6, 1e6)

    def sse(theta):
        p = ev(X, theta)
        p = np.nan_to_num(p, nan=np.inf, posinf=np.inf, neginf=-np.inf)
        if not np.all(np.isfinite(p)):
            return np.inf
        return float(np.sum((p - y) ** 2))

    starts = [x0]
    if extra_starts:
        for s in extra_starts:
            s = np.asarray(s, dtype=float).ravel()
            if s.size == npar and np.all(np.isfinite(s)):
                starts.append(s)
    if npar and n_starts > 1:
        rng = np.random.default_rng(seed)
        starts.append(np.ones(npar))
        for k in range(n_starts - 2):
            scale = 10.0 ** rng.integers(-2, 2)
            starts.append(x0 * scale * (1.0 + 0.5 * rng.standard_normal(npar)))

    best_theta, best_sse = x0, sse(x0)
    for s in starts:
        try:
            sol = least_squares(resid, s, max_nfev=max_nfev, loss="linear")
            cand = sol.x
        except Exception:
            cand = s
        v = sse(cand)
        if np.isfinite(v) and v < best_sse:
            best_theta, best_sse = cand, v
    return best_theta


def physical_sanity(pexpr, variables, X, n_samples=4000, seed=0, theta=None):
    """Evaluate over the [1,99] percentile box of the features and report finite-ness."""
    rng = np.random.default_rng(seed)
    lo = np.nanpercentile(X, 1, axis=0)
    hi = np.nanpercentile(X, 99, axis=0)
    lo = np.where(np.isfinite(lo), lo, 0.0)
    hi = np.where(np.isfinite(hi), hi, 1.0)
    hi = np.where(hi > lo, hi, lo + 1.0)
    Xs = rng.uniform(lo, hi, size=(n_samples, X.shape[1]))
    if theta is None or len(np.atleast_1d(theta)) != _count_c(pexpr):
        theta = np.ones(_count_c(pexpr))
    ev = make_evaluator(pexpr, variables)
    with np.errstate(all="ignore"):
        v = ev(Xs, theta)
    finite = np.isfinite(v)
    frac = float(finite.mean())
    if finite.any():
        maxabs = float(np.nanmax(np.abs(v[finite])))
        p1, p50, p99 = (float(x) for x in np.nanpercentile(v[finite], [1, 50, 99]))
    else:
        maxabs, p1, p50, p99 = float("inf"), float("nan"), float("nan"), float("nan")
    return {"finite_fraction": frac, "max_abs_pred": maxabs,
            "pred_p1": p1, "pred_p50": p50, "pred_p99": p99,
            "n_probe": int(n_samples),
            "pass": bool(frac >= 0.999 and np.isfinite(maxabs) and maxabs < 1e6)}

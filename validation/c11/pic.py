"""Partial informational correlation (Sharma and Mehrotra, 2014), the third published rule of the comparison
(docs/methods.md, Appendix G, G.8), implemented from the papers.

- Partial information, Sharma and Mehrotra (2014), Eq. 4: PI(X, P | Z) = MI(X, P, Z) - MI(X, Z) - MI(P, Z) + MI(Z),
  each MI the sample mean of the log ratio of a joint density to the product of single-variable densities
  (their Eq. 2 and paragraph 8). The single-variable densities cancel (their paragraph 13), so
      PI = mean_i log[ f(x_i, p_i, z_i) f(z_i) / ( f(x_i, z_i) f(p_i, z_i) ) ],
  and with Z empty, PI = MI(X, P) = mean_i log[ f(x_i, p_i) / ( f(x_i) f(p_i) ) ].
- Densities: the Gaussian kernel estimate at the sample points with the sample covariance S of each variable set
  (Sharma, 2000, Eq. 5) and the Gaussian reference bandwidth lam = (4 / (d + 2))^(1 / (d + 4)) n^(-1 / (d + 4))
  (Sharma, 2000, Eq. 6), d the dimension of the set. No multiplier, no transform (raw flows). The density at
  each sample leaves that sample out (the papers do not say). With the sample's own kernel left in, the
  estimate of PI for a redundant candidate is strongly biased upward, and the authors' own known answers are not
  reproduced: in their AR1 case (Sharma and Mehrotra, 2014, Table 2), lag 2 given lag 1 is selected in 3% of
  samples, which leaving the sample out reproduces and leaving it in does not (it is selected in every sample).
- PIC = sqrt(1 - exp(-2 PI)) (Sharma and Mehrotra, 2014, Eq. 5), PI below zero read as no dependence.
- Selection (Sharma and Mehrotra, 2014, paragraphs 23-27): forward stepwise; the candidate with the highest PIC
  is added if significant, and selection stops at the first step whose best candidate is not. Z starts with the
  predictors identified beforehand (their Z, paragraph 10: "a preidentified predictor variable or vector"),
  empty when there are none. In the comparison these are the method's seasonal phase (docs/methods.md, G.8),
  which are never candidates and stay in Z throughout.
- Significance: the randomization test, which the authors recommend where Gaussian residuals are doubtful
  (Sharma and Mehrotra, 2014, paragraph 48): the best candidate is randomly rearranged, so as to remove its
  dependence (Sharma, 2000, Section 3.3), 100 times (May et al., 2008), and it is significant if its PI exceeds
  the 95th percentile of the rearranged PIs (Sharma, 2000).
- A candidate whose set with Z has a singular sample covariance (an exact linear function of the selected
  formulations, such as the composite once all its parts are selected) is predictable by Z, which the measure
  eliminates (Sharma and Mehrotra, 2014, paragraph 15): it is not eligible at that step. If no candidate is
  eligible, selection stops.

The kernel sums run in C (pic_kernel.c): the library named by PIC_LIB (the container builds it), or one compiled
on first use with gcc. Where neither exists (no C compiler, as on a Windows host), the same sums are computed in
numpy (_numpy_log_sums), more slowly; both are exact pairwise sums of the same terms.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile

import numpy as np

N_SHUFFLES = 100
PERCENTILE = 95.0
_SRC = os.path.join(os.path.dirname(__file__), "pic_kernel.c")
_LIB = None


_NO_LIB = object()


def _lib():
    """The C library, or None where none is given and none can be compiled."""
    global _LIB
    if _LIB is None:
        path = os.environ.get("PIC_LIB")
        if not path or not os.path.exists(path):
            src = open(_SRC, "rb").read()
            path = os.path.join(tempfile.gettempdir(), f"pic_kernel_{hashlib.sha1(src).hexdigest()[:12]}.so")
            if not os.path.exists(path):
                tmp = f"{path}.{os.getpid()}"
                try:
                    subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", tmp, _SRC, "-lm"], check=True,
                                   capture_output=True)
                    os.replace(tmp, path)
                except (OSError, subprocess.CalledProcessError):
                    _LIB = _NO_LIB
                    return None
        lib = ctypes.CDLL(path)
        lib.kernel_sums.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_double,
                                    ctypes.POINTER(ctypes.c_double)]
        lib.kernel_sums.restype = None
        lib.row_log_sum.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_double,
                                    ctypes.c_int]
        lib.row_log_sum.restype = ctypes.c_double
        _LIB = lib
    return None if _LIB is _NO_LIB else _LIB


def _numpy_log_sums(u: np.ndarray, lam: float, chunk: int = 512) -> np.ndarray:
    """log sum_{j != i} exp(-|u_i - u_j|^2 / (2 lam^2)) for every i, by log-sum-exp (no underflow)."""
    from scipy.special import logsumexp
    n = u.shape[0]
    sq = np.einsum("ij,ij->i", u, u)
    out = np.empty(n)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        d2 = np.maximum(sq[a:b, None] + sq[None, :] - 2.0 * u[a:b] @ u.T, 0.0)
        d2[np.arange(b - a), np.arange(a, b)] = np.inf          # the sample itself left out
        out[a:b] = logsumexp(-d2 / (2.0 * lam * lam), axis=1)
    return out


def bandwidth(n: int, d: int) -> float:
    """The Gaussian reference bandwidth, Sharma (2000), Eq. 6."""
    return (4.0 / (d + 2)) ** (1.0 / (d + 4)) * n ** (-1.0 / (d + 4))


class Singular(Exception):
    """The variable set's sample covariance is singular."""


def log_density(v) -> np.ndarray:
    """log f at every sample of the variable set v (n by d), each sample left out: Sharma (2000), Eqs. 5-6."""
    v = np.asarray(v, float)
    if v.ndim == 1:
        v = v[:, None]
    n, d = v.shape
    s = np.atleast_2d(np.cov(v, rowvar=False))
    try:
        low = np.linalg.cholesky(s)
    except np.linalg.LinAlgError:
        raise Singular
    if np.min(np.diag(low)) <= 1e-10 * np.sqrt(np.max(np.diag(s))):
        raise Singular
    u = np.ascontiguousarray(np.linalg.solve(low, (v - v.mean(axis=0)).T).T)
    lam = bandwidth(n, d)
    lib = _lib()
    if lib is None:
        log_sum = _numpy_log_sums(u, lam)
    else:
        out = np.empty(n)
        up = u.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        lib.kernel_sums(up, n, d, lam, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        with np.errstate(divide="ignore"):
            log_sum = np.log(out)
        for i in np.flatnonzero(out < 1e-280):         # every term underflows: the sum relative to the nearest
            log_sum[i] = lib.row_log_sum(up, n, d, lam, int(i))
    log_det = 2.0 * np.sum(np.log(np.diag(low)))
    return log_sum - np.log(n - 1) - 0.5 * d * np.log(2 * np.pi) - d * np.log(lam) - 0.5 * log_det


def pic(pi: float) -> float:
    """Sharma and Mehrotra (2014), Eq. 5."""
    return float(np.sqrt(1.0 - np.exp(-2.0 * max(pi, 0.0))))


class _Step:
    """The densities of one step that do not depend on the candidate: f(x, z) and f(z), or f(x) when Z is empty."""

    def __init__(self, x, z):
        self.x, self.z = x, z
        if z is None:
            self.lx = log_density(x)
        else:
            self.lxz, self.lz = log_density(np.column_stack([x, z])), log_density(z)

    def pi(self, p, lp=None):
        """PI(X, P | Z), or None where the set of P and Z has a singular covariance. lp: log f(p) when Z is
        empty, if known (a rearrangement only permutes it)."""
        x, z = self.x, self.z
        try:
            if z is None:
                lp = log_density(p) if lp is None else lp
                return float(np.mean(log_density(np.column_stack([x, p])) - self.lx - lp))
            # [x, z, p] and [z, p]: the order of the next step's sets (Z with P appended), so a candidate that
            # passes here cannot make the next step's Z singular (the density is the same in any column order;
            # the check for a singular covariance, on the Cholesky factor's diagonal, is not)
            lxpz = log_density(np.column_stack([x, z, p]))
            lpz = log_density(np.column_stack([z, p]))
        except Singular:
            return None
        return float(np.mean(lxpz + self.lz - self.lxz - lpz))


def stepwise(x, candidates: dict, rng, n_shuffles: int = N_SHUFFLES, percentile: float = PERCENTILE, given=None):
    """(selected, trace). x: the response; candidates: {name: series}; rng: numpy Generator for the
    rearrangements; given: predictors identified beforehand (n, or n by k), in Z from the first step and never
    selected (None: Z starts empty). trace: one dict per step (best, pi, pic, threshold, added)."""
    x = np.asarray(x, float)
    cand = {k: np.asarray(v, float) for k, v in candidates.items()}
    base = [] if given is None else [np.asarray(given, float).reshape(len(x), -1)]
    selected, trace = [], []
    while len(selected) < len(cand):
        cols = base + [cand[k][:, None] for k in selected]
        z = None if not cols else np.column_stack(cols)
        try:
            step = _Step(x, z)
        except Singular:                                   # not expected (see _Step.pi); stop rather than fail
            trace.append({"best": None, "pi": None, "pic": None, "threshold": None, "added": False,
                          "note": "the selected set's covariance is singular"})
            break
        rest = [k for k in cand if k not in selected]
        lps = {k: log_density(cand[k]) for k in rest} if z is None else {}
        pis = {k: step.pi(cand[k], lps.get(k)) for k in rest}
        eligible = [k for k in rest if pis[k] is not None]
        if not eligible:
            trace.append({"best": None, "pi": None, "pic": None, "threshold": None, "added": False})
            break
        best = max(eligible, key=lambda k: pis[k])
        null = []
        for _ in range(n_shuffles):
            idx = rng.permutation(len(x))
            v = step.pi(cand[best][idx], None if z is not None else lps[best][idx])
            null.append(0.0 if v is None else v)          # singular only if the rearranged set is degenerate
        thr = float(np.percentile(null, percentile))
        added = pis[best] > thr
        trace.append({"best": best, "pi": pis[best], "pic": pic(pis[best]), "threshold": thr, "added": bool(added)})
        if not added:
            break
        selected.append(best)
    return selected, trace

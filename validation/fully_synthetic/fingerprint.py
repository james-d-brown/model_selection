"""Fingerprints of what a stored result depends on, so a cached answer or a kept selection run is never
reused after its construction or its code has changed.

construction_id(g): the installed constructions/<g>.npz's content (every array's name, dtype, shape and bytes, the
metadata included), whatever the file's own bytes (a re-saved identical construction keeps its id).

code_id(modules, extra): the code's syntax tree with comments and docstrings left out, so an edit to wording keeps
the id and an edit to what the code does changes it. Answers: ANSWER_MODULES and ondemand.compute; selection runs'
records: GENERATOR_MODULES.
"""
from __future__ import annotations

import ast
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ANSWER_MODULES = ("answers", "zero_answers", "censored_ff", "construction", "flowmap")
GENERATOR_MODULES = ("construction", "flowmap", "freeform_exact")
_ids = {}


def _npz_path(g):
    return os.path.join(HERE, "data", "constructions", f"{g}.npz")


def construction_id(g):
    """16 hex digits; 'absent' when the basin has no construction (test basins)."""
    p = _npz_path(g)
    if not os.path.exists(p):
        return "absent"
    st = os.stat(p)
    key = ("con", p, st.st_mtime_ns, st.st_size)
    if key not in _ids:
        import numpy as np
        h = hashlib.sha256()
        with np.load(p, allow_pickle=False) as z:
            for name in sorted(z.files):
                a = np.ascontiguousarray(z[name])
                h.update(name.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
                h.update(a.tobytes())
        _ids[key] = h.hexdigest()[:16]
    return _ids[key]


def _targets(node):
    """The names an assignment binds (a, or a, b = ...)."""
    out = set()
    for t in node.targets:
        out |= {getattr(e, "id", None) for e in (t.elts if isinstance(t, ast.Tuple) else [t])}
    return out


def _source_tree(path, function=None):
    """The code of a module, or of its named top-level functions, classes and assignments, with comments and
    docstrings left out and blank lines and trailing spaces dropped. It is built from the source text and the
    positions Python reports (identical in every Python version since 3.8), so the same code gives the same
    fingerprint whatever the interpreter; an edit to wording keeps it and an edit to what the code does changes it."""
    import io
    import tokenize
    src = open(path, encoding="utf-8").read()
    lines = src.splitlines(keepends=True)
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln))
    pos = lambda row, col: starts[row - 1] + col
    cut = []                                                     # character ranges to leave out
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            cut.append((pos(*tok.start), pos(*tok.end)))
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                d = body[0]
                cut.append((pos(d.lineno, d.col_offset), pos(d.end_lineno, d.end_col_offset)))
    chars = list(src)
    for a, b in cut:
        for i in range(a, b):
            if chars[i] != "\n":
                chars[i] = " "
    clean = "".join(chars).splitlines()
    if function is None:
        keep = [(1, len(clean))]
    else:
        names = set(function) if isinstance(function, tuple) else {function}
        keep = [(n.lineno, n.end_lineno) for n in tree.body
                if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names)
                or (isinstance(n, ast.Assign) and names & _targets(n))]
    out = []
    for a, b in keep:
        out += [ln.rstrip() for ln in clean[a - 1:b] if ln.strip()]
    return "\n".join(out)


def code_id(modules, extra=()):
    """16 hex digits over the modules (names in this folder) and extra (module, function) pairs."""
    parts = [(m, None) for m in modules] + list(extra)
    stamp = []
    for m, fn in parts:
        p = os.path.join(HERE, f"{m}.py")
        st = os.stat(p)
        stamp.append((p, fn, st.st_mtime_ns, st.st_size))
    key = ("code", tuple(stamp))
    if key not in _ids:
        h = hashlib.sha256()
        for m, fn in parts:
            h.update(f"{m}:{fn!r}".encode())
            h.update(_source_tree(os.path.join(HERE, f"{m}.py"), fn).encode())
        _ids[key] = h.hexdigest()[:16]
    return _ids[key]


def answer_code_id():
    # ondemand.compute and what it uses there (checked 28 Dec: _construction, FLOOR, TOL)
    return code_id(ANSWER_MODULES, extra=(("ondemand", ("compute", "_construction", "FLOOR", "TOL")),))


def generator_code_id():
    return code_id(GENERATOR_MODULES)


# What determines a construction (build.py's fitting steps and settings, and what they use): a construction records
# this fingerprint when it is built, so a change to any of it shows the committed constructions as stale
# (Construction.stale) until they are rebuilt. The checks in build.py (check, check_day_maps, check_observations,
# tolerance_change) are not part of it.
BUILD_FUNCTIONS = ("HALF", "K_HERMITE", "HARMONICS", "SMOOTH", "MIN_FLOOR", "read_record", "_standardized", "_window",
                   "record_targets", "record_lag1", "record_dry_lag1", "smooth_targets", "_hermite_basis",
                   "hermite_coefficients", "hermite_censored", "coefficients", "model_analysis", "invert", "rows",
                   "unrows", "score_corr", "fit_day", "fit_sameday", "simulated", "refit_ls", "fit_sameday_censored",
                   "floor_rule", "contraction", "_GL_X", "bvn_lower", "fit_transition", "corr_ds", "gamma_noise", "size",
                   "calibrate_nulls")
CONSTRUCTION_FUNCTIONS = ("N_DAYS", "ar_parts", "smoothing", "_w0_value", "_Fit", "Construction", "calendar_day",
                          "_scores_transition", "_scores")


def build_code_id():
    """16 hex digits over the code that determines a construction."""
    season = os.path.join(os.path.dirname(HERE), "synthetic", "season_spline.py")
    parts = [(os.path.join(HERE, "build.py"), BUILD_FUNCTIONS), (os.path.join(HERE, "construction.py"),
             CONSTRUCTION_FUNCTIONS), (os.path.join(HERE, "flowmap.py"), None), (season, None)]
    h = hashlib.sha256()
    for p, fn in parts:
        h.update(f"{os.path.basename(p)}:{fn!r}".encode())
        h.update(_source_tree(p, fn).encode())
    return h.hexdigest()[:16]


def file_sha256(path):
    """The SHA-256 of a file's bytes (a benchmark file: the data a construction was fitted to)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

"""The public library interface of HALO: what ``import halosaxs`` offers to a script or a notebook.

Every function here is a thin wrapper over the engine (``halosaxs.core``): it holds no fitting, selection or
reduction logic of its own, so a script, the command line and the desktop interface give the same numbers.
The names in ``__all__`` are the stable interface; the engine modules remain importable for finer control, but
their functions can change between versions.

Units everywhere: q in 1/Å, I in 1/cm (absolute), lengths in Å inside fits and in nm in the reported tables,
contrast in 1e10 cm^-2, densities in g/cm^3.

    import halosaxs as hs

    ref = hs.read_curve("parent.dat")
    smp = hs.read_curve("sample.dat")
    fit = hs.fit_series([ref, smp], references={smp.name: ref.name})
    print(fit.summary().T)
    print(fit.verdict(smp.name))
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from halosaxs.core.curve import Curve
from halosaxs.core.fit_workflow import CurveInput, CurveResult, WorkflowOptions, WorkflowResult
from halosaxs.core.holder import HolderOptions

FitOptions = WorkflowOptions            # the options of the fitting workflow, under its public name
PathLike = Union[str, "os.PathLike[str]"]
Log = Callable[[str], None]


def _quiet(_msg: str) -> None:
    return None


# ------------------------------------------------------------------------------------------------ curves
def read_curve(path: PathLike, q_unit: Optional[str] = None, q_col: Optional[str] = None, i_col: Optional[str] = None,
               sigma_col: Optional[str] = None, dq_col: Optional[str] = None, name: Optional[str] = None,
               log: Log = print) -> Curve:
    """Read one reduced curve from a text table.

    Named columns are used when the file has them, else the columns are read by position (q, I, sigma, dQ).
    ``q_unit`` (``"1/A"`` or ``"1/nm"``) declares the unit of q when the column name does not; nothing is converted
    on a guess. Rows without a positive q and a number for I are dropped and counted. The resolved path, the number
    of points, the q range and the count of dropped rows are passed to ``log``.
    """
    from halosaxs.core.loader import load_any_curve

    path = os.path.abspath(os.fspath(path))
    curve = load_any_curve(path, q_col=q_col, i_col=i_col, sigma_col=sigma_col, dq_col=dq_col, q_unit=q_unit)
    if name is not None:
        curve.name = str(name)
    md = curve.metadata or {}
    log(f"read {path}: {curve.q.size} points, q {curve.q.min():.4g}-{curve.q.max():.4g} 1/A, "
        f"sigma {'yes' if curve.sigma is not None else 'no (3 % of I will be used)'}, "
        f"dQ {'yes' if md.get('dq') is not None else 'no'}, {int(md.get('n_dropped') or 0)} row(s) dropped"
        f"{', read by position' if md.get('positional') else ''}"
        f"{', ' + str(md['q_unit_converted']) if md.get('q_unit_converted') else ''}")
    return curve


def make_curve(q_inv_A, i_cm1, sigma_cm1=None, dq_inv_A=None, name: str = "curve") -> Curve:
    """A curve from arrays already in memory: q in 1/Å, I and sigma in 1/cm, dQ (Gaussian sigma) in 1/Å.

    The arrays must have the same length, q must be positive and increasing, I finite; this is checked, and nothing
    is dropped or sorted here.
    """
    q = np.asarray(q_inv_A, dtype=float)
    i = np.asarray(i_cm1, dtype=float)
    if q.ndim != 1 or q.shape != i.shape:
        raise ValueError(f"q and I must be one-dimensional arrays of the same length, not {q.shape} and {i.shape}")
    if not (np.all(np.isfinite(q)) and np.all(q > 0) and np.all(np.diff(q) > 0)):
        raise ValueError("q must be finite, positive and strictly increasing")
    if not np.all(np.isfinite(i)):
        raise ValueError("I must be finite")
    sigma = None if sigma_cm1 is None else np.asarray(sigma_cm1, dtype=float)
    dq = None if dq_inv_A is None else np.asarray(dq_inv_A, dtype=float)
    for label, arr in (("sigma", sigma), ("dQ", dq)):
        if arr is not None and arr.shape != q.shape:
            raise ValueError(f"{label} must have the length of q ({q.size}), not {arr.shape}")
    return Curve(q=q, intensity=i, sigma=sigma, name=str(name),
                 metadata={"dq": dq, "columns": {}, "n_dropped": 0, "q_unit_converted": None})


# ------------------------------------------------------------------------------------------------ fitting
@dataclass
class SeriesFit:
    """The result of :func:`fit_series`: the engine's result object with its inputs, and the tables read from it."""
    result: WorkflowResult
    inputs: List[CurveInput]
    robustness_table: Optional[pd.DataFrame] = field(default=None)

    @property
    def names(self) -> List[str]:
        return list(self.result.curves)

    def curve(self, name: str) -> CurveResult:
        """The engine's full result of one curve: every candidate fit, the gate, the reasons, the derived values."""
        if name not in self.result.curves:
            raise KeyError(f"no curve named {name!r}; known: {self.names}")
        return self.result.curves[name]

    def summary(self) -> pd.DataFrame:
        """One row per curve: gate, retained model, chi2_red, dBIC, next best model, derived quantities (nm)."""
        from halosaxs.core.fit_workflow import summary_table
        return summary_table(self.result)

    def candidates(self) -> pd.DataFrame:
        """Every candidate of every curve with its verdict and the recorded reason."""
        from halosaxs.core.fit_workflow import comparison_table
        return comparison_table(self.result)

    def parameters(self) -> pd.DataFrame:
        """Every parameter of every candidate: value, standard error, bounds, at-bound flag."""
        from halosaxs.core.fit_workflow import parameters_table
        return parameters_table(self.result)

    def fitted_curve(self, name: str, candidate: Optional[str] = None) -> pd.DataFrame:
        """q, I, model, normalised residual and one column per component, for the retained model or ``candidate``."""
        from halosaxs.core.fit_workflow import curve_table
        return curve_table(self.curve(name), candidate)

    def structure_detected(self, name: str) -> bool:
        """True when a structural model was retained; False when the curve keeps its base."""
        cr = self.curve(name)
        return cr.retained != cr.base

    def verdict(self, name: str) -> str:
        """One factual sentence for one curve, in the engine's terms. No size is given for a base-retained curve."""
        from halosaxs.core.fit_workflow import FAMILY_TITLES, parse_key
        cr = self.curve(name)
        if cr.gate.method == "is reference":
            return f"{name}: used as a reference; fitted with its base ({cr.base}) only."
        if not self.structure_detected(name):
            why = "the gate did not pass" if not cr.gate.passed else "no structural candidate passed the selection rules"
            return f"{name}: no structure detected ({why}); base {cr.base} retained."
        family = parse_key(cr.retained, cr.base)[0]
        title = FAMILY_TITLES.get(family, family)
        s = self.summary().set_index("curve").loc[name]
        nxt, d = s.get("next_best"), s.get("dBIC_next_minus_retained")
        tail = ""
        if isinstance(nxt, str) and nxt and pd.notna(d) and float(d) < float(self.result.options.dbic_min):
            tail = f" The data do not distinguish it from {nxt} (dBIC {float(d):.1f} < {self.result.options.dbic_min:g})."
        return (f"{name}: {cr.retained} retained ({title}), chi2_red {float(s['chi2_red']):.2f}, "
                f"dBIC {float(s['dBIC_retained_vs_base']):.1f} against the base {cr.base}.{tail}")

    def check_robustness(self, variants: Sequence[str] = ("stat", "qmax", "noedge", "nosmear"),
                         progress=None) -> pd.DataFrame:
        """Refit the retained models on perturbed data; the table is kept in ``robustness_table`` and returned."""
        from halosaxs.core.fit_workflow import robustness
        self.robustness_table = robustness(self.result, self.inputs, tuple(variants), progress=progress)
        return self.robustness_table

    def save(self, path: PathLike) -> str:
        """Write the full result as JSON (reloadable with :func:`load_fit`)."""
        path = os.path.abspath(os.fspath(path))
        self.result.save(path)
        return path


def fit_series(curves: Sequence[Curve], references: Optional[Mapping[str, Optional[str]]] = None,
               contrasts_1e10_cm2: Optional[Mapping[str, float]] = None, options: Optional[FitOptions] = None,
               tags: Optional[Mapping[str, Mapping[str, str]]] = None, progress=None) -> SeriesFit:
    """Fit a series of curves with the HALO workflow: base, reference gate, candidates, selection.

    ``references`` maps a curve name to the name of its reference curve (which must be in ``curves``); curves that
    are references of others get no structural term. ``contrasts_1e10_cm2`` maps a curve name to the particle
    contrast, which puts spheres on an absolute scale and turns invariants into volume fractions. A curve without a
    reference is offered the structural candidates with a flag (see ``FitOptions.unreferenced``). With fewer than
    two reference curves the gate threshold is not measured from the data; the result says so.
    """
    from halosaxs.core.fit_workflow import run_workflow

    names = [c.name for c in curves]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"curve names must be unique; repeated: {dup}")
    refs = dict(references or {})
    con = dict(contrasts_1e10_cm2 or {})
    tg = {k: dict(v) for k, v in (tags or {}).items()}
    for label, mapping in (("references", refs), ("contrasts_1e10_cm2", con), ("tags", tg)):
        unknown = sorted(k for k in mapping if k not in names)
        if unknown:
            raise KeyError(f"{label}: no curve named {unknown}; known: {names}")
    for k, r in refs.items():
        if r is not None and r not in names:
            raise KeyError(f"reference {r!r} of {k!r} is not among the curves {names}")
        if r == k:
            raise ValueError(f"{k!r} cannot be its own reference")
    inputs = [CurveInput.from_curve(c, reference=refs.get(c.name), contrast=con.get(c.name), tags=tg.get(c.name, {}))
              for c in curves]
    result = run_workflow(inputs, options or FitOptions(), progress=progress)
    return SeriesFit(result=result, inputs=inputs)


def fit_curve(curve: Curve, reference: Optional[Curve] = None, contrast_1e10_cm2: Optional[float] = None,
              options: Optional[FitOptions] = None, progress=None) -> SeriesFit:
    """Fit one curve, with its reference when there is one. A single reference gives no null: the peak threshold of
    the gate falls back to 1 and the gate result carries that note. For a data-based threshold use
    :func:`fit_series` with two or more references."""
    curves = [curve] if reference is None else [reference, curve]
    refs = {} if reference is None else {curve.name: reference.name}
    con = {} if contrast_1e10_cm2 is None else {curve.name: float(contrast_1e10_cm2)}
    return fit_series(curves, references=refs, contrasts_1e10_cm2=con, options=options, progress=progress)


def load_fit(path: PathLike) -> WorkflowResult:
    """Reload a result written by :meth:`SeriesFit.save` or by the pipeline (``fits.json``)."""
    return WorkflowResult.load(os.path.abspath(os.fspath(path)))


# ------------------------------------------------------------------------------------------------ models and contrast
def list_models() -> pd.DataFrame:
    """The scattering components the engine can sum: name, title, literature reference, parameters with their
    defaults, bounds and units."""
    from halosaxs.core.models import COMPONENTS

    rows = []
    for name, cls in COMPONENTS.items():
        comp = cls()
        rows.append({"model": name, "title": comp.title, "reference": comp.reference,
                     "parameters": ", ".join(f"{p.name}={p.value:g} [{p.min:g}, {p.max:g}]{(' ' + p.unit) if p.unit else ''}"
                                             for p in comp.params())})
    return pd.DataFrame(rows)


def model_intensity(model: str, q_inv_A, dq_inv_A=None, n_nodes: int = 20, **parameters: float) -> np.ndarray:
    """I(q) of one component for the given parameters (the others at their defaults), optionally smeared with a
    Gaussian resolution dQ. Unknown models and unknown parameters are errors."""
    from halosaxs.core.models import COMPONENTS
    from halosaxs.core.resolution import smear_points

    if model not in COMPONENTS:
        raise KeyError(f"unknown model {model!r}; known: {sorted(COMPONENTS)}")
    comp = COMPONENTS[model]()
    known = {p.name for p in comp.params()}
    unknown = sorted(set(parameters) - known)
    if unknown:
        raise KeyError(f"{model} has no parameter {unknown}; known: {sorted(known)}")
    q = np.asarray(q_inv_A, dtype=float)
    if dq_inv_A is None:
        return comp.eval(q, **parameters)
    return smear_points(lambda x: comp.eval(x, **parameters), q, np.asarray(dq_inv_A, dtype=float), n_nodes=n_nodes)


def sld_1e10_cm2(composition, density_g_cm3: float) -> float:
    """X-ray scattering-length density r_e x electron density, in 1e10 cm^-2 (no anomalous terms). ``composition``
    is a formula, a mixture string such as ``50(SiO2)25(Na2O)25(B2O3)`` or a ``{formula: amount}`` mapping."""
    from halosaxs.core.contrast import sld_1e10cm2
    return float(sld_1e10cm2(composition, density_g_cm3))


def contrast_1e10_cm2(phase, phase_density_g_cm3: float, sample, sample_density_g_cm3: float) -> float:
    """SLD(phase) - SLD(sample) in 1e10 cm^-2, the sample taken as the matrix (valid while the phase is dilute)."""
    from halosaxs.core.contrast import phase_contrast_1e10cm2
    return float(phase_contrast_1e10cm2(phase, phase_density_g_cm3, sample, sample_density_g_cm3))


def max_volume_fraction(phase, phase_density_g_cm3: float, sample, sample_density_g_cm3: float) -> float:
    """The largest volume fraction of ``phase`` the sample's composition allows (oxygen never limiting)."""
    from halosaxs.core.contrast import stoichiometric_ceiling
    return float(stoichiometric_ceiling(phase, phase_density_g_cm3, sample, sample_density_g_cm3))


# ------------------------------------------------------------------------------------------------ frames and projects
def reduce_holders(holder_dirs: Sequence[PathLike], samples_table=None, options: Optional[HolderOptions] = None,
                   out_dir: Optional[PathLike] = None, log: Log = print, progress=None):
    """From the detector frames of sample-changer runs to merged absolute curves.

    ``samples_table`` (a csv path or a DataFrame with ``sample`` and ``mu_mm``, or ``composition`` +
    ``density_g_cm3``) supplies the absorption coefficient the thickness needs. The raw folders are only read. With
    ``out_dir`` the merged, per-configuration and per-frame curves and the quality tables are written there.
    Returns the engine's ``HolderSeries`` (``.merged_table(sample)``, ``.inventory``, ``.samples_qc`` ...).
    """
    from halosaxs.core.holder_merge import reduce_holders as _reduce, write_outputs

    dirs = [os.path.abspath(os.fspath(d)) for d in holder_dirs]
    series = _reduce(dirs, samples_table=samples_table, options=options, log=log, progress=progress)
    if out_dir is not None:
        out = os.path.abspath(os.fspath(out_dir))
        for d in dirs:
            if os.path.normcase(out + os.sep).startswith(os.path.normcase(d + os.sep)):
                raise ValueError(f"out_dir {out} is inside the raw holder folder {d}; raw data folders are read-only")
        write_outputs(series, out)
        log(f"wrote the reduced curves and quality tables under {out}")
    return series


def run_project(project_file: PathLike, steps: Optional[Sequence[str]] = None, log: Log = print, progress=None):
    """Run a project file (the same call as ``halo run``). Returns the manifest object; its ``data`` holds, for
    every step, the code and library versions, the options, the inputs and the outputs."""
    from halosaxs.core import pipeline as pl

    cfg = pl.ProjectConfig.load(os.path.abspath(os.fspath(project_file)))
    return pl.run(cfg, tuple(steps) if steps else pl.STEPS, progress=progress, log=log)


def write_demo(folder: PathLike, force: bool = False) -> str:
    """Write the synthetic demo series (known parameters) and its project file; returns the project path."""
    from halosaxs.demo import write_demo as _write
    return _write(os.path.abspath(os.fspath(folder)), force=force)


def compare_outputs(stored_dir: PathLike, rerun_dir: PathLike, sigma_tol: float = 1.0, rel_tol: float = 1e-3):
    """Does a rerun reproduce a stored output folder? Returns the comparison (``.verdict``: identical / equivalent /
    different, and ``.lines()``)."""
    from halosaxs.compare import compare_outputs as _compare
    return _compare(os.path.abspath(os.fspath(stored_dir)), os.path.abspath(os.fspath(rerun_dir)),
                    sigma_tol=sigma_tol, rel_tol=rel_tol)


__all__ = [
    "Curve", "FitOptions", "HolderOptions", "SeriesFit",
    "read_curve", "make_curve", "fit_series", "fit_curve", "load_fit",
    "list_models", "model_intensity", "sld_1e10_cm2", "contrast_1e10_cm2", "max_volume_fraction",
    "reduce_holders", "run_project", "write_demo", "compare_outputs",
]

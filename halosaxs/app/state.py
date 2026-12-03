"""The shared state of an open project: what the pages read, and what the Project page edits.

    state = ProjectState.load(path)          # in a job, never on the GUI thread
    state.curves["textured"].reference       # inputs, as the engine loads and pairs them
    state.result.curves["textured"].retained # outputs found in the output folder (fits.json), None before a fit
    state.stale.sentence                     # "results match the current inputs" / "results are older than 2 input files"
    state.set_references(["a", "b"], "ref")  # an edit: the project in memory changes, state.dirty until state.save()

Everything here comes from the engine (halosaxs.core): the project file is read by ProjectConfig.load, the curves by
pipeline.curve_set, references and contrasts by pipeline.references_for / contrasts_for, the results by
WorkflowResult.load, the tables by fit_workflow.summary_table / comparison_table / parameters_table. No fit, no
selection and no derived quantity is computed in this module. An edit changes the project configuration (the same
keys a user would write in the JSON file) and asks the engine again what it makes of it.

ProjectState is plain Python (no Qt object is created while it loads, so it can be built on a worker thread). The
curve the user selected lives in `state.selection`, a small QObject made on first use, on the GUI thread.
"""
from __future__ import annotations

import copy
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

RUN_STEPS = ("describe", "fit", "robustness", "figures", "tables")     # the steps of a project of reduced curves
ENGINE_JOB = "engine"                # the one job key of everything that writes into the output folder
SIGMA_FALLBACK = "σ taken as 3 % of I: χ² and BIC then have no statistical meaning"
CONTRAST_COLUMN = "contrast_1e10cm2"         # the samples-table column the interface writes typed contrasts into
DEFAULT_VARIANTS = ("stat", "qmax", "noedge", "nosmear", "offset")       # pipeline.step_robustness's default
NM_QMAX, NM_QMIN = 3.0, 0.02         # a curve whose q_max is above 3 or whose q_min is above 0.02 looks like 1/nm
RESULTS_ONLY = "results only: the project file was not found, so the input curves are not loaded"


@dataclass
class CurveInfo:
    """One input curve as the engine loaded it."""
    name: str
    path: str
    curve: object                              # halosaxs.core.curve.Curve
    reference: Optional[str] = None
    contrast: Optional[float] = None
    contrast_alt: Optional[float] = None
    phi_max: Optional[float] = None

    @property
    def n_points(self) -> int:
        return int(self.curve.npts)

    @property
    def q_min(self) -> float:
        return float(self.curve.qmin)

    @property
    def q_max(self) -> float:
        return float(self.curve.qmax)

    @property
    def has_sigma(self) -> bool:
        return self.curve.sigma is not None

    @property
    def has_dq(self) -> bool:
        return (self.curve.metadata or {}).get("dq") is not None

    @property
    def n_dropped(self) -> int:
        return int((self.curve.metadata or {}).get("n_dropped") or 0)

    @property
    def unit_converted(self) -> Optional[str]:
        return (self.curve.metadata or {}).get("q_unit_converted")

    @property
    def positional(self) -> bool:
        return bool((self.curve.metadata or {}).get("positional"))

    @property
    def columns_text(self) -> str:
        """The columns the loader used: their names, or 'by position'."""
        md = self.curve.metadata or {}
        if self.positional:
            return "by position: q, I" + (", σ" if self.has_sigma else "") + (", dQ" if self.has_dq else "")
        cols = [md.get(k) for k in ("q_col", "i_col", "sigma_col", "dq_col")]
        return ", ".join(str(c) for c in cols if c) or "–"


@dataclass
class Notice:
    tone: str                                  # 'warn' | 'muted'
    text: str
    curves: List[str] = field(default_factory=list)
    action: Optional[tuple] = None             # (button text, action key) the Project page offers with the notice


@dataclass
class Staleness:
    kind: str                                  # 'none' (no fit recorded) | 'match' | 'stale'
    sentence: str
    details: List[str] = field(default_factory=list)


def _norm(path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _json_same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def _clean(d: Optional[dict]) -> dict:
    """A fit sub-block without its empty entries ({} and {'explicit': {}} mean the same to the engine)."""
    return {k: v for k, v in dict(d or {}).items() if v not in (None, {}, [], "")}


class ProjectState:
    def __init__(self, path):
        self.path = Path(path)
        self.config = None                         # halosaxs.core.pipeline.ProjectConfig (edited in memory)
        self.raw: Optional[dict] = None            # the project file as written (comments and all)
        self.error = ""                            # the project file could not be read
        self.read_only = False                     # results opened without their project file
        self.dirty = False                         # edits not yet saved to the project file
        self.curves: Dict[str, CurveInfo] = {}
        self.input_paths: List[str] = []
        self.curves_error = ""                     # the curves could not be loaded
        self.load_log: List[str] = []              # what the engine said while loading (dropped rows, references)
        self.options = None                        # halosaxs.core.fit_workflow.WorkflowOptions of the project
        self.options_error = ""
        self.samples_error = ""
        self.contrast_edits: Dict[str, Optional[float]] = {}     # typed contrasts not yet in the samples table
        self._engine_contrasts: Dict[str, dict] = {}
        self._saved_fit: dict = {}
        self.result = None                         # WorkflowResult of fits.json
        self.result_error = ""
        self.summary = None                        # fit_workflow.summary_table(result)
        self.comparison = None                     # fit_workflow.comparison_table(result)
        self.parameters = None                     # fit_workflow.parameters_table(result)
        self.descriptors = None                    # descriptors.csv
        self.modelfree = None                      # tables.modelfree_sheet(descriptors)
        self.manifest: Optional[dict] = None       # manifest.json
        self.inventory = None                      # inventory.csv of a raw-frame project (one row per frame)
        self.stale = Staleness("none", "no results yet")
        self.loaded_at = ""
        self._selection = None

    # ------------------------------------------------------------------ loading (worker thread)
    @classmethod
    def load(cls, path, progress=None) -> "ProjectState":
        """Read the project file, its curves and whatever outputs exist. Never raises for a bad project: the reason
        is kept in .error / .curves_error / .result_error and shown by the pages."""
        st = cls(path)
        say = progress or (lambda i, n, msg="": None)
        say(0, 3, "reading the project file")
        from halosaxs.core import pipeline
        try:
            st.config = pipeline.ProjectConfig.load(str(st.path))
            with open(st.path, encoding="utf-8") as fh:
                st.raw = json.load(fh)
        except Exception as exc:                    # noqa: BLE001  a file that is not a project is said, not raised
            st.config = None
            st.error = _reason(exc)
            st.loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")
            return st
        st._saved_fit = copy.deepcopy(dict(st.config.fit or {}))
        say(1, 3, "reading the curves")
        st._load_curves()
        st._derive()
        say(2, 3, "reading the results")
        st.load_outputs()
        say(3, 3, "done")
        st.loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")
        return st

    @classmethod
    def load_results(cls, folder, progress=None) -> "ProjectState":
        """An output folder on its own (its project file was not found): the results, read-only. The configuration
        is the one the manifest recorded, when there is a manifest."""
        from halosaxs.core import pipeline
        folder = Path(folder)
        st = cls(folder / ("fits.json" if (folder / "fits.json").is_file() else "manifest.json"))
        st.read_only = True
        man = {}
        try:
            with open(folder / "manifest.json", encoding="utf-8") as fh:
                man = json.load(fh)
        except (OSError, json.JSONDecodeError):
            man = {}
        try:
            cfg = pipeline.ProjectConfig.from_dict(dict(man.get("config") or {}), base_dir=str(man.get("config_dir") or folder))
        except Exception:                           # noqa: BLE001
            cfg = pipeline.ProjectConfig(name=folder.name, base_dir=str(folder))
        if not man.get("config"):
            cfg.name = folder.name
        cfg.output_dir = str(folder)
        st.config = cfg
        st._saved_fit = copy.deepcopy(dict(cfg.fit or {}))
        st.curves_error = RESULTS_ONLY
        try:
            from halosaxs.core.fit_workflow import WorkflowOptions
            st.options = WorkflowOptions.from_dict((cfg.fit or {}).get("options"))
        except Exception as exc:                    # noqa: BLE001
            st.options_error = _reason(exc)
        st.load_outputs()
        st.loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")
        return st

    def _load_curves(self) -> None:
        from halosaxs.core import pipeline
        self.load_log = []
        self.curves_error = ""
        self._curve_objs, self.input_paths = {}, []
        try:
            curves, paths = pipeline.curve_set(self.config, self.load_log.append)
        except Exception as exc:                    # noqa: BLE001
            self.curves_error = _reason(exc)
            return
        self._curve_objs = dict(curves)
        self.input_paths = [str(p) for p in paths]

    def read_curves(self):
        """For a job: load the curves of the project as it is in memory. Returns what apply_curves takes."""
        from halosaxs.core import pipeline
        cfg = copy.deepcopy(self.config)
        log: List[str] = []
        try:
            curves, paths = pipeline.curve_set(cfg, log.append)
            return dict(curves), [str(p) for p in paths], log, ""
        except Exception as exc:                    # noqa: BLE001
            return {}, [], log, _reason(exc)

    def apply_curves(self, loaded) -> None:
        self._curve_objs, self.input_paths, self.load_log, self.curves_error = loaded
        self._derive()
        self.stale = self.staleness()

    def _derive(self) -> None:
        """Ask the engine what the configuration in memory means: options, the reference and contrast of each curve."""
        from halosaxs.core import pipeline
        from halosaxs.core.fit_workflow import WorkflowOptions
        cfg = self.config
        self.options_error = self.samples_error = ""
        try:
            self.options = WorkflowOptions.from_dict((cfg.fit or {}).get("options"))
        except Exception as exc:                    # noqa: BLE001
            self.options_error = _reason(exc)
        objs = getattr(self, "_curve_objs", {})
        names = list(objs)
        self._ref_log: List[str] = []
        refs = {n: None for n in names}
        try:
            refs = pipeline.references_for(cfg, names, self._ref_log.append)
        except Exception as exc:                    # noqa: BLE001
            self.samples_error = _reason(exc)
        if not self.contrast_edits:                 # typed values wait in memory; the engine reads the saved table
            self._engine_contrasts = {n: {} for n in names}
            try:
                self._engine_contrasts = pipeline.contrasts_for(cfg, names, self._ref_log.append)
            except Exception as exc:                # noqa: BLE001
                self.samples_error = self.samples_error or _reason(exc)
        self.curves = {}
        paths = dict(zip(names, self.input_paths))
        for name, c in objs.items():
            k = dict(self._engine_contrasts.get(name) or {})
            if name in self.contrast_edits:
                k = {"contrast": self.contrast_edits[name]}
            self.curves[name] = CurveInfo(name=name, path=paths.get(name, ""), curve=c, reference=refs.get(name),
                                          contrast=k.get("contrast"), contrast_alt=k.get("contrast_alt"),
                                          phi_max=k.get("phi_max"))

    def load_outputs(self) -> None:
        """Read fits.json, descriptors.csv and manifest.json of the output folder again (after a run)."""
        import pandas as pd
        from halosaxs.core import fit_workflow as fw
        self.result, self.result_error = None, ""
        self.summary = self.comparison = self.parameters = None
        self.descriptors = self.modelfree = None
        self.manifest = None
        out = self.out_dir
        if out is None:
            return
        fits = out / "fits.json"
        if fits.is_file():
            try:
                self.result = fw.WorkflowResult.load(str(fits))
                self.summary = fw.summary_table(self.result)
                self.comparison = fw.comparison_table(self.result)
                self.parameters = fw.parameters_table(self.result)
            except Exception as exc:                # noqa: BLE001  a half-written or foreign file is not trusted
                self.result = self.summary = self.comparison = self.parameters = None
                self.result_error = _reason(exc)
        desc = out / "descriptors.csv"
        if desc.is_file():
            try:
                from halosaxs.core.tables import modelfree_sheet
                self.descriptors = pd.read_csv(desc, encoding="utf-8-sig")
                self.modelfree = modelfree_sheet(self.descriptors)
            except Exception:                       # noqa: BLE001
                self.descriptors = self.modelfree = None
        man = out / "manifest.json"
        if man.is_file():
            try:
                with open(man, encoding="utf-8") as fh:
                    self.manifest = json.load(fh)
            except (OSError, json.JSONDecodeError):
                self.manifest = None
        self.inventory = None
        inv = out / "inventory.csv"
        if inv.is_file():
            try:
                self.inventory = pd.read_csv(inv, encoding="utf-8-sig")
            except Exception:                       # noqa: BLE001
                self.inventory = None
        self.stale = self.staleness()

    # ------------------------------------------------------------------ paths and names
    @property
    def ok(self) -> bool:
        return self.config is not None

    @property
    def editable(self) -> bool:
        return self.config is not None and not self.read_only

    @property
    def name(self) -> str:
        return str(self.config.name) if self.config is not None else ""

    @property
    def out_dir(self) -> Optional[Path]:
        return Path(self.config.out) if self.config is not None else None

    @property
    def is_frames(self) -> bool:
        """A raw-frame project (frames_roots, no curves block): inventory and reduce come first."""
        return self.config is not None and not self.config.curves and not self.read_only

    @property
    def curves_dir(self) -> Optional[Path]:
        if self.config is None:
            return None
        if self.config.curves:
            p = self.config.resolve(dict(self.config.curves).get("dir"))
            return Path(p) if p else None
        return self.out_dir / "curves"

    def curves_source(self) -> str:
        """Where the curves come from, in a few words."""
        cfg = self.config
        if cfg is None:
            return ""
        if not cfg.curves:
            roots = ", ".join(str(cfg.resolve(r)) for r in cfg.frames_roots) or "no frames folder"
            return f"reduced from raw frames ({roots}) into {self.out_dir / 'curves'}"
        spec = dict(cfg.curves)
        parts = []
        if spec.get("dir"):
            parts.append(f"{cfg.resolve(spec['dir'])} · {spec.get('pattern', '*.dat')}")
        files = list(spec.get("files") or [])
        if files:
            folders = sorted({str(Path(cfg.resolve(f)).parent) for f in files})
            parts.append(f"{_plural(len(files), 'listed file')} in {folders[0] if len(folders) == 1 else _plural(len(folders), 'folder')}")
        return " + ".join(parts)

    def resolved(self, attr: str) -> Optional[Path]:
        p = self.config.resolve(getattr(self.config, attr, None)) if self.config is not None else None
        return Path(p) if p else None

    @property
    def names(self) -> List[str]:
        """The curves, inputs first (in the engine's order), then any curve only the results know."""
        out = list(self.curves)
        if self.result is not None:
            out += [n for n in self.result.curves if n not in self.curves]
        return out

    @property
    def has_results(self) -> bool:
        return self.result is not None

    @property
    def has_robustness(self) -> bool:
        r = self.result.robustness if self.result is not None else None
        return r is not None and len(r) > 0 and "curve" in r

    def curve_result(self, name: str):
        return self.result.curves.get(name) if self.result is not None else None

    def references_used(self) -> List[str]:
        return sorted({c.reference for c in self.curves.values() if c.reference})

    def used_by(self, name: str) -> List[str]:
        return [n for n, c in self.curves.items() if c.reference == name]

    def steps_run(self) -> List[tuple]:
        """[(step, finished, seconds, HALO version it ran with)] from the manifest, in pipeline order."""
        from halosaxs.core.pipeline import STEPS
        man = self.manifest or {}
        steps = dict(man.get("steps") or {})
        out = []
        for s in STEPS:
            if s in steps:
                code = steps[s].get("code") or man.get("code") or {}
                out.append((s, str(steps[s].get("finished", "")), steps[s].get("seconds"), str(code.get("halosaxs") or "")))
        return out

    def run_steps(self) -> tuple:
        """The steps Run… offers: the whole pipeline for a raw-frame project, from describe for reduced curves."""
        from halosaxs.core.pipeline import STEPS
        return tuple(STEPS) if self.is_frames else RUN_STEPS

    # ------------------------------------------------------------------ fit options
    def option_rows(self) -> List[tuple]:
        """[(option, value, default, differs)] of the fit options, in the engine's order."""
        from halosaxs.core.fit_workflow import WorkflowOptions
        if self.options is None:
            return []
        cur, default = self.options.to_dict(), WorkflowOptions().to_dict()
        return [(k, cur[k], default[k], not _json_same(cur[k], default[k])) for k in cur]

    def variants(self) -> List[str]:
        v = (self.config.fit or {}).get("robustness_variants") if self.config is not None else None
        return [str(x) for x in (v or DEFAULT_VARIANTS)]

    # ------------------------------------------------------------------ staleness
    def staleness(self) -> Staleness:
        """Compare what the manifest recorded for the fit step (inputs with size and date, options, the project as
        that step ran it) with the files and the project as they are now."""
        from halosaxs.core.pipeline import file_info
        man = self.manifest or {}
        fit = dict((man.get("steps") or {}).get("fit") or {})
        if not fit or self.result is None:
            return Staleness("none", "no results yet")
        if self.read_only:
            return Staleness("match", "results shown as stored (their inputs are not checked without the project file)")
        recorded = {_norm(i.get("path")): (i.get("size"), i.get("mtime")) for i in (fit.get("inputs") or [])}
        current = {}
        for p in self.input_paths:
            info = file_info(p)
            current[_norm(p)] = (info.get("size"), info.get("mtime"))
        # the samples table is an input of the fit (references, contrasts and tags can come from it)
        table = self.resolved("samples_table")
        was_fit_cfg = dict(fit.get("config") or man.get("config") or {})
        old_dir = str(fit.get("config_dir") or man.get("config_dir") or "")
        old_table = was_fit_cfg.get("samples_table")
        old_table = _norm(old_table if os.path.isabs(str(old_table)) else os.path.join(old_dir, str(old_table))) if old_table else None
        tables = {t for t in (old_table, _norm(table) if table else None) if t}
        curves_then = {p: v for p, v in recorded.items() if p not in tables}
        changed = sorted(p for p in current if p in curves_then and current[p] != curves_then[p])
        added = sorted(p for p in current if p not in curves_then)
        gone = sorted(p for p in curves_then if p not in current)
        parts, details = [], []
        table_changed = False
        if table is not None and _norm(table) in recorded:
            info = file_info(str(table))
            table_changed = (info.get("size"), info.get("mtime")) != recorded[_norm(table)]
        n_changed = len(changed) + int(table_changed)
        if n_changed:
            parts.append(f"results are older than {_plural(n_changed, 'input file')}")
            details += [f"changed since the fit: {os.path.basename(p)}" for p in changed]
            if table_changed:
                details.append(f"changed since the fit: {table.name} (the samples table)")
        if added:
            parts.append(f"{_plural(len(added), 'curve')} not in the results")
            details += [f"not in the results: {os.path.basename(p)}" for p in added]
        if gone:
            parts.append(f"{_plural(len(gone), 'fitted curve')} no longer among the inputs")
            details += [f"no longer an input: {os.path.basename(p)}" for p in gone]
        if self.options is not None:
            was, now = dict(fit.get("options") or {}), self.options.to_dict()
            keys = sorted(k for k in set(was) | set(now) if not _json_same(was.get(k), now.get(k)))
            if keys:
                parts.append(f"fit options changed since the fit ({', '.join(keys)})")
                details.append("options that differ from the fitted ones: " + ", ".join(keys))
        was_fit = dict(was_fit_cfg.get("fit") or {})
        now_fit = dict(self.config.fit or {}) if self.config is not None else {}
        keys = [k for k in ("references", "contrast", "tags") if not _json_same(_clean(was_fit.get(k)), _clean(now_fit.get(k)))]
        if self.contrast_edits and "contrast" not in keys:
            keys.append("contrast")
        was_unit, now_unit = dict(was_fit_cfg.get("curves") or {}).get("q_unit"), dict(self.config.curves or {}).get("q_unit")
        if was_unit != now_unit:
            keys.append("q unit")
        if keys:
            parts.append(f"the project's {' and '.join(keys)} changed since the fit")
            details.append("project settings that differ from the fitted ones: " + ", ".join(keys))
        if not parts:
            return Staleness("match", "results match the current inputs")
        sentence = "; ".join(parts)
        if not sentence.startswith("results"):
            sentence = "results do not match the project: " + sentence
        return Staleness("stale", sentence, details)

    # ------------------------------------------------------------------ notices
    def looks_like_nm(self) -> bool:
        """A stated guess: every curve has q_max above 3 or q_min above 0.02, which is unusual for q in 1/Å."""
        cs = self.curves
        if not cs or self.q_unit is not None or any(c.unit_converted for c in cs.values()):
            return False
        return all(c.q_max > NM_QMAX or c.q_min > NM_QMIN for c in cs.values())

    @property
    def q_unit(self) -> Optional[str]:
        return dict(self.config.curves or {}).get("q_unit") if self.config is not None else None

    def units_line(self) -> str:
        cs = self.curves
        if not cs:
            return ""
        conv = [n for n, c in cs.items() if c.unit_converted]
        if self.q_unit == "1/nm":
            q = "q declared in nm⁻¹ and divided by 10 (shown and fitted in Å⁻¹)"
        elif conv:
            q = f"q of {_names(conv)} converted from nm⁻¹ (column name) to Å⁻¹"
        elif self.q_unit == "1/A":
            q = "q declared in Å⁻¹"
        else:
            q = "q taken as Å⁻¹ (as written in the files)"
        return f"{q} · I taken as cm⁻¹ (absolute) · lengths are reported in nm"

    def next_step(self) -> str:
        """The one next thing to do, when there is an obvious one."""
        if self.config is None or self.read_only:
            return ""
        if self.is_frames and not self.curves:
            done = [s for s, *_ in self.steps_run()]
            if "inventory" not in done:
                return "Raw-frame project: Run… the inventory step first (it lists and pairs the frames), then reduce."
            return "Frames inventoried: Run… the reduce step to get the curves."
        if not self.curves:
            return ""
        if not self.has_results:
            if not self.references_used():
                return ("Choose a reference for each curve (Reference column, or Rule…), or run without: structures "
                        "will then be offered and flagged as not corroborated.")
            return "References are set: Run… fits the curves."
        return ""

    def notices(self) -> List[Notice]:
        """Things the guide (AGENTS.md) asks to check before trusting a run. Calm facts, never dialogs."""
        out: List[Notice] = []
        if self.config is None:
            return out
        if self.read_only:
            out.append(Notice("muted", RESULTS_ONLY + ". Open the project file to edit or run it."))
        for label, err in (("fit options", self.options_error), ("curves", "" if self.read_only else self.curves_error),
                           ("references and contrasts", self.samples_error), ("fits.json", self.result_error)):
            if err:
                out.append(Notice("warn", f"{label}: {err}"))
        cs = self.curves
        if self.looks_like_nm():
            out.append(Notice("warn", f"The q values look like nm⁻¹ rather than Å⁻¹: every curve has q_max above {NM_QMAX:g} "
                                      f"or q_min above {NM_QMIN:g}. This is a guess from the range; nothing was converted.",
                              list(cs), ("q is in nm⁻¹", "q_unit:1/nm")))
        elif self.q_unit == "1/nm":
            out.append(Notice("muted", "q is declared in nm⁻¹: every q (and an unlabelled dQ) was divided by 10 on load.",
                              list(cs), ("q is in Å⁻¹", "q_unit:")))
        elif cs and any(c.unit_converted for c in cs.values()) and self.config.curves:
            conv = [n for n, c in cs.items() if c.unit_converted]
            out.append(Notice("muted", f"q converted from nm⁻¹ to Å⁻¹ on load, from the column name: {_names(conv)}", conv,
                              ("q is in Å⁻¹", "q_unit:1/A")))
        no_sigma = [n for n, c in cs.items() if not c.has_sigma]
        if no_sigma:
            out.append(Notice("warn", f"no σ column in {_names(no_sigma)}: {SIGMA_FALLBACK}", no_sigma))
        o = self.options
        if o is not None and cs:
            above = [n for n, c in cs.items() if c.q_min > float(o.norm_qmax)]
            if above:
                out.append(Notice("warn", f"{_names(above)} {'starts' if len(above) == 1 else 'start'} above norm_qmax "
                                          f"({o.norm_qmax:g} Å⁻¹): the normalisation of the gate ratio falls back to 1",
                                  above))
            lo, hi = float(o.gate_window[0]), float(o.gate_window[1])
            outside = [n for n, c in cs.items() if lo < c.q_min or hi > c.q_max]
            if outside:
                out.append(Notice("warn", f"gate_window ({lo:g} – {hi:g} Å⁻¹) is not inside the measured range of "
                                          f"{_names(outside)}", outside))
            refs = self.references_used()
            if o.gate == "reference" and o.gate_null_max is None and 0 < len(refs) < 2:
                out.append(Notice("warn", f"{_plural(len(refs), 'reference curve')}: the gate threshold is not measured "
                                          "from the data (no reference/reference null: peak threshold 1)", refs))
            if o.gate == "none":
                out.append(Notice("warn", "gate disabled (gate = \"none\"): structures are always offered; exploratory only"))
            if o.gate_null_max is not None:
                out.append(Notice("muted", f"the gate threshold is set by hand (gate_null_max = {o.gate_null_max:g})"))
        for line in list(self.load_log) + list(getattr(self, "_ref_log", [])):      # the engine's own sentences
            text = str(line).strip()
            if "is not among the curves" in text or "no composition/density" in text:
                out.append(Notice("warn", text))
        dropped = [(n, c.n_dropped) for n, c in cs.items() if c.n_dropped]
        if dropped:
            out.append(Notice("muted", "rows dropped on load (text lines, non-finite q or I, or q ≤ 0): "
                              + ", ".join(f"{n} {k}" for n, k in dropped), [n for n, _k in dropped]))
        unref = [n for n, c in cs.items() if not c.reference and n not in self.references_used()]
        if unref and o is not None and o.gate == "reference":
            what = "structures are offered and flagged as not corroborated" if o.unreferenced == "offer" else "skipped"
            out.append(Notice("muted", f"no reference for {_names(unref)}: {what}", unref))
        return out

    # ------------------------------------------------------------------ edits (the project in memory)
    def _fit(self) -> dict:
        if not isinstance(self.config.fit, dict):
            self.config.fit = {}
        return self.config.fit

    def _edited(self) -> None:
        self.dirty = True
        self._derive()
        self.stale = self.staleness()

    def set_references(self, names, reference: Optional[str]) -> int:
        """Give `reference` (a curve name, or None for none) to each of `names`, as explicit pairs. Returns how many
        changed."""
        refs = dict(self._fit().get("references") or {})
        explicit = dict(refs.get("explicit") or {})
        n = 0
        for name in names:
            if name in self.curves and name != reference and self.curves[name].reference != reference:
                explicit[name] = reference
                n += 1
        if n:
            refs["explicit"] = explicit
            self._fit()["references"] = refs
            self._edited()
        return n

    def mark_reference(self, name: str) -> int:
        """`name` becomes the reference of every other curve that has none and is not itself a reference; it gets
        no reference itself. Returns how many curves now refer to it."""
        if name not in self.curves:
            return 0
        used = set(self.references_used()) | {name}
        targets = [n for n, c in self.curves.items() if n not in used and not c.reference]
        refs = dict(self._fit().get("references") or {})
        explicit = dict(refs.get("explicit") or {})
        explicit[name] = None
        for n in targets:
            explicit[n] = name
        refs["explicit"] = explicit
        self._fit()["references"] = refs
        self._edited()
        return len(targets)

    def preview_rule(self, pattern: str, replace: str):
        """What pipeline.references_for makes of a rule alone: ({curve: reference or None}, {curve: why none}, error)."""
        from halosaxs.core import pipeline
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return {}, {}, f"the pattern is not a regular expression: {exc}"
        cfg = copy.deepcopy(self.config)
        cfg.fit = dict(cfg.fit or {})
        cfg.fit["references"] = {"pattern": pattern, "replace": replace}
        log: List[str] = []
        names = list(self.curves)
        try:
            refs = pipeline.references_for(cfg, names, log.append)
        except Exception as exc:                    # noqa: BLE001  a bad group reference in the replacement
            return {}, {}, f"the replacement does not fit the pattern: {_reason(exc)}"
        why = {}
        for n in names:
            if refs.get(n):
                continue
            if not rx.fullmatch(n):
                why[n] = "not matched by the pattern"
            else:
                hit = next((ln.strip() for ln in log if ln.strip().startswith(f"{n}:")), "")
                why[n] = hit.split(":", 1)[1].strip() if hit else "the rule gives the curve itself: it is a reference"
        return refs, why, ""

    def set_rule(self, pattern: str, replace: str) -> bool:
        """Write the rule into fit.references; explicit pairs of curves the rule matches are dropped (the rule shows)."""
        refs_now, _why, err = self.preview_rule(pattern, replace)
        if err:
            return False
        refs = dict(self._fit().get("references") or {})
        rx = re.compile(pattern)
        refs["explicit"] = {k: v for k, v in dict(refs.get("explicit") or {}).items() if not rx.fullmatch(k)}
        refs["pattern"], refs["replace"] = pattern, replace
        self._fit()["references"] = refs
        self._edited()
        return True

    def clear_rule(self) -> None:
        refs = dict(self._fit().get("references") or {})
        refs.pop("pattern", None)
        refs.pop("replace", None)
        self._fit()["references"] = refs
        self._edited()

    def rule(self) -> tuple:
        refs = dict((self.config.fit or {}).get("references") or {}) if self.config is not None else {}
        return str(refs.get("pattern") or ""), str(refs.get("replace") or "")

    def suggest_rule(self):
        """A rule read from the names, or None: names that share a stem and end in a number, where the member with
        the lowest number of every family carries the same digits (…_0, …_00): that member is proposed as the
        reference of its family. Returns (pattern, replacement, sentence)."""
        groups: Dict[str, List[tuple]] = {}
        for n in self.curves:
            m = re.fullmatch(r"(.*?)(\d+)", n)
            if m and m.group(1):
                groups.setdefault(m.group(1), []).append((int(m.group(2)), m.group(2)))
        groups = {k: sorted(v) for k, v in groups.items() if len(v) >= 2}
        if not groups:
            return None
        lowest = {v[0][1] for v in groups.values()}
        if len(lowest) != 1:
            return None
        token = lowest.pop()
        n_curves = sum(len(v) - 1 for v in groups.values())
        fam = _plural(len(groups), "family") if len(groups) == 1 else f"{len(groups)} families"
        return (r"^(?P<stem>.*?)\d+$", rf"\g<stem>{token}",
                f"{fam} of names ending in a number: the member ending in {token} would be the reference of the "
                f"{_plural(n_curves, 'other curve')}. A suggestion from the names only.")

    def sample_key(self, name: str) -> str:
        from halosaxs.core import pipeline
        return pipeline._sample_key(self.config, name)

    def set_contrast(self, names, value: Optional[float]) -> int:
        """A contrast (1e10 cm^-2) typed for curves, or None to clear it. Kept in memory until save() writes it to
        the samples table, in the column fit.contrast names."""
        n = 0
        for name in names:
            if name in self.curves:
                self.contrast_edits[name] = None if value is None else float(value)
                n += 1
        if n:
            self._edited()
        return n

    def check_option(self, key: str, value) -> str:
        """Why `value` cannot be the option `key` ('' when it can): the engine's own check, and the kind of value
        its default has."""
        from halosaxs.core.fit_workflow import WorkflowOptions
        default = WorkflowOptions().to_dict().get(key, None)
        if key not in WorkflowOptions().to_dict():
            return f"unknown fit option {key}"
        try:
            WorkflowOptions.from_dict({key: value})
        except Exception as exc:                    # noqa: BLE001
            return _reason(exc)
        num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)      # noqa: E731
        if isinstance(default, bool):
            return "" if isinstance(value, bool) else "true or false is expected"
        if num(default):
            return "" if num(value) else "a number is expected"
        if isinstance(default, list) and default and all(num(x) for x in default):
            ok = isinstance(value, list) and len(value) == len(default) and all(num(x) for x in value)
            if ok and len(value) == 2 and not value[0] < value[1]:
                return "the lower limit must be below the upper one"
            return "" if ok else f"{len(default)} numbers are expected, as [low, high]"
        if isinstance(default, list):
            return "" if isinstance(value, list) and value and all(isinstance(x, str) for x in value) else "a list of names is expected"
        if isinstance(default, str):
            allowed = {"gate": ("reference", "none"), "unreferenced": ("offer", "skip")}.get(key)
            if not isinstance(value, str):
                return "a word is expected"
            return "" if not allowed or value in allowed else f"one of {', '.join(allowed)} is expected"
        if default is None:
            if key == "offset_variant":
                return "" if value is None or isinstance(value, dict) else "null, or {factor, q_lo, q_hi, tag, value}, is expected"
            return "" if value is None or num(value) else "a number, or null, is expected"
        return ""

    def set_option(self, key: str, value) -> str:
        """Set one fit option (only what differs from the default is written). Returns '' or why it was refused."""
        from halosaxs.core.fit_workflow import WorkflowOptions
        err = self.check_option(key, value)
        if err:
            return err
        opts = dict(self._fit().get("options") or {})
        if _json_same(value, WorkflowOptions().to_dict()[key]):
            opts.pop(key, None)
        else:
            opts[key] = value
        self._fit()["options"] = opts
        self._edited()
        return ""

    def reset_options(self) -> None:
        self._fit()["options"] = {}
        self._edited()

    def set_variants(self, variants) -> None:
        self._fit()["robustness_variants"] = [v for v in DEFAULT_VARIANTS if v in variants]
        self._edited()

    def set_q_unit(self, unit: Optional[str]) -> None:
        """Declare the unit of q of every curve ('1/nm', '1/A', or None for what the files say). The curves must be
        read again afterwards (read_curves in a job, then apply_curves)."""
        spec = dict(self.config.curves or {})
        if unit:
            spec["q_unit"] = unit
        else:
            spec.pop("q_unit", None)
        self.config.curves = spec
        self.dirty = True

    def add_files(self, paths) -> tuple:
        """Add curve files to curves.files (absolute paths). Returns (added, skipped): a file already in the project
        or whose name is already a curve's is skipped. The curves must be read again afterwards."""
        spec = dict(self.config.curves or {})
        files = list(spec.get("files") or [])
        have = {_norm(p) for p in self.input_paths} | {_norm(self.config.resolve(f)) for f in files}
        names = set(self.curves)
        added, skipped = [], []
        for p in paths:
            p = Path(p)
            stem = p.stem
            if _norm(p) in have or stem in names:
                skipped.append(str(p))
                continue
            files.append(str(p.resolve()))
            have.add(_norm(p))
            names.add(stem)
            added.append(str(p))
        if added:
            spec["files"] = files
            self.config.curves = spec
            self.dirty = True
        return added, skipped

    def remove_curves(self, names) -> int:
        """Take curves out of the project (never off the disk): a listed file leaves curves.files, a file found by
        dir + pattern is excluded by name (curves.exclude_regex). Their explicit references go with them."""
        spec = dict(self.config.curves or {})
        files = list(spec.get("files") or [])
        listed = {_norm(self.config.resolve(f)): f for f in files}
        exclude = []
        n = 0
        for name in names:
            info = self.curves.get(name)
            if info is None:
                continue
            key = _norm(info.path)
            if key in listed:
                files.remove(listed[key])
            else:
                exclude.append(re.escape(os.path.basename(info.path)))
            n += 1
        if not n:
            return 0
        if "files" in spec or files:
            spec["files"] = files
        if exclude:
            new = "^(?:" + "|".join(exclude) + ")$"
            spec["exclude_regex"] = f"(?:{spec['exclude_regex']})|{new}" if spec.get("exclude_regex") else new
        self.config.curves = spec
        gone = set(names)
        refs = dict(self._fit().get("references") or {})
        if refs.get("explicit"):
            refs["explicit"] = {k: v for k, v in dict(refs["explicit"]).items() if k not in gone and v not in gone}
            self._fit()["references"] = refs
        for name in gone:
            self.contrast_edits.pop(name, None)
        self.dirty = True
        return n

    # ------------------------------------------------------------------ saving
    def samples_path(self) -> Path:
        """The samples table typed contrasts go to: the project's own, else one next to the project file."""
        p = self.resolved("samples_table")
        if p is not None:
            return p
        folder = self.path.parent
        return folder / ("samples.csv" if self.path.name == "project.json" else f"{self.path.stem}_samples.csv")

    def _write_contrasts(self) -> None:
        import pandas as pd
        spec = dict(self._fit().get("contrast") or {})
        column = str(spec.get("column") or CONTRAST_COLUMN)
        path = self.samples_path()
        keys = [self.sample_key(n) for n in self.curves]
        df = pd.read_csv(path, encoding="utf-8-sig") if path.is_file() else pd.DataFrame({"sample": list(dict.fromkeys(keys))})
        df["sample"] = df["sample"].astype(str)
        for k in keys:
            if k not in set(df["sample"]):
                df.loc[len(df), "sample"] = k
        if column not in df.columns:
            df[column] = float("nan")
        if not spec.get("column"):                  # the contrast came from a phase: keep what the engine computed
            for n in self.curves:
                v = (self._engine_contrasts.get(n) or {}).get("contrast")
                if v is not None:
                    df.loc[df["sample"] == self.sample_key(n), column] = float(v)
        for n, v in self.contrast_edits.items():
            df.loc[df["sample"] == self.sample_key(n), column] = float("nan") if v is None else float(v)
        df.to_csv(path, index=False, encoding="utf-8")
        self._fit()["contrast"] = {"column": column}
        if self.resolved("samples_table") is None:
            self.config.samples_table = os.path.relpath(path, self.path.parent).replace("\\", "/")

    def _file_dict(self) -> dict:
        """The project file to write: what it held, with the blocks the interface edits replaced."""
        raw = dict(self.raw or {})
        cfg = self.config
        raw["name"] = cfg.name
        if cfg.curves is not None:
            raw["curves"] = cfg.curves
        if cfg.frames_roots or "frames_roots" in raw:
            raw["frames_roots"] = list(cfg.frames_roots)
        raw["fit"] = {k: v for k, v in dict(cfg.fit or {}).items()}
        if cfg.samples_table:
            raw["samples_table"] = cfg.samples_table
        raw.setdefault("output_dir", cfg.output_dir)
        return raw

    def save(self) -> None:
        """Write the edits: typed contrasts into the samples table, then the project file (its other keys and its
        comments are kept). Raises OSError when a file cannot be written; nothing is marked saved then."""
        from halosaxs.core import pipeline
        if not self.editable:
            raise OSError("results opened without their project file cannot be saved")
        if self.contrast_edits:
            self._write_contrasts()
        raw = self._file_dict()
        pipeline.ProjectConfig.from_dict(raw, base_dir=str(self.path.parent))       # the engine must read it back
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(raw, fh, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)
        self.raw = raw
        self.config = pipeline.ProjectConfig.load(str(self.path))
        self._saved_fit = copy.deepcopy(dict(self.config.fit or {}))
        self.contrast_edits = {}
        self.dirty = False
        self._derive()
        self.stale = self.staleness()

    def save_as(self, target) -> Path:
        """Write the project to another place: the data paths become absolute, the output folder is `output` next to
        the new file (the results of the old place stay there), the samples table is copied alongside."""
        import shutil
        from halosaxs.core import pipeline
        target = Path(target)
        cfg = self.config
        if self.contrast_edits:
            self._write_contrasts()
        raw = self._file_dict()
        if cfg.curves:
            spec = dict(cfg.curves)
            if spec.get("dir"):
                spec["dir"] = cfg.resolve(spec["dir"])
            if spec.get("files"):
                spec["files"] = [cfg.resolve(f) for f in spec["files"]]
            raw["curves"] = spec
        if cfg.frames_roots:
            raw["frames_roots"] = [cfg.resolve(r) for r in cfg.frames_roots]
        for key in ("samples_table", "series_table"):
            src = self.resolved(key)
            if src is not None and src.is_file():
                dst = target.parent / (f"{target.stem}_{src.name}" if (target.parent / src.name).exists()
                                       and _norm(target.parent / src.name) != _norm(src) else src.name)
                if _norm(dst) != _norm(src):
                    shutil.copyfile(src, dst)
                raw[key] = dst.name
        raw["output_dir"] = "output" if not (target.parent / "output").exists() or _norm(target.parent) == _norm(self.path.parent) \
            else f"{target.stem}_output"
        pipeline.ProjectConfig.from_dict(raw, base_dir=str(target.parent))
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(raw, fh, indent=2, ensure_ascii=False)
        return target

    # ------------------------------------------------------------------ GUI side
    @property
    def selection(self) -> "Selection":
        """The selected curve, shared by the pages (created on first use, on the GUI thread)."""
        if self._selection is None:
            self._selection = Selection()
        return self._selection


def _names(names: List[str], limit: int = 4) -> str:
    names = list(names)
    if len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + f" and {len(names) - limit} more"


def _reason(exc: BaseException) -> str:
    text = str(exc).strip() or type(exc).__name__
    if isinstance(exc, KeyError):
        text = text.strip("'\"")
    if isinstance(exc, json.JSONDecodeError):
        text = f"not a JSON file ({text})"
    return re.sub(r"\s+", " ", text)


# ---------------------------------------------------------------------------------------- the selected curve
def _selection_class():
    from PySide6.QtCore import QObject, Signal

    class _Selection(QObject):
        changed = Signal(str)

        def __init__(self):
            super().__init__()
            self._name = ""

        @property
        def name(self) -> str:
            return self._name

        def set(self, name: str) -> None:
            name = str(name or "")
            if name != self._name:
                self._name = name
                self.changed.emit(name)

    return _Selection


_SELECTION = []


def Selection():        # noqa: N802  (a class made on first use, so importing this module never imports Qt)
    if not _SELECTION:
        _SELECTION.append(_selection_class())
    return _SELECTION[0]()


# ---------------------------------------------------------------------------------------- running the engine
def run_pipeline(config, steps, progress) -> List[str]:
    """pipeline.run(config, steps) for a job: the engine's progress messages are passed on with the step in front,
    its log lines are returned. progress raises Cancelled once the job was cancelled (at the next message)."""
    from halosaxs.core import pipeline
    lines: List[str] = []
    step = [""]

    def log(msg) -> None:
        text = str(msg)
        lines.append(text)
        m = re.fullmatch(r"\[(\w+)\]", text.strip())
        if m:
            step[0] = m.group(1)
            progress(0, 0, f"{step[0]} …")

    def prog(i, n, msg="") -> None:
        progress(i, n, f"{step[0]}: {msg}" if step[0] and msg else (msg or step[0]))

    pipeline.run(config, [s for s in pipeline.STEPS if s in steps], progress=prog, log=log)
    return lines


def with_block(config, block: str, **changes):
    """A copy of the project configuration with some keys of one block replaced (figures.formats, tables.formats)."""
    from dataclasses import replace
    merged = dict(getattr(config, block) or {})
    merged.update(changes)
    return replace(config, **{block: merged})

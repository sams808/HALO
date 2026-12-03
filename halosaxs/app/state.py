"""The shared state of an open project: what the pages read.

    state = ProjectState.load(path)          # in a job, never on the GUI thread
    state.curves["textured"].reference       # inputs, as the engine loads and pairs them
    state.result.curves["textured"].retained # outputs found in the output folder (fits.json), None before a fit
    state.stale.sentence                     # "results match the current inputs" / "results are older than 2 input files"

Everything here comes from the engine (halosaxs.core): the project file is read by ProjectConfig.load, the curves by
the pipeline's own curve loader, references and contrasts by pipeline.references_for / contrasts_for, the results by
WorkflowResult.load, the tables by fit_workflow.summary_table / comparison_table / parameters_table. No fit, no
selection and no derived quantity is computed in this module.

ProjectState is plain Python (no Qt object is created while it loads, so it can be built on a worker thread). The
curve the user selected lives in `state.selection`, a small QObject made on first use, on the GUI thread.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

RUN_STEPS = ("describe", "fit", "robustness", "figures", "tables")     # the steps the interface offers, in order
ENGINE_JOB = "engine"                # the one job key of everything that writes into the output folder
SIGMA_FALLBACK = "σ taken as 3 % of I: χ² and BIC then have no statistical meaning"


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


@dataclass
class Notice:
    tone: str                                  # 'warn' | 'muted'
    text: str
    curves: List[str] = field(default_factory=list)


@dataclass
class Staleness:
    kind: str                                  # 'none' (no fit recorded) | 'match' | 'stale'
    sentence: str
    details: List[str] = field(default_factory=list)


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _json_same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


class ProjectState:
    def __init__(self, path):
        self.path = Path(path)
        self.config = None                         # halosaxs.core.pipeline.ProjectConfig
        self.error = ""                            # the project file could not be read
        self.curves: Dict[str, CurveInfo] = {}
        self.input_paths: List[str] = []
        self.curves_error = ""                     # the curves could not be loaded
        self.load_log: List[str] = []              # what the engine said while loading (dropped rows, references)
        self.options = None                        # halosaxs.core.fit_workflow.WorkflowOptions of the project
        self.options_error = ""
        self.samples_error = ""
        self.result = None                         # WorkflowResult of fits.json
        self.result_error = ""
        self.summary = None                        # fit_workflow.summary_table(result)
        self.comparison = None                     # fit_workflow.comparison_table(result)
        self.parameters = None                     # fit_workflow.parameters_table(result)
        self.descriptors = None                    # descriptors.csv
        self.modelfree = None                      # tables.modelfree_sheet(descriptors)
        self.manifest: Optional[dict] = None       # manifest.json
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
        except Exception as exc:                    # noqa: BLE001  a file that is not a project is said, not raised
            st.error = _reason(exc)
            st.loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")
            return st
        say(1, 3, "reading the curves")
        st._load_inputs()
        say(2, 3, "reading the results")
        st.load_outputs()
        say(3, 3, "done")
        st.loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")
        return st

    def _load_inputs(self) -> None:
        from halosaxs.core import pipeline
        from halosaxs.core.fit_workflow import WorkflowOptions
        cfg = self.config
        try:
            self.options = WorkflowOptions.from_dict((cfg.fit or {}).get("options"))
        except Exception as exc:                    # noqa: BLE001
            self.options_error = _reason(exc)
        log = self.load_log.append
        try:
            # the pipeline's own loader (the one step_fit and step_describe use): names, dropped rows, units
            curves, paths = pipeline._curve_set(cfg, log)
        except Exception as exc:                    # noqa: BLE001
            self.curves_error = _reason(exc)
            return
        names = list(curves)
        refs = {n: None for n in names}
        con = {n: {} for n in names}
        try:
            refs = pipeline.references_for(cfg, names, log)
            con = pipeline.contrasts_for(cfg, names, log)
        except Exception as exc:                    # noqa: BLE001
            self.samples_error = _reason(exc)
        for (name, c), p in zip(curves.items(), paths):
            k = con.get(name) or {}
            self.curves[name] = CurveInfo(name=name, path=str(p), curve=c, reference=refs.get(name),
                                          contrast=k.get("contrast"), contrast_alt=k.get("contrast_alt"),
                                          phi_max=k.get("phi_max"))
        self.input_paths = [str(p) for p in paths]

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
        self.stale = self.staleness()

    # ------------------------------------------------------------------ paths and names
    @property
    def ok(self) -> bool:
        return self.config is not None

    @property
    def name(self) -> str:
        return str(self.config.name) if self.config is not None else ""

    @property
    def out_dir(self) -> Optional[Path]:
        return Path(self.config.out) if self.config is not None else None

    @property
    def curves_dir(self) -> Optional[Path]:
        if self.config is None:
            return None
        if self.config.curves:
            p = self.config.resolve(dict(self.config.curves).get("dir"))
            return Path(p) if p else None
        return self.out_dir / "curves"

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

    def steps_run(self) -> List[tuple]:
        """[(step, finished, seconds)] from the manifest, in pipeline order."""
        from halosaxs.core.pipeline import STEPS
        steps = dict((self.manifest or {}).get("steps") or {})
        return [(s, str(steps[s].get("finished", "")), steps[s].get("seconds")) for s in STEPS if s in steps]

    def manifest_outputs(self) -> List[tuple]:
        """[(step, path)] of every output the manifest records."""
        steps = dict((self.manifest or {}).get("steps") or {})
        return [(s, str(o.get("path"))) for s, info in steps.items() for o in (info.get("outputs") or []) if o.get("path")]

    # ------------------------------------------------------------------ fit options
    def option_rows(self) -> List[tuple]:
        """[(option, value, default, differs)] of the fit options, in the engine's order."""
        from halosaxs.core.fit_workflow import WorkflowOptions
        if self.options is None:
            return []
        cur, default = self.options.to_dict(), WorkflowOptions().to_dict()
        return [(k, cur[k], default[k], not _json_same(cur[k], default[k])) for k in cur]

    # ------------------------------------------------------------------ staleness
    def staleness(self) -> Staleness:
        """Compare what the manifest recorded for the fit step (inputs with size and date, options) with the files
        and the project as they are now."""
        from halosaxs.core.pipeline import _file_info
        fit = dict(((self.manifest or {}).get("steps") or {}).get("fit") or {})
        if not fit or self.result is None:
            return Staleness("none", "no results yet")
        recorded = {_norm(i.get("path")): (i.get("size"), i.get("mtime")) for i in (fit.get("inputs") or [])}
        current = {}
        for p in self.input_paths:
            info = _file_info(p)
            current[_norm(p)] = (info.get("size"), info.get("mtime"))
        changed = sorted(p for p in current if p in recorded and current[p] != recorded[p])
        added = sorted(p for p in current if p not in recorded)
        gone = sorted(p for p in recorded if p not in current)
        parts, details = [], []
        if changed:
            parts.append(f"results are older than {_plural(len(changed), 'input file')}")
            details += [f"changed since the fit: {os.path.basename(p)}" for p in changed]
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
        was_fit = dict(((self.manifest or {}).get("config") or {}).get("fit") or {})
        now_fit = dict(self.config.fit or {}) if self.config is not None else {}
        keys = [k for k in ("references", "contrast", "tags") if not _json_same(was_fit.get(k), now_fit.get(k))]
        if keys:
            parts.append(f"the project's {' and '.join(keys)} changed since the last run")
            details.append("project blocks that differ from the recorded run: " + ", ".join(keys))
        if not parts:
            return Staleness("match", "results match the current inputs")
        sentence = "; ".join(parts)
        if not sentence.startswith("results"):
            sentence = "results do not match the project: " + sentence
        return Staleness("stale", sentence, details)

    # ------------------------------------------------------------------ notices
    def notices(self) -> List[Notice]:
        """Things the guide (AGENTS.md) asks to check before trusting a run. Calm facts, never dialogs."""
        out: List[Notice] = []
        if self.config is None:
            return out
        for label, err in (("fit options", self.options_error), ("curves", self.curves_error),
                           ("references and contrasts", self.samples_error), ("fits.json", self.result_error)):
            if err:
                out.append(Notice("warn", f"{label}: {err}"))
        cs = self.curves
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
            if o.gate == "reference" and o.gate_null_max is None and len(refs) < 2:
                out.append(Notice("warn", f"{_plural(len(refs), 'reference curve')}: the gate threshold is not measured "
                                          "from the data (no reference/reference null: peak threshold 1)", refs))
            if o.gate == "none":
                out.append(Notice("warn", "gate disabled (gate = \"none\"): structures are always offered; exploratory only"))
            if o.gate_null_max is not None:
                out.append(Notice("muted", f"the gate threshold is set by hand (gate_null_max = {o.gate_null_max:g})"))
        for line in self.load_log:                  # the engine's own sentences: a reference that is not a curve ...
            text = str(line).strip()
            if "is not among the curves" in text or "no composition/density" in text:
                out.append(Notice("warn", text))
        dropped = [(n, c.n_dropped) for n, c in cs.items() if c.n_dropped]
        if dropped:
            out.append(Notice("muted", "rows dropped on load (non-finite q or I, or q ≤ 0): "
                              + ", ".join(f"{n} {k}" for n, k in dropped), [n for n, _k in dropped]))
        conv = [n for n, c in cs.items() if c.unit_converted]
        if conv:
            out.append(Notice("muted", f"q converted from nm⁻¹ to Å⁻¹ on load: {_names(conv)}", conv))
        unref = [n for n, c in cs.items() if not c.reference and n not in self.references_used()]
        if unref and o is not None and o.gate == "reference":
            what = "structures are offered and flagged" if o.unreferenced == "offer" else "skipped"
            out.append(Notice("muted", f"no reference for {_names(unref)}: {what}", unref))
        return out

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

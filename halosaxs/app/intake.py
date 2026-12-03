"""Open anything: work out what the user handed over (a project file, an output folder, curve files, a folder of
curves, a folder of detector frames) and, for data without a project, write a new project around it.

    plan = inspect(paths)                    # reads, never writes (run it in a job)
    project = create(plan, workspace)        # writes <workspace>/<name>/project.json for plan.kind 'curves' / 'frames'

The rules, in the order they are tried (inspect):

1. one .json file
   - named fits.json or manifest.json, or carrying their format marker -> its folder is an output folder (rule 2);
   - read by ProjectConfig.from_dict without error -> a HALO project: open it;
   - anything else -> 'not a HALO project', with the engine's reason.
2. an output folder (it holds fits.json or manifest.json): the project file is looked for in the folder the manifest
   recorded (config_dir): a .json there whose output folder is this one. Found -> open that project; else the results
   are opened on their own, read-only.
3. a folder: one project file at its top level -> open it; else every file at its top level that the engine's
   load_any_curve reads as a curve (at least two rows) is a curve, the others are skipped and counted; no curve but
   .edf frames somewhere below -> a raw-frame project.
4. several files (or files and folders): the curves among them; .edf files -> a raw-frame project of their folder.

A new project never goes into the data folder: it is written under the workspace (Documents/HALO by default) with
absolute paths to the data. Nothing here imports Qt.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

NOT_CURVES = {".json", ".edf", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".pdf", ".svg", ".xlsx", ".xls",
              ".docx", ".doc", ".pptx", ".h5", ".hdf5", ".nxs", ".cbf", ".zip", ".gz", ".7z", ".npy", ".npz", ".exe", ".dll",
              ".py", ".pyc", ".ipynb", ".md", ".html", ".ini", ".log", ".lnk", ".db", ".tmp"}
MAX_CURVE_BYTES = 64 * 1024 * 1024
FRAME_EXT = ".edf"
OUTPUT_FILES = ("fits.json", "manifest.json")
OUTPUT_FORMATS = ("prism-saxs-fit-workflow", "prism-saxs-manifest")


@dataclass
class Plan:
    kind: str                                  # project | results | curves | frames | not_project | nothing
    sentence: str = ""                         # what was understood, for the status bar and the Project page
    project: Optional[Path] = None             # kind 'project': the project file
    results: Optional[Path] = None             # kind 'results': the output folder
    folder: Optional[Path] = None              # kind 'curves' from one folder / kind 'frames': that folder
    files: List[Path] = field(default_factory=list)       # kind 'curves': the curve files
    skipped: List[str] = field(default_factory=list)      # files that are not curves (names)
    duplicates: List[str] = field(default_factory=list)   # curve files whose name another one already has
    name: str = ""
    frame_roots: List[Path] = field(default_factory=list)    # kind 'frames': the folders that hold the frames
    n_frames: int = 0                          # kind 'frames': how many detector frames were found


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def is_curve(path) -> bool:
    """Whether the engine reads the file as a curve (load_any_curve: named columns or bare columns, two rows or
    more). Binary and document types are not tried."""
    p = Path(path)
    try:
        if not p.is_file() or p.suffix.lower() in NOT_CURVES or p.stat().st_size > MAX_CURVE_BYTES or p.stat().st_size == 0:
            return False
        with open(p, "rb") as fh:
            if b"\x00" in fh.read(4096):
                return False
        from halosaxs.core.loader import load_any_curve
        return load_any_curve(str(p)).npts >= 2
    except Exception:                               # noqa: BLE001  whatever the loader refuses is not a curve
        return False


def _load_project(path: Path):
    from halosaxs.core.pipeline import ProjectConfig
    return ProjectConfig.load(str(path))


def _reason(exc: BaseException) -> str:
    text = str(exc).strip().strip("'\"") or type(exc).__name__
    return re.sub(r"\s+", " ", text)


def find_project_of(output: Path) -> Optional[Path]:
    """The project file that writes into `output`: a .json in the folder the manifest recorded (else next to the
    output folder) whose output folder is this one."""
    folders = []
    try:
        with open(output / "manifest.json", encoding="utf-8") as fh:
            man = json.load(fh)
        dirs = [man.get("config_dir")] + [s.get("config_dir") for s in dict(man.get("steps") or {}).values()]
        folders += [Path(d) for d in dirs if d]
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    folders.append(output.parent)
    seen = set()
    for folder in folders:
        key = os.path.normcase(str(folder))
        if key in seen or not folder.is_dir():
            continue
        seen.add(key)
        for cand in sorted(folder.glob("*.json")):
            try:
                cfg = _load_project(cand)
                if os.path.normcase(os.path.abspath(cfg.out)) == os.path.normcase(os.path.abspath(str(output))):
                    return cand
            except Exception:                       # noqa: BLE001
                continue
    return None


def _inspect_output(folder: Path) -> Plan:
    project = find_project_of(folder)
    if project is not None:
        return Plan("project", f"{folder.name} is an output folder: opened the project that wrote it, {project.name}",
                    project=project)
    if not (folder / "fits.json").is_file() and not (folder / "manifest.json").is_file():
        return Plan("nothing", f"{folder} holds no results")
    return Plan("results", f"{folder.name}: results only, the project file was not found. They are shown as stored; "
                           "nothing can be edited or run from here.", results=folder)


def _inspect_json(path: Path) -> Plan:
    if path.name.lower() in OUTPUT_FILES:
        return _inspect_output(path.parent)
    try:
        with open(path, encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return Plan("not_project", f"{path.name} could not be read as JSON ({_reason(exc)}): nothing opened")
    if isinstance(data, dict) and data.get("format") in OUTPUT_FORMATS:
        return _inspect_output(path.parent)
    if not isinstance(data, dict):
        return Plan("not_project", f"{path.name} is a JSON file but not a HALO project (it is not a set of keys): nothing opened")
    try:
        from halosaxs.core.pipeline import ProjectConfig
        ProjectConfig.from_dict(data, base_dir=str(path.parent))
    except Exception as exc:                        # noqa: BLE001
        return Plan("not_project", f"{path.name} is a JSON file but not a HALO project ({_reason(exc)}): nothing opened")
    return Plan("project", f"opened the project {path}", project=path)


def _split_curves(files: List[Path]) -> tuple:
    """(curves, skipped names, duplicate names): a second file with the name of an earlier curve is left out (the
    engine needs unique names)."""
    curves, skipped, dups, seen = [], [], [], set()
    for f in files:
        if not is_curve(f):
            skipped.append(f.name)
        elif f.stem in seen:
            dups.append(f.name)
        else:
            seen.add(f.stem)
            curves.append(f)
    return curves, skipped, dups


def count_frames(folder: Path) -> int:
    """Detector frames (.edf) in the folder and below it."""
    n = 0
    for _root, _dirs, names in os.walk(folder):
        n += sum(1 for x in names if x.lower().endswith(FRAME_EXT))
    return n


def _frames_plan(roots: List[Path], n_frames: int, files: List[Path]) -> Plan:
    """Folders of detector frames are raw-frame folders, whatever sits next to the frames. The 1D curves the
    instrument wrote beside them are counted and offered as the other reading, never taken silently."""
    curves, _skipped, dups = _split_curves([f for f in files if f.suffix.lower() != FRAME_EXT])
    where = roots[0].name if len(roots) == 1 else f"{len(roots)} folders"
    text = f"{where}: {_plural(n_frames, 'detector frame')}"
    if curves:
        text += f" with {_plural(len(curves), 'instrument-reduced curve')}"
    name = roots[0].name if len(roots) == 1 else Path(os.path.commonpath([str(r) for r in roots])).name
    return Plan("frames", text, folder=roots[0], files=curves, duplicates=dups, name=_safe_name(name),
                frame_roots=list(roots), n_frames=n_frames)


def _inspect_folder(folder: Path) -> Plan:
    if any((folder / n).is_file() for n in OUTPUT_FILES):
        return _inspect_output(folder)
    files = sorted(p for p in folder.iterdir() if p.is_file())
    projects = []
    for p in files:
        if p.suffix.lower() == ".json":
            try:
                cfg = _load_project(p)
                if cfg.curves or cfg.frames_roots:
                    projects.append(p)
            except Exception:                       # noqa: BLE001
                pass
    if len(projects) == 1:
        return Plan("project", f"{folder.name} holds one HALO project: opened {projects[0].name}", project=projects[0])
    if len(projects) > 1:
        return Plan("nothing", f"{folder.name} holds {len(projects)} HALO projects ({', '.join(p.name for p in projects)}): "
                               "open the one you want with Open…")
    n_frames = count_frames(folder)
    if n_frames:                                    # frames first: .dat twins next to them do not make it a curve folder
        return _frames_plan([folder], n_frames, files)
    curves, skipped, dups = _split_curves(files)
    if curves:
        return Plan("curves", folder=folder, files=curves, skipped=skipped, duplicates=dups, name=_safe_name(folder.name))
    return Plan("nothing", f"no curve file, project or detector frame found in {folder}"
                + (f" ({_plural(len(files), 'file')} looked at)" if files else " (the folder is empty)"))


def inspect(paths) -> Plan:
    """What the paths are. Reads files, writes nothing."""
    paths = [Path(p) for p in paths if p]
    paths = [p for p in paths if p.exists()]
    if not paths:
        return Plan("nothing", "nothing to open: the file or folder was not found")
    if len(paths) == 1:
        p = paths[0]
        if p.is_dir():
            return _inspect_folder(p)
        if p.suffix.lower() == ".json":
            return _inspect_json(p)
    files: List[Path] = []
    for p in paths:
        files += sorted(x for x in p.iterdir() if x.is_file()) if p.is_dir() else [p]
    dirs = [p for p in paths if p.is_dir()]
    counts = {d: count_frames(d) for d in dirs}
    if any(counts.values()):                        # several holder folders dropped together: one raw-frame project
        roots = [d for d in dirs if counts[d]]
        return _frames_plan(roots, sum(counts.values()), files)
    frames = [f for f in files if f.suffix.lower() == FRAME_EXT]
    curves, skipped, dups = _split_curves([f for f in files if f.suffix.lower() != FRAME_EXT])
    if curves:
        parents = {os.path.normcase(str(f.parent)) for f in curves}
        return Plan("curves", folder=None, files=curves, skipped=skipped + [f.name for f in frames], duplicates=dups,
                    name=_name_from_files(curves, single_folder=len(parents) == 1))
    if frames:
        root = Path(os.path.commonpath([str(f.parent) for f in frames]))
        return _frames_plan([root], count_frames(root), [])
    if len(paths) == 1:
        return Plan("nothing", f"{paths[0].name} is not a curve HALO can read (a text table with q and I in named columns, "
                               "or in columns 1 and 2), nor a project: nothing opened")
    return Plan("nothing", f"none of the {len(files)} files is a curve HALO can read: nothing opened")


# ----------------------------------------------------------------------------- new projects
def _safe_name(text: str) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(text)).strip(" ._-")
    return text[:60] or "curves"


def _name_from_files(files: List[Path], single_folder: bool) -> str:
    """The common start of the file names when it says something (three characters or more), else their folder."""
    stems = [f.stem for f in files]
    prefix = os.path.commonprefix(stems).rstrip(" ._-0123456789") if len(stems) > 1 else ""
    if len(prefix) >= 3:
        return _safe_name(prefix)
    if len(files) == 1:
        return _safe_name(files[0].stem)
    return _safe_name(files[0].parent.name) if single_folder else "curves"


def default_workspace() -> Path:
    """Documents/HALO (HALO_WORKSPACE_DIR overrides it, for tests and for shared machines)."""
    env = os.environ.get("HALO_WORKSPACE_DIR")
    if env:
        return Path(env)
    docs = Path.home() / "Documents"
    return (docs if docs.is_dir() else Path.home()) / "HALO"


def new_project_dir(workspace, name: str) -> Path:
    """<workspace>/<name>, or <name>-2, -3 … when it exists: an existing project folder is never written into."""
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    k = 1
    while True:
        cand = workspace / (name if k == 1 else f"{name}-{k}")
        try:
            cand.mkdir()
            return cand
        except FileExistsError:
            k += 1


def curves_block(plan: Plan) -> dict:
    """dir + pattern when the plan is a whole folder whose curves share one extension that no other file of the
    folder has; else the list of files. Paths are absolute."""
    files = [f.resolve() for f in plan.files]
    if plan.folder is not None and not plan.duplicates:
        exts = {f.suffix.lower() for f in files}
        if len(exts) == 1:
            ext = exts.pop()
            same = [p for p in plan.folder.iterdir() if p.is_file() and p.suffix.lower() == ext]
            if ext and len(same) == len(files):
                return {"dir": str(plan.folder.resolve()), "pattern": f"*{files[0].suffix}"}
    return {"files": [str(f) for f in files]}


def create(plan: Plan, workspace, as_curves: bool = False) -> Path:
    """Write the new project of a 'curves' or 'frames' plan under the workspace and return its project file; the
    plan's sentence then says what was done. as_curves: for a frames plan, make a project of the instrument's 1D
    curves found next to the frames instead. The engine reads the file back before it is returned."""
    from halosaxs.core.pipeline import ProjectConfig
    if plan.kind == "frames" and as_curves:
        if not plan.files:
            raise ValueError("no instrument-reduced curve next to these frames")
        sub = Plan("curves", folder=plan.frame_roots[0] if len(plan.frame_roots) == 1 else None, files=list(plan.files),
                   duplicates=list(plan.duplicates), name=plan.name, n_frames=plan.n_frames)
        plan.project = create(sub, workspace)
        plan.sentence = sub.sentence
        return plan.project
    folder = new_project_dir(workspace, plan.name or "curves")
    project = folder / "project.json"
    stamp = time.strftime("%Y-%m-%d %H:%M")
    if plan.kind == "curves":
        source = str(plan.folder) if plan.folder is not None else str(Path(os.path.commonpath([str(f.parent) for f in plan.files])))
        cfg = {"_comment": [f"HALO project created by the interface on {stamp} from {source}.",
                            "The data stay where they are: the paths below are absolute. Edit on the Project page or here."],
               "name": folder.name, "curves": curves_block(plan), "output_dir": "output",
               "fit": {"options": {}, "references": {}}}
        extra = []
        if plan.skipped:
            extra.append(f"{_plural(len(plan.skipped), 'other file')} skipped (not curves)")
        if plan.duplicates:
            extra.append(f"{_plural(len(plan.duplicates), 'file')} left out (same name as another curve)")
        if plan.n_frames:
            extra.append(f"the instrument's 1D curves as they are; the {_plural(plan.n_frames, 'detector frame')} beside them were not reduced")
        plan.sentence = (f"new project '{folder.name}' from {_plural(len(plan.files), 'curve file')} in {source}"
                         + (f"; {'; '.join(extra)}" if extra else "") + f". Saved in {folder}; nothing was written next to the data.")
    elif plan.kind == "frames":
        roots = [str(r.resolve()) for r in (plan.frame_roots or [plan.folder])]
        cfg = {"_comment": [f"HALO raw-frame project created by the interface on {stamp} from {', '.join(roots)}.",
                            "Run the inventory step, check pairs.csv, then reduce."],
               "name": folder.name, "frames_roots": roots, "output_dir": "output"}
        plan.sentence = (f"new raw-frame project '{folder.name}' for {_plural(plan.n_frames, 'detector frame')} in "
                         f"{roots[0] if len(roots) == 1 else _plural(len(roots), 'folder')}. Saved in {folder}; "
                         "nothing was written next to the data. The inventory step comes first.")
    else:
        raise ValueError(f"no project to create for a plan of kind {plan.kind!r}")
    with open(project, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False)
    ProjectConfig.load(str(project))
    plan.project = project
    return project

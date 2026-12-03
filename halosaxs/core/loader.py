"""Unified ASCII loader for 1D SAXS/WAXS curves.

Merges the two loaders that evolved separately in the historical tools:
- the reduction app's parser (broad comment prefixes, dominant-column-count
  filtering, transmission/thickness extraction from Xenocs-style headers);
- the plot tool's named-column detection (q / corrected / sigma_corrected ...).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .curve import Curve

COMMENT_PREFIXES = ("#", ";", "//", "%", "!", "'")
DELIM_RE = re.compile(r"[\s,;\t]+")

TRANSMISSION_PATTERNS = [
    re.compile(r"\bTransmittedFlux\b\s*[:=]?\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", re.IGNORECASE),
    re.compile(r"\btrans(?:mission)?\b\s*[:=]?\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", re.IGNORECASE),
    re.compile(r"\btr\b\s*[:=]?\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", re.IGNORECASE),
]
THICKNESS_PATTERNS = [
    re.compile(r"\bthickness\b\s*[:=]?\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(mm|cm|um|µm)?", re.IGNORECASE),
    re.compile(r"\bpath\s*length\b\s*[:=]?\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(mm|cm|um|µm)?", re.IGNORECASE),
]
IMPORTANT_HEADER_KEYS = [
    "Date", "ExposureTime", "SampleDistance", "Intensity1", "SampleEnvKind",
    "SampleEnvPN", "WaveLength", "DetectorModel", "FlatField", "TransmittedFlux",
]


def _convert_length_to_mm(value: float, unit: Optional[str]) -> float:
    unit = (unit or "mm").lower()
    if unit == "cm":
        return value * 10.0
    if unit in ("um", "µm"):
        return value / 1000.0
    return value


def parse_header_key_values(header_lines: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for raw in header_lines:
        line = raw.strip()
        for prefix in COMMENT_PREFIXES:
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
                break
        m = re.match(r"([A-Za-z][A-Za-z0-9_\-]*)\s*(?:[:=]|\s)\s*(.+)", line)
        if not m:
            continue
        key, value = m.group(1).strip(), m.group(2).strip()
        if key and value and key not in out:
            out[key] = value
    return out


def extract_metadata_from_header(header_lines: List[str]) -> Dict[str, object]:
    metadata: Dict[str, object] = {}
    text = "\n".join(header_lines)
    header_map = parse_header_key_values(header_lines)
    metadata["header_fields"] = header_map

    transmission = None
    for pat in TRANSMISSION_PATTERNS:
        m = pat.search(text)
        if m:
            try:
                transmission = float(m.group(1))
            except Exception:
                continue
            break
    if transmission is not None:
        metadata["transmission"] = transmission

    thickness_mm = None
    for pat in THICKNESS_PATTERNS:
        m = pat.search(text)
        if m:
            thickness_mm = _convert_length_to_mm(float(m.group(1)), m.group(2))
            break
    if thickness_mm is not None:
        metadata["thickness_mm"] = thickness_mm

    for key in IMPORTANT_HEADER_KEYS:
        if key in header_map:
            metadata[key] = header_map[key]
    return metadata


def normalize_colname(name: str) -> str:
    return (
        name.strip().lower()
        .replace("(", "").replace(")", "")
        .replace("[", "").replace("]", "")
        .replace("/", "_").replace("-", "_")
    )


def choose_q_i_err_columns(header_tokens: List[str], ncols: int) -> Tuple[int, int, Optional[int]]:
    """Choose q / intensity / error column indices from a named header line."""
    if not header_tokens or len(header_tokens) != ncols:
        if ncols >= 3:
            return 0, 1, 2
        return 0, 1, None

    names = [normalize_colname(x) for x in header_tokens]
    q_candidates = ["q", "q_a^1", "q_a^-1", "q_inv_a", "q_a_1", "q_a__1", "2theta", "two_theta", "tth"]
    i_priority = ["corrected", "i_corr", "iq", "i_q", "intensity", "sample_aligned", "sample", "counts"]
    err_priority = ["sigma_corrected", "sigma_i", "error", "sigma", "err", "uncertainty", "di", "dy"]

    q_idx = 0
    for cand in q_candidates:
        if cand in names:
            q_idx = names.index(cand)
            break
    else:
        for j, nm in enumerate(names):
            if nm.startswith("q"):
                q_idx = j
                break

    i_idx = None
    for cand in i_priority:
        if cand in names:
            i_idx = names.index(cand)
            break
    if i_idx is None or i_idx == q_idx:
        i_idx = 1 if ncols >= 2 else 0

    err_idx = None
    for cand in err_priority:
        if cand in names:
            err_idx = names.index(cand)
            break
    if err_idx is None and ncols == 3:
        err_idx = 2
    return q_idx, i_idx, err_idx


def _parse_numeric_block(path: str) -> Tuple[List[str], np.ndarray]:
    header_lines: List[str] = []
    rows: List[List[float]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(COMMENT_PREFIXES):
                header_lines.append(stripped)
                continue
            tokens = [tok for tok in DELIM_RE.split(stripped) if tok]
            numeric: List[float] = []
            bad = False
            for tok in tokens:
                try:
                    numeric.append(float(tok))
                except ValueError:
                    bad = True
                    break
            if bad:
                header_lines.append(stripped)
                continue
            rows.append(numeric)

    if not rows:
        raise ValueError(f"No numeric rows found in {path}")

    counts: Dict[int, int] = {}
    for row in rows:
        counts[len(row)] = counts.get(len(row), 0) + 1
    n_columns = max(counts.items(), key=lambda item: item[1])[0]
    if n_columns < 2:
        raise ValueError(f"Need at least 2 numeric columns in {path}")
    filtered = [row[:n_columns] for row in rows if len(row) >= n_columns]
    return header_lines, np.asarray(filtered, dtype=float)


def _last_header_tokens(header_lines: List[str], ncols: int) -> List[str]:
    """Tokens of the last commented header line — usually the column names."""
    for raw in reversed(header_lines):
        s = raw.strip()
        for prefix in COMMENT_PREFIXES:
            if s.startswith(prefix):
                s = s[len(prefix):].strip()
                break
        if not s:
            continue
        parts = [p for p in DELIM_RE.split(s) if p]
        if len(parts) == ncols:
            return parts
    return []


def load_curve(path: str, file_role: str = "sample") -> Curve:
    """Load one 1D curve from an ASCII file into a Curve."""
    header_lines, arr = _parse_numeric_block(path)
    ncols = arr.shape[1]
    tokens = _last_header_tokens(header_lines, ncols)
    q_idx, i_idx, err_idx = choose_q_i_err_columns(tokens, ncols)

    q = arr[:, q_idx]
    intensity = arr[:, i_idx]
    sigma = arr[:, err_idx] if err_idx is not None and err_idx < ncols else None

    order = np.argsort(q)
    q, intensity = q[order], intensity[order]
    if sigma is not None:
        sigma = sigma[order]

    mask = np.isfinite(q) & np.isfinite(intensity)
    if sigma is not None:
        mask &= np.isfinite(sigma)
    q, intensity = q[mask], intensity[mask]
    if sigma is not None:
        sigma = sigma[mask]

    uniq = np.concatenate(([True], np.diff(q) > 0))
    q, intensity = q[uniq], intensity[uniq]
    if sigma is not None:
        sigma = sigma[uniq]

    metadata = extract_metadata_from_header(header_lines)
    curve = Curve(
        q=q,
        intensity=intensity,
        sigma=sigma,
        name=Path(path).stem,
        path=str(Path(path).resolve()),
        header_lines=header_lines,
        metadata=metadata,
        transmission=metadata.get("transmission"),
        thickness_mm=metadata.get("thickness_mm"),
        file_role=file_role,
    )
    curve.record("load", path=str(path), columns={"q": q_idx, "I": i_idx, "sigma": err_idx})
    return curve


Q_NAMES = ("q", "q_a", "q_inva", "q_nm", "q_invnm", "q_1/a", "q(1/a)", "q(a-1)")
I_NAMES = ("i", "i_cm", "intensity", "i_abs", "dsigma_domega", "corrected", "i(q)")
SIGMA_NAMES = ("sigma", "sigma_total_cm", "sigma_cm", "di", "err", "error", "sigma_corrected", "idev", "sig(q)")
DQ_NAMES = ("dq", "dq_a", "dq_inva", "sigma_q", "qdev")
Q_PER_NM = ("q_nm", "q_invnm")                     # q in 1/nm: converted to 1/Å on load
DQ_PER_A = ("dq_a", "dq_inva")                     # resolution columns that state 1/Å (never converted)


def _pick(columns: List[str], wanted: Optional[str], candidates: Tuple[str, ...]) -> Optional[str]:
    if wanted is not None:
        if wanted not in columns:
            raise KeyError(f"column {wanted!r} not in {columns}")
        return wanted
    low = {c.lower(): c for c in columns}
    for name in candidates:
        if name in low:
            return low[name]
    return None


def load_tabular_curve(
    path: str,
    q_col: Optional[str] = None,
    i_col: Optional[str] = None,
    sigma_col: Optional[str] = None,
    dq_col: Optional[str] = None,
    file_role: str = "sample",
) -> Curve:
    """Load a delimited table with one header row of column names (after any comment lines).

    Unlike `load_curve`, text columns are allowed (e.g. a per-point provenance label). q / I / sigma are chosen by
    name (or given explicitly); every other column is kept, row-aligned with q, in ``curve.metadata["columns"]``
    (numeric columns as float arrays, text columns as lists), and the resolution column, if any, in
    ``curve.metadata["dq"]``. Rows with non-finite q or I, or with q <= 0, are dropped and COUNTED in
    ``curve.metadata["n_dropped"]`` (never silently). q (and dQ) are returned in 1/Å: a q column named in 1/nm
    (``q_nm``, ``q_invnm``) is divided by 10, and so is the resolution column unless its name says 1/Å; the
    conversion is recorded in ``curve.metadata["q_unit_converted"]`` (the kept columns stay as read).
    """
    header_lines: List[str] = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        lines = fh.read().splitlines()
    start = 0
    for start, raw in enumerate(lines):
        s = raw.strip()
        if not s or s.startswith(COMMENT_PREFIXES):
            header_lines.append(raw)
            continue
        break
    table_text = "\n".join(lines[start:])
    sep = "\t" if "\t" in lines[start] else ("," if "," in lines[start] else r"\s+")
    import io
    df = pd.read_csv(io.StringIO(table_text), sep=sep, engine="python")
    cols = [str(c) for c in df.columns]
    qc = _pick(cols, q_col, Q_NAMES)
    ic = _pick(cols, i_col, I_NAMES)
    if qc is None or ic is None:
        raise ValueError(f"cannot identify q / I columns among {cols}; pass q_col= and i_col=")
    sc = _pick(cols, sigma_col, SIGMA_NAMES)
    dc = _pick(cols, dq_col, DQ_NAMES)
    q_scale = 0.1 if qc.lower() in Q_PER_NM else 1.0
    q = pd.to_numeric(df[qc], errors="coerce").to_numpy(float) * q_scale
    intensity = pd.to_numeric(df[ic], errors="coerce").to_numpy(float)
    keep = np.isfinite(q) & np.isfinite(intensity) & (q > 0)
    n_dropped = int((~keep).sum())
    order = np.argsort(q[keep])
    extra: Dict[str, object] = {}
    for c in cols:
        num = pd.to_numeric(df[c], errors="coerce")
        if num.notna().sum() == df[c].notna().sum():
            extra[c] = num.to_numpy(float)[keep][order]
        else:
            extra[c] = [str(v) for v in np.asarray(df[c].astype(str))[keep][order]]
    sigma = None if sc is None else np.asarray(extra[sc], dtype=float)
    metadata = extract_metadata_from_header(header_lines)
    dq_scale = q_scale if (dc is not None and dc.lower() not in DQ_PER_A) else 1.0
    metadata.update({"columns": extra, "q_col": qc, "i_col": ic, "sigma_col": sc, "dq_col": dc, "n_dropped": n_dropped,
                     "dq": None if dc is None else np.asarray(extra[dc], dtype=float) * dq_scale,
                     "q_unit_converted": "1/nm -> 1/A" if q_scale != 1.0 else None})
    curve = Curve(q=q[keep][order], intensity=intensity[keep][order], sigma=sigma, name=Path(path).stem,
                  path=str(Path(path).resolve()), header_lines=header_lines, metadata=metadata,
                  transmission=metadata.get("transmission"), thickness_mm=metadata.get("thickness_mm"), file_role=file_role)
    curve.record("load_tabular", path=str(path), columns={"q": qc, "I": ic, "sigma": sc, "dq": dc}, n_dropped=n_dropped,
                 q_scale=q_scale)
    return curve


POSITIONAL_COLUMNS = ("q", "I", "sigma", "dQ")


def load_positional_curve(path: str, file_role: str = "sample") -> Curve:
    """Load a table WITHOUT column names: column 1 = q, 2 = I, 3 = sigma (if present), 4 = dQ (if present).

    Columns are separated by blanks, tabs, commas or semicolons (so a decimal comma is not supported). Comment lines
    are skipped. Every other line that does not hold a positive number for q and a number for I (a text header, a short
    row, a non-finite value) is dropped and COUNTED in ``curve.metadata["n_dropped"]``. Rows are sorted by q;
    duplicate q values are kept. q is taken as 1/Å (see ``load_any_curve`` to declare 1/nm). The metadata carry the
    same keys as ``load_tabular_curve`` plus ``"positional": True``.
    """
    import re as _re

    header_lines: List[str] = []
    table: List[List[float]] = []
    n_rejected = 0
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        for raw in fh.read().splitlines():
            s = raw.strip()
            if not s or s.startswith(COMMENT_PREFIXES):
                header_lines.append(raw)
                continue
            tokens = [tok for tok in _re.split(r"[,;\t]|\s+", s) if tok != ""]
            values: List[float] = []
            for tok in tokens[:4]:
                try:
                    values.append(float(tok))
                except ValueError:
                    values.append(float("nan"))
            if len(values) < 2 or not (np.isfinite(values[0]) and np.isfinite(values[1]) and values[0] > 0):
                n_rejected += 1                                   # a text line, a short row, a non-finite or q <= 0 row
                continue
            table.append(values + [float("nan")] * (4 - len(values)))
    if len(table) < 2:
        raise ValueError(f"{path}: fewer than two rows with a positive q and a number for I in columns 1 and 2")
    arr = np.asarray(table, dtype=float)
    order = np.argsort(arr[:, 0], kind="stable")
    arr = arr[order]
    q, intensity = arr[:, 0], arr[:, 1]
    sigma = arr[:, 2] if np.isfinite(arr[:, 2]).any() else None
    dq = arr[:, 3] if np.isfinite(arr[:, 3]).any() else None
    n_dropped = int(n_rejected)
    n_columns = 2 + int(sigma is not None) + int(dq is not None)
    metadata = extract_metadata_from_header(header_lines)
    metadata.update({"columns": {}, "q_col": "column 1", "i_col": "column 2",
                     "sigma_col": None if sigma is None else "column 3", "dq_col": None if dq is None else "column 4",
                     "n_dropped": n_dropped, "dq": dq, "q_unit_converted": None, "positional": True})
    curve = Curve(q=q, intensity=intensity, sigma=sigma, name=Path(path).stem,
                  path=str(Path(path).resolve()), header_lines=header_lines, metadata=metadata,
                  transmission=metadata.get("transmission"), thickness_mm=metadata.get("thickness_mm"), file_role=file_role)
    curve.record("load_positional", path=str(path), n_columns=n_columns, n_dropped=n_dropped)
    return curve


def load_any_curve(path: str, q_col: Optional[str] = None, i_col: Optional[str] = None, sigma_col: Optional[str] = None,
                   dq_col: Optional[str] = None, q_unit: Optional[str] = None, file_role: str = "sample") -> Curve:
    """``load_tabular_curve`` when the file names its columns, else ``load_positional_curve``.

    ``q_unit``: ``None`` keeps what the loader decided (1/nm only when the q column is named so), ``"1/nm"`` declares
    q (and an unlabelled dQ) in 1/nm and divides them by 10, ``"1/A"`` declares 1/Å and undoes a conversion made
    from the column name. The decision is recorded in ``curve.metadata["q_unit_converted"]``.
    """
    if q_unit not in (None, "1/A", "1/nm"):
        raise ValueError(f"q_unit must be '1/A' or '1/nm', not {q_unit!r}")
    explicit = any(c is not None for c in (q_col, i_col, sigma_col, dq_col))
    try:
        curve = load_tabular_curve(path, q_col=q_col, i_col=i_col, sigma_col=sigma_col, dq_col=dq_col, file_role=file_role)
    except ValueError as exc:
        if explicit or "cannot identify q / I columns" not in str(exc):
            raise
        curve = load_positional_curve(path, file_role=file_role)
    if q_unit is None:
        return curve
    converted = bool(curve.metadata.get("q_unit_converted"))
    dq_named_per_A = str(curve.metadata.get("dq_col") or "").lower() in DQ_PER_A
    if q_unit == "1/nm" and not converted:
        curve.q = np.asarray(curve.q, float) * 0.1
        if curve.metadata.get("dq") is not None and not dq_named_per_A:
            curve.metadata["dq"] = np.asarray(curve.metadata["dq"], float) * 0.1
        curve.metadata["q_unit_converted"] = "1/nm -> 1/A (declared)"
    elif q_unit == "1/A" and converted:
        curve.q = np.asarray(curve.q, float) * 10.0
        if curve.metadata.get("dq") is not None and not dq_named_per_A:
            curve.metadata["dq"] = np.asarray(curve.metadata["dq"], float) * 10.0
        curve.metadata["q_unit_converted"] = None
    curve.record("q_unit_declared", q_unit=q_unit)
    return curve


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------


def export_curve(path: str, curve: Curve, fmt: str = "dat", metadata: Optional[Dict[str, object]] = None) -> None:
    """Write a single curve as q / I / sigma with commented metadata."""
    df = pd.DataFrame({"q_A^-1": curve.q, "intensity": curve.intensity})
    if curve.sigma is not None:
        df["sigma"] = curve.sigma
    meta = dict(metadata or {})
    meta.setdefault("name", curve.name)
    fmt = fmt.lower()
    if fmt == "csv":
        with open(path, "w", encoding="utf-8") as fh:
            for key, value in meta.items():
                fh.write(f"# {key}: {value}\n")
            df.to_csv(fh, index=False, lineterminator="\n")
        return
    if fmt == "xlsx":
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="curve")
            meta_df = pd.DataFrame({"key": list(meta.keys()), "value": [str(v) for v in meta.values()]})
            meta_df.to_excel(writer, index=False, sheet_name="metadata")
        return
    with open(path, "w", encoding="utf-8") as fh:
        for key, value in meta.items():
            fh.write(f"# {key}: {value}\n")
        fh.write("# " + "\t".join(df.columns) + "\n")
        for _, row in df.iterrows():
            fh.write("\t".join(f"{val:.10g}" for val in row.values) + "\n")


def export_correction_table(
    path: str,
    q: np.ndarray,
    sample: np.ndarray,
    empty_scaled: np.ndarray,
    corrected: np.ndarray,
    sigma: Optional[np.ndarray] = None,
    metadata: Optional[Dict[str, object]] = None,
    fmt: str = "dat",
) -> None:
    df = pd.DataFrame({
        "q_A^-1": q,
        "sample_aligned": sample,
        "empty_scaled": empty_scaled,
        "corrected": corrected,
    })
    if sigma is not None:
        df["sigma_corrected"] = sigma
    fmt = fmt.lower()
    meta = metadata or {}
    if fmt == "csv":
        with open(path, "w", encoding="utf-8") as fh:
            for key, value in meta.items():
                fh.write(f"# {key}: {value}\n")
            df.to_csv(fh, index=False, lineterminator="\n")
        return
    if fmt == "xlsx":
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="corrected_curve")
            if meta:
                meta_df = pd.DataFrame({"key": list(meta.keys()), "value": [str(v) for v in meta.values()]})
                meta_df.to_excel(writer, index=False, sheet_name="metadata")
        return
    with open(path, "w", encoding="utf-8") as fh:
        for key, value in meta.items():
            fh.write(f"# {key}: {value}\n")
        fh.write("# q_A^-1\tsample_aligned\tempty_scaled\tcorrected")
        if sigma is not None:
            fh.write("\tsigma_corrected")
        fh.write("\n")
        for idx in range(len(q)):
            row = [q[idx], sample[idx], empty_scaled[idx], corrected[idx]]
            if sigma is not None:
                row.append(sigma[idx])
            fh.write("\t".join(f"{val:.10g}" for val in row) + "\n")


def export_summary_table(path: str, rows: List[Dict[str, object]], fmt: str = "csv") -> None:
    df = pd.DataFrame(rows)
    fmt = fmt.lower()
    if fmt == "xlsx":
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="summary")
        return
    if fmt == "json":
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2, default=str)
        return
    df.to_csv(path, index=False)

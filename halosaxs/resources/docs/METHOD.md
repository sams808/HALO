# HALO: physical fitting of SAXS curves

HALO fits reduced 1D SAXS curves with a single, physically constrained engine (`halosaxs.core.fit_workflow`, built on
`halosaxs.core.physical_fit`). For every curve it answers three questions, in this order:

1. **What is the featureless baseline?** A grain power law plus a high-q level.
2. **Is there anything else to fit?** Decided model-free, by comparison with a reference curve.
3. **If so, which physical model describes it, with which sizes, and how robust are those numbers?**

A structure is reported only when it passes explicit rules. Every candidate that was tried stays in the result, with
the reason it was rejected. The engine knows nothing about samples: names, references, contrasts and figure layouts
are supplied by the user.

- [1. Input data](#1-input-data)
- [2. Running a fit](#2-running-a-fit) — one curve from the command line, a series from a project file
- [3. Method](#3-method) — weights, base, gate, candidates, selection, derived quantities, robustness
- [4. Reading the results](#4-reading-the-results)
- [5. Options](#5-options)
- [6. Project file reference](#6-project-file-reference)
- [7. Python API](#7-python-api)
- [8. Limits and good practice](#8-limits-and-good-practice)
- [9. References](#9-references)
- [10. From detector frames to absolute curves](#10-from-detector-frames-to-absolute-curves) — raw holder runs: roles, corrections, merge, options

## 1. Input data

Curves are named-column text tables (tab, comma or whitespace separated; `#` comment lines before the header). The
loader (`halosaxs.core.loader.load_tabular_curve`) picks the columns by name, case-insensitively:

| Quantity | Column names recognised | Needed | Notes |
|---|---|---|---|
| q | `q`, `q_A`, `q_invA`, `q_1/A`, `q(1/A)`, `q(A-1)`; `q_nm`, `q_invnm` | yes | 1/Å. Columns in 1/nm are divided by 10 on load, and so is an unlabelled dQ column (recorded in `metadata["q_unit_converted"]`). |
| I | `I`, `I_cm`, `intensity`, `I_abs`, `dsigma_domega`, `corrected`, `I(q)` | yes | Absolute units (1/cm) are needed for volume fractions. Sizes do not depend on the scale. |
| σ | `sigma`, `sigma_total_cm`, `sigma_cm`, `dI`, `err`, `error`, `sigma_corrected`, `Idev`, `Sig(q)` | recommended | Total uncertainty. 3 % of I when absent. |
| statistical σ | `sigma_stat…`, `dI_stat…` | optional | Counting statistics only; used by the `stat` robustness variant. |
| dQ | `dQ`, `dQ_A`, `dQ_invA`, `sigma_q`, `Qdev` | optional | Gaussian σ of the q resolution (1/Å). Turns on resolution smearing. |
| smeared flags | `smeared…`, `…smear…flag…` | optional | 1 where a Gaussian dQ under-represents the beam. Those points are left out of the `nosmear` variant. |

Every other column, text included, is kept with the curve. Rows with a non-finite q or I, or with q ≤ 0, are dropped
and counted, never silently. Files without column names are read by position: column 1 = q, 2 = I, 3 = σ, 4 = dQ (the last two when present).
Columns may be separated by blanks, tabs, commas or semicolons. Every line that does not hold a positive q and a
number for I is dropped and counted, and the log says the file was read by position.

**q unit.** q is taken in 1/Å unless the column name says 1/nm. For a file in 1/nm whose column name does not say so,
set `"q_unit": "1/nm"` in the `curves` block: q and an unlabelled dQ are divided by 10, and the log records it.
`"q_unit": "1/A"` forces the opposite. Nothing is converted on a guess.

Three inputs make a fit much more informative:

- **A reference curve per sample**: the same material without the minority component, such as a parent
  composition, an untreated state or the matrix alone. The gate (§3.3) compares each curve with its reference. With
  two or more references, the gate threshold is measured from the data. With fewer, it falls back to 1, and the
  result says so.
- **The particle contrast Δρ** (10¹⁰ cm⁻²). It puts spheres on an absolute scale and turns invariants into volume
  fractions. Type it, take it from a samples-table column, or compute it from a phase formula and density against
  the sample's composition and density. The X-ray SLD is r_e·ρ_e (`halosaxs.core.contrast`). The same computation gives
  the stoichiometric ceiling of the phase.
- **dQ**: without it the steep low-q end of a grain law is fitted unsmeared. The error is small but systematic.

## 2. Running a fit

### 2.1 In the application

The desktop interface is not part of version 0.9. Use the command line (2.2, 2.3) or the Python API (7).

### 2.2 One curve from the command line

```
halo quick sample.dat --reference parent.dat --contrast DRHO -o sample_fit
```

`DRHO` is the particle contrast in 10¹⁰ cm⁻². Leave it out to fit spheres on a relative scale.

This writes `fits.json`, `tables.xlsx/.csv/.md`, `<curve>_fit.csv` and `fits.pdf/.png`. For each curve it prints
the retained model and every rejection reason. Without `--reference` the gate is off: structures are offered and
flagged. Other flags:
- `--families teubner_strey debye` limits the candidates;
- `--no-second-population` drops the +UNI2 candidates;
- `--iq4` draws I q⁴;
- `--no-robustness` skips the refits.

### 2.3 A series from a project file

```
halo init project.json --curves-dir reduced_curves
#   edit project.json: references, contrast, series table, figures, tables
halo fit project.json
```

`fit` runs fit → robustness → figures → tables. `run project.json --steps …` runs any subset of inventory, reduce,
describe, fit, robustness, figures and tables. Each step reads the files of the previous one, so any step reruns
alone. `manifest.json` records, for every step, the code version (package, git commit and whether the checkout had
uncommitted changes, library versions), the project settings, options, inputs, outputs and timings. A project can
also start from raw 2D frames (`init --frames-root …`); the inventory and reduce steps then produce the curves.

A complete example. Paths are relative to the project file, and §6 lists every key. The density is that of corundum
(α-Al₂O₃), calculated from its unit cell (a = 4.759 Å, c = 12.991 Å, Z = 6); use your phase's density and keep its
source.

```json
{
  "name": "Doped series",
  "curves": {"dir": "reduced", "pattern": "*_merged.dat", "name_regex": "^(.*)_merged$"},
  "samples_table": "samples.csv",
  "output_dir": "fits_output",
  "fit": {
    "options": {"dbic_min": 10},
    "references": {"pattern": "^(S\\d)_x\\d+$", "replace": "\\1_x0"},
    "contrast": {"phase": "Al2O3", "density_g_cm3": 3.987,
                 "composition_column": "composition", "density_column": "density_g_cm3"},
    "tags": {"holder": "header:holder (H\\d)"},
    "robustness_variants": ["stat", "qmax", "noedge", "nosmear"]
  },
  "series_table": "series.csv",
  "figures": {
    "formats": ["pdf", "png"], "dpi": 600,
    "fit_panels": [{"name": "Fig_fits_{group}", "group": "*", "ncol": 3},
                   {"name": "Fig_fits_structural_Iq4", "only": "structural", "iq4": true}],
    "trends": {"name": "Fig_trends", "x_label": "x (mol%)"}
  },
  "tables": {"base_name": "fits", "extra_columns": {"x (mol%)": "samples:x_mol:2"}}
}
```

`samples.csv` needs a `sample` column matching the curve names (or `sample_key_regex` to map them), plus whatever
the blocks refer to, here `composition` (e.g. `50(SiO2)25(Na2O)25(B2O3)`), `density_g_cm3` and `x_mol`.

## 3. Method

### 3.1 Fitting

- **Residuals in ln I.** Each residual is r = (ln I − ln M) / w, with w = √((σ/I)² + f²) and a relative floor
  f = 0.03. Thanks to the floor, a few very precise points cannot dominate, and systematic errors of a few per cent
  are acknowledged.
- **Resolution.** When dQ is given, the model is smeared point by point with a Gaussian of width dQ (Gauss–Hermite
  quadrature, 12 nodes).
- **Model comparison.** BIC = χ² + k ln n. A difference above 10 is "very strong" evidence (Kass & Raftery 1995),
  and that is the threshold used everywhere.
- **Optimiser.** lmfit `least_squares` from a grid of starts:
  - for structural candidates, the 10 starts with the lowest initial cost are optimised;
  - a best start that runs out of evaluations is continued, up to 3 times.

  "Did not converge" therefore means a genuine failure, not a spent budget. Multistart least squares on these models
  is sensitive to last-digit changes of the input, and the continuation makes the minimum found reproducible.
- **At-bound flag.** A parameter is flagged when it lies within 1 % of a bound, measured on a log scale for ranges
  wider than ×50. A zero lower bound counts only below 10⁻⁴ of the upper bound.
- **Standard errors.** The covariance at the solution is (JᵀJ)⁻¹ × χ²_red, with J the Jacobian of the residual vector
  by central differences in each free parameter (relative step 10⁻⁵, one-sided next to a bound), its columns scaled to
  unit norm and inverted through a singular-value decomposition. The scaling is necessary: a power-law prefactor near
  10⁻⁸ next to an exponent near 4 gives JᵀJ a condition number near 10²⁰. Versions before 0.9.0 took the optimiser's
  own unscaled inversion, which made the grain-law errors 2–3 times too small; values, χ², BIC and every decision were
  not affected. When the Jacobian is rank-deficient (a parameter with no effect, two degenerate terms) no standard
  error is reported. With the 3 % floor, χ²_red is often well below 1, and the errors scale with it: they describe the
  curvature of this objective, not a calibrated noise model.

### 3.2 Base

| Key | Model | Constraint | Meaning |
|---|---|---|---|
| B0 | B q⁻ᵖ + C | p ∈ [3.7, 4.7], C ≥ 0 | Outer surfaces of grains or particles (Porod) + flat level |
| B1 | B q⁻ᵖ + A / (1 + q²ξ²) | ξ ∈ [1, 5] Å | Grain law + sub-nanometre concentration fluctuations (Ornstein–Zernike) |

The grain law is never interpreted as a structural level. ξ is capped so that the Ornstein–Zernike term cannot absorb
nanometre structure. B1 is preferred only when it beats B0 by ΔBIC > 10 with no parameter at a bound.

### 3.3 Gate: is there a structure to fit?

The gate compares each curve with its reference, without a model:

1. The ratio of the curve to its reference is formed after subtracting each curve's fitted high-q term, and
   normalised to 1 at q ≤ 0.006 Å⁻¹, where the grain law dominates both curves.
2. The curve passes when the ratio exceeds 1 by more than its uncertainty over a contiguous run spanning a factor ≥ 2
   in q inside 0.006–0.1 Å⁻¹, **and** its peak exceeds the null maximum.
3. The null maximum is the largest ratio between any two references (all ordered pairs) in the same window. It is the
   scatter between references themselves, for instance grinding or batch differences of the grain law.

A curve that serves as a reference gets no structural term. A curve without a reference is either offered the
candidates with a flag (`unreferenced: "offer"`, the default) or skipped (`"skip"`).

The base residuals are not used to decide. A run of residuals against the base (`fit_gate_span`) is reported as a
diagnostic only, because it fires on clean, featureless curves: a real grain law is not a single power law at the
2–3σ level.

### 3.4 Structural candidates

Every candidate is fitted on both bases. A key without a suffix is on the preferred base; `@B0` / `@B1` marks the
other one. `+UNI2` adds a second, smaller population. Size bounds follow the measured window [q_min, q_max], because a
length outside it cannot be measured.

| Key | Model | Free parameters (bounds) | Describes |
|---|---|---|---|
| SPH | Schulz-polydisperse spheres | φ (0–0.74 with a contrast; a free amplitude without), R (10 Å – 4/q_min), σ_R/R (0.05–0.7) | Dilute particles. φ is a volume fraction when Δρ is known. |
| SPHPY | SPH × Percus–Yevick hard-sphere S(q) | + φ_HS (0–0.5) | Interacting particles. Must beat SPH by ΔBIC > 10. |
| TS | Teubner–Strey | S, d (2π/q_max – 2π/q_min), ξ (5 Å – 2π/q_min) | Quasi-periodic two-phase medium with spacing d and correlation length ξ |
| DAB | Debye–Anderson–Brumberger | A, ξ (2 Å – 1/q_min) | Random two-phase medium with sharp interfaces |
| UNI | Unified level, Porod prefactor tied to G (Beaucage 1996) | G, Rg (5 Å – 1/q_min), d (2–4.5), pf (0.1–1.5) | A population with a Guinier knee |
| +UNI2 | Second unified level | G, Rg (5–100 Å), d (2–4.5), pf (0.1–1.5) | A second, smaller population |

The sphere ensemble uses generalised Gauss–Laguerre quadrature (Golub–Welsch, 64 nodes), which gives the exact
Schulz moments. Past q R = 2.5 / σ_R it hands over smoothly to the Porod asymptote.

### 3.5 Selection

A structural model is retained only if **all** of the following hold:

- the gate passed;
- the fit converged, and no free parameter is at a bound;
- it beats its base by ΔBIC > 10;
- it is visible: the structural component carries ≥ 10 % of the model over a span ≥ ×2 in q, at q ≤ 0.2 Å⁻¹;
- for spheres, the ensemble Rg lies inside the window 1/q_max … 1/q_min. Outside it, the "spheres" are only a q⁻⁴ law,
  i.e. grain-like.

SPHPY must also beat SPH by ΔBIC > 10. A second population must beat the retained single structure by ΔBIC > 10 and
be visible itself. Among the candidates that pass, the lowest BIC wins. Every rejection is recorded with its reason
(`CurveResult.reasons`).

### 3.6 Derived quantities

All lengths are reported in nm.

- **TS**: d, ξ, d/ξ, and the amphiphilicity factor f_a (a maximum of I(q) requires f_a < 0).
- **Spheres**: number-mean R and D, the volume-weighted D, the volume-weighted Scherrer-equivalent length (comparable
  with an XRD crystallite size) and the ensemble Rg. Also φ (absolute), and φ_alt for an alternative contrast.
- **Invariant of the structural component**: Q = ∫ I q² dq, integrated over 10⁻⁶–100 Å⁻¹. From it:
  - the two-phase product φ(1−φ)Δρ² = Q / (2π²);
  - φ for the given Δρ;
  - Δρ_min, the smallest contrast able to produce Q (reached at φ = ½). Any candidate phase must exceed it.
- **Stoichiometric ceiling φ_max**: the largest volume fraction of the phase that the sample's composition allows,
  with oxygen ignored. A φ above φ_max rules the phase out.

### 3.7 Robustness

The retained model is refitted, starting from its own solution, on perturbed data:

| Variant | Perturbation |
|---|---|
| `stat` | Weights from the statistical σ only (skipped when the curve has none) |
| `qmax` | q ≤ 0.2 Å⁻¹ |
| `noedge` | Last point removed |
| `nosmear` | Unsmeared fit without the flagged low-q points (or above `nosmear_qmin`) |
| `offset` | A known calibration offset applied to tagged curves (`offset_variant`): the factor applies below `q_lo` and ramps to 1 at `q_hi` |

A parameter is robust when every variant keeps it within max(20 %, 2σ) of the main value and off its bounds.
`robust_primary` covers the main structure, and `robust_second` covers the second population.

## 4. Reading the results

Outputs of a project run, under `output_dir`:

| File | Content |
|---|---|
| `fits.json` | The full result: every candidate, every parameter, the gate arrays. Reload it with `WorkflowResult.load` or **Load…** in the Fit tab. |
| `fits_summary.csv` | One row per curve: gate, retained model, χ²_red, ΔBIC, next best model, derived quantities, robustness |
| `fits/<curve>_fit.csv` | q, I, model, normalised residual, one column per component |
| `fits_robustness.csv` | One row per (curve, variant, parameter) |
| `tables/<base>.xlsx`, `.csv`, `.md` | Sheets *summary*, *models* (every candidate with its verdict), *parameters*, *robustness*, *notes* (the method in five lines). The csv files are Excel-safe ASCII. |
| `figures/` | Grid of curves, fit panels (I or I q⁴), trends against your x-value |
| `manifest.json` | For every step: code and library versions, project settings, options, inputs (size, date), outputs, timings |

How to read them:

- **Sizes and spacings** (Rg, R, d, ξ) are the robust numbers.
- **Amplitudes** become volume fractions only through a contrast you trust. When it is uncertain, report Δρ_min and
  the two-phase product instead.
- **Near-degenerate families.** When `dBIC_next_minus_retained` < 10, the data do not distinguish the retained model
  from the next one. State both; do not choose.
- **At a bound, or not converged**: not a result. The models sheet shows these candidates with their status, and
  they are never retained.
- A **non-robust** parameter (`robustness_failures` names the parameter:variant pairs) is reported with that flag.
  Trend figures draw it faded.

## 5. Options

`WorkflowOptions` (the `fit.options` block of a project file; Options box of the Fit tab). The defaults are the
recommended values.

| Option | Default | Meaning |
|---|---|---|
| `floor` | 0.03 | Relative floor of the weights |
| `n_nodes` | 12 | Gauss–Hermite nodes of the resolution smearing |
| `smear` | true | Use dQ when a curve has it |
| `grain_p_bounds` | [3.7, 4.7] | Exponent range of the grain law |
| `highq` | ["flat", "oz"] | High-q terms offered to the base |
| `oz_xi_bounds` | [1, 5] | ξ range of the Ornstein–Zernike term (Å) |
| `highq_seed_qmin` | 0.3 | Start value of the high-q term: median I above this q (1/Å) |
| `gate` | "reference" | `"reference"`, or `"none"` (structures always offered, flagged) |
| `gate_window` | [0.006, 0.1] | q window of the gate (1/Å) |
| `norm_qmax` | 0.006 | The ratio is normalised at q ≤ this value |
| `gate_span` | 2 | Minimum span of the excess run (factor in q); also used for visibility |
| `gate_sigma` | 1 | Excess threshold in units of the ratio's uncertainty |
| `gate_null_max` | null | Peak threshold. null = largest reference/reference ratio |
| `unreferenced` | "offer" | Curves without a reference: `"offer"` (flagged) or `"skip"` |
| `families` | all five | Any of `sphere`, `sphere_py`, `teubner_strey`, `debye`, `unified` |
| `second_population` | true | Offer +UNI2 |
| `second_rg_bounds` | [5, 100] | Rg range of the second population (Å) |
| `dbic_min` | 10 | ΔBIC threshold of every comparison |
| `visibility_fraction` | 0.10 | Minimum share of the model carried by a structural component |
| `visibility_qmax` | 0.2 | Visibility is assessed at q ≤ this value (1/Å) |
| `prescreen` | 10 | Starts optimised per structural candidate |
| `max_nfev` | 3000 | Evaluation budget per start (4000 for the bases) |
| `polish_rounds` | 3 | Continuations of a best start that ran out of evaluations (0 = off) |
| `report_q` | 0.45 | The high-q term is also reported at this q (1/Å) |
| `robust_qmax` | 0.2 | q limit of the `qmax` variant (1/Å) |
| `robust_tol` | 0.20 | Relative tolerance of the robustness test (or 2σ, whichever is larger) |
| `nosmear_qmin` | null | `nosmear` variant: fit above this q (else drop the flagged points) |
| `offset_variant` | null | `{"factor", "q_lo", "q_hi", "tag", "value"}`: the `offset` variant for curves whose tag matches |

Unknown keys and unknown families are rejected with an error, never ignored.

## 6. Project file reference

| Key | Content |
|---|---|
| `name` | Project name |
| `curves` | Reduced curves: `dir` + `pattern` (glob, default `*.dat`) and/or `files` (a list of paths), `name_regex` (group 1 = curve name), `exclude_regex`, optional `q_col` / `i_col` / `sigma_col` / `dq_col`, `q_unit` (`"1/A"` or `"1/nm"`). Unknown keys are an error, and so are two curves with the same name. Without this block the curves come from the reduce step. |
| `frames_roots`, `empty_pattern`, `calibrant_pattern`, `exclude_pattern`, `name_from`, `pairing`, `default_wavelength_A`, `reduction` | Raw-frame projects: inventory, pairing and reduction |
| `holders` | Raw-holder projects (§10): `dirs` (holder folders), `names`, `options`, `role_overrides`, `samples_table`, `write_frames`. The merged absolute curves written by the reduce step are the curves of the project. |
| `samples_table`, `sample_key_regex`, `energy_ev` | csv with `sample` plus `mu_mm`, or `composition` + `density_g_cm3`, plus any columns the blocks below refer to |
| `output_dir` | Where everything is written |
| `fit.options` | `WorkflowOptions` overrides (§5) |
| `fit.references` | `{"explicit": {curve: reference}}`, `{"pattern": regex, "replace": replacement}` (re.sub on the full name) and/or `{"column": samples-table column}`. Explicit pairs win over the rule, which wins over the column. A reference must be one of the curves. |
| `fit.contrast` | `{"phase", "density_g_cm3", "alt_density_g_cm3", "composition_column", "density_column", "ceiling"}`, or `{"column": samples-table column}` in 10¹⁰ cm⁻² |
| `fit.tags` | `{tag: "header:<regex with one group>" \| "samples:<column>"}`, used by the `offset` variant |
| `fit.robustness_variants` | Subset of `stat`, `qmax`, `noedge`, `nosmear`, `offset` |
| `series_table` | csv with sample, panel_row, panel_col, stack_index, label (+ colour, marker, linestyle, x_value, family_label, col_title, quantified, note_symbol, group, extra_panels, fit_order). Needed for the grid and trend figures and for table order. |
| `figures` | `formats`, `dpi`, `style`; `grid` (shift_decades, x_range, q_max, per_decade, ylabel); `fit_panels` (a list: `name` with `{group}`, `samples` or `group` (`"*"` = every group), `only: "structural"`, `ncol`, `iq4`, `x_range`, `title`, `per_figure`); `trends` (`name`, `x_label`, optional `panels`); `frame` |
| `tables` | `base_name`, `formats`, `extra_columns` (`{"title": "samples:<column>[:<decimals>]" \| "series:<column>[:<decimals>]"}`) |

`halo init` writes a template with these keys and a comment block.

## 7. Python API

```python
from halosaxs.core.loader import load_tabular_curve
from halosaxs.core.fit_workflow import CurveInput, WorkflowOptions, run_workflow, robustness, summary_table
from halosaxs.core.contrast import phase_contrast_1e10cm2

ref = CurveInput.from_curve(load_tabular_curve("parent.dat"))
# densities in g/cm3: the phase's from its crystal structure, the sample's measured
drho = phase_contrast_1e10cm2("Al2O3", rho_phase, "50(SiO2)25(Na2O)25(B2O3)", rho_sample)
smp = CurveInput.from_curve(load_tabular_curve("sample.dat"), reference=ref.name, contrast=drho)
result = run_workflow([ref, smp], WorkflowOptions())
robustness(result, [ref, smp])
print(summary_table(result).T)
result.save("fits.json")
```

The modules, from the bottom up:

| Module | Content |
|---|---|
| `halosaxs.core.models` | Components (flat, power law, Ornstein–Zernike, Guinier, Guinier–Porod, unified levels, DAB, Teubner–Strey, Schulz spheres with Percus–Yevick S(q)), each with parameters, bounds, units and its literature source |
| `halosaxs.core.resolution` | Gaussian pinhole smearing |
| `halosaxs.core.contrast` | Electron density, X-ray SLD, phase contrast, stoichiometric ceiling, invariant |
| `halosaxs.core.physical_fit` | `fit_physical` (multistart, prescreen, continuation, BIC, at-bound flags), residual runs, reference ratio |
| `halosaxs.core.fit_workflow` | Base, gate, candidates, selection, derived quantities, robustness, tables |
| `halosaxs.core.pipeline`, `halosaxs.cli` (command `halo`) | JSON projects, steps, manifest, command line |
| `halosaxs.core.series_figures`, `halosaxs.core.tables` | Figures and xlsx / csv / md tables |

## 8. Limits and good practice

- **Reduction quality bounds everything.** Absolute calibration, transmission, background and the merge of
  configurations decide what the fit can say. Check them first: overlaps between configurations should agree within
  their uncertainty, and the plateau should agree with the blank.
- **Choose references carefully.** A reference must differ from the sample only by the component whose structure is
  being sought. With several references, their mutual scatter sets the gate threshold, so a poor reference raises
  the bar for every curve.
- **Contrast is a hypothesis.** Volume fractions inherit its uncertainty. Use an alternative density
  (`alt_density_g_cm3`), the stoichiometric ceiling and Δρ_min to test it.
- **Degeneracy is a result.** Spheres, Teubner–Strey and a unified level can describe the same knee. When ΔBIC < 10
  between them, report the size scale, not the morphology.
- **Run time** grows with the candidates. A curve that passes the gate gets up to 20 structural fits (5 families ×
  2 bases × with or without a second population), each from 10 starts, which takes minutes. A curve that fails the
  gate takes seconds. `families` and `second_population` shorten exploratory runs.
- **Start grids** are written for a window starting near q ≈ 0.0026 Å⁻¹ and rescaled to the curve's q_min.

## 9. References

- Beaucage, G. (1995). *J. Appl. Cryst.* 28, 717–728 (unified exponential/power-law approach).
- Beaucage, G. (1996). *J. Appl. Cryst.* 29, 134–146 (polydispersity and the Porod prefactor).
- Debye, P., Anderson, H. R. & Brumberger, H. (1957). *J. Appl. Phys.* 28, 679–683.
- Golub, G. H. & Welsch, J. H. (1969). *Math. Comp.* 23, 221–230 (Gauss quadrature rules).
- Hölzer, G., Fritsch, M., Deutsch, M., Härtwig, J. & Förster, E. (1997). *Phys. Rev. A* 56, 4554–4568 (Kα₁, Kα₂ wavelengths).
- Kass, R. E. & Raftery, A. E. (1995). *J. Am. Stat. Assoc.* 90, 773–795 (Bayes factors; the BIC scale).
- Kinning, D. J. & Thomas, E. L. (1984). *Macromolecules* 17, 1712–1718 (Percus–Yevick S(q) in SAXS).
- Kotlarchyk, M. & Chen, S.-H. (1983). *J. Chem. Phys.* 79, 2461–2469 (Schulz-polydisperse spheres).
- Ornstein, L. S. & Zernike, F. (1914). *Proc. K. Ned. Akad. Wet.* 17, 793–806.
- Porod, G. (1951). *Kolloid-Z.* 124, 83–114.
- Schwarz, G. (1978). *Ann. Stat.* 6, 461–464 (BIC).
- Teubner, M. & Strey, R. (1987). *J. Chem. Phys.* 87, 3195–3200.

## 10. From detector frames to absolute curves

A second way into a project: the raw 2D frames of a sample-changer run on a beamstopless instrument, reduced to one
absolute curve per sample with its uncertainties and its resolution (`halosaxs.core.holder`, `holder_reduce`,
`holder_merge`). The fit steps then read those curves with no further configuration. The recipe was checked against
the stored curves of a real holder series: the merged and per-configuration files are reproduced to the last
printed digit (§10.7).

### 10.1 Inputs

A *holder* is one folder of EDF frames recorded in one run. For each instrument *configuration* (a sample-detector
distance with its slit set) it holds:

| Role | What it is | Used for |
|---|---|---|
| `direct_beam` | the beam with nothing in it | beam width, hence the resolution |
| `blank` | the empty cell, repeated in time (start, middle, end) | background and transmission reference, interpolated in time |
| `calibrant` | a powder with known rings (silver behenate) | sample-detector distance |
| `standard` | a secondary intensity standard | reduced like a sample, reported, never used to rescale |
| `sample` | one frame per sample and *spot* (position in the cell) | the curves |
| `dark` | one frame with the beam blocked (any configuration) | dark rate of the detector |

plus a samples table (csv) with `sample` and `mu_mm` (linear attenuation coefficient, 1/mm) or `composition` +
`density_g_cm3` (μ is then computed at the frame energy by `halosaxs.core.chemistry`), and optionally
`nominal_thickness_mm` (the cell thickness; gives a packing fraction `t_eff / nominal`, nothing else).

Raw folders are only read. Every loader line states the resolved path and the array shape.

### 10.2 Roles, spots and configurations from the header

`scan_holders` reads each header and writes one inventory row per frame. The *label* is the header comment after
`" - "` when the separator is there (`Name - Label`), else the whole comment. Role tests run in a fixed order on the
label (regular expressions, all options): direct beam `^Direct_Beam`, blank `^EMPTY`, standard `^GC`, calibrant
`^AgBeh`, dark `^Dark`, then the sample pattern `^(sample)_(spot)_(configuration)_`, where the spot is one letter
and the configuration one of the defined names. The **configuration is taken from the header distance** (nearest
defined configuration within `distance_tolerance_m`; the slit openings too when a configuration states its
`collimation_mm`); when the label names another one, the header wins and the row says so. Pixel size and wavelength
come from the header and are checked against `pixel_size_m` and `wavelength_A`; a mismatch is noted on the row.

Nothing is guessed. A frame whose label matches no pattern, whose distance matches no configuration (or several), or
a sample without a name or a spot, gets the role `unclassified` with the reason in `note`; it is listed in
`unclassified.csv` and left out. Correct it in the project file:

```json
"role_overrides": {"H1/frame_00012.edf": {"role": "sample", "sample": "A1", "spot": "a"},
                   "H1/frame_00040.edf": {"role": "excluded"}}
```

(fields `role`, `sample`, `spot`, `configuration`; an override that matches no frame is an error). From Python the
inventory is a DataFrame that can be edited and passed to `reduce_inventory`, which validates it again.

### 10.3 Per frame: the corrections in order

Symbols: `c` counts in a pixel, `t` exposure (s), `D` distance, `p` pixel size, `2θ = atan(r p / D)`, `n` pixels
in a ring.

1. **Mask.** Pixels with `c < 0` (gaps, flags) or `c ≥ invalid_at_or_above`; isolated hot pixels, `c > 4 m + 5 √m + 10`
   with `m` the median of the 5 × 5 neighbourhood, farther than `hot_min_radius_px` from the header centre. The
   three counts are kept per frame (`frame_metrics.csv`).
2. **Beam centroid.** Among the valid pixels within `centroid_seed_radius_px` of the header centre, those at or
   above the 99th percentile, weighted by their counts. If the seed is off the detector, or the brightest pixel is
   below `centroid_min_rate_cps`, the header centre is kept.
3. **Flux.** `beam_rate = Σc / t` over the valid pixels with `r < beam_disc_radius_px` about the centroid: the photons
   that crossed the object unscattered. `full_rate = Σc / t` over all valid pixels: the photons that were not
   absorbed (transmitted and scattered).
4. **Rings.** One-pixel rings (`round(r)`) about the centroid over the *diagonal sectors*: pixels farther than
   `axis_exclusion_deg` from both detector axes and outside the rectangle `bar_rect_px` about the beam, which removes
   the slit streaks. Each pixel is divided by `g = cos³(2θ) (1 + cos²(2θ)) / 2`: the solid angle of a flat-detector
   pixel relative to the one on the axis, times the polarisation factor of an unpolarised beam. `g` is computed
   with the **header** distance. TODO: need reference.
5. **Dark rate.** The dark frame is cut in blocks of `dark_block_px`; the dark rate `d` (counts/s/pixel) is the
   median of the block rates. The excess of the brightest block is reported as a leak of the blocked beam.
6. **Distance.** For each calibrant frame and order k = 1…8 the expected ring radius is
   `D_header tan(2 asin(k q₀ λ / 4π)) / p`, `q₀ = calibrant_q_inv_A` (first order of silver behenate, 0.10763 Å⁻¹.
   TODO: need reference). A Gaussian on a sloping line is fitted to the all-azimuth profile within
   ± max(10 px, 6 % of the radius), weighted by the Poisson σ. A ring is kept when its amplitude is positive, its
   centre inside the window and amplitude / median σ > 5. `D` of the configuration is the mean of
   `r_fit p / tan 2θ_k` weighted by `1 / max(σ_r / r, 10⁻⁵)²`. Without any ring the nominal distance is used and said.
7. **Ring intensity and its σ**, with the calibrated `D` for q = (4π/λ) sin(θ):
   `I = Σ(c/g) / n / t − d / g`,  `σ = √(Σc + n d t) / n / t`
   (one detected photon is one unit of pixel value, so Σc is the Poisson variance).
8. **Blank.** For a frame at time τ between the blanks at τ₀ ≤ τ ≤ τ₁ of the same configuration, w = (τ − τ₀)/(τ₁ − τ₀):
   `J_E = (1 − w) I_E0/Φ_E0 + w I_E1/Φ_E1`, with Φ the beam rate of each blank; outside the blanks the nearest one
   is used. The beam and full rates of the blank are interpolated the same way.
9. **Transmission and thickness.** `T = full_rate / full_rate_blank(τ)`,  `t_eff = −ln T / μ`. The beam-disc ratio
   `T_beam` is also reported; it is lower than T by the sample's own scattering.
10. **Absolute intensity.** `dΣ/dΩ = (I/Φ − J_E) / (ΔΩ t_eff)`, `ΔΩ = (p / D)²`, in 1/cm with `t_eff` in cm; σ is the
    quadrature sum of the two terms. Φ is the frame's own beam rate, so no monitor, no standard and no scale factor
    enter. Standards and calibrants stop at `t dΣ/dΩ = (I/Φ − J_E) / ΔΩ` in 1/sr. TODO: need reference.
11. **Usable rings.** `ratio = I / (T_beam I_E)` compares the sample with the attenuated blank. On a running pool of
    5 rings a ring passes when the mean ratio ≥ 1.25 (≥ 5 at r ≤ 30 px) and the mean I ≥ 3 pooled σ. Runs of at least
    8 passing rings (gaps ≤ 3) are candidates; the first is kept, a later one when it starts within 10 rings of the
    previous kept run, or when it is ≥ 15 rings long with a median ratio ≥ 1.5. Rings below the configuration's
    `tail_px` (tail of the direct beam for its slit set) or beyond `r_max_px` are removed. These thresholds are
    empirical settings, not derived quantities. A stricter single-run version (longest run only, rings with more
    than `min_ring_pixels` pixels) is kept as `n_usable` for the acceptance test below.

### 10.4 Per sample: spots, configurations, uncertainties, resolution

1. **Acceptance.** A sample frame is rejected when `T < t_min` (the beam did not cross the sample) or when it has
   fewer than `min_usable_rings` usable rings (single-run count). A second spot closer than
   `spot_repeat_distance_mm` to the first one is a repeat of it, not a second spot.
2. **Rebinning.** Each accepted frame on a logarithmic grid (`bins_per_decade` from `q_grid_min_inv_A` to
   `q_grid_max_inv_A`, bin centre = geometric mean of the edges), usable rings only, inverse-variance mean in a bin:
   `y = Σ(I/σ²)/Σ(1/σ²)`, `e = 1/√Σ(1/σ²)`. Bins outside the configuration's `usable_q_inv_A` are dropped (counted).
3. **Spots.** Frames of one spot (repeats): inverse-variance mean. Spots: plain mean, `e = √Σe² / n`. With exactly
   two spots the relative **spot spread** is `|y_a − y_b| / mean`: it measures how much the loading varies, which
   counting statistics do not. With more than two spots the mean is used and no spread is defined.
4. **Series median spread.** Per configuration and bin, the median of the spreads of all two-spot samples of the
   run; bins without one take the median over q. A one-spot sample carries this median. A configuration listed in
   `spread_from` (one spot by design) takes one q-independent value instead: the median spread of the same sample
   in another configuration over a q band, or the series median there.
5. **Resolution.** Gaussian σ of q from the direct beam of the holder and configuration:
   `σ_r = √((FWHM / 2.3548)² + 1/12)` px, FWHM = geometric mean of the widths of the beam projections on x and z;
   `σ_q² = [(4π/λ) cos θ · σ_r p cos²(2θ) / (2D)]² + (q σ_λ/λ)²`, with `σ_λ/λ = √(2/9) (λ₂ − λ₁) / ((2λ₁ + λ₂)/3)` for
   the Kα₁/Kα₂ doublet in the ratio 2 : 1 (Hölzer et al., 1997). The real beam has wider tails than a Gaussian.
6. **Merge, without any scale factor.** Configurations from the longest to the shortest distance. Each enters only
   inside its `merge_q_inv_A`, with the weight `w = f / var`, `var = e² + (spread · y / 2)²`. `f` is the hand-over
   factor: for a rule `{low, high, [a, b]}`, `f = clip(ln(q/a)/ln(b/a), 0, 1)` for the high-q configuration and
   `1 − f` for the low-q one, 1 otherwise. Then
   `I = Σ w y / Σ w`,  `σ_stat = √Σ(w² e²) / Σ w`,  `dQ = Σ w σ_q / Σ w`,
   `σ_total = √( Σ(w² var) / (Σ w)² + s² )`, where `s` is half the difference between two configurations that both
   contribute to a bin (running median over `overlap_smooth_bins` bins, largest pair). An overlap is reported,
   never used to rescale.
7. **Smeared flag.** `smeared_gt5pct = 1` for merged points below `smeared_below_q_inv_A`: there the beam size
   inflates a steep power law, so those points should be fitted with resolution smearing only (the `nosmear`
   robustness variant leaves them out).

### 10.5 Options (`holders.options`)

Every constant is an option; the defaults are the values the recipe was validated with on one laboratory instrument
(Cu Kα, 75 µm pixels, three configurations at 1.8, 0.9 and 0.37 m). On another instrument at least
`configurations`, `handover`, `spread_from`, `smeared_below_q_inv_A` and the mask sizes must be set. Unknown keys
are an error.

| Option | Default | Meaning |
|---|---|---|
| `configurations` | ESAXS 1.8 m, tail 13 px, usable 0.0022–0.04, merge 0.0022–0.035; SAXSstd 0.9 m, tail 19 px, usable 0.0065–0.26, merge 0.02–0.2; MAXS 0.37 m, tail 13 px, usable 0.011–0.75, merge 0.05–0.75 | list of `{name, distance_m, tail_px, usable_q_inv_A, merge_q_inv_A, collimation_mm}` |
| `distance_tolerance_m`, `collimation_tolerance_mm` | 0.05, 0.02 | matching of the header to a configuration |
| `comment_key`, `comment_separator`, `distance_key`, `exposure_key`, `date_key`, `wavelength_key`, `pixel_keys`, `centre_keys`, `position_keys` | `Comment`, `" - "`, `SampleDistance`, `ExposureTime`, `Date`, `WaveLength`, `PSize_1/2`, `Center_1/2`, `x`/`z` | header fields |
| `pixel_size_m`, `wavelength_A`, `header_rel_tolerance` | 75e-6, null, 1e-4 | expected values the header is checked against (also used when the header has none) |
| `direct_beam_regex`, `blank_regex`, `standard_regex`, `calibrant_regex`, `dark_regex` | `^Direct_Beam`, `^EMPTY`, `^GC`, `^AgBeh`, `^Dark` | role patterns on the label |
| `sample_regex`, `configuration_label_regex`, `frame_pattern` | `^(?P<sample>.+)_(?P<spot>[A-Za-z])_(?P<configuration>{configurations})_`, `_({configurations})_`, `(?i)\.edf$` | `{configurations}` stands for the defined names |
| `invalid_at_or_above` | 1e12 | mask of saturated values |
| `hot_filter_px`, `hot_factor`, `hot_sqrt_factor`, `hot_offset`, `hot_min_radius_px` | 5, 4, 5, 10, 20 | hot-pixel test |
| `centroid_seed_radius_px`, `centroid_percentile`, `centroid_min_pixels`, `centroid_min_rate_cps` | 25, 99, 50, 50 | beam centroid |
| `beam_disc_radius_px` | 16 | direct-beam disc (r < value) |
| `beam_box_half_px` | 60 | box of the beam projections (FWHM) |
| `axis_exclusion_deg`, `bar_rect_px` | 20, [40, 14] | diagonal sectors |
| `n_rings` | 1000 | rings kept per profile |
| `dark_block_px`, `dark_rate_cps_px` | 128, null | dark estimate; a known rate replaces the dark frame |
| `calibrant_q_inv_A`, `calibrant_max_order` | 0.10763, 8 | calibrant rings |
| `calibrant_half_window_px`, `calibrant_half_window_rel`, `calibrant_min_ring_pixels`, `calibrant_min_points`, `calibrant_min_snr`, `calibrant_seed_width_px`, `calibrant_min_rel_err`, `calibrant_maxfev` | 10, 0.06, 30, 10, 5, 2.5, 1e-5, 20000 | ring fit and weighted mean |
| `min_ratio`, `min_ratio_footprint`, `footprint_r_px`, `n_sigma`, `pool_rings` | 1.25, 5, 30, 3, 5 | usable-ring test |
| `min_run_rings`, `max_gap_rings`, `run_join_gap_rings`, `isolated_run_min_rings`, `isolated_run_min_ratio` | 8, 3, 10, 15, 1.5 | runs of usable rings |
| `r_max_px`, `min_ring_pixels` | 850, 20 | outer limit; single-run count only |
| `t_min`, `min_usable_rings`, `spot_repeat_distance_mm` | 0.03, 20, 0.5 | frame acceptance and spot roles |
| `q_grid_min_inv_A`, `q_grid_max_inv_A`, `bins_per_decade` | 0.002, 1.0, 30 | rebinning grid |
| `handover` | `[{"low": "ESAXS", "high": "SAXSstd", "q_inv_A": [0.02, 0.035]}]` | hand-over ramps of the merge |
| `spread_from` | `{"MAXS": {"configuration": "SAXSstd", "q_inv_A": [0.05, 0.15]}}` | configurations that borrow their spot spread |
| `overlap_smooth_bins` | 5 | running median of the overlap term |
| `smeared_below_q_inv_A` | 0.006 | smeared flag |
| `k_alpha1_A`, `k_alpha2_A`, `wavelength_spread_rel`, `fwhm_to_sigma` | 1.5405929, 1.5444274, null, 2.3548 | resolution |
| `summary_configuration` | `SAXSstd` | configuration whose T and t_eff are quoted per sample |
| `overlap_checks` | ESAXS/SAXSstd 0.008–0.015; ESAXS/SAXSstd 0.02–0.03 (flag beyond 15 %); MAXS/SAXSstd 0.05–0.15 (flag beyond 10 %) | ratios between configurations in the quality table |
| `flag_t_below`, `flag_packing_above` | 0.1, 0.74 | flags of the quality table |
| `nominal_thickness_column` | `nominal_thickness_mm` | samples-table column of the cell thickness |

### 10.6 Running it, and the outputs

```
halo init project.json --holders run_1 run_2 run_3     # template with a holders block and every option
#   edit project.json: samples_table, holders.options, holders.role_overrides
halo inventory --config project.json                   # inventory.csv, unclassified.csv (exit code 2 if any)
halo reduce --config project.json                      # inventory + reduce
halo run project.json                                  # ... then describe, fit, robustness, figures, tables
```

Project keys: `holders = {"dirs": [...], "names": [...] or null, "options": {...}, "role_overrides": {...} or a csv
with a "frame" column, "samples_table": path or null (the project's samples_table), "write_frames": true}`. A project
has one source of curves: `holders`, `frames_roots` or `curves`.

| File under `output_dir` | Content |
|---|---|
| `inventory.csv`, `unclassified.csv` | one row per frame: header values, role, sample, spot, configuration, notes |
| `reduced/merged/<sample>_merged.dat` | `q_A  I_cm  sigma_total_cm  sigma_stat_cm  dQ_A  smeared_gt5pct  configurations`; the curves the fit steps read |
| `reduced/per_config/<sample>__<configuration>.dat` | `q_A  I_cm  sigma_stat_cm  spread_rel  dQ_A  merge_weight` over the whole usable range |
| `reduced/frames/<holder>/<frame>.dat` | every reduced frame on its rings: r, q, I, σ, ratio to the blank, pixels, both usable flags |
| `reduced/frames_qc.csv` | per reduced frame: fluxes, T, t_eff, distance, dark, usable counts, accept / reason, spot role |
| `reduced/samples_qc.csv` | per sample: T and roles per configuration and spot, mean T / t_eff / packing fraction, spreads, overlap ratios, merged range, flags |
| `reduced/standards_qc.csv`, `calibrant.csv`, `dark.csv`, `blanks.csv`, `resolution.csv`, `frame_metrics.csv` | distances and their rings, dark, blank flux and drift, beam widths, masks and centroids |
| `reduced/exclusions.csv` | every frame left out or rejected, and every fallback (no dark, no merged point), with stage and reason |
| `manifest.json` | per step: code version, options, every input frame with size and date, outputs |

What to check before fitting: `unclassified.csv` is empty or understood; the distances in `standards_qc.csv` are
within a fraction of a percent of nominal; the dark rate and the blank drift are small; T lies in the measurable
window; the overlap ratios in `samples_qc.csv` are near 1; the standard gives the same level in every configuration.

### 10.7 What it does not do, and what is not established

- **No scaling between configurations** and no use of the standard to set the scale: the absolute scale is the
  direct beam. A wrong μ or density changes `t_eff` and the intensity in proportion. In the validation series μ
  computed from composition and density differed from the tabulated μ by 2 × 10⁻⁶ relative.
- **No comparison of the standard with a reference curve**, no model-free descriptors beyond the `describe` step, no
  SasView / canSAS export of the merged curves.
- **Desmearing is not done.** dQ is a Gaussian σ; the first points keep the `smeared_gt5pct` flag.
- **The dark is one number per holder** (no time or position dependence), and σ is not divided by `g` although I
  is (6 % at the largest angle of the shortest default configuration, less elsewhere).
- **`g` uses the header distance and q the calibrated one**; the difference is below 10⁻³ for the distances met.
- **A sample must belong to one holder.** The same name in two holders is an error.
- **Spread needs two-spot samples.** In a run without any, `σ_total` has no spread term and the sample is flagged.
- **One-spot samples depend on the rest of the series.** Their spread is the median over the two-spot samples of
  all the holders reduced together. It enters `σ_total` and, where two configurations overlap, the weights of the
  merge, hence the merged intensity. Reducing a holder alone or with others can therefore change those curves.
- **A transmission of 1 or more is not rejected** (only `T < t_min` is): it gives a zero or negative thickness.
  Read T in `frames_qc.csv`.
- **A calibrant ring whose fit fails is skipped** without a line in the tables; `calibrant.csv` lists the rings kept.
- **Resolution needs a direct-beam frame per configuration**; without one dQ is NaN and the sample is flagged.
- **Reproduction.** On the validation series (three holders, 280 frames, 42 samples) the 42 merged and 126
  per-configuration files are identical to the stored ones in every printed digit. Intermediate values agree to
  a few 10⁻⁹ relative with the stored ones (the ring fit depends on the numerical library at the 10⁻¹¹ level)
  and to 10⁻¹¹ or better with a rerun of the reference code on the same machine. The opt-in test
  `tests/test_holder_reference.py` repeats the comparison (`HALO_HOLDER_RAW_DIRS`, `HALO_HOLDER_REFERENCE_DIR`,
  `HALO_HOLDER_SAMPLES_TABLE`).

# HALO: guide for AI assistants

You are reading this because you were asked to run HALO, to interpret its output, or to change its code. This file
tells you what the tool decides, how to drive it, every option, and where its results stop being trustworthy. The
full method is in `docs/METHOD.md` and the function reference in `docs/API.md`. When this file and the code disagree,
the code is right: read the code and report the disagreement.

## 1. What HALO is, in five sentences

HALO analyses small-angle X-ray scattering (SAXS) curves of powders and glasses in absolute units. For each curve it
fits a featureless baseline (grain power law plus a high-q level). It then decides, without a model, whether the
curve contains anything more than its reference curve does. Only if that gate passes does it fit structural models,
and it retains one only under explicit rules. Every candidate that was tried is kept in the output with the reason it
was retained or rejected.

The gate is what distinguishes HALO from a general fitting program. Do not bypass it to "get a size".

## 2. Units and conventions (check these before anything else)

| Quantity | Unit inside the code | Unit in reported tables |
|---|---|---|
| q | 1/Å | 1/Å |
| I | 1/cm (absolute) | 1/cm |
| lengths (Rg, R, d, ξ) | Å | nm |
| contrast Δρ | 10¹⁰ cm⁻² | 10¹⁰ cm⁻² |
| density | g/cm³ | g/cm³ |
| dQ | 1/Å, Gaussian standard deviation (not FWHM) | |

- A q column in 1/nm is divided by 10 on load, only when its name says so (`q_nm`, `q_invnm`). An unlabelled q
  column is taken as 1/Å. If a user's file is in 1/nm with a column called `q`, every size comes out 10 times wrong
  with no warning. Check the q range: a laboratory SAXS curve typically spans about 0.002 to 0.5 1/Å.
  For such a file, declare the unit in the project (`"q_unit": "1/nm"` in the `curves` block). Never rescale the
  file by hand or assume the unit: read the header or ask.
- dQ must be the Gaussian σ. If the reduction software wrote a FWHM, divide by 2.355 first.
- Sizes do not depend on the intensity scale. Volume fractions do: they need absolute intensities and a contrast.

## 3. Running it

```
pip install -e .            # from a checkout; Python >= 3.11
halo --help
```

One curve, no project file:

```
halo quick sample.dat --reference parent.dat --contrast DRHO -o out_dir
```

A series:

```
halo init project.json --curves-dir reduced_curves     # writes a template
#   edit project.json (section 5)
halo fit project.json                                  # fit -> robustness -> figures -> tables
halo run project.json --steps describe fit robustness figures tables
```

From raw detector frames: `halo init project.json --frames-root DIR`, then the `inventory` and `reduce` steps come
first. Exit codes: 0 success, 1 error, 2 finished with unpaired sample frames.

From sample-changer runs with their own direct beam, blanks, dark and calibrant ("holders"), to absolute merged
curves and on to the fits: `halo init project.json --holders DIR [DIR ...]`, then `halo run project.json`. See
section 13. Exit code 2 there means that frames could not be classified.

Run time: a curve that fails the gate takes seconds. A curve that passes gets up to 20 structural fits, each from 10
starts, and takes minutes. A 42-curve series took 43 minutes on a laptop. Do not kill a quiet run; progress lines are
printed per candidate.

**Never point two runs at the same `output_dir`.** A run overwrites the previous outputs. To compare with an earlier
run, copy the project file and change `output_dir`.

## 4. Input curves

Named-column text tables (tab, comma or whitespace separated, `#` comment lines above the header).

| Quantity | Column names recognised | Needed |
|---|---|---|
| q | `q`, `q_A`, `q_invA`, `q_1/A`, `q(1/A)`, `q(A-1)`; `q_nm`, `q_invnm` | yes |
| I | `I`, `I_cm`, `intensity`, `I_abs`, `dsigma_domega`, `corrected`, `I(q)` | yes |
| σ | `sigma`, `sigma_total_cm`, `sigma_cm`, `dI`, `err`, `error`, `sigma_corrected`, `Idev`, `Sig(q)` | recommended |
| statistical σ | `sigma_stat…`, `dI_stat…` | optional (`stat` robustness variant) |
| dQ | `dQ`, `dQ_A`, `dQ_invA`, `sigma_q`, `Qdev` | optional (turns on resolution smearing) |
| smeared flag | `smeared…`, `…smear…flag…` | optional (points left out of the `nosmear` variant) |

What the loaders do to the data, so you can tell the user:
- `load_tabular_curve` drops rows with non-finite q or I, or q ≤ 0, and records the count (`n_dropped`).
- The fit excludes points with I ≤ 0, σ ≤ 0 or non-finite values and records the count and reason (`n_excluded`,
  `excluded_reason` in every fit).
- **A curve with no σ column gets σ = 3 % of I.** This is documented but not logged. χ² and BIC then have no
  statistical meaning; say so in any report.
- A file without column names is read by position (q, I, σ, dQ). Every line without a positive q and a number for I
  is dropped and counted, and the log says "read by position". Check that the columns really are in that order.
- `load_curve` is an older reader kept for reduced `.dat` files; it sorts by q and drops non-finite rows and
  duplicate q values without counting them. Projects do not use it.
- The gate ratio is computed only where the sample's q range overlaps the reference's; points outside are dropped
  without a count.

## 5. The project file

JSON. Paths are relative to the file. Keys starting with `_` are comments. Unknown keys raise an error.

| Key | Content |
|---|---|
| `name` | Project name |
| `holders` | Raw-holder project: `dirs`, `names`, `options`, `role_overrides`, `samples_table`, `write_frames` (section 13). One source of curves per project: `holders`, `curves` or `frames_roots` |
| `curves` | `dir` + `pattern` (glob, default `*.dat`) and/or `files` (list of paths), `name_regex` (group 1 = curve name), `exclude_regex`, optional `q_col`, `i_col`, `sigma_col`, `dq_col`, `q_unit` (`"1/A"` or `"1/nm"`) |
| `samples_table` | csv with a `sample` column matching the curve names, plus `composition`, `density_g_cm3` or `mu_mm`, and any column other blocks refer to |
| `sample_key_regex`, `energy_ev` | Map curve names to table rows; photon energy for absorption |
| `output_dir` | Where everything is written |
| `fit.options` | Overrides of the options in section 7 |
| `fit.references` | `{"explicit": {curve: reference}}`, and/or `{"pattern": regex, "replace": replacement}` (re.sub on the full name), and/or `{"column": samples-table column}`. Explicit wins over the rule, which wins over the column. A reference must itself be one of the curves. |
| `fit.contrast` | `{"phase", "density_g_cm3", "alt_density_g_cm3", "composition_column", "density_column", "ceiling"}`, or `{"column": samples-table column}` in 10¹⁰ cm⁻² |
| `fit.tags` | `{tag: "header:<regex with one group>"` or `"samples:<column>"}`; used by the `offset` variant |
| `fit.robustness_variants` | Subset of `stat`, `qmax`, `noedge`, `nosmear`, `offset` |
| `series_table` | csv: sample, panel_row, panel_col, stack_index, label, and optional colour, marker, linestyle, x_value, group… Needed for grid and trend figures and for table order |
| `figures` | `formats`, `dpi`, `style`, `grid`, `fit_panels`, `trends`, `frame` |
| `tables` | `base_name`, `formats`, `extra_columns` |
| `frames_roots`, `empty_pattern`, `calibrant_pattern`, `exclude_pattern`, `name_from`, `pairing`, `default_wavelength_A`, `reduction`, `descriptors` | Raw-frame projects and descriptor options |

A complete worked example is in `docs/METHOD.md`, section 2.3.

## 6. What the workflow does, in order

1. **Base.** B0 = B q⁻ᵖ + C. B1 = B q⁻ᵖ + A/(1 + q²ξ²) with ξ capped at 1–5 Å. B1 is preferred only if it beats B0
   by ΔBIC > 10 with no parameter at a bound. The power law is the outer surface of the grains. It is never
   interpreted as a structural level.
2. **Gate.** The ratio of the curve to its reference is formed after subtracting each one's fitted high-q term, and
   normalised to 1 at q ≤ `norm_qmax`. The curve passes when the ratio exceeds 1 by more than its uncertainty over a
   contiguous run spanning a factor ≥ `gate_span` in q inside `gate_window`, and its peak exceeds the null maximum.
   The null maximum is the largest ratio between any two reference curves in the same window.
3. **Candidates**, each on both bases, each with and without a second small population (`+UNI2`):

   | Key | Model | Describes |
   |---|---|---|
   | SPH | Schulz-polydisperse spheres, absolute scale | dilute particles |
   | SPHPY | SPH × Percus–Yevick hard-sphere S(q) | interacting particles |
   | TS | Teubner–Strey | quasi-periodic two-phase medium: spacing d, correlation length ξ |
   | DAB | Debye–Anderson–Brumberger | random two-phase medium, sharp interfaces |
   | UNI | one unified (Beaucage) level, Porod prefactor tied to G | a population with a Guinier knee |

   Candidate keys read `TS` (on the preferred base), `TS@B1` (on the other base), `TS+UNI2`, `TS+UNI2@B1`.
4. **Selection.** A structural model is retained only if all hold: the gate passed; the fit converged; no free
   parameter is at a bound; it beats its base by ΔBIC > `dbic_min`; its structural component carries ≥
   `visibility_fraction` of the model over a span ≥ `gate_span` in q at q ≤ `visibility_qmax`; for spheres, the
   ensemble Rg lies inside 1/q_max … 1/q_min. SPHPY must also beat SPH by ΔBIC > `dbic_min`. A second population must
   beat the retained single structure by the same margin and be visible itself. Among survivors the lowest BIC wins.
5. **Derived quantities.** Sizes in nm; the invariant Q of the structural component; the two-phase product
   φ(1−φ)Δρ² = Q/(2π²); φ for the given contrast; Δρ_min, the smallest contrast able to produce Q; the
   stoichiometric ceiling φ_max of the phase.
6. **Robustness.** The retained model is refitted from its own solution on perturbed data (section 8). A parameter
   is robust when every variant keeps it within max(20 %, 2σ) and off its bounds.

Fit objective: residuals in ln I, weights 1/√((σ/I)² + floor²), floor 0.03. BIC = χ² + k ln n is computed on that
floored χ². It is a likelihood-based criterion only where the floor is small against σ/I; where the floor dominates,
χ² is smaller than the true one and ΔBIC is conservative.

## 7. Every option (`fit.options`)

The defaults are the recommended values. Change one only with a stated reason, and report the change.

| Option | Default | Meaning | When to change |
|---|---|---|---|
| `floor` | 0.03 | Relative floor of the weights | Raise if systematic errors exceed 3 %. Do not lower to sharpen ΔBIC. |
| `n_nodes` | 12 | Gauss–Hermite nodes of the smearing | Rarely |
| `smear` | true | Use dQ when present | Off only for a sensitivity test |
| `grain_p_bounds` | [3.7, 4.7] | Exponent range of the grain law | If the base hits a bound on every curve, the samples are not sharp-surfaced powders; report it rather than widening silently |
| `highq` | ["flat", "oz"] | High-q terms offered to the base | |
| `oz_xi_bounds` | [1, 5] Å | ξ range of the Ornstein–Zernike term | Do not raise the cap: a larger ξ absorbs nanometre structure |
| `highq_seed_qmin` | 0.3 | Start of the high-q term: median I above this q | Lower it if the curve stops before 0.3 1/Å |
| `gate` | "reference" | or `"none"`: structures always offered, flagged | `"none"` is exploratory only |
| `gate_window` | [0.006, 0.1] | q window of the gate (1/Å) | Must lie inside the measured range and above the normalisation region |
| `norm_qmax` | 0.006 | Ratio normalised at q ≤ this | Must be a region where the grain law dominates both curves. If the curve starts above it, the normalisation silently falls back to 1 |
| `gate_span` | 2 | Minimum span of the excess run (factor in q) | |
| `gate_sigma` | 1 | Excess threshold in units of the ratio's uncertainty | |
| `gate_null_max` | null | Peak threshold; null = largest reference/reference ratio | Set it by hand only with fewer than two references, and say so |
| `unreferenced` | "offer" | Curves with no reference: `"offer"` (flagged) or `"skip"` | |
| `families` | all five | `sphere`, `sphere_py`, `teubner_strey`, `debye`, `unified` | Restrict for a fast exploratory run, not for the final one |
| `second_population` | true | Offer `+UNI2` | |
| `second_rg_bounds` | [5, 100] Å | Rg range of the second population | |
| `dbic_min` | 10 | ΔBIC threshold of every comparison | Do not lower |
| `visibility_fraction` | 0.10 | Minimum share of the model carried by a structural component | |
| `visibility_qmax` | 0.2 | Visibility assessed at q ≤ this | |
| `prescreen` | 10 | Starts optimised per structural candidate | Raise if two runs give different minima |
| `max_nfev` | 3000 | Evaluation budget per start | |
| `polish_rounds` | 3 | Continuations of a start that ran out of budget | 0 turns "out of budget" back into "not converged" |
| `report_q` | 0.45 | The high-q term is also reported at this q | |
| `robust_qmax` | 0.2 | q limit of the `qmax` variant | |
| `robust_tol` | 0.20 | Relative tolerance of the robustness test | |
| `nosmear_qmin` | null | `nosmear` variant: fit above this q | |
| `offset_variant` | null | `{"factor", "q_lo", "q_hi", "tag", "value"}` | Only for a known calibration offset of tagged curves |

The defaults of `gate_window`, `norm_qmax` and the start grids were set on one laboratory instrument whose curves
start near q = 0.0026 1/Å. On another instrument, check that these windows lie inside the measured range before
trusting a gate verdict. The start grids are rescaled to the curve's q_min; the gate windows are not.

Model parameter bounds (sizes follow the measured window, because a length outside it cannot be measured):

| Model | Free parameters and bounds |
|---|---|
| SPH | φ 0–0.74 (with a contrast), R 10 Å – 4/q_min, σ_R/R 0.05–0.7 |
| SPHPY | + φ_HS 0–0.5 |
| TS | S ≥ 0, d 2π/q_max – 2π/q_min, ξ 5 Å – 2π/q_min |
| DAB | A ≥ 0, ξ 2 Å – 1/q_min |
| UNI | G ≥ 0, Rg 5 Å – 1/q_min, d 2–4.5, pf 0.1–1.5 |
| +UNI2 | G ≥ 0, Rg 5–100 Å, d 2–4.5, pf 0.1–1.5 |

## 8. Robustness variants

| Variant | Perturbation |
|---|---|
| `stat` | Weights from the statistical σ only (skipped if the curve has none) |
| `qmax` | q ≤ `robust_qmax` |
| `noedge` | Last point removed |
| `nosmear` | Unsmeared, without the flagged low-q points (or above `nosmear_qmin`) |
| `offset` | A calibration offset applied to tagged curves |

## 9. Outputs and how to read them

| File | Content |
|---|---|
| `fits.json` | Everything: every candidate, parameter, gate array, rejection reason |
| `fits_summary.csv` | One row per curve: gate, retained model, χ²_red, ΔBIC, next best, derived quantities, robustness |
| `fits/<curve>_fit.csv` | q, I, model, normalised residual, one column per component |
| `fits_robustness.csv` | One row per (curve, variant, parameter) |
| `tables/<base>.xlsx`, `.csv`, `.md` | Sheets: summary, models (every candidate and its verdict), parameters, robustness, notes |
| `figures/` | Curve grid, fit panels (I or I q⁴), trends |
| `manifest.json` | For every step separately: package version, git commit and dirty flag, library versions, project settings, options, inputs (size, date), outputs, timings |

Rules for reporting a result to a user. Follow them even when the user would prefer a cleaner story.

1. `retained` equal to the base (`B0` or `B1`) means **no structure was detected**. Say that. Do not quote a size
   from a rejected candidate.
2. A candidate at a bound, or not converged, is not a result, whatever its χ².
3. When `dBIC_next_minus_retained` < 10, the data do not distinguish the retained model from the next one. State
   both and report the size scale, not the morphology.
4. Sizes (Rg, R, d, ξ) are the robust numbers. Amplitudes become volume fractions only through a contrast, and the
   contrast is a hypothesis. When it is uncertain, report Δρ_min and the two-phase product instead of φ.
5. A φ above φ_max rules the assumed phase out. A Δρ_min above the contrast of the assumed phase does the same.
6. A parameter named in `robustness_failures` is reported with that flag, never silently.
7. Always give the uncertainty and the unit with a value, and say which variant or check supports it.
8. χ²_red near 3 with a wave in the residuals: suspect the optimiser before the physics. Rerun with a larger
   `prescreen`; a real minimum is the same from 6 or 10 starts.

## 10. What HALO cannot tell

- **Morphology from a peak alone.** A correlation peak fits Teubner–Strey, interacting spheres and a unified level
  with similar quality. HALO reports which passes its rules, not which is true.
- **Volume fractions without a contrast.** Without Δρ, sphere amplitudes are the product φΔρ².
- **Anything outside the q window.** Sizes much larger than 1/q_min or smaller than 1/q_max are not measured.
- **Anisotropy.** The curves are azimuthal averages.
- **Non-Gaussian beam tails.** Smearing assumes a Gaussian dQ per point. The first one or two points at the lowest q
  can sit several σ above every model for that reason. Do not add a model term to fit them.
- **Reduction errors.** Absolute calibration, transmission, background subtraction and the merge of configurations
  decide what the fit can say. HALO does not repair them. Check that overlapping configurations agree within their
  uncertainties before fitting.
- **A bad reference.** A reference must differ from the sample only by the component under study. The scatter
  between references sets the gate threshold, so one poor reference raises the bar for every curve.

## 11. Checklist for an accurate analysis

Before the run:
1. Curves in absolute units (1/cm), q in 1/Å, with σ and dQ columns. Confirm the q range and the units by eye.
2. At least two reference curves, so the gate threshold is measured from the data instead of defaulting to 1.
3. Sample compositions and measured densities in the samples table; the phase density with its source.
4. A fresh `output_dir`.

After the run:
5. Look for the `[fit]` log line "reference/reference null maximum … (N pairs)". If the line is absent, there were
   not enough references: the peak threshold fell back to 1 and each gate carries the note "no reference/reference
   null available". The threshold is then not data-based; say so.
6. For every curve, read `gate`, `retained`, `at_bound`, `n_excluded`, `chi2_red`, `dBIC_next_minus_retained`.
7. Look at the fit panels in I q⁴ as well as I: a structure invisible in I q⁴ is usually not there.
8. Run the robustness step and read `robustness_failures`.
9. Test the contrast with `alt_density_g_cm3`, φ_max and Δρ_min.
10. Keep `manifest.json` with the results. It is the record of what produced them.

## 12. If you are asked to change the code

- Numbers first. The regression reference is a full fit of a real series whose stored tables the code must reproduce
  exactly. After any change to `models`, `physical_fit`, `fit_workflow`, `contrast`, `resolution`, `loader` or
  `pipeline`, rerun it and compare every parameter, uncertainty, BIC and retained model. After any change to
  `holder`, `holder_reduce` or `holder_merge`, run `tests/test_holder_reference.py` with its three environment
  variables: the merged files must stay identical in every printed digit. A changed retained model, or
  a parameter moved beyond its stored uncertainty, stops the work: report it.
- Multistart least squares on these models is sensitive to last-digit changes. Reordering a sum or changing a
  constant in the last digit can move a fit to another minimum. Treat "harmless" refactors of the model functions as
  changes.
- No invented formula, constant or citation. Every model carries its literature reference in `models.py`.
- Never drop, sort, resample or clip data points without recording the count.
- The command line and any interface call the same functions. No fitting logic outside `halosaxs/core`.
- Run `pytest` before proposing a change. The suite takes about five minutes.
- File-format identifiers inside output files (`prism-saxs-manifest`, the fit-workflow format string) are kept from
  the program HALO was extracted from, so that older result files still load. Do not rename them casually.

## 13. From detector frames to absolute curves (holders)

Method, formulas and the full options table: `docs/METHOD.md`, section 10. What you need to drive it:

```
halo init project.json --holders run_1 run_2      # one folder per sample-changer run
#   edit: samples_table (sample, mu_mm or composition + density_g_cm3), holders.options, holders.role_overrides
halo inventory --config project.json              # inventory.csv + unclassified.csv; exit 2 if any frame is unclassified
halo reduce --config project.json                 # inventory + reduce -> reduced/merged/<sample>_merged.dat
halo run project.json                             # ... then describe, fit, robustness, figures, tables
```

What the reduction decides, in order: role, spot and configuration of every frame from its header; dark rate from
the dark frame; distance of each configuration from the calibrant rings; per frame the intensity normalised by its
own direct beam, minus the blank interpolated in time; T from the whole detector and `t_eff = -ln T / mu`;
dSigma/dOmega in 1/cm; usable rings; then per sample the mean of the spots, the spot spread, the resolution and the
merge of the configurations with no scale factor.

Check, and tell the user, before any fit:

1. `unclassified.csv`. A frame the inventory could not classify is left out, never guessed. Fix it with
   `holders.role_overrides` (`{"<holder>/<file>": {"role", "sample", "spot", "configuration"}}`), or exclude it.
2. `reduced/exclusions.csv`: every frame left out or rejected with its reason (no blank for its configuration, no mu
   for its sample, T below `t_min`, too few usable rings) and every fallback (no dark frame: dark taken as 0).
3. `reduced/standards_qc.csv`: distances within a fraction of a percent of nominal, and from the calibrant (the
   note says "nominal" when no ring was fitted); dark rate; drift of the blank flux.
4. `reduced/samples_qc.csv`: T inside the measurable window, overlap ratios between configurations near 1, flags.
5. The header of a merged file states T, mu and t_eff. The intensity is proportional to 1/mu: a wrong composition
   or density is a wrong absolute scale, and nothing in the data reveals it.

Traps:

- The defaults (configurations, q ranges, hand-over, tail limits, pixel size, mask sizes) belong to one laboratory
  instrument. On another one they are wrong, not approximate. Set `holders.options.configurations` first.
- The configuration comes from the header distance, not from the label. Two configurations at the same distance
  need `collimation_mm`, or their frames are unclassified.
- `sigma_total_cm` contains the spot spread; `sigma_stat_cm` is counting statistics only. One-spot samples carry the
  series median spread; in a run with no two-spot sample there is no spread term at all and the sample is flagged.
- The series median spread couples the samples: a one-spot sample's `sigma_total_cm`, and its merged intensity where
  two configurations overlap, depend on which holders were reduced together. Reduce the whole series in one project.
- `T >= 1` is not rejected (only `T < t_min`): read the transmissions in `reduced/frames_qc.csv`.
- Points with `smeared_gt5pct = 1` are real data inflated by the beam size. Fit them with smearing or leave them
  out; do not interpret an upturn there.
- A sample name may appear in one holder only. The standard is reduced and reported, never used to rescale.
- The absolute scale needs no standard, but it has not been audited against a certified one by this code: say so
  when a volume fraction depends on it.
- Raw folders are read only. `reduced/` is rewritten by every run of the reduce step.

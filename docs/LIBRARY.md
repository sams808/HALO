# HALO as a Python library

`import halosaxs` gives a script or a notebook the same functions the command line and the desktop interface use.
The names listed here are the stable interface. The engine modules under `halosaxs.core` stay importable for finer
control ([API.md](API.md)), but their functions can change between versions.

```
pip install git+https://github.com/sams808/HALO.git             # the library and the `halo` command
pip install "halo-saxs[gui] @ git+https://github.com/sams808/HALO.git"    # with the desktop interface
```

HALO is not on the Python Package Index; it installs from the repository or from a checkout (`pip install -e .`).

Units, everywhere: q in 1/Å, I in 1/cm (absolute), lengths in Å inside fits and in nm in the reported tables,
contrast in 10¹⁰ cm⁻², densities in g/cm³. The method, the options and the limits are in [METHOD.md](METHOD.md).

## Fit a curve against its reference

```python
import halosaxs as hs

parent_a = hs.read_curve("parent_a.dat")
parent_b = hs.read_curve("parent_b.dat")
sample = hs.read_curve("sample.dat")

fit = hs.fit_series(
    [parent_a, parent_b, sample],
    references={sample.name: parent_a.name},
)
print(fit.verdict(sample.name))
print(fit.summary().T)
```

`read_curve` prints what it read: the resolved path, the number of points, the q range, whether the file has σ and
dQ, and how many rows it dropped. Two reference curves let the gate measure its threshold from the data; with one,
the threshold falls back to 1 and the gate result says so.

`fit.verdict(name)` returns one factual sentence. For a curve whose retained model is its base it reads "no
structure detected" and gives no size.

## The functions

### Curves

| Function | Purpose |
|---|---|
| `read_curve(path, q_unit=None, q_col=None, i_col=None, sigma_col=None, dq_col=None, name=None, log=print)` | Read a text table. Named columns when present, else by position (q, I, σ, dQ). `q_unit="1/nm"` declares the unit when the column name does not. Returns a `Curve`. |
| `make_curve(q_inv_A, i_cm1, sigma_cm1=None, dq_inv_A=None, name="curve")` | A `Curve` from arrays in memory. q must be positive and increasing; nothing is sorted or dropped. |
| `Curve` | The curve object: `.q`, `.intensity`, `.sigma`, `.name`, `.metadata` (`dq`, `n_dropped`, the columns kept). |

### Fitting

| Function | Purpose |
|---|---|
| `fit_series(curves, references=None, contrasts_1e10_cm2=None, options=None, tags=None, progress=None)` | The workflow on a series: base, reference gate, candidates, selection. `references` maps a curve name to its reference's name. `contrasts_1e10_cm2` maps a curve name to the particle contrast. Returns a `SeriesFit`. |
| `fit_curve(curve, reference=None, contrast_1e10_cm2=None, options=None)` | One curve, with its reference when there is one. |
| `FitOptions(...)` | The options of the workflow ([METHOD.md](METHOD.md), section 5). Unknown names, wrong kinds and reversed bounds are errors. |
| `load_fit(path)` | Reload a saved result (`fits.json`). |

`SeriesFit`:

| Member | Content |
|---|---|
| `.names` | The curve names |
| `.summary()` | One row per curve: gate, retained model, χ²_red, ΔBIC, next best model, derived quantities in nm |
| `.candidates()` | Every candidate of every curve with its verdict and recorded reason |
| `.parameters()` | Every parameter: value, standard error, bounds, at-bound flag |
| `.fitted_curve(name, candidate=None)` | q, I, model, normalised residual, one column per component |
| `.curve(name)` | The engine's full result of one curve (every fit, the gate arrays, the reasons) |
| `.structure_detected(name)` | True when a structural model was retained |
| `.verdict(name)` | One factual sentence |
| `.check_robustness(variants=("stat", "qmax", "noedge", "nosmear"))` | Refit on perturbed data; the table is returned and kept in `.robustness_table` |
| `.save(path)` | Write the result as JSON |
| `.result`, `.inputs` | The engine objects |

### Models and contrast

| Function | Purpose |
|---|---|
| `list_models()` | The components the engine sums: name, title, literature reference, parameters with defaults, bounds and units |
| `model_intensity(model, q_inv_A, dq_inv_A=None, **parameters)` | I(q) of one component, optionally smeared with a Gaussian resolution |
| `sld_1e10_cm2(composition, density_g_cm3)` | X-ray scattering-length density |
| `contrast_1e10_cm2(phase, phase_density_g_cm3, sample, sample_density_g_cm3)` | SLD(phase) − SLD(sample) |
| `max_volume_fraction(phase, phase_density_g_cm3, sample, sample_density_g_cm3)` | The largest volume fraction of the phase the sample's composition allows |

A composition is a formula (`"Al2O3"`), a mixture string (`"50(SiO2)25(Na2O)25(B2O3)"`) or a `{formula: amount}`
mapping.

### Detector frames and projects

| Function | Purpose |
|---|---|
| `reduce_holders(holder_dirs, samples_table=None, options=None, out_dir=None, log=print)` | From the frames of sample-changer runs to merged absolute curves ([METHOD.md](METHOD.md), section 10). The raw folders are only read; `out_dir` may not lie inside them. Returns the series (`.merged_table(sample)`, `.inventory`, `.samples_qc`, …). |
| `HolderOptions(...)` | Every constant of the reduction |
| `run_project(project_file, steps=None, log=print)` | Run a project file, as `halo run` does. Returns the manifest. |
| `write_demo(folder, force=False)` | Write the synthetic demo series and its project file |
| `compare_outputs(stored_dir, rerun_dir, sigma_tol=1.0, rel_tol=1e-3)` | Does a rerun reproduce a stored output folder? `.verdict` is `identical`, `equivalent` or `different`. |

## Examples

Contrast, then an absolute sphere fit:

```python
drho = hs.contrast_1e10_cm2("Al2O3", 3.987, "50(SiO2)25(Na2O)25(B2O3)", 2.40)
fit = hs.fit_series([parent_a, parent_b, sample],
                    references={sample.name: parent_a.name},
                    contrasts_1e10_cm2={sample.name: drho},
                    options=hs.FitOptions(families=("sphere", "teubner_strey")))
row = fit.summary().set_index("curve").loc[sample.name]
```

The corundum density is the value calculated from its unit cell; use the density of your own phase and keep its
source.

A model curve on your own q grid, with the resolution of a measurement:

```python
import numpy as np
q = np.logspace(-2.5, -0.3, 80)
i = hs.model_intensity("teubner_strey", q, dq_inv_A=0.04 * q, S=400.0, d=500.0, xi=200.0)
```

Raw frames to fits:

```python
series = hs.reduce_holders(["H1", "H2"], samples_table="samples.csv", out_dir="reduced")
table = series.merged_table("sample_1")          # q_A, I_cm, sigma_total_cm, sigma_stat_cm, dQ_A, ...
```

## What the library does not do for you

The limits are those of the method ([METHOD.md](METHOD.md), section 8). In short: a retained model is the one that
passed the rules, not proof of a morphology; volume fractions need a contrast you trust; sizes outside the measured
q window are not measured; and nothing here repairs a faulty reduction.

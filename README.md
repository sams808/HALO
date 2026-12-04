# HALO

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24841925.svg)](https://doi.org/10.5281/zenodo.24841925)

Small-angle X-ray scattering (SAXS) of powders and glasses in absolute units.

HALO answers three questions about each curve, in this order:

1. **What is the featureless baseline?** A power law from the grain surfaces plus a high-q level.
2. **Is there anything else to fit?** Decided without a model, by comparing the curve with a reference curve (the same
   material without the component under study). The threshold comes from the scatter between the references
   themselves.
3. **If so, which physical model describes it, and how robust are the numbers?** Polydisperse spheres (with or
   without a hard-sphere structure factor), Teubner–Strey, Debye–Anderson–Brumberger and unified levels are fitted on
   an absolute scale with resolution smearing. A model is retained only under explicit rules (convergence, no
   parameter at a bound, ΔBIC > 10 against the baseline, a visible contribution), then refitted on perturbed data.

Every candidate that was tried stays in the output with the reason it was retained or rejected. The method is
described in [docs/METHOD.md](docs/METHOD.md), the functions in [docs/API.md](docs/API.md). Assistants and scripts
that drive HALO should read [AGENTS.md](AGENTS.md).

Status: version 0.9.0, the first archived release. See [CHANGELOG.md](CHANGELOG.md).

## Installation

Python 3.11 or later.

```
git clone https://github.com/sams808/HALO.git
cd HALO
pip install -e .            # command line and Python API
pip install -e .[gui]       # with the desktop interface
```

The versions the reference results were computed with are pinned in `packaging/constraints.txt`
(`pip install -c packaging/constraints.txt -e .[gui]`).

## A complete example

`halo demo` writes a small synthetic series with known parameters: two reference curves, one featureless curve, one
with a Teubner–Strey structure and one with spheres. Nothing in it is measured data.

```
halo demo my_demo
halo fit my_demo/demo_project.json
```

The fit takes one to three minutes on a laptop. It prints, for each curve, the gate verdict and the retained model:

```
  reference/reference null maximum 2.86 (2 pairs)
  particles            gate reference PASS (peak 1.07e+04) -> SPH          chi2_r  0.16
  plain                gate reference (peak 1.25e+03) -> B0           chi2_r  0.22
  ref_a                gate is reference -> B0           chi2_r  0.21
  ref_b                gate is reference -> B0           chi2_r  0.14
  textured             gate reference PASS (peak 346) -> TS           chi2_r  0.30
```

and writes tables, figures, one file per fitted curve and a manifest under `my_demo/output`. Recovered against true
values (`my_demo/demo_truth.csv`):

| Curve | Quantity | Recovered | True |
|---|---|---|---|
| textured | Teubner–Strey spacing d | 50.04 ± 0.16 nm | 50 nm |
| textured | correlation length ξ | 19.86 ± 0.16 nm | 20 nm |
| particles | mean sphere radius | 12.02 ± 0.03 nm | 12 nm |
| particles | relative width | 0.196 | 0.2 |
| particles | volume fraction | 0.01004 | 0.01 |

The reduced χ² is below 1 by construction: the demo's uncertainty column (3 %) is larger than its noise (2 %).

## Your own data

```
halo quick sample.dat --reference parent.dat --contrast DRHO -o out      # one curve
halo init project.json --curves-dir reduced_curves                       # a series: write a template, edit it
halo fit project.json
halo gui project.json                                                    # the desktop interface
```

Curves are named-column text tables with q in 1/Å, I in 1/cm, and preferably σ and dQ columns
([docs/METHOD.md](docs/METHOD.md), section 1). `halo compare STORED RERUN` tells whether a rerun reproduces a stored
output folder.

## As a Python library

```python
import halosaxs as hs

parent_a = hs.read_curve("parent_a.dat")
parent_b = hs.read_curve("parent_b.dat")
sample = hs.read_curve("sample.dat")
fit = hs.fit_series([parent_a, parent_b, sample], references={sample.name: parent_a.name})
print(fit.verdict(sample.name))
print(fit.summary().T)
```

The same functions as the command line and the interface, with the same numbers: reading curves, fitting a series,
robustness, models, contrast, reduction of detector frames, projects. See [docs/LIBRARY.md](docs/LIBRARY.md).

## What HALO does not tell

Morphology from a peak alone, volume fractions without a contrast, sizes outside the measured q window, and anything
the data reduction got wrong. See [docs/METHOD.md](docs/METHOD.md), section 8.

## Tests

```
pip install -e .[gui,dev]
pytest
```

## How to cite

Cite the version you used. Each release is archived on Zenodo with its own DOI; the DOI
[10.5281/zenodo.24841925](https://doi.org/10.5281/zenodo.24841925) always resolves to the latest version and lists
every version. Version 0.9.0: [10.5281/zenodo.24841926](https://doi.org/10.5281/zenodo.24841926).

> Soudani, S. (2026). HALO: small-angle X-ray scattering of powders and glasses in absolute units (Version 0.9.0)
> [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24841926

`CITATION.cff` carries the same metadata (GitHub's "Cite this repository").

## License

MIT. See [LICENSE](LICENSE).

# Changelog

## 0.9.0 (2026-12-04)
- **Standard errors corrected.** They now come from a column-scaled central-difference Jacobian inverted by SVD
  (`physical_fit.standard_errors`). The optimiser's unscaled inversion, used before, lost most of its digits on
  badly scaled parameters: the grain-law errors were 2–3 times too small, structural errors were within about
  10 %. Fitted values, χ², BIC and every retained model are unchanged; the robustness tolerance uses the new errors.
- The SAXS engine of PRISM (github.com/sams808/PRISM, commit de9586e) as a standalone package: `halosaxs`, command
  `halo`. Fit engine, workflow, frame reduction, descriptors, figures, tables and their tests are moved with only
  their import lines changed. A rerun of the reference project gives the stored tables to the last digit.
- Not carried over: the 1D empty-subtraction reduction, the manual Guinier / Porod / pseudo-Bragg analysis, WAXS peak
  fitting and the pyFAI full-azimuth reduction.
- The run manifest records the package version, the git commit of a source checkout with a dirty flag, and the
  versions of Python, numpy, scipy, lmfit, pandas, matplotlib, xraydb and fabio.
- `halo demo FOLDER`: a synthetic series with known parameters and its project file.
- `halo compare STORED RERUN`: whether a rerun reproduces a stored output folder (identical / equivalent / different).
- `halo gui`: the desktop interface. `halo --version`.
- `AGENTS.md`: usage, options, limits and reporting rules for assistants that drive the program.
- Curve files without column names are read by position (q, I, σ, dQ), with every rejected line counted. The
  `curves` block accepts a list of `files` and a declared `q_unit` (`"1/A"` or `"1/nm"`), and rejects unknown keys
  and duplicate curve names.
- The manifest records the code version and the project settings of each step separately, and the fit and
  robustness steps record the samples table among their inputs.
- Raw-holder projects (`holders` block, `halo init --holders DIR ...`): frames of sample-changer runs (direct beam,
  blanks, dark, distance calibrant, samples in several configurations) are reduced to absolute merged curves with
  total and statistical uncertainties, resolution and smeared flag, which the fit steps read as they are. Roles
  come from the frame headers, with explicit overrides; every constant is an option; every frame left out is
  listed with its reason (`halosaxs.core.holder`, `holder_reduce`, `holder_merge`; METHOD.md section 10).
- The tabular loader recognises the column names of the instrument's 1D export (`q(A-1)`, `I(q)`, `Sig(q)`).
- Interface: Open and drag-and-drop accept a project, an output folder, curve files, a folder of curves or a folder
  of detector frames; new projects are written to a HALO workspace, never next to the data. References, contrast and
  every fit option are set on screen and saved to the project file.
- Library interface: `import halosaxs` exposes reading, fitting, robustness, models, contrast, holder reduction and
  projects as documented functions (`docs/LIBRARY.md`).

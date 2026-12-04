"""HALO: small-angle X-ray scattering of powders and glasses in absolute units.

Frame reduction, model-free description of the curves, physical fits with a reference gate, explicit selection rules
and robustness variants, figures and tables.

As a program: ``halo run PROJECT.json``, ``halo gui``. As a library::

    import halosaxs as hs

    ref = hs.read_curve("parent.dat")
    smp = hs.read_curve("sample.dat")
    fit = hs.fit_series([ref, smp], references={smp.name: ref.name})
    print(fit.verdict(smp.name))

The public functions live in ``halosaxs.api`` and are reachable from the package itself (``hs.fit_series``). They
are loaded on first use, so ``import halosaxs`` stays light. See docs/LIBRARY.md.
"""
APP_NAME = "HALO"
__version__ = "0.9.0"

_API = (
    "Curve", "FitOptions", "HolderOptions", "SeriesFit",
    "read_curve", "make_curve", "fit_series", "fit_curve", "load_fit",
    "list_models", "model_intensity", "sld_1e10_cm2", "contrast_1e10_cm2", "max_volume_fraction",
    "reduce_holders", "run_project", "write_demo", "compare_outputs",
)
__all__ = ["APP_NAME", "__version__", *_API]


def __getattr__(name):
    if name in _API:
        from halosaxs import api
        return getattr(api, name)
    raise AttributeError(f"module 'halosaxs' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_API))

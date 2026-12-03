"""
halosaxs.core - the science engine of HALO (framework-agnostic, nothing Qt).

Data and reduction: the Curve container with provenance, ASCII loaders (``load_tabular_curve`` for named-column
tables with dQ / statistical sigma / flags, ``load_curve`` for generic two/three-column files), sector reduction of
beamstopless 2D frames (frames, edf_sectors, sector_batch), reduction of raw holder runs to absolute merged curves
(holder, holder_reduce, holder_merge) and model-free descriptors.

Fitting (one engine): the model library (``models``), the single-model fit with per-point resolution smearing
(``physical_fit``), the multi-curve physical workflow with a model-free reference gate, model families, selection
rules and robustness (``fit_workflow``), contrast / invariant / volume-fraction helpers (``contrast``).

Outputs: series figures (``series_figures``), tables (``tables``) and the JSON project pipeline (``pipeline``,
command ``halo``). See docs/METHOD.md.
"""
from halosaxs.core.chemistry import CapillaryConfig, SamplePhysicsConfig
from halosaxs.core.contrast import (electron_density_cm3, invariant, min_contrast_1e10cm2, phase_contrast_1e10cm2,
                                sld_1e10cm2, stoichiometric_ceiling, volume_fraction_from_invariant, xray_sld_1e10cm2)
from halosaxs.core.curve import Curve
from halosaxs.core.descriptors import DescriptorOptions, DescriptorResult, describe_batch, describe_curve, maximum_test, rebin_log
from halosaxs.core.edf_sectors import SectorReduction, reduce_arrays, reduce_frame_pair, sector_anisotropy
from halosaxs.core.fit_workflow import (CurveInput, CurveResult, WorkflowOptions, WorkflowResult, comparison_table,
                                    parameters_table, robustness, run_workflow)
from halosaxs.core.fit_workflow import summary_table as fit_summary_table
from halosaxs.core.frames import FramePair, FrameRecord, PairingResult, inventory_table, pair_frames, scan_frames, write_inventory
from halosaxs.core.holder import HolderOptions, scan_holders
from halosaxs.core.holder_merge import HolderSeries, reduce_holders
from halosaxs.core.loader import load_curve, load_tabular_curve
from halosaxs.core.models import COMPONENTS
from halosaxs.core.physical_fit import PhysFitResult, TermSpec, fit_physical, reference_ratio
from halosaxs.core.pipeline import ProjectConfig, STEPS as PIPELINE_STEPS, run as run_pipeline
from halosaxs.core.resolution import smear_points
from halosaxs.core.sector_batch import (MuSource, ReducedSample, ReductionOptions, classify_loading, export_sasview, load_reduced_dat,
                                    load_reduced_folder, reduce_pairs, summary_table, write_reduced_dat, write_sasview_dat)
from halosaxs.core.series_figures import SeriesTable, export_figure, fit_panels_figure, frame_figure, grid_figure, trends_figure
from halosaxs.core.tables import modelfree_sheet, write_tables, write_workflow_tables

__all__ = [
    "CapillaryConfig", "SamplePhysicsConfig",
    "electron_density_cm3", "invariant", "min_contrast_1e10cm2", "phase_contrast_1e10cm2", "sld_1e10cm2",
    "stoichiometric_ceiling", "volume_fraction_from_invariant", "xray_sld_1e10cm2",
    "Curve",
    "DescriptorOptions", "DescriptorResult", "describe_batch", "describe_curve", "maximum_test", "rebin_log",
    "SectorReduction", "reduce_arrays", "reduce_frame_pair", "sector_anisotropy",
    "CurveInput", "CurveResult", "WorkflowOptions", "WorkflowResult", "comparison_table", "parameters_table",
    "robustness", "run_workflow", "fit_summary_table",
    "FramePair", "FrameRecord", "PairingResult", "inventory_table", "pair_frames", "scan_frames", "write_inventory",
    "HolderOptions", "HolderSeries", "reduce_holders", "scan_holders",
    "load_curve", "load_tabular_curve",
    "COMPONENTS",
    "PhysFitResult", "TermSpec", "fit_physical", "reference_ratio",
    "ProjectConfig", "PIPELINE_STEPS", "run_pipeline",
    "smear_points",
    "MuSource", "ReducedSample", "ReductionOptions", "classify_loading", "export_sasview", "load_reduced_dat", "load_reduced_folder",
    "reduce_pairs", "summary_table", "write_reduced_dat", "write_sasview_dat",
    "SeriesTable", "export_figure", "fit_panels_figure", "frame_figure", "grid_figure", "trends_figure",
    "modelfree_sheet", "write_tables", "write_workflow_tables",
]

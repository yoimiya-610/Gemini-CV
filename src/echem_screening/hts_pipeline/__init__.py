"""High-throughput screening pipeline: dual-module calibration and routing."""

from .actions import AggregatedAction, collect_actions
from .bundle import BundleLoadError, BundleLoadResult, load_bundles
from .calibration import FcCalibration, calibration_from_result, convert_potential
from .config import HtsConfig, load_hts_config
from .gates import check_bundle, compare_pair, contamination, pair_acquisitions
from .manifest import Manifest, ManifestEntry, ManifestError, load_manifest
from .models import (
    CalibratedPeak, CalibratedWindow, CalibrationMode, CalibrationState, ComparabilityReport,
    ConvertedPotential, FormulationBundle, GateFinding, GateSeverity, HtsFormulationResult,
    LoadedAcquisition, MeasurementRole, MethodSummary, PipelineStatus,
    RoutingDecision, RoutingDestination, SideCalibration, UncertaintyStatus,
)
from .pipeline import ModuleConfigs, run_hts_formulation
from .routing import route

__all__ = [
    "AggregatedAction", "BundleLoadError", "BundleLoadResult", "CalibratedPeak",
    "CalibratedWindow", "CalibrationMode", "CalibrationState", "ComparabilityReport",
    "ConvertedPotential", "FcCalibration", "FormulationBundle", "GateFinding",
    "GateSeverity", "HtsConfig", "HtsFormulationResult", "LoadedAcquisition",
    "Manifest", "ManifestEntry", "ManifestError", "MeasurementRole", "MethodSummary",
    "ModuleConfigs", "PipelineStatus", "RoutingDecision", "RoutingDestination",
    "SideCalibration", "UncertaintyStatus", "calibration_from_result", "check_bundle",
    "collect_actions", "compare_pair", "contamination", "convert_potential",
    "load_bundles", "load_hts_config", "load_manifest", "pair_acquisitions", "route",
    "run_hts_formulation",
]

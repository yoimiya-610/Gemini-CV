"""Fc/Fc⁺ internal-standard attribution and midpoint extraction.

Stage one exposes the analysis kernel: configuration, data models, branch
preparation, peak detection, blank differencing, peak pairing, concentration
and scan-rate evidence, scoring and the next-experiment decision.
"""

from .analysis import analyze_fc_peaks
from .config import (
    CurrentMode, FcConfig, PlotConfig, PlotFormat, load_fc_config,
)
from .models import (
    BaselineModel, BlankComparison, CandidateScore, ConcentrationEvidence, ControlMode, CyclePeak,
    DifferenceResult, EvidenceLevel, EvidenceState, FcDataset, FcMetadata, FcResult, FcStatus, FcTrace,
    PeakPair, PointwiseResponse, PreparedBranch, QCFlag, ReferenceCalibration, ScanRateEvidence,
    ScoreBreakdown, Severity, UncertaintyBudget, VertexFit,
)
from .blank import comparability, difference
from .figures import export_fc_plots, plot_fc
from .manifest import FcManifest, FcManifestError, ManifestTrace, load_dataset, load_manifest
from .peaks import detect_peaks
from .prepare import BranchPreparationError, prepare_branch, split_traces

__all__ = [
    "BaselineModel", "BlankComparison", "BranchPreparationError", "CandidateScore", "ConcentrationEvidence",
    "ControlMode", "CurrentMode", "CyclePeak", "DifferenceResult", "EvidenceLevel", "EvidenceState",
    "FcConfig", "FcDataset", "FcManifest", "FcManifestError", "FcMetadata", "FcResult", "FcStatus",
    "FcTrace", "ManifestTrace", "PeakPair", "PlotConfig", "PlotFormat", "PointwiseResponse",
    "PreparedBranch", "QCFlag", "ReferenceCalibration", "ScanRateEvidence", "ScoreBreakdown", "Severity",
    "UncertaintyBudget", "VertexFit", "analyze_fc_peaks", "comparability", "detect_peaks", "difference",
    "export_fc_plots", "load_dataset", "load_fc_config", "load_manifest", "plot_fc", "prepare_branch",
    "split_traces",
]

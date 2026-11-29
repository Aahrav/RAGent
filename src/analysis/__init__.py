"""TRACE narrative continuity analysis and validation package."""

from src.analysis.character_checker import (
    AttributeObservation,
    CharacterConsistencyChecker,
    CharacterConsistencyReport,
    CharacterSnapshot,
    CharacterStateTracker,
    CharacterViolation,
    CharacterViolationType,
)
from src.analysis.report_generator import (
    FindingCategory,
    FindingStatus,
    FindingStatusResponse,
    FindingStatusUpdate,
    PlotHoleFinding,
    PlotHoleReport,
    PlotHoleReportGenerator,
    SortField,
    SortOrder,
)
from src.analysis.timeline_validator import (
    Severity,
    SourceLocation,
    TimelineValidationReport,
    TimelineValidator,
    TimelineViolation,
    ViolationType,
)

__all__ = [
    "AttributeObservation",
    "CharacterConsistencyChecker",
    "CharacterConsistencyReport",
    "CharacterSnapshot",
    "CharacterStateTracker",
    "CharacterViolation",
    "CharacterViolationType",
    "FindingCategory",
    "FindingStatus",
    "FindingStatusResponse",
    "FindingStatusUpdate",
    "PlotHoleFinding",
    "PlotHoleReport",
    "PlotHoleReportGenerator",
    "Severity",
    "SortField",
    "SortOrder",
    "SourceLocation",
    "TimelineValidationReport",
    "TimelineValidator",
    "TimelineViolation",
    "ViolationType",
]


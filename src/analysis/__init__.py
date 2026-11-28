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
    "Severity",
    "SourceLocation",
    "TimelineValidationReport",
    "TimelineValidator",
    "TimelineViolation",
    "ViolationType",
]


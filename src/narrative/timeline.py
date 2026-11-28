"""Narrative Timeline Constructor (DAG) for TRACE (Issue #57).

Builds an ordered timeline of narrative events linked by temporal relations
(before, after, simultaneous, during), resolves relative temporal references
(e.g., "the next morning", "three days later"), and performs topological sorting.
"""

from __future__ import annotations

import re
from typing import Any, Literal

import networkx as nx
from pydantic import BaseModel, Field

from src.narrative.extractor import DocumentExtraction, TemporalMarker
from src.utils.logger import get_logger

logger = get_logger(__name__)

TemporalRelation = Literal["before", "after", "simultaneous", "simultaneous_with", "during"]

_WORD_NUMBERS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "several": 3,
    "few": 3,
    "couple": 2,
}

_UNIT_MINUTES: dict[str, int] = {
    "second": 1,
    "seconds": 1,
    "minute": 1,
    "minutes": 1,
    "hour": 60,
    "hours": 60,
    "day": 1440,
    "days": 1440,
    "week": 10080,
    "weeks": 10080,
    "month": 43200,
    "months": 43200,
    "year": 525600,
    "years": 525600,
}

_REL_OFFSET_RE = re.compile(
    r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|several|few|couple)\s+"
    r"(seconds?|minutes?|hours?|days?|weeks?|months?|years?)\s+"
    r"(later|after|earlier|before|ago)\b",
    re.IGNORECASE,
)
_NEXT_PERIOD_RE = re.compile(
    r"\b(?:the\s+)?next\s+(morning|day|afternoon|evening|night|week|month|year)\b",
    re.IGNORECASE,
)
_SIMUL_RE = re.compile(
    r"\b(?:meanwhile|simultaneously|at\s+the\s+same\s+time|continuous|during)\b",
    re.IGNORECASE,
)


def resolve_relative_time(
    cue: str | None,
    base_offset_minutes: int = 0,
) -> tuple[int, str]:
    """Resolve a relative temporal cue into (offset_minutes, human_estimated_time).

    Examples:
        "three days later" from 0 -> (4320, "T+3d (Day 4)")
        "the next morning" from 0 -> (720, "T+12h (Day 1)")
        "2 hours earlier" from 1440 -> (1320, "T+22h (Day 1)")
    """
    if not cue or not cue.strip():
        return base_offset_minutes, _format_offset(base_offset_minutes)

    clean = cue.strip()

    m = _REL_OFFSET_RE.search(clean)
    if m:
        qty_raw, unit_raw, direction = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
        qty = int(qty_raw) if qty_raw.isdigit() else _WORD_NUMBERS.get(qty_raw, 1)
        unit_mins = _UNIT_MINUTES.get(unit_raw, 60)
        delta = qty * unit_mins
        if direction in ("earlier", "before", "ago"):
            delta = -delta
        new_offset = base_offset_minutes + delta
        return new_offset, f"{_format_offset(new_offset)} [{clean}]"

    m_next = _NEXT_PERIOD_RE.search(clean)
    if m_next:
        period = m_next.group(1).lower()
        period_mins = {
            "morning": 720,
            "day": 1440,
            "afternoon": 900,
            "evening": 1080,
            "night": 1200,
            "week": 10080,
            "month": 43200,
            "year": 525600,
        }.get(period, 1440)
        new_offset = base_offset_minutes + period_mins
        return new_offset, f"{_format_offset(new_offset)} [{clean}]"

    if _SIMUL_RE.search(clean):
        return base_offset_minutes, f"{_format_offset(base_offset_minutes)} [{clean}]"

    # Explicit non-relative anchor (e.g. "SUMMER 1945", "NIGHT", "00:01:12,300")
    return base_offset_minutes, clean


def _format_offset(minutes: int) -> str:
    sign = "-" if minutes < 0 else "+"
    abs_m = abs(minutes)
    days, rem = divmod(abs_m, 1440)
    hours, mins = divmod(rem, 60)
    if days > 0:
        return f"T{sign}{days}d {hours:02d}h{mins:02d}m (Day {days + 1})"
    return f"T{sign}{hours:02d}h{mins:02d}m (Day 1)"


# ── Pydantic v2 Timeline Models ────────────────────────────────────────────────


class TimelineEvent(BaseModel):
    """A single narrative event node on the Timeline DAG."""

    event_id: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    characters: list[str] = Field(default_factory=list)
    location: str | None = Field(default=None)
    scene_id: str | None = Field(default=None)
    source_segment: str | None = Field(default=None)
    estimated_time: str | None = Field(default=None)
    estimated_offset_minutes: int = Field(default=0)
    narrative_index: int = Field(default=0, ge=0)


class TimelineLink(BaseModel):
    """A temporal relationship edge between two timeline events."""

    source_event_id: str = Field(..., min_length=1)
    relation: TemporalRelation
    target_event_id: str = Field(..., min_length=1)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    cue: str | None = Field(default=None)


# ── Timeline Constructor (DAG) ─────────────────────────────────────────────────


class TimelineConstructor:
    """Constructs and topologically orders a Directed Acyclic Graph of narrative events."""

    def __init__(self, title: str = "Untitled") -> None:
        self.title = title
        self.dag: nx.DiGraph = nx.DiGraph()
        self.events: dict[str, TimelineEvent] = {}
        self.links: list[TimelineLink] = []
        self._scene_to_events: dict[str, list[str]] = {}

    @classmethod
    def from_extraction(cls, extraction: DocumentExtraction) -> "TimelineConstructor":
        """Build a Timeline DAG from a DocumentExtraction."""
        tc = cls(title=extraction.title)
        current_offset = 0

        for seg in extraction.segments:
            cue = None
            for tm in seg.temporal_markers:
                if tm.cue:
                    cue = tm.cue
                    break
            if cue is None:
                for fact in seg.triples:
                    if fact.predicate == "occurs_at":
                        cue = fact.object
                        break

            current_offset, est_time = resolve_relative_time(cue, current_offset)

            for ev in seg.events:
                eid = f"ev_{len(tc.events):04d}_{seg.scene_id}"
                tl_ev = TimelineEvent(
                    event_id=eid,
                    description=ev.description,
                    characters=list(ev.characters),
                    location=ev.location,
                    scene_id=ev.scene_id or seg.scene_id,
                    source_segment=ev.source_segment or seg.segment_id,
                    estimated_time=est_time,
                    estimated_offset_minutes=current_offset,
                    narrative_index=len(tc.events),
                )
                tc.add_event(tl_ev)

        # Link events using extracted TemporalMarkers
        for marker in extraction.all_temporal_markers:
            tc._apply_temporal_marker(marker)

        # Ensure sequential narrative progression when no explicit link contradicts it
        ordered_ids = list(tc.events.keys())
        for i in range(len(ordered_ids) - 1):
            a, b = ordered_ids[i], ordered_ids[i + 1]
            if not tc.dag.has_edge(a, b) and not tc.dag.has_edge(b, a):
                # Only add implicit forward edge if no simultaneous link connects them
                if not any(
                    l.relation in ("simultaneous", "simultaneous_with", "during")
                    and {l.source_event_id, l.target_event_id} == {a, b}
                    for l in tc.links
                ):
                    tc.add_link(a, "before", b, confidence=0.6, cue="narrative_sequence")

        return tc

    @classmethod
    def from_db(cls, document_id: Any, db: Any | None = None) -> "TimelineConstructor":
        """Reconstruct a Timeline DAG from persisted NarrativeEventRecord & TemporalLink rows."""
        import uuid as _uuid

        from src.storage.db.database import SessionLocal
        from src.storage.db.models import (
            Document,
            NarrativeEventRecord,
            NarrativeTemporalLinkRecord,
        )

        doc_uuid = (
            document_id if isinstance(document_id, _uuid.UUID) else _uuid.UUID(str(document_id))
        )
        owns_session = db is None
        session = db if db is not None else SessionLocal()

        try:
            doc = session.query(Document).filter(Document.id == doc_uuid).first()
            tc = cls(title=doc.filename if doc else str(doc_uuid))

            rows = (
                session.query(NarrativeEventRecord)
                .filter(NarrativeEventRecord.document_id == doc_uuid)
                .order_by(NarrativeEventRecord.created_at.asc())
                .all()
            )
            current_offset = 0
            for idx, row in enumerate(rows):
                cue = row.estimated_time or row.temporal_order
                current_offset, est_time = resolve_relative_time(cue, current_offset)
                eid = f"ev_{idx:04d}_{row.scene_id or 'na'}"
                tc.add_event(
                    TimelineEvent(
                        event_id=eid,
                        description=row.description,
                        characters=list(row.characters or []),
                        location=row.location,
                        scene_id=row.scene_id,
                        source_segment=row.source_segment,
                        estimated_time=row.estimated_time or est_time,
                        estimated_offset_minutes=current_offset,
                        narrative_index=idx,
                    )
                )

            link_rows = (
                session.query(NarrativeTemporalLinkRecord)
                .filter(NarrativeTemporalLinkRecord.document_id == doc_uuid)
                .all()
            )
            for lr in link_rows:
                tc._apply_temporal_marker(
                    TemporalMarker(
                        source_event=lr.source_event,
                        relation=lr.relation
                        if lr.relation in ("before", "after", "simultaneous_with")
                        else "before",
                        target_event=lr.target_event,
                        scene_id=lr.scene_id or "unknown",
                        confidence=lr.confidence,
                        cue=lr.cue,
                    )
                )

            ordered_ids = list(tc.events.keys())
            for i in range(len(ordered_ids) - 1):
                a, b = ordered_ids[i], ordered_ids[i + 1]
                if not tc.dag.has_edge(a, b) and not tc.dag.has_edge(b, a):
                    tc.add_link(a, "before", b, confidence=0.6, cue="narrative_sequence")

            return tc
        finally:
            if owns_session:
                session.close()

    def add_event(self, event: TimelineEvent) -> None:
        """Register an event node in the Timeline DAG."""
        self.events[event.event_id] = event
        self.dag.add_node(event.event_id, **event.model_dump())
        if event.scene_id:
            self._scene_to_events.setdefault(event.scene_id, []).append(event.event_id)

    def add_link(
        self,
        source_event_id: str,
        relation: TemporalRelation,
        target_event_id: str,
        confidence: float = 1.0,
        cue: str | None = None,
    ) -> None:
        """Link two events by a temporal relation; 'before'/'after' add directed DAG edges."""
        if source_event_id not in self.events or target_event_id not in self.events:
            return
        if source_event_id == target_event_id:
            return

        self.links.append(
            TimelineLink(
                source_event_id=source_event_id,
                relation=relation,
                target_event_id=target_event_id,
                confidence=confidence,
                cue=cue,
            )
        )

        if relation == "before":
            self.dag.add_edge(source_event_id, target_event_id, relation=relation, cue=cue)
        elif relation == "after":
            self.dag.add_edge(target_event_id, source_event_id, relation=relation, cue=cue)

    def _apply_temporal_marker(self, marker: TemporalMarker) -> None:
        src_ids = self._resolve_event_ids(marker.source_event)
        tgt_ids = self._resolve_event_ids(marker.target_event)
        for s in src_ids:
            for t in tgt_ids:
                self.add_link(s, marker.relation, t, confidence=marker.confidence, cue=marker.cue)

    def _resolve_event_ids(self, ref: str) -> list[str]:
        if ref in self.events:
            return [ref]
        return self._scene_to_events.get(ref, [])

    def topological_order(self) -> tuple[list[TimelineEvent], list[list[str]]]:
        """Return (ordered_events, detected_cycles). Uses topological sort when acyclic."""
        if nx.is_directed_acyclic_graph(self.dag):
            ordered_ids = list(nx.topological_sort(self.dag))
            return [self.events[eid] for eid in ordered_ids], []

        cycles = list(nx.simple_cycles(self.dag))
        # Deterministic fallback order when cycles exist
        ordered = sorted(
            self.events.values(),
            key=lambda e: (e.estimated_offset_minutes, e.narrative_index),
        )
        return ordered, cycles

    def to_timeline_json(self) -> dict[str, Any]:
        """Serialize ordered timeline events, links, and cycle status for APIs/UI."""
        ordered_events, cycles = self.topological_order()
        return {
            "title": self.title,
            "is_valid_dag": len(cycles) == 0,
            "cycles": cycles,
            "events": [e.model_dump() for e in ordered_events],
            "links": [l.model_dump() for l in self.links],
        }

"""Plot Hole Report Generator for TRACE (Issue #60).

Aggregates findings across:
  1. Knowledge Graph contradictions (category="contradiction")
  2. Timeline Validator impossibilities (category="timeline")
  3. Character Consistency Checker violations (category="character")

Supports deterministic finding IDs, user triage status overlays
("open", "valid", "intentional", "wont_fix"), sorting/filtering by
severity, category, status, and narrative location, plus CSV and PDF export.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import textwrap
from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from src.analysis.character_checker import CharacterConsistencyReport
from src.analysis.timeline_validator import (
    Severity,
    SourceLocation,
    TimelineValidationReport,
)
from src.narrative.graph import ConflictingEdgePair
from src.utils.logger import get_logger

logger = get_logger(__name__)

FindingCategory = Literal["contradiction", "timeline", "character"]
FindingStatus = Literal["open", "valid", "intentional", "wont_fix"]
SortField = Literal["severity", "category", "location", "status"]
SortOrder = Literal["asc", "desc"]

_SEVERITY_RANK: dict[str, int] = {
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
}

_STATUS_RANK: dict[str, int] = {
    "valid": 4,
    "open": 3,
    "intentional": 2,
    "wont_fix": 1,
}

_SCENE_NUM_RE = re.compile(r"(\d+)")


# ── Pydantic v2 Report Schemas ─────────────────────────────────────────────────


class PlotHoleFinding(BaseModel):
    """A unified, prioritized continuity finding across all TRACE analyzers."""

    finding_id: str = Field(..., min_length=1)
    category: FindingCategory
    sub_type: str = Field(..., min_length=1)
    severity: Severity
    status: FindingStatus = "open"
    status_note: str | None = None
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    evidence: list[str] = Field(default_factory=list)
    source_locations: list[SourceLocation] = Field(default_factory=list)
    primary_location: str | None = None
    narrative_position: int = 0
    characters: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class PlotHoleReport(BaseModel):
    """Aggregated, filterable, and sortable continuity report for a project."""

    project_id: str
    project_title: str = "Untitled"
    total_findings: int = Field(default=0, ge=0)
    filtered_findings: int = Field(default=0, ge=0)
    findings: list[PlotHoleFinding] = Field(default_factory=list)
    summary_by_severity: dict[str, int] = Field(default_factory=dict)
    summary_by_category: dict[str, int] = Field(default_factory=dict)
    summary_by_status: dict[str, int] = Field(default_factory=dict)


class FindingStatusUpdate(BaseModel):
    """Request body for updating a finding's triage status."""

    status: FindingStatus
    note: str | None = None


class FindingStatusResponse(BaseModel):
    """Response body after persisting a finding triage status."""

    project_id: str
    finding_id: str
    status: FindingStatus
    note: str | None = None


# ── Helpers ────────────────────────────────────────────────────────────────────


def _stable_finding_id(
    category: str,
    sub_type: str,
    title: str,
    locations: list[SourceLocation],
) -> str:
    """Create a deterministic finding ID so user triage persists across re-runs."""
    loc_tokens = sorted(
        f"{loc.scene_id or ''}:{loc.source_segment or ''}:{loc.location or ''}"
        for loc in locations
    )
    raw = f"{category}|{sub_type}|{title.strip().lower()}|{'|'.join(loc_tokens)}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"finding_{digest}"


def _extract_narrative_position(locations: list[SourceLocation]) -> tuple[str | None, int]:
    """Derive a human-readable primary location and sortable numeric position."""
    if not locations:
        return None, 0
    first = locations[0]
    primary = first.scene_id or first.location or first.source_segment
    pos = 0
    for loc in locations:
        candidate = loc.scene_id or loc.source_segment or ""
        m = _SCENE_NUM_RE.search(candidate)
        if m:
            pos = int(m.group(1))
            break
    return primary, pos


def _matches_location(finding: PlotHoleFinding, query: str) -> bool:
    q = query.strip().lower()
    if not q:
        return True
    if finding.primary_location and q in finding.primary_location.lower():
        return True
    for loc in finding.source_locations:
        for field in (loc.scene_id, loc.location, loc.source_segment, loc.estimated_time):
            if field and q in field.lower():
                return True
    return False


# ── Report Generator ───────────────────────────────────────────────────────────


class PlotHoleReportGenerator:
    """Aggregates, filters, sorts, and exports TRACE continuity findings."""

    def build_report(
        self,
        project_id: str,
        project_title: str,
        graph_conflicts: list[ConflictingEdgePair] | None = None,
        timeline_report: TimelineValidationReport | None = None,
        character_report: CharacterConsistencyReport | None = None,
        status_map: dict[str, tuple[FindingStatus, str | None]] | None = None,
        severity: str | None = None,
        category: str | None = None,
        location: str | None = None,
        status: str | None = None,
        sort_by: SortField = "severity",
        sort_order: SortOrder = "desc",
    ) -> PlotHoleReport:
        """Merge findings from all analyzers, overlay triage statuses, filter, and sort."""
        triage = status_map or {}
        all_findings: list[PlotHoleFinding] = []

        # 1. Knowledge Graph Contradictions
        for conflict in graph_conflicts or []:
            locs = [
                SourceLocation(
                    scene_id=conflict.edge_a.scene_id,
                    source_segment=conflict.edge_a.source_segment,
                ),
                SourceLocation(
                    scene_id=conflict.edge_b.scene_id,
                    source_segment=conflict.edge_b.source_segment,
                ),
            ]
            title = f"Conflicting '{conflict.predicate}' for {conflict.entity_id}"
            fid = _stable_finding_id("contradiction", conflict.predicate, title, locs)
            f_status, f_note = triage.get(fid, ("open", None))
            primary, pos = _extract_narrative_position(locs)
            all_findings.append(
                PlotHoleFinding(
                    finding_id=fid,
                    category="contradiction",
                    sub_type=f"conflicting_{conflict.predicate}",
                    severity="high",
                    status=f_status,
                    status_note=f_note,
                    title=title,
                    description=conflict.reason,
                    evidence=[
                        f"{conflict.edge_a.scene_id}: {conflict.edge_a.evidence or conflict.edge_a.target}",
                        f"{conflict.edge_b.scene_id}: {conflict.edge_b.evidence or conflict.edge_b.target}",
                    ],
                    source_locations=locs,
                    primary_location=primary,
                    narrative_position=pos,
                    characters=[conflict.entity_id],
                    confidence=min(conflict.edge_a.confidence, conflict.edge_b.confidence),
                )
            )

        # 2. Timeline Violations
        if timeline_report is not None:
            for tv in timeline_report.violations:
                fid = _stable_finding_id("timeline", tv.violation_type, tv.title, tv.source_locations)
                f_status, f_note = triage.get(fid, ("open", None))
                primary, pos = _extract_narrative_position(tv.source_locations)
                all_findings.append(
                    PlotHoleFinding(
                        finding_id=fid,
                        category="timeline",
                        sub_type=tv.violation_type,
                        severity=tv.severity,
                        status=f_status,
                        status_note=f_note,
                        title=tv.title,
                        description=tv.description,
                        evidence=list(tv.evidence),
                        source_locations=list(tv.source_locations),
                        primary_location=primary,
                        narrative_position=pos,
                        characters=list(tv.characters),
                        confidence=tv.confidence,
                    )
                )

        # 3. Character Consistency Violations
        if character_report is not None:
            for cv in character_report.violations:
                fid = _stable_finding_id("character", cv.violation_type, cv.title, cv.source_locations)
                f_status, f_note = triage.get(fid, ("open", None))
                primary, pos = _extract_narrative_position(cv.source_locations)
                all_findings.append(
                    PlotHoleFinding(
                        finding_id=fid,
                        category="character",
                        sub_type=cv.violation_type,
                        severity=cv.severity,
                        status=f_status,
                        status_note=f_note,
                        title=cv.title,
                        description=cv.description,
                        evidence=list(cv.evidence),
                        source_locations=list(cv.source_locations),
                        primary_location=primary,
                        narrative_position=pos,
                        characters=[cv.character],
                        confidence=cv.confidence,
                    )
                )

        # Summaries over all findings before filtering
        sev_counts: dict[str, int] = defaultdict(int)
        cat_counts: dict[str, int] = defaultdict(int)
        stat_counts: dict[str, int] = defaultdict(int)
        for f in all_findings:
            sev_counts[f.severity] += 1
            cat_counts[f.category] += 1
            stat_counts[f.status] += 1

        # Filtering
        filtered = all_findings
        if severity:
            allowed_sev = {s.strip().lower() for s in severity.split(",") if s.strip()}
            filtered = [f for f in filtered if f.severity.lower() in allowed_sev]
        if category:
            allowed_cat = {c.strip().lower() for c in category.split(",") if c.strip()}
            filtered = [f for f in filtered if f.category.lower() in allowed_cat]
        if status:
            allowed_stat = {s.strip().lower() for s in status.split(",") if s.strip()}
            filtered = [f for f in filtered if f.status.lower() in allowed_stat]
        if location:
            filtered = [f for f in filtered if _matches_location(f, location)]

        # Sorting
        reverse = sort_order == "desc"
        if sort_by == "severity":
            filtered.sort(
                key=lambda f: (_SEVERITY_RANK.get(f.severity, 0), -f.narrative_position),
                reverse=reverse,
            )
        elif sort_by == "category":
            filtered.sort(
                key=lambda f: (f.category, _SEVERITY_RANK.get(f.severity, 0)),
                reverse=reverse,
            )
        elif sort_by == "location":
            filtered.sort(
                key=lambda f: (f.narrative_position, f.primary_location or ""),
                reverse=reverse,
            )
        elif sort_by == "status":
            filtered.sort(
                key=lambda f: (_STATUS_RANK.get(f.status, 0), _SEVERITY_RANK.get(f.severity, 0)),
                reverse=reverse,
            )

        return PlotHoleReport(
            project_id=project_id,
            project_title=project_title,
            total_findings=len(all_findings),
            filtered_findings=len(filtered),
            findings=filtered,
            summary_by_severity=dict(sev_counts),
            summary_by_category=dict(cat_counts),
            summary_by_status=dict(stat_counts),
        )

    # ── Export: CSV ────────────────────────────────────────────────────────────

    def to_csv(self, report: PlotHoleReport) -> str:
        """Serialize a PlotHoleReport to UTF-8 CSV."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "finding_id",
                "severity",
                "category",
                "sub_type",
                "status",
                "title",
                "description",
                "primary_location",
                "characters",
                "evidence",
                "source_locations",
                "confidence",
                "status_note",
            ]
        )
        for f in report.findings:
            locs_str = "; ".join(
                " / ".join(
                    p for p in (loc.scene_id, loc.location, loc.estimated_time, loc.source_segment) if p
                )
                for loc in f.source_locations
            )
            writer.writerow(
                [
                    f.finding_id,
                    f.severity,
                    f.category,
                    f.sub_type,
                    f.status,
                    f.title,
                    f.description,
                    f.primary_location or "",
                    ", ".join(f.characters),
                    " | ".join(f.evidence),
                    locs_str,
                    f"{f.confidence:.2f}",
                    f.status_note or "",
                ]
            )
        return buf.getvalue()

    # ── Export: Pure-Python Multi-Page PDF 1.4 ─────────────────────────────────

    def to_pdf(self, report: PlotHoleReport) -> bytes:
        """Generate a spec-compliant multi-page PDF 1.4 report without external C deps."""
        lines: list[str] = [
            f"TRACE Plot Hole Report: {report.project_title}",
            f"Project ID: {report.project_id}",
            f"Total Findings: {report.total_findings} (Displayed: {report.filtered_findings})",
            f"By Severity: {report.summary_by_severity}",
            f"By Category: {report.summary_by_category}",
            f"By Status: {report.summary_by_status}",
            "-" * 80,
        ]

        if not report.findings:
            lines.append("No continuity findings matched the current filters.")
        else:
            for idx, f in enumerate(report.findings, start=1):
                lines.append(
                    f"{idx}. [{f.severity.upper()}] ({f.category}/{f.sub_type}) [{f.status.upper()}] {f.title}"
                )
                for wrapped in textwrap.wrap(f"Description: {f.description}", width=88):
                    lines.append(f"   {wrapped}")
                if f.primary_location:
                    lines.append(f"   Location: {f.primary_location}")
                if f.characters:
                    lines.append(f"   Characters: {', '.join(f.characters)}")
                for ev in f.evidence:
                    for wrapped in textwrap.wrap(f"Evidence: {ev}", width=86):
                        lines.append(f"   - {wrapped}")
                if f.source_locations:
                    locs = ", ".join(
                        loc.scene_id or loc.location or loc.source_segment or "unknown"
                        for loc in f.source_locations
                    )
                    lines.append(f"   Sources: {locs}")
                if f.status_note:
                    lines.append(f"   Triage Note: {f.status_note}")
                lines.append("")

        return _render_text_pdf(lines)


def _pdf_escape(text: str) -> str:
    ascii_safe = text.encode("latin-1", "replace").decode("latin-1")
    return ascii_safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _render_text_pdf(lines: list[str], lines_per_page: int = 48) -> bytes:
    """Render lines of text into a clean multi-page PDF 1.4 document."""
    pages_lines = [
        lines[i : i + lines_per_page] for i in range(0, max(len(lines), 1), lines_per_page)
    ]

    objects: list[bytes] = []
    # Object 1: Catalog, Object 2: Pages, Object 3: Helvetica Font
    # Page objects start at 4 (2 objects per page: Page + Content stream)
    num_pages = len(pages_lines)
    page_obj_ids = [4 + i * 2 for i in range(num_pages)]

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {num_pages} >>\nendobj\n".encode())
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for i, page_chunk in enumerate(pages_lines):
        page_id = 4 + i * 2
        content_id = page_id + 1

        stream_cmds = ["BT", "/F1 10 Tf", "50 750 Td", "14 TL"]
        for line in page_chunk:
            stream_cmds.append(f"({_pdf_escape(line)}) Tj T*")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1")

        objects.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n".encode()
        )
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode()
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode())
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())

    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(out)

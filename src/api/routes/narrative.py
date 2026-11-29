"""Narrative & Timeline API routes for TRACE (Issue #57+)."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.analysis.character_checker import (
    CharacterConsistencyChecker,
    CharacterConsistencyReport,
)
from src.analysis.character_factsheet import (
    CharacterFactSheet,
    CharacterFactSheetBuilder,
    CharacterListResponse,
)
from src.analysis.report_generator import (
    FindingStatus,
    FindingStatusResponse,
    FindingStatusUpdate,
    PlotHoleReport,
    PlotHoleReportGenerator,
    SortField,
    SortOrder,
)
from src.analysis.timeline_validator import TimelineValidationReport, TimelineValidator
from src.api.auth import get_current_user, rate_limit_dependency
from src.narrative.extractor import FactTriple, KnowledgeAssertion, WorldRule
from src.narrative.graph import NarrativeKnowledgeGraph
from src.narrative.timeline import TimelineConstructor, TimelineEvent, TimelineLink
from src.storage.db.database import get_db
from src.storage.db.models import (
    Document,
    DocumentAccess,
    NarrativeFact,
    NarrativeKnowledgeRecord,
    PlotHoleFindingStatusRecord,
    User,
    WorldRuleRecord,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/projects",
    tags=["Narrative"],
    dependencies=[Depends(rate_limit_dependency)],
)


class TimelineResponse(BaseModel):
    """Response body for GET /api/projects/{project_id}/timeline."""

    project_id: str
    title: str
    is_valid_dag: bool
    cycles: list[list[str]] = Field(default_factory=list)
    events: list[TimelineEvent] = Field(default_factory=list)
    links: list[TimelineLink] = Field(default_factory=list)


def _authorize_project(project_id: str, current_user: User, db: Session) -> uuid.UUID:
    """Validate project UUID, verify existence, and enforce document-level RBAC."""
    try:
        doc_uuid = uuid.UUID(project_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid project_id UUID format.",
        ) from exc

    doc = db.query(Document).filter(Document.id == doc_uuid).first()
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{project_id}' not found.",
        )

    has_access = (
        db.query(DocumentAccess)
        .filter(
            DocumentAccess.document_id == doc_uuid,
            DocumentAccess.allowed_role == current_user.role,
        )
        .first()
    )
    if has_access is None and current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this project.",
        )
    return doc_uuid


@router.get(
    "/{project_id}/timeline",
    response_model=TimelineResponse,
    status_code=status.HTTP_200_OK,
    summary="Get ordered narrative timeline",
    description="Returns the topologically ordered timeline of narrative events for a project/document.",
)
def get_project_timeline(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TimelineResponse:
    """Return the ordered event timeline for a document/project."""
    doc_uuid = _authorize_project(project_id, current_user, db)

    tc = TimelineConstructor.from_db(doc_uuid, db=db)
    data: dict[str, Any] = tc.to_timeline_json()
    return TimelineResponse(
        project_id=str(doc_uuid),
        title=data["title"],
        is_valid_dag=data["is_valid_dag"],
        cycles=data["cycles"],
        events=[TimelineEvent(**e) for e in data["events"]],
        links=[TimelineLink(**l) for l in data["links"]],
    )


def _load_narrative_context(
    doc_uuid: uuid.UUID,
    db: Session,
) -> tuple[TimelineConstructor, list[FactTriple], list[KnowledgeAssertion], list[WorldRule]]:
    """Load Timeline DAG and persisted facts, knowledge, and world rules from PostgreSQL."""
    tc = TimelineConstructor.from_db(doc_uuid, db=db)
    fact_rows = db.query(NarrativeFact).filter(NarrativeFact.document_id == doc_uuid).all()
    know_rows = (
        db.query(NarrativeKnowledgeRecord)
        .filter(NarrativeKnowledgeRecord.document_id == doc_uuid)
        .all()
    )
    rule_rows = db.query(WorldRuleRecord).filter(WorldRuleRecord.document_id == doc_uuid).all()

    facts = [
        FactTriple(
            subject=r.subject,
            predicate=r.predicate,
            object=r.object,
            scene_id=r.scene_id or "unknown",
            confidence=r.confidence,
            evidence=r.evidence,
        )
        for r in fact_rows
    ]
    knowledge = [
        KnowledgeAssertion(
            character=r.character,
            fact=r.fact,
            knows=r.knows,
            scene_id=r.scene_id or "unknown",
            confidence=r.confidence,
        )
        for r in know_rows
    ]
    world_rules = [
        WorldRule(
            rule=r.rule,
            established_in=r.established_in,
            confidence=r.confidence,
            evidence=r.evidence,
        )
        for r in rule_rows
    ]
    return tc, facts, knowledge, world_rules


@router.get(
    "/{project_id}/timeline/validate",
    response_model=TimelineValidationReport,
    status_code=status.HTTP_200_OK,
    summary="Validate narrative timeline for temporal impossibilities",
    description="Checks travel times, character ages, causal sequence, and event durations.",
)
def validate_project_timeline(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TimelineValidationReport:
    """Validate a project's reconstructed timeline and persisted facts for temporal errors."""
    doc_uuid = _authorize_project(project_id, current_user, db)
    tc, facts, knowledge, world_rules = _load_narrative_context(doc_uuid, db)
    return TimelineValidator().validate(tc, facts=facts, knowledge=knowledge, world_rules=world_rules)


@router.get(
    "/{project_id}/characters/consistency",
    response_model=CharacterConsistencyReport,
    status_code=status.HTTP_200_OK,
    summary="Check character consistency across narrative",
    description="Audits physical traits, dead character appearances, epistemic state, skills, and personality shifts.",
)
def get_project_character_consistency(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CharacterConsistencyReport:
    """Validate character continuity across all scenes for a project/document."""
    doc_uuid = _authorize_project(project_id, current_user, db)
    tc, facts, knowledge, world_rules = _load_narrative_context(doc_uuid, db)
    return CharacterConsistencyChecker().check(
        tc, facts=facts, knowledge=knowledge, world_rules=world_rules
    )


@router.get(
    "/{project_id}/characters",
    response_model=CharacterListResponse,
    status_code=status.HTTP_200_OK,
    summary="List detected characters in project",
    description="Returns all detected characters with summary counts, status, and first/last seen scenes.",
)
def list_project_characters(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CharacterListResponse:
    """List all detected characters for a project/document."""
    doc_uuid = _authorize_project(project_id, current_user, db)
    tc, facts, knowledge, world_rules = _load_narrative_context(doc_uuid, db)
    graph = NarrativeKnowledgeGraph.from_db(doc_uuid, db=db)
    return CharacterFactSheetBuilder().list_characters(
        tc,
        graph=graph,
        facts=facts,
        knowledge=knowledge,
        world_rules=world_rules,
    )


@router.get(
    "/{project_id}/characters/{name}",
    response_model=CharacterFactSheet,
    status_code=status.HTTP_200_OK,
    summary="Get character fact sheet dossier",
    description="Returns the full character fact sheet (physical traits, knowledge, locations, relationships, appearances, facts, state evolution).",
)
def get_project_character_fact_sheet(
    project_id: str,
    name: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CharacterFactSheet:
    """Return the full CharacterFactSheet for a character (case-insensitive lookup)."""
    doc_uuid = _authorize_project(project_id, current_user, db)
    tc, facts, knowledge, world_rules = _load_narrative_context(doc_uuid, db)
    graph = NarrativeKnowledgeGraph.from_db(doc_uuid, db=db)
    sheet = CharacterFactSheetBuilder().build_fact_sheet(
        name,
        tc,
        graph=graph,
        facts=facts,
        knowledge=knowledge,
        world_rules=world_rules,
    )
    if sheet is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Character '{name}' not found in project '{project_id}'.",
        )
    return sheet


@router.get(
    "/{project_id}/report",
    response_model=PlotHoleReport,
    status_code=status.HTTP_200_OK,
    summary="Get aggregated plot hole report",
    description=(
        "Aggregates contradiction, timeline, and character findings. "
        "Supports filtering by severity/category/location/status, sorting, and CSV/PDF export."
    ),
)
def get_project_report(
    project_id: str,
    severity: str | None = Query(default=None, description="Comma-separated severities (critical,high,medium,low)"),
    category: str | None = Query(default=None, description="Comma-separated categories (contradiction,timeline,character)"),
    location: str | None = Query(default=None, description="Filter by scene_id, location, or segment"),
    finding_status: str | None = Query(default=None, alias="status", description="Filter by triage status (open,valid,intentional,wont_fix)"),
    sort_by: SortField = Query(default="severity", description="Sort field: severity, category, location, status"),
    sort_order: SortOrder = Query(default="desc", description="Sort order: asc or desc"),
    export_format: Literal["json", "csv", "pdf"] = Query(default="json", alias="format", description="Output format: json, csv, or pdf"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Any:
    """Return all continuity findings for a project in JSON, CSV, or PDF format."""
    doc_uuid = _authorize_project(project_id, current_user, db)
    tc, facts, knowledge, world_rules = _load_narrative_context(doc_uuid, db)

    graph = NarrativeKnowledgeGraph.from_db(doc_uuid, db=db)
    graph_conflicts = graph.find_conflicting_edges()
    timeline_report = TimelineValidator().validate(
        tc, facts=facts, knowledge=knowledge, world_rules=world_rules
    )
    character_report = CharacterConsistencyChecker().check(
        tc, facts=facts, knowledge=knowledge, world_rules=world_rules
    )

    status_rows = (
        db.query(PlotHoleFindingStatusRecord)
        .filter(PlotHoleFindingStatusRecord.document_id == doc_uuid)
        .all()
    )
    status_map: dict[str, tuple[FindingStatus, str | None]] = {
        r.finding_id: (r.status, r.note)  # type: ignore[misc]
        for r in status_rows
    }

    generator = PlotHoleReportGenerator()
    report = generator.build_report(
        project_id=str(doc_uuid),
        project_title=tc.title,
        graph_conflicts=graph_conflicts,
        timeline_report=timeline_report,
        character_report=character_report,
        status_map=status_map,
        severity=severity,
        category=category,
        location=location,
        status=finding_status,
        sort_by=sort_by,
        sort_order=sort_order,
    )

    if export_format == "csv":
        csv_body = generator.to_csv(report)
        return Response(
            content=csv_body,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="trace_report_{doc_uuid}.csv"'},
        )
    if export_format == "pdf":
        pdf_bytes = generator.to_pdf(report)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="trace_report_{doc_uuid}.pdf"'},
        )
    return report


@router.patch(
    "/{project_id}/report/findings/{finding_id}",
    response_model=FindingStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Update finding triage status",
    description="Mark a finding as open, valid, intentional (plot twist), or wont_fix.",
)
def update_finding_status(
    project_id: str,
    finding_id: str,
    payload: FindingStatusUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FindingStatusResponse:
    """Persist a user triage decision (Valid, Intentional, Wont Fix, Open) for a finding."""
    doc_uuid = _authorize_project(project_id, current_user, db)

    record = (
        db.query(PlotHoleFindingStatusRecord)
        .filter(
            PlotHoleFindingStatusRecord.document_id == doc_uuid,
            PlotHoleFindingStatusRecord.finding_id == finding_id,
        )
        .first()
    )
    if record is None:
        record = PlotHoleFindingStatusRecord(
            document_id=doc_uuid,
            finding_id=finding_id,
            status=payload.status,
            note=payload.note,
            updated_by=current_user.username,
        )
        db.add(record)
    else:
        record.status = payload.status
        record.note = payload.note
        record.updated_by = current_user.username

    db.commit()
    return FindingStatusResponse(
        project_id=str(doc_uuid),
        finding_id=finding_id,
        status=payload.status,
        note=payload.note,
    )


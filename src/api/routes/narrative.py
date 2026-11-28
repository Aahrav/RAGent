"""Narrative & Timeline API routes for TRACE (Issue #57+)."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.analysis.character_checker import (
    CharacterConsistencyChecker,
    CharacterConsistencyReport,
)
from src.analysis.timeline_validator import TimelineValidationReport, TimelineValidator
from src.api.auth import get_current_user, rate_limit_dependency
from src.narrative.extractor import FactTriple, KnowledgeAssertion, WorldRule
from src.narrative.timeline import TimelineConstructor, TimelineEvent, TimelineLink
from src.storage.db.database import get_db
from src.storage.db.models import (
    Document,
    DocumentAccess,
    NarrativeFact,
    NarrativeKnowledgeRecord,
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

    validator = TimelineValidator()
    return validator.validate(tc, facts=facts, knowledge=knowledge, world_rules=world_rules)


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

    checker = CharacterConsistencyChecker()
    return checker.check(tc, facts=facts, knowledge=knowledge, world_rules=world_rules)


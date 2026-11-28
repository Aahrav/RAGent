"""Unit & API tests for TRACE Timeline Constructor (Issue #57)."""

from __future__ import annotations

import uuid

from src.narrative.extractor import (
    DocumentExtraction,
    NarrativeEvent,
    SegmentExtraction,
    TemporalMarker,
    save_extraction,
)
from src.narrative.timeline import TimelineConstructor, resolve_relative_time
from src.storage.db.models import Document, DocumentAccess


def test_resolve_relative_time_parses_cues() -> None:
    off1, label1 = resolve_relative_time("three days later", base_offset_minutes=0)
    assert off1 == 3 * 1440
    assert "Day 4" in label1

    off2, label2 = resolve_relative_time("the next morning", base_offset_minutes=0)
    assert off2 == 720
    assert "next morning" in label2.lower()

    off3, _ = resolve_relative_time("2 hours earlier", base_offset_minutes=1440)
    assert off3 == 1440 - 120


def test_timeline_topological_sort_and_flashback_ordering() -> None:
    extraction = DocumentExtraction(
        title="Flashback Script",
        segments=[
            SegmentExtraction(
                segment_id="scene_0001_seg_0",
                scene_id="scene_0001",
                events=[
                    NarrativeEvent(
                        description="Present day interrogation.",
                        characters=["DETECTIVE"],
                        location="PRECINCT",
                        source_segment="scene_0001_seg_0",
                        scene_id="scene_0001",
                    )
                ],
            ),
            SegmentExtraction(
                segment_id="scene_0002_seg_0",
                scene_id="scene_0002",
                events=[
                    NarrativeEvent(
                        description="Flashback to the bank heist.",
                        characters=["THIEF"],
                        location="BANK",
                        source_segment="scene_0002_seg_0",
                        scene_id="scene_0002",
                    )
                ],
                temporal_markers=[
                    TemporalMarker(
                        source_event="scene_0002",
                        relation="before",
                        target_event="scene_0001",
                        scene_id="scene_0002",
                        cue="three days earlier",
                    )
                ],
            ),
        ],
    )

    tc = TimelineConstructor.from_extraction(extraction)
    ordered, cycles = tc.topological_order()

    assert cycles == []
    assert [e.scene_id for e in ordered] == ["scene_0002", "scene_0001"]


def test_timeline_detects_causal_cycles() -> None:
    extraction = DocumentExtraction(
        title="Paradox",
        segments=[
            SegmentExtraction(
                segment_id="scene_0001_seg_0",
                scene_id="scene_0001",
                events=[NarrativeEvent(description="Event A", scene_id="scene_0001")],
                temporal_markers=[
                    TemporalMarker(
                        source_event="scene_0001",
                        relation="before",
                        target_event="scene_0002",
                        scene_id="scene_0001",
                    )
                ],
            ),
            SegmentExtraction(
                segment_id="scene_0002_seg_0",
                scene_id="scene_0002",
                events=[NarrativeEvent(description="Event B", scene_id="scene_0002")],
                temporal_markers=[
                    TemporalMarker(
                        source_event="scene_0002",
                        relation="before",
                        target_event="scene_0001",
                        scene_id="scene_0002",
                    )
                ],
            ),
        ],
    )

    tc = TimelineConstructor.from_extraction(extraction)
    _, cycles = tc.topological_order()
    assert len(cycles) == 1


def test_api_get_project_timeline_endpoint(client, db_session) -> None:
    doc_id = uuid.uuid4()
    db_session.add(Document(id=doc_id, filename="godfather.pdf", raw_text="..."))
    db_session.add(DocumentAccess(document_id=doc_id, allowed_role="public"))
    db_session.commit()

    extraction = DocumentExtraction(
        title="godfather.pdf",
        segments=[
            SegmentExtraction(
                segment_id="scene_0001_seg_0",
                scene_id="scene_0001",
                events=[
                    NarrativeEvent(
                        description="Bonasera asks the Don for justice.",
                        characters=["BONASERA", "DON CORLEONE"],
                        location="DON'S OFFICE",
                        source_segment="scene_0001_seg_0",
                        scene_id="scene_0001",
                    )
                ],
            ),
            SegmentExtraction(
                segment_id="scene_0002_seg_0",
                scene_id="scene_0002",
                events=[
                    NarrativeEvent(
                        description="Connie's wedding reception begins.",
                        characters=["CONNIE", "SONNY"],
                        location="MALL",
                        source_segment="scene_0002_seg_0",
                        scene_id="scene_0002",
                    )
                ],
                temporal_markers=[
                    TemporalMarker(
                        source_event="scene_0002",
                        relation="after",
                        target_event="scene_0001",
                        scene_id="scene_0002",
                        cue="two hours later",
                    )
                ],
            ),
        ],
    )
    save_extraction(doc_id, extraction, db=db_session)

    token = client.post(
        "/auth/token",
        data={"username": "public_user", "password": "password123"},
    ).json()["access_token"]

    resp = client.get(
        f"/api/projects/{doc_id}/timeline",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["project_id"] == str(doc_id)
    assert body["is_valid_dag"] is True
    assert len(body["events"]) == 2
    assert body["events"][0]["scene_id"] == "scene_0001"
    assert body["events"][1]["scene_id"] == "scene_0002"
    assert "T+02h00m" in body["events"][1]["estimated_time"]

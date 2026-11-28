"""Tests for TimelineValidator (Issue #58)."""

from __future__ import annotations

import uuid

from src.analysis.timeline_validator import TimelineValidator
from src.narrative.extractor import (
    DocumentExtraction,
    FactTriple,
    KnowledgeAssertion,
    NarrativeEvent,
    SegmentExtraction,
    WorldRule,
    save_extraction,
)
from src.narrative.timeline import TimelineConstructor, TimelineEvent
from src.storage.db.models import Document, DocumentAccess


def test_travel_time_violation_london_to_new_york_in_one_hour() -> None:
    tc = TimelineConstructor(title="Jetset Thriller")
    tc.add_event(
        TimelineEvent(
            event_id="ev_london",
            description="Evelyn meets her contact in Soho.",
            characters=["Evelyn"],
            location="INT. LONDON CAFE - DAY",
            scene_id="scene_0001",
            source_segment="scene_0001_seg_0",
            estimated_time="2pm",
            estimated_offset_minutes=0,
            narrative_index=0,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_ny",
            description="Evelyn arrives at JFK terminal.",
            characters=["Evelyn"],
            location="EXT. NEW YORK AIRPORT - DAY",
            scene_id="scene_0002",
            source_segment="scene_0002_seg_0",
            estimated_time="3pm",
            estimated_offset_minutes=0,
            narrative_index=1,
        )
    )

    report = TimelineValidator().validate(tc)
    assert not report.is_valid
    assert len(report.violations) == 1
    v = report.violations[0]
    assert v.violation_type == "travel_time"
    assert v.severity == "critical"
    assert "Evelyn" in v.characters
    assert len(v.source_locations) == 2
    assert {loc.scene_id for loc in v.source_locations} == {"scene_0001", "scene_0002"}
    assert any("km" in ev for ev in v.evidence)


def test_travel_time_allows_plausible_london_to_paris_flight() -> None:
    tc = TimelineConstructor(title="Eurostar")
    tc.add_event(
        TimelineEvent(
            event_id="ev_1",
            description="Evelyn departs London.",
            characters=["Evelyn"],
            location="London",
            scene_id="scene_0001",
            estimated_time="10:00",
            estimated_offset_minutes=0,
            narrative_index=0,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_2",
            description="Evelyn arrives in Paris.",
            characters=["Evelyn"],
            location="Paris",
            scene_id="scene_0002",
            estimated_time="12:30",
            estimated_offset_minutes=150,
            narrative_index=1,
        )
    )

    report = TimelineValidator().validate(tc)
    assert report.is_valid
    assert report.violations == []


def test_age_inconsistency_25_in_1990_and_30_in_2025() -> None:
    tc = TimelineConstructor(title="Generations")
    tc.add_event(
        TimelineEvent(
            event_id="ev_1990",
            description="Arthur is 25 years old when he opens the shop.",
            characters=["Arthur"],
            scene_id="scene_0001",
            source_segment="scene_0001_seg_0",
            estimated_time="Summer 1990",
            estimated_offset_minutes=0,
            narrative_index=0,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_2025",
            description="Arthur is 30 years old at the anniversary dinner.",
            characters=["Arthur"],
            scene_id="scene_0002",
            source_segment="scene_0002_seg_0",
            estimated_time="Autumn 2025",
            estimated_offset_minutes=35 * 525600,
            narrative_index=1,
        )
    )

    report = TimelineValidator().validate(tc)
    assert not report.is_valid
    age_violations = [v for v in report.violations if v.violation_type == "age_inconsistency"]
    assert len(age_violations) == 1
    v = age_violations[0]
    assert v.severity == "high"
    assert "Arthur" in v.characters
    assert len(v.source_locations) == 2
    assert any("1990" in ev for ev in v.evidence)
    assert any("2025" in ev for ev in v.evidence)


def test_sequence_error_event_b_references_outcome_of_later_event_a() -> None:
    tc = TimelineConstructor(title="Broken Causality")
    tc.add_event(
        TimelineEvent(
            event_id="ev_b",
            description="After Marcus's death, Elena flees the estate.",
            characters=["Elena"],
            scene_id="scene_0001",
            source_segment="scene_0001_seg_0",
            estimated_offset_minutes=60,
            narrative_index=0,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_a",
            description="Marcus is killed in the courtyard.",
            characters=["Marcus"],
            scene_id="scene_0002",
            source_segment="scene_0002_seg_0",
            estimated_offset_minutes=180,
            narrative_index=1,
        )
    )
    tc.add_link("ev_b", "before", "ev_a", cue="narrative_sequence")

    report = TimelineValidator().validate(
        tc,
        knowledge=[
            KnowledgeAssertion(
                character="Elena",
                fact="Marcus is dead",
                knows=True,
                scene_id="scene_0001",
            )
        ],
    )
    assert not report.is_valid
    seq_violations = [v for v in report.violations if v.violation_type == "sequence_error"]
    assert len(seq_violations) >= 1
    assert any(v.severity == "critical" for v in seq_violations)
    assert all(len(v.source_locations) == 2 for v in seq_violations)


def test_duration_error_three_day_siege_spanning_three_weeks() -> None:
    tc = TimelineConstructor(title="Chronicles of the Siege")
    tc.add_event(
        TimelineEvent(
            event_id="ev_start",
            description="The siege begins; scouts say the siege lasted three days.",
            characters=["Captain"],
            scene_id="scene_0001",
            estimated_time="Day 1",
            estimated_offset_minutes=0,
            narrative_index=0,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_mid",
            description="Rations run low during the siege.",
            characters=["Captain"],
            scene_id="scene_0002",
            estimated_time="Day 10",
            estimated_offset_minutes=10 * 1440,
            narrative_index=1,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_end",
            description="The siege finally breaks.",
            characters=["Captain"],
            scene_id="scene_0003",
            estimated_time="Day 21",
            estimated_offset_minutes=21 * 1440,
            narrative_index=2,
        )
    )

    report = TimelineValidator().validate(
        tc,
        world_rules=[WorldRule(rule="The siege lasted three days.", established_in="scene_0001")],
    )
    assert not report.is_valid
    dur_violations = [v for v in report.violations if v.violation_type == "duration_error"]
    assert len(dur_violations) == 1
    v = dur_violations[0]
    assert v.severity == "high"
    assert len(v.source_locations) == 3
    assert any("three days" in ev.lower() for ev in v.evidence)


def test_api_validate_project_timeline_endpoint(client, db_session) -> None:
    doc_id = uuid.uuid4()
    db_session.add(Document(id=doc_id, filename="continuity_test.fountain", raw_text="..."))
    db_session.add(DocumentAccess(document_id=doc_id, allowed_role="public"))
    db_session.commit()

    extraction = DocumentExtraction(
        title="continuity_test.fountain",
        segments=[
            SegmentExtraction(
                segment_id="scene_0001_seg_0",
                scene_id="scene_0001",
                events=[
                    NarrativeEvent(
                        description="In 1990, Alice is 25 years old in London.",
                        characters=["Alice"],
                        location="London",
                        temporal_order="1990",
                        source_segment="scene_0001_seg_0",
                        scene_id="scene_0001",
                    )
                ],
                triples=[
                    FactTriple(
                        subject="Alice",
                        predicate="age_is",
                        object="25 in 1990",
                        scene_id="scene_0001",
                    )
                ],
            ),
            SegmentExtraction(
                segment_id="scene_0002_seg_0",
                scene_id="scene_0002",
                events=[
                    NarrativeEvent(
                        description="In 2025, Alice is 30 years old in New York.",
                        characters=["Alice"],
                        location="New York",
                        temporal_order="2025",
                        source_segment="scene_0002_seg_0",
                        scene_id="scene_0002",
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
        f"/api/projects/{doc_id}/timeline/validate",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_valid"] is False
    assert body["summary_by_type"]["age_inconsistency"] >= 1
    # Travel between London and New York at same offset (0 -> 0) also triggers travel_time
    assert body["summary_by_type"]["travel_time"] >= 1

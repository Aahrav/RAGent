"""Tests for TimelineValidator (Issue #58)."""

from __future__ import annotations

import uuid

import pytest

from src.analysis.timeline_validator import TimelineValidator, _is_generic_period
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
    # NOTE: Alice's events have estimated_time="1990" and "2025" — these are bare-year markers
    # (not explicit clock times), so the travel-time bilocation check correctly returns None
    # (indeterminate) and does NOT fire.  Only the age inconsistency violation is raised.
    assert "travel_time" not in body["summary_by_type"] or body["summary_by_type"].get("travel_time", 0) == 0


# ── Regression tests for the generic-period false-positive bug ─────────────────


def test_is_generic_period_detects_slugline_markers() -> None:
    """_is_generic_period must recognise all standard slugline time tokens."""
    from src.analysis.timeline_validator import _is_generic_period

    generic = [
        "DAY", "day", "NIGHT", "NITE", "Morning", "AFTERNOON", "EVENING",
        "DUSK", "DAWN", "CONTINUOUS", "LATER", "SAME TIME", "SUMMER 1945",
        "WINTER 1945", "SPRING 2001", "FALL 1999", "AUTUMN 2010",
        "1945", "2001",  # bare years
        "T+30",          # offset notation
        "Day 1", "Day 10",
        "CONT'D",
        None,            # absence of time is also indeterminate
        "",
    ]
    for marker in generic:
        assert _is_generic_period(marker), f"Expected generic: {marker!r}"


def test_is_generic_period_allows_explicit_clock_times() -> None:
    """_is_generic_period must NOT match explicit clock times."""
    from src.analysis.timeline_validator import _is_generic_period

    explicit = ["2pm", "3pm", "14:35", "10:00", "12:30", "9:15 AM", "11:59 PM"]
    for clock in explicit:
        assert not _is_generic_period(clock), f"Should NOT be generic: {clock!r}"


def test_travel_time_no_false_positive_on_generic_day_marker() -> None:
    """Characters in different locations with only 'DAY' as a time marker must NOT
    produce a bilocation/travel-time violation — 'DAY' is a slugline period token,
    not an explicit clock time, so we cannot infer simultaneity."""
    tc = TimelineConstructor(title="Godfather Regression")

    # Mirrors the Hagen false-positive: two consecutive scenes, same broad period.
    tc.add_event(
        TimelineEvent(
            event_id="ev_mall",
            description="Hagen waits in the mall.",
            characters=["HAGEN"],
            location="MALL (SUMMER 1945)",
            scene_id="scene_0008",
            source_segment="scene_0008_seg_0",
            estimated_time="DAY",
            estimated_offset_minutes=0,
            narrative_index=8,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_hallway",
            description="Hagen speaks with the Don.",
            characters=["HAGEN"],
            location="DON'S HALLWAY (SUMMER 1945)",
            scene_id="scene_0009",
            source_segment="scene_0009_seg_0",
            estimated_time="DAY",
            estimated_offset_minutes=0,
            narrative_index=9,
        )
    )

    report = TimelineValidator().validate(tc)
    travel_violations = [v for v in report.violations if v.violation_type == "travel_time"]
    assert travel_violations == [], (
        f"Expected 0 travel_time violations for generic 'DAY' marker, "
        f"got {len(travel_violations)}: {[v.description for v in travel_violations]}"
    )


def test_travel_time_no_false_positive_on_seasonal_year_marker() -> None:
    """'SUMMER 1945' and 'WINTER 1945' in different locations must not trigger
    a bilocation check — they are season-level periods, not clock times."""
    tc = TimelineConstructor(title="Seasonal Regression")

    tc.add_event(
        TimelineEvent(
            event_id="ev_a",
            description="Michael is in Corleone, Sicily.",
            characters=["MICHAEL"],
            location="CORLEONE - SICILY",
            scene_id="scene_0020",
            source_segment="scene_0020_seg_0",
            estimated_time="SUMMER 1945",
            estimated_offset_minutes=0,
            narrative_index=20,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_b",
            description="Michael visits a village.",
            characters=["MICHAEL"],
            location="VILLAGE SQUARE - SICILY",
            scene_id="scene_0021",
            source_segment="scene_0021_seg_0",
            estimated_time="WINTER 1945",
            estimated_offset_minutes=0,
            narrative_index=21,
        )
    )

    report = TimelineValidator().validate(tc)
    travel_violations = [v for v in report.violations if v.violation_type == "travel_time"]
    assert travel_violations == [], (
        f"Got unexpected travel violations: {[v.description for v in travel_violations]}"
    )


def test_travel_time_still_fires_on_explicit_clock_simultaneity() -> None:
    """When BOTH events have an explicit clock time that is *identical*, the
    simultaneous-presence violation must still be raised."""
    tc = TimelineConstructor(title="Real Simultaneity")

    tc.add_event(
        TimelineEvent(
            event_id="ev_lon",
            description="Evelyn meets her contact in London.",
            characters=["EVELYN"],
            location="LONDON CAFÉ",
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
            description="Evelyn boards a plane in New York.",
            characters=["EVELYN"],
            location="NEW YORK AIRPORT",
            scene_id="scene_0002",
            source_segment="scene_0002_seg_0",
            estimated_time="2pm",
            estimated_offset_minutes=0,
            narrative_index=1,
        )
    )

    report = TimelineValidator().validate(tc)
    travel_violations = [v for v in report.violations if v.violation_type == "travel_time"]
    assert len(travel_violations) == 1
    assert travel_violations[0].severity == "critical"
    assert "EVELYN" in travel_violations[0].characters


def test_travel_time_no_false_positive_on_bare_year() -> None:
    """A bare year like '1945' in estimated_time must be treated as a generic
    period marker, not a clock time, and must not trigger bilocation."""
    tc = TimelineConstructor(title="Bare Year Regression")

    tc.add_event(
        TimelineEvent(
            event_id="ev_1",
            description="Tom is at home.",
            characters=["TOM"],
            location="INT. TOM'S HOUSE - 1945",
            scene_id="scene_0030",
            source_segment="scene_0030_seg_0",
            estimated_time="1945",
            estimated_offset_minutes=0,
            narrative_index=30,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_2",
            description="Tom walks the streets.",
            characters=["TOM"],
            location="EXT. MARKET STREET - 1945",
            scene_id="scene_0031",
            source_segment="scene_0031_seg_0",
            estimated_time="1945",
            estimated_offset_minutes=0,
            narrative_index=31,
        )
    )

    report = TimelineValidator().validate(tc)
    travel_violations = [v for v in report.violations if v.violation_type == "travel_time"]
    assert travel_violations == [], (
        f"Got unexpected travel violations: {[v.description for v in travel_violations]}"
    )

"""Tests for Character Consistency Checker (Issue #59)."""

from __future__ import annotations

import uuid

from src.analysis.character_checker import (
    CharacterConsistencyChecker,
    CharacterStateTracker,
)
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


def test_character_state_tracker_rolls_state_and_snapshots() -> None:
    tracker = CharacterStateTracker()
    s1 = tracker.get_or_create("Marcus", "scene_0001", 0)
    assert s1.character == "Marcus"
    assert s1.is_alive is True

    tracker.record_attribute(
        "Marcus", "hair", "hair_color", "black", "scene_0001", evidence="black hair", chrono_order=0
    )
    tracker.record_skill("Marcus", "fencing", "scene_0001")
    tracker.finalize_snapshot("Marcus")

    s2 = tracker.get_or_create("Marcus", "scene_0002", 1)
    assert s2.physical_attributes["hair_color"].value == "black"
    assert "fencing" in s2.skills

    tracker.record_death("Marcus", "scene_0002", "Marcus is killed in the duel.")
    tracker.finalize_snapshot("Marcus")

    assert len(tracker.character_histories["Marcus"]) == 2
    assert tracker.character_histories["Marcus"][0].is_alive is True
    assert tracker.character_histories["Marcus"][1].is_alive is False


def test_physical_attribute_contradiction_hair_color() -> None:
    tc = TimelineConstructor(title="The Spy Who Changed Hair")
    tc.add_event(
        TimelineEvent(
            event_id="ev_01",
            description="Elena, with blonde hair, steps off the train.",
            characters=["Elena"],
            scene_id="scene_0001",
            source_segment="scene_0001_seg_0",
            narrative_index=0,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_02",
            description="Elena, with black hair, enters the ballroom.",
            characters=["Elena"],
            scene_id="scene_0002",
            source_segment="scene_0002_seg_0",
            narrative_index=1,
        )
    )

    report = CharacterConsistencyChecker().check(tc)
    assert not report.is_consistent
    phys_violations = [v for v in report.violations if v.violation_type == "physical_contradiction"]
    assert len(phys_violations) == 1
    v = phys_violations[0]
    assert v.character == "Elena"
    assert v.severity == "high"
    assert len(v.source_locations) == 2
    assert any("blonde" in ev for ev in v.evidence)
    assert any("black" in ev for ev in v.evidence)


def test_dead_character_reappearing_alive_without_explanation() -> None:
    tc = TimelineConstructor(title="The Resurrected Detective")
    tc.add_event(
        TimelineEvent(
            event_id="ev_death",
            description="Detective Miller is shot dead by the sniper.",
            characters=["Miller"],
            scene_id="scene_0001",
            narrative_index=0,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_wake",
            description="The precinct holds a wake for Miller.",
            characters=["Captain"],
            scene_id="scene_0002",
            narrative_index=1,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_alive",
            description="Miller walks into the interrogation room to question the suspect.",
            characters=["Miller"],
            scene_id="scene_0003",
            narrative_index=2,
        )
    )

    report = CharacterConsistencyChecker().check(tc)
    assert not report.is_consistent
    dead_violations = [v for v in report.violations if v.violation_type == "dead_character_reappearance"]
    assert len(dead_violations) == 1
    v = dead_violations[0]
    assert v.character == "Miller"
    assert v.severity == "critical"
    assert len(v.source_locations) == 2
    assert v.source_locations[0].scene_id == "scene_0001"
    assert v.source_locations[1].scene_id == "scene_0003"


def test_dead_character_allowed_with_supernatural_world_rule() -> None:
    tc = TimelineConstructor(title="Vampire Chronicles")
    tc.add_event(
        TimelineEvent(
            event_id="ev_death",
            description="Dracula is killed by Jonathan.",
            characters=["Dracula"],
            scene_id="scene_0001",
            narrative_index=0,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_alive",
            description="Dracula rises and attacks Mina.",
            characters=["Dracula"],
            scene_id="scene_0002",
            narrative_index=1,
        )
    )

    report = CharacterConsistencyChecker().check(
        tc,
        world_rules=[
            WorldRule(
                rule="Vampires are immortal undead and resurrect under the full moon.",
                established_in="scene_0001",
            )
        ],
    )
    # Permitted by supernatural rule
    dead_violations = [v for v in report.violations if v.violation_type == "dead_character_reappearance"]
    assert len(dead_violations) == 0


def test_epistemic_knowledge_inconsistency() -> None:
    tc = TimelineConstructor(title="The Whodunit")
    tc.add_event(
        TimelineEvent(
            event_id="ev_01",
            description="Sherlock uncovers that Moriarty stole the diamond.",
            characters=["Sherlock"],
            scene_id="scene_0001",
            narrative_index=0,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_02",
            description="Sherlock questions the inspector about the thief.",
            characters=["Sherlock"],
            scene_id="scene_0002",
            narrative_index=1,
        )
    )

    knowledge = [
        KnowledgeAssertion(
            character="Sherlock",
            fact="Moriarty stole the diamond",
            knows=True,
            scene_id="scene_0001",
        ),
        KnowledgeAssertion(
            character="Sherlock",
            fact="Moriarty stole the diamond",
            knows=False,
            scene_id="scene_0002",
        ),
    ]

    report = CharacterConsistencyChecker().check(tc, knowledge=knowledge)
    assert not report.is_consistent
    epis_violations = [v for v in report.violations if v.violation_type == "epistemic_inconsistency"]
    assert len(epis_violations) == 1
    v = epis_violations[0]
    assert v.character == "Sherlock"
    assert v.severity == "high"


def test_unjustified_personality_shift() -> None:
    tc = TimelineConstructor(title="The Monk")
    tc.add_event(
        TimelineEvent(
            event_id="ev_01",
            description="Brother John is a gentle pacifist monk devoted to nonviolence.",
            characters=["Brother John"],
            scene_id="scene_0001",
            narrative_index=0,
        )
    )
    tc.add_event(
        TimelineEvent(
            event_id="ev_02",
            description="Brother John acts in a bloodthirsty manner, executing prisoners without trial.",
            characters=["Brother John"],
            scene_id="scene_0002",
            narrative_index=1,
        )
    )

    report = CharacterConsistencyChecker().check(tc)
    assert not report.is_consistent
    pers_violations = [v for v in report.violations if v.violation_type == "unjustified_personality_shift"]
    assert len(pers_violations) == 1
    v = pers_violations[0]
    assert v.character == "Brother John"
    assert v.severity == "medium"


def test_api_character_consistency_endpoint(client, db_session) -> None:
    doc_id = uuid.uuid4()
    db_session.add(Document(id=doc_id, filename="character_script.fountain", raw_text="..."))
    db_session.add(DocumentAccess(document_id=doc_id, allowed_role="public"))
    db_session.commit()

    extraction = DocumentExtraction(
        title="character_script.fountain",
        segments=[
            SegmentExtraction(
                segment_id="scene_0001_seg_0",
                scene_id="scene_0001",
                events=[
                    NarrativeEvent(
                        description="Carlos, with brown eyes, enters the saloon.",
                        characters=["Carlos"],
                        location="Saloon",
                        source_segment="scene_0001_seg_0",
                        scene_id="scene_0001",
                    )
                ],
                triples=[
                    FactTriple(
                        subject="Carlos",
                        predicate="eye_color",
                        object="brown",
                        scene_id="scene_0001",
                    )
                ],
            ),
            SegmentExtraction(
                segment_id="scene_0002_seg_0",
                scene_id="scene_0002",
                events=[
                    NarrativeEvent(
                        description="Carlos is shot dead in the street shootout.",
                        characters=["Carlos"],
                        location="Street",
                        source_segment="scene_0002_seg_0",
                        scene_id="scene_0002",
                    )
                ],
            ),
            SegmentExtraction(
                segment_id="scene_0003_seg_0",
                scene_id="scene_0003",
                events=[
                    NarrativeEvent(
                        description="Carlos, with green eyes, pours drinks at the bar.",
                        characters=["Carlos"],
                        location="Saloon",
                        source_segment="scene_0003_seg_0",
                        scene_id="scene_0003",
                    )
                ],
                triples=[
                    FactTriple(
                        subject="Carlos",
                        predicate="eye_color",
                        object="green",
                        scene_id="scene_0003",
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
        f"/api/projects/{doc_id}/characters/consistency",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_consistent"] is False
    assert "Carlos" in body["characters_tracked"]
    assert body["summary_by_type"]["dead_character_reappearance"] >= 1
    assert body["summary_by_type"]["physical_contradiction"] >= 1

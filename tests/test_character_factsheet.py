"""Tests for Character Fact Sheet Builder & API routes (Issue #62)."""

from __future__ import annotations

import uuid

from src.analysis.character_factsheet import CharacterFactSheetBuilder
from src.narrative.extractor import (
    DocumentExtraction,
    FactTriple,
    KnowledgeAssertion,
    NarrativeEvent,
    SegmentExtraction,
    save_extraction,
)
from src.narrative.graph import NarrativeKnowledgeGraph
from src.narrative.timeline import TimelineConstructor, TimelineEvent
from src.storage.db.models import Document, DocumentAccess


def _build_sample_narrative() -> tuple[
    TimelineConstructor,
    DocumentExtraction,
    NarrativeKnowledgeGraph,
]:
    extraction = DocumentExtraction(
        title="The Midnight Express",
        segments=[
            SegmentExtraction(
                segment_id="scene_0001_seg_0",
                scene_id="scene_0001",
                events=[
                    NarrativeEvent(
                        description="Elena, with blonde hair and blue eyes, boards the train in Vienna.",
                        characters=["Elena", "Marcus"],
                        location="Vienna Station",
                        source_segment="scene_0001_seg_0",
                        scene_id="scene_0001",
                    )
                ],
                triples=[
                    FactTriple(
                        subject="Elena",
                        predicate="hair_color",
                        object="blonde",
                        scene_id="scene_0001",
                        evidence="Elena, with blonde hair",
                    ),
                    FactTriple(
                        subject="Elena",
                        predicate="allied_with",
                        object="Marcus",
                        scene_id="scene_0001",
                        evidence="Elena and Marcus board together",
                    ),
                ],
                knowledge_assertions=[
                    KnowledgeAssertion(
                        character="Elena",
                        fact="The courier carries the cipher",
                        knows=True,
                        scene_id="scene_0001",
                    )
                ],
            ),
            SegmentExtraction(
                segment_id="scene_0002_seg_0",
                scene_id="scene_0002",
                events=[
                    NarrativeEvent(
                        description="Elena learns swordsmanship from Marcus in the dining car and is brave.",
                        characters=["Elena", "Marcus"],
                        location="Dining Car",
                        source_segment="scene_0002_seg_0",
                        scene_id="scene_0002",
                    )
                ],
                triples=[
                    FactTriple(
                        subject="Victor",
                        predicate="hunts",
                        object="Elena",
                        scene_id="scene_0002",
                        evidence="Victor tracks Elena onto the train",
                    ),
                ],
                knowledge_assertions=[
                    KnowledgeAssertion(
                        character="Elena",
                        fact="Victor is aboard the train",
                        knows=True,
                        scene_id="scene_0002",
                    )
                ],
            ),
            SegmentExtraction(
                segment_id="scene_0003_seg_0",
                scene_id="scene_0003",
                events=[
                    NarrativeEvent(
                        description="Marcus is killed by Victor on the bridge.",
                        characters=["Marcus", "Victor"],
                        location="Danube Bridge",
                        source_segment="scene_0003_seg_0",
                        scene_id="scene_0003",
                    )
                ],
            ),
        ],
    )

    estimated_times = ["Day 1, 21:00", "Day 2, 09:00", "Day 2, 23:00"]
    tc = TimelineConstructor(title=extraction.title)
    for idx, ev in enumerate(extraction.all_events):
        tc.add_event(
            TimelineEvent(
                event_id=f"ev_{idx + 1:02d}",
                description=ev.description,
                characters=ev.characters,
                location=ev.location,
                estimated_time=estimated_times[idx],
                source_segment=ev.source_segment,
                scene_id=ev.scene_id,
                narrative_index=idx,
            )
        )

    graph = NarrativeKnowledgeGraph.from_extraction(extraction)
    return tc, extraction, graph


def test_list_characters_returns_summaries() -> None:
    tc, extraction, graph = _build_sample_narrative()
    builder = CharacterFactSheetBuilder()
    result = builder.list_characters(tc, extraction=extraction, graph=graph)

    assert result.project_title == "The Midnight Express"
    assert result.total_characters >= 3

    by_name = {c.name: c for c in result.characters}
    assert "Elena" in by_name
    assert "Marcus" in by_name
    assert "Victor" in by_name

    elena = by_name["Elena"]
    assert elena.status == "alive"
    assert elena.scene_count == 2
    assert elena.appearance_count == 2
    assert elena.first_seen_scene == "scene_0001"
    assert elena.last_seen_scene == "scene_0002"

    marcus = by_name["Marcus"]
    assert marcus.status == "dead"
    assert marcus.first_seen_scene == "scene_0001"
    assert marcus.last_seen_scene == "scene_0003"


def test_build_fact_sheet_full_dossier() -> None:
    tc, extraction, graph = _build_sample_narrative()
    builder = CharacterFactSheetBuilder()
    sheet = builder.build_fact_sheet("elena", tc, extraction=extraction, graph=graph)

    assert sheet is not None
    assert sheet.name == "Elena"
    assert sheet.project_title == "The Midnight Express"
    assert sheet.status == "alive"

    # Physical description
    assert len(sheet.physical_description) >= 1
    assert any(
        p.attribute == "hair_color" and p.value == "blonde"
        for p in sheet.physical_description
    )

    # Knowledge state
    assert len(sheet.knowledge_state) == 2
    known_facts = {k.fact for k in sheet.knowledge_state if k.knows}
    assert "The courier carries the cipher" in known_facts
    assert "Victor is aboard the train" in known_facts

    # Location history
    locations = [loc.location for loc in sheet.location_history]
    assert locations == ["Vienna Station", "Dining Car"]

    # Relationship map (outgoing + incoming)
    rel_predicates = {(r.source, r.predicate, r.target, r.direction) for r in sheet.relationship_map}
    assert ("Elena", "allied_with", "Marcus", "outgoing") in rel_predicates
    assert ("Victor", "hunts", "Elena", "incoming") in rel_predicates

    # Appearances & facts
    assert len(sheet.appearances) == 2
    assert len(sheet.facts) >= 2

    # State evolution across scenes
    assert len(sheet.state_evolution) == 2
    assert sheet.state_evolution[0].scene_id == "scene_0001"
    assert sheet.state_evolution[0].alive is True
    assert sheet.state_evolution[1].scene_id == "scene_0002"
    assert sheet.state_evolution[1].knowledge_count >= 1


def test_build_fact_sheet_missing_character_returns_none() -> None:
    tc, extraction, graph = _build_sample_narrative()
    builder = CharacterFactSheetBuilder()
    assert builder.build_fact_sheet("NonExistent", tc, extraction=extraction, graph=graph) is None


def test_api_characters_list_and_fact_sheet_endpoints(client, db_session) -> None:
    doc_id = uuid.uuid4()
    db_session.add(Document(id=doc_id, filename="midnight_express.fountain", raw_text="..."))
    db_session.add(DocumentAccess(document_id=doc_id, allowed_role="public"))
    db_session.commit()

    _, extraction, _ = _build_sample_narrative()
    save_extraction(doc_id, extraction, db=db_session)

    token = client.post(
        "/auth/token",
        data={"username": "public_user", "password": "password123"},
    ).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 1. List characters
    list_resp = client.get(f"/api/projects/{doc_id}/characters", headers=headers)
    assert list_resp.status_code == 200
    list_body = list_resp.json()
    assert list_body["total_characters"] >= 3
    names = {c["name"] for c in list_body["characters"]}
    assert {"Elena", "Marcus", "Victor"}.issubset(names)

    # 2. Get fact sheet (exact + case-insensitive)
    sheet_resp = client.get(f"/api/projects/{doc_id}/characters/ELENA", headers=headers)
    assert sheet_resp.status_code == 200
    sheet_body = sheet_resp.json()
    assert sheet_body["name"] == "Elena"
    assert sheet_body["status"] == "alive"
    assert len(sheet_body["physical_description"]) >= 1
    assert len(sheet_body["knowledge_state"]) == 2
    assert [loc["location"] for loc in sheet_body["location_history"]] == [
        "Vienna Station",
        "Dining Car",
    ]
    assert len(sheet_body["relationship_map"]) >= 2
    assert len(sheet_body["appearances"]) == 2
    assert len(sheet_body["state_evolution"]) == 2

    # 3. Unknown character -> 404
    missing_resp = client.get(f"/api/projects/{doc_id}/characters/Ghost", headers=headers)
    assert missing_resp.status_code == 404

    # 4. Unknown project -> 404
    unknown_proj = uuid.uuid4()
    proj_404 = client.get(f"/api/projects/{unknown_proj}/characters", headers=headers)
    assert proj_404.status_code == 404

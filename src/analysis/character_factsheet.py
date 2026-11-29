"""Character Fact Sheet Engine for TRACE (Issue #62).

Aggregates per-character dossiers across the narrative timeline, extracted facts,
epistemic knowledge assertions, and knowledge graph relationships:
  - CharacterSummary & CharacterListResponse for listing all characters
  - CharacterFactSheet for a full chronological dossier of a single character
  - CharacterFactSheetBuilder for constructing summaries and dossiers
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from src.analysis.character_checker import (
    _SUPERNATURAL_REVIVAL_RE,
    AttributeObservation,
    CharacterConsistencyChecker,
    CharacterSnapshot,
    CharacterStateTracker,
)
from src.narrative.extractor import (
    DocumentExtraction,
    FactTriple,
    KnowledgeAssertion,
    WorldRule,
)
from src.narrative.graph import NarrativeKnowledgeGraph
from src.narrative.timeline import TimelineConstructor, TimelineEvent

CharacterStatus = Literal["alive", "dead", "unknown"]

_CHARACTER_SUBJECT_PREDICATES: frozenset[str] = frozenset(
    {
        "hair_color",
        "hair_is",
        "has_hair",
        "eye_color",
        "eyes_are",
        "has_eyes",
        "has_scar",
        "scar",
        "disability",
        "has_disability",
        "prosthetic",
        "state",
        "status",
        "has_status",
        "has_injury",
        "skilled_in",
        "has_skill",
        "can_speak",
        "speaks",
        "personality",
        "trait",
        "disposition",
        "knows",
        "holds",
        "owns",
        "carries",
        "has_item",
        "wields",
        "possesses",
        "age",
        "lives_in",
        "born_in",
        "died_in",
    }
)

_LOCATION_PREDICATES: frozenset[str] = frozenset(
    {"located_at", "lives_in", "arrived_at", "went_to", "at", "visited"}
)

_DEATH_STATUS_VALUES: frozenset[str] = frozenset(
    {"dead", "deceased", "killed", "slain", "murdered", "perished"}
)


# ── Pydantic v2 Models ─────────────────────────────────────────────────────────


class CharacterSummary(BaseModel):
    """Summary metadata for a single character in a project."""

    name: str = Field(..., min_length=1)
    aliases: list[str] = Field(default_factory=list)
    scene_count: int = Field(default=0, ge=0)
    appearance_count: int = Field(default=0, ge=0)
    status: CharacterStatus = "unknown"
    first_seen_scene: str | None = None
    last_seen_scene: str | None = None


class CharacterListResponse(BaseModel):
    """Response model listing all detected characters in a project."""

    project_title: str = Field(default="Untitled")
    total_characters: int = Field(default=0, ge=0)
    characters: list[CharacterSummary] = Field(default_factory=list)


class PhysicalAttributeEntry(BaseModel):
    """A physical attribute observation anchored to a scene and evidence."""

    category: Literal["hair", "eyes", "scar", "disability", "prosthetic", "general"] = "general"
    attribute: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)
    scene_id: str
    source_segment: str | None = None
    evidence: str | None = None
    chronological_order: int = 0


class KnowledgeStateEntry(BaseModel):
    """An epistemic knowledge record for a character."""

    fact: str = Field(..., min_length=1)
    knows: bool = True
    scene_id: str
    source_segment: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence: str | None = None


class LocationHistoryEntry(BaseModel):
    """A chronological location visit for a character."""

    location: str = Field(..., min_length=1)
    scene_id: str | None = None
    source_segment: str | None = None
    estimated_time: str | None = None
    narrative_index: int = 0


class RelationshipEntry(BaseModel):
    """A directed relationship involving the character from the knowledge graph."""

    source: str = Field(..., min_length=1)
    target: str = Field(..., min_length=1)
    predicate: str = Field(..., min_length=1)
    direction: Literal["outgoing", "incoming"]
    scene_id: str | None = None
    source_segment: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence: str | None = None


class AppearanceEntry(BaseModel):
    """A chronological scene/event appearance of the character."""

    event_id: str | None = None
    scene_id: str | None = None
    source_segment: str | None = None
    description: str = Field(..., min_length=1)
    location: str | None = None
    estimated_time: str | None = None
    narrative_index: int = 0


class StateEvolutionEntry(BaseModel):
    """A chronological state snapshot and delta from the previous scene."""

    scene_id: str
    chronological_order: int = 0
    alive: bool = True
    physical_attributes: dict[str, str] = Field(default_factory=dict)
    skills: list[str] = Field(default_factory=list)
    traits: list[str] = Field(default_factory=list)
    knowledge_count: int = Field(default=0, ge=0)
    changes: list[str] = Field(default_factory=list)


class CharacterFactSheet(BaseModel):
    """Full character dossier aggregating timeline, facts, knowledge, and graph edges."""

    name: str = Field(..., min_length=1)
    aliases: list[str] = Field(default_factory=list)
    project_title: str = Field(default="Untitled")
    status: CharacterStatus = "unknown"
    physical_description: list[PhysicalAttributeEntry] = Field(default_factory=list)
    knowledge_state: list[KnowledgeStateEntry] = Field(default_factory=list)
    location_history: list[LocationHistoryEntry] = Field(default_factory=list)
    relationship_map: list[RelationshipEntry] = Field(default_factory=list)
    appearances: list[AppearanceEntry] = Field(default_factory=list)
    facts: list[FactTriple] = Field(default_factory=list)
    state_evolution: list[StateEvolutionEntry] = Field(default_factory=list)


# ── Builder ────────────────────────────────────────────────────────────────────


def _norm_key(name: str) -> str:
    return " ".join(name.strip().split()).lower()


def _prefer_display_name(current: str, candidate: str) -> str:
    """Prefer mixed-case/longer display names over all-lowercase variants."""
    cur_clean = " ".join(current.strip().split())
    cand_clean = " ".join(candidate.strip().split())
    if not cur_clean:
        return cand_clean
    if cur_clean.islower() and not cand_clean.islower():
        return cand_clean
    return cur_clean


class CharacterFactSheetBuilder:
    """Builds character summaries and detailed fact sheets from narrative artifacts."""

    def __init__(self) -> None:
        self._checker = CharacterConsistencyChecker()

    def list_characters(
        self,
        timeline: TimelineConstructor,
        extraction: DocumentExtraction | None = None,
        graph: NarrativeKnowledgeGraph | None = None,
        facts: list[FactTriple] | None = None,
        knowledge: list[KnowledgeAssertion] | None = None,
        world_rules: list[WorldRule] | None = None,
    ) -> CharacterListResponse:
        """List all detected characters in the project with summary statistics."""
        ordered_events, _ = timeline.topological_order()
        all_facts = list(facts if facts is not None else (extraction.all_triples if extraction else []))
        all_knowledge = list(
            knowledge
            if knowledge is not None
            else (extraction.all_knowledge_assertions if extraction else [])
        )
        all_rules = list(
            world_rules if world_rules is not None else (extraction.all_world_rules if extraction else [])
        )

        registry = self._discover_characters(ordered_events, all_facts, all_knowledge, graph)
        tracker, _ = self._run_state_tracker(
            ordered_events, all_facts, all_knowledge, all_rules, registry
        )

        summaries: list[CharacterSummary] = []
        for canon_key, info in sorted(registry.items(), key=lambda kv: kv[1]["canonical"].lower()):
            canon_name: str = info["canonical"]
            variants: set[str] = info["variants"]
            aliases = sorted(v for v in variants if v != canon_name)

            char_events = [
                ev for ev in ordered_events if any(_norm_key(c) in info["keys"] for c in ev.characters)
            ]
            scenes_seen: list[str] = []
            seen_scene_set: set[str] = set()
            for ev in char_events:
                if ev.scene_id and ev.scene_id not in seen_scene_set:
                    seen_scene_set.add(ev.scene_id)
                    scenes_seen.append(ev.scene_id)

            # Include scenes from facts/knowledge if character had no event in those scenes
            for f in all_facts:
                if _norm_key(f.subject) in info["keys"] and f.scene_id not in seen_scene_set:
                    seen_scene_set.add(f.scene_id)
                    scenes_seen.append(f.scene_id)
            for k in all_knowledge:
                if _norm_key(k.character) in info["keys"] and k.scene_id not in seen_scene_set:
                    seen_scene_set.add(k.scene_id)
                    scenes_seen.append(k.scene_id)

            history = self._get_merged_history(tracker, info["keys"])
            status = self._resolve_status(history, all_facts, info["keys"], len(char_events) > 0)

            summaries.append(
                CharacterSummary(
                    name=canon_name,
                    aliases=aliases,
                    scene_count=len(scenes_seen),
                    appearance_count=len(char_events),
                    status=status,
                    first_seen_scene=scenes_seen[0] if scenes_seen else None,
                    last_seen_scene=scenes_seen[-1] if scenes_seen else None,
                )
            )

        return CharacterListResponse(
            project_title=timeline.title,
            total_characters=len(summaries),
            characters=summaries,
        )

    def build_fact_sheet(
        self,
        character_name: str,
        timeline: TimelineConstructor,
        extraction: DocumentExtraction | None = None,
        graph: NarrativeKnowledgeGraph | None = None,
        facts: list[FactTriple] | None = None,
        knowledge: list[KnowledgeAssertion] | None = None,
        world_rules: list[WorldRule] | None = None,
    ) -> CharacterFactSheet | None:
        """Build a detailed CharacterFactSheet for a character (case-insensitive).

        Returns None if the character is not found in the project.
        """
        if not character_name or not character_name.strip():
            return None

        ordered_events, _ = timeline.topological_order()
        all_facts = list(facts if facts is not None else (extraction.all_triples if extraction else []))
        all_knowledge = list(
            knowledge
            if knowledge is not None
            else (extraction.all_knowledge_assertions if extraction else [])
        )
        all_rules = list(
            world_rules if world_rules is not None else (extraction.all_world_rules if extraction else [])
        )

        registry = self._discover_characters(ordered_events, all_facts, all_knowledge, graph)
        target_key = _norm_key(character_name)
        matched_info = None
        for info in registry.values():
            if target_key in info["keys"]:
                matched_info = info
                break

        if matched_info is None:
            return None

        canon_name: str = matched_info["canonical"]
        name_keys: set[str] = matched_info["keys"]
        aliases = sorted(v for v in matched_info["variants"] if v != canon_name)

        tracker, all_attr_obs = self._run_state_tracker(
            ordered_events, all_facts, all_knowledge, all_rules, registry
        )
        history = self._get_merged_history(tracker, name_keys)

        # 1. Appearances & Location History
        appearances: list[AppearanceEntry] = []
        location_history: list[LocationHistoryEntry] = []
        seen_event_ids: set[str] = set()

        for ev in ordered_events:
            if any(_norm_key(c) in name_keys for c in ev.characters):
                appearances.append(
                    AppearanceEntry(
                        event_id=ev.event_id,
                        scene_id=ev.scene_id,
                        source_segment=ev.source_segment,
                        description=ev.description,
                        location=ev.location,
                        estimated_time=ev.estimated_time,
                        narrative_index=ev.narrative_index,
                    )
                )
                seen_event_ids.add(ev.event_id)
                if ev.location:
                    location_history.append(
                        LocationHistoryEntry(
                            location=ev.location,
                            scene_id=ev.scene_id,
                            source_segment=ev.source_segment,
                            estimated_time=ev.estimated_time,
                            narrative_index=ev.narrative_index,
                        )
                    )

        # Supplement location history from location facts if not already recorded for that scene
        recorded_loc_scenes = {(loc.scene_id, _norm_key(loc.location)) for loc in location_history}
        scene_index_map = {ev.scene_id: ev for ev in ordered_events if ev.scene_id}
        for f in all_facts:
            if _norm_key(f.subject) in name_keys and f.predicate.lower().strip() in _LOCATION_PREDICATES:
                key = (f.scene_id, _norm_key(f.object))
                if key not in recorded_loc_scenes:
                    recorded_loc_scenes.add(key)
                    ev_ref = scene_index_map.get(f.scene_id)
                    location_history.append(
                        LocationHistoryEntry(
                            location=f.object,
                            scene_id=f.scene_id,
                            source_segment=f.source_segment,
                            estimated_time=ev_ref.estimated_time if ev_ref else None,
                            narrative_index=ev_ref.narrative_index if ev_ref else 0,
                        )
                    )

        # 2. Facts involving character as subject or object
        char_facts = [
            f
            for f in all_facts
            if _norm_key(f.subject) in name_keys or _norm_key(f.object) in name_keys
        ]

        # 3. Physical description observations
        physical_description = self._collect_physical_attributes(
            name_keys, all_attr_obs, history
        )

        # 4. Knowledge state
        knowledge_state: list[KnowledgeStateEntry] = []
        seen_knowledge: set[tuple[str, str, bool]] = set()
        # Map scene_id -> source_segment from events/extraction if available
        scene_segment_map: dict[str, str] = {}
        for ev in ordered_events:
            if ev.scene_id and ev.source_segment and ev.scene_id not in scene_segment_map:
                scene_segment_map[ev.scene_id] = ev.source_segment
        if extraction:
            for seg in extraction.segments:
                if seg.scene_id not in scene_segment_map:
                    scene_segment_map[seg.scene_id] = seg.segment_id

        for k in all_knowledge:
            if _norm_key(k.character) in name_keys:
                dedup_key = (_norm_key(k.fact), k.scene_id, k.knows)
                if dedup_key not in seen_knowledge:
                    seen_knowledge.add(dedup_key)
                    knowledge_state.append(
                        KnowledgeStateEntry(
                            fact=k.fact,
                            knows=k.knows,
                            scene_id=k.scene_id,
                            source_segment=scene_segment_map.get(k.scene_id),
                            confidence=k.confidence,
                            evidence=k.evidence,
                        )
                    )

        # 5. Relationship map from NarrativeKnowledgeGraph
        relationship_map = self._collect_relationships(graph, matched_info["variants"])

        # 6. State evolution
        state_evolution = self._build_state_evolution(history)

        # 7. Final status
        status = self._resolve_status(history, char_facts, name_keys, len(appearances) > 0)

        return CharacterFactSheet(
            name=canon_name,
            aliases=aliases,
            project_title=timeline.title,
            status=status,
            physical_description=physical_description,
            knowledge_state=knowledge_state,
            location_history=location_history,
            relationship_map=relationship_map,
            appearances=appearances,
            facts=char_facts,
            state_evolution=state_evolution,
        )

    # ── Internal Helpers ───────────────────────────────────────────────────────

    def _discover_characters(
        self,
        ordered_events: list[TimelineEvent],
        facts: list[FactTriple],
        knowledge: list[KnowledgeAssertion],
        graph: NarrativeKnowledgeGraph | None,
    ) -> dict[str, dict[str, object]]:
        """Discover all characters and group their aliases/case-variants."""
        # key -> {"canonical": str, "variants": set[str], "keys": set[str]}
        registry: dict[str, dict[str, object]] = {}

        def _register(raw_name: str, extra_aliases: list[str] | None = None) -> None:
            clean = " ".join(raw_name.strip().split())
            if not clean:
                return
            nk = _norm_key(clean)

            # Check if nk already belongs to an existing entry (via alias)
            target_entry = registry.get(nk)
            if target_entry is None and extra_aliases:
                for al in extra_aliases:
                    al_k = _norm_key(al)
                    if al_k in registry:
                        target_entry = registry[al_k]
                        break

            if target_entry is None:
                target_entry = {
                    "canonical": clean,
                    "variants": {clean},
                    "keys": {nk},
                }
                registry[nk] = target_entry
            else:
                target_entry["canonical"] = _prefer_display_name(
                    str(target_entry["canonical"]), clean
                )
                variants: set[str] = target_entry["variants"]  # type: ignore[assignment]
                keys: set[str] = target_entry["keys"]  # type: ignore[assignment]
                variants.add(clean)
                keys.add(nk)
                registry[nk] = target_entry

            if extra_aliases:
                variants = target_entry["variants"]  # type: ignore[assignment]
                keys = target_entry["keys"]  # type: ignore[assignment]
                for al in extra_aliases:
                    al_clean = " ".join(al.strip().split())
                    if al_clean:
                        al_k = _norm_key(al_clean)
                        variants.add(al_clean)
                        keys.add(al_k)
                        registry[al_k] = target_entry

        # 1. From graph Character nodes (authoritative for aliases)
        if graph is not None:
            for _, data in graph.graph.nodes(data=True):
                if data.get("node_type") == "Character":
                    label = data.get("label", "")
                    aliases = list(data.get("aliases", []))
                    if label:
                        _register(label, aliases)

        # 2. From timeline events
        for ev in ordered_events:
            for char in ev.characters:
                _register(char)

        # 3. From knowledge assertions
        for k in knowledge:
            _register(k.character)

        # 4. From character-specific fact predicates
        for f in facts:
            if f.predicate.lower().strip() in _CHARACTER_SUBJECT_PREDICATES:
                _register(f.subject)

        # Deduplicate registry values (since multiple alias keys point to same dict)
        deduped: dict[str, dict[str, object]] = {}
        seen_ids: set[int] = set()
        for info in registry.values():
            if id(info) not in seen_ids:
                seen_ids.add(id(info))
                deduped[_norm_key(str(info["canonical"]))] = info

        return deduped

    def _run_state_tracker(
        self,
        ordered_events: list[TimelineEvent],
        facts: list[FactTriple],
        knowledge: list[KnowledgeAssertion],
        world_rules: list[WorldRule],
        registry: dict[str, dict[str, object]],
    ) -> tuple[CharacterStateTracker, dict[str, list[AttributeObservation]]]:
        """Walk events chronologically and populate CharacterStateTracker."""
        is_supernatural = any(_SUPERNATURAL_REVIVAL_RE.search(r.rule) for r in world_rules)
        tracker = CharacterStateTracker(supernaturally_permissive=is_supernatural)
        all_attr_obs: dict[str, list[AttributeObservation]] = defaultdict(list)

        # Map any variant key -> canonical name so state is unified across aliases
        key_to_canon: dict[str, str] = {}
        for info in registry.values():
            canon = str(info["canonical"])
            keys: set[str] = info["keys"]  # type: ignore[assignment]
            for k in keys:
                key_to_canon[k] = canon

        def _canon(name: str) -> str:
            return key_to_canon.get(_norm_key(name), name.strip())

        facts_by_scene: dict[str, list[FactTriple]] = defaultdict(list)
        for f in facts:
            facts_by_scene[f.scene_id].append(f)

        knowledge_by_scene: dict[str, list[KnowledgeAssertion]] = defaultdict(list)
        for k in knowledge:
            knowledge_by_scene[k.scene_id].append(k)

        processed_scenes: set[str] = set()

        for idx, ev in enumerate(ordered_events):
            scene_id = ev.scene_id or f"scene_{idx:04d}"
            touched_chars: set[str] = set()

            for char in ev.characters:
                c = _canon(char)
                tracker.get_or_create(c, scene_id, idx)
                touched_chars.add(c)

            if scene_id not in processed_scenes:
                processed_scenes.add(scene_id)
                for f in facts_by_scene.get(scene_id, []):
                    if _norm_key(f.subject) in key_to_canon:
                        c = _canon(f.subject)
                        tracker.get_or_create(c, scene_id, idx)
                        touched_chars.add(c)
                        norm_fact = f.model_copy(update={"subject": c})
                        self._checker._ingest_fact(tracker, norm_fact, scene_id, idx, ev)
                        self._capture_latest_attrs(tracker, c, all_attr_obs)

                for k in knowledge_by_scene.get(scene_id, []):
                    c = _canon(k.character)
                    tracker.get_or_create(c, scene_id, idx)
                    touched_chars.add(c)
                    tracker.record_knowledge(c, k.fact, k.knows, scene_id)

            # Ingest event text patterns with canonicalized character names
            canon_ev = ev.model_copy(update={"characters": [_canon(c) for c in ev.characters]})
            self._checker._ingest_event_text(tracker, canon_ev, scene_id, idx)
            for c in touched_chars:
                self._capture_latest_attrs(tracker, c, all_attr_obs)
                tracker.finalize_snapshot(c)

        return tracker, all_attr_obs

    @staticmethod
    def _capture_latest_attrs(
        tracker: CharacterStateTracker,
        canon_char: str,
        all_attr_obs: dict[str, list[AttributeObservation]],
    ) -> None:
        snap = tracker._current_states.get(canon_char)
        if snap is None:
            return
        existing = all_attr_obs[canon_char]
        seen = {(o.attribute, o.value, o.scene_id) for o in existing}
        for obs in snap.physical_attributes.values():
            sig = (obs.attribute, obs.value, obs.scene_id)
            if sig not in seen:
                seen.add(sig)
                existing.append(obs.model_copy(deep=True))

    @staticmethod
    def _get_merged_history(
        tracker: CharacterStateTracker,
        name_keys: set[str],
    ) -> list[CharacterSnapshot]:
        snapshots: list[CharacterSnapshot] = []
        for char_name, hist in tracker.character_histories.items():
            if _norm_key(char_name) in name_keys:
                snapshots.extend(hist)
        snapshots.sort(key=lambda s: s.chronological_order)
        return snapshots

    @staticmethod
    def _collect_physical_attributes(
        name_keys: set[str],
        all_attr_obs: dict[str, list[AttributeObservation]],
        history: list[CharacterSnapshot],
    ) -> list[PhysicalAttributeEntry]:
        entries: list[PhysicalAttributeEntry] = []
        seen: set[tuple[str, str, str]] = set()

        for char_name, obs_list in all_attr_obs.items():
            if _norm_key(char_name) in name_keys:
                for obs in obs_list:
                    sig = (obs.attribute, obs.value, obs.scene_id)
                    if sig not in seen:
                        seen.add(sig)
                        entries.append(
                            PhysicalAttributeEntry(
                                category=obs.category,
                                attribute=obs.attribute,
                                value=obs.value,
                                scene_id=obs.scene_id,
                                source_segment=obs.source_segment,
                                evidence=obs.evidence,
                                chronological_order=obs.chronological_order,
                            )
                        )

        # Fallback from snapshots if any attribute wasn't captured in all_attr_obs
        for snap in history:
            for obs in snap.physical_attributes.values():
                sig = (obs.attribute, obs.value, obs.scene_id)
                if sig not in seen:
                    seen.add(sig)
                    entries.append(
                        PhysicalAttributeEntry(
                            category=obs.category,
                            attribute=obs.attribute,
                            value=obs.value,
                            scene_id=obs.scene_id,
                            source_segment=obs.source_segment,
                            evidence=obs.evidence,
                            chronological_order=obs.chronological_order,
                        )
                    )

        entries.sort(key=lambda e: e.chronological_order)
        return entries

    @staticmethod
    def _collect_relationships(
        graph: NarrativeKnowledgeGraph | None,
        variants: set[str],
    ) -> list[RelationshipEntry]:
        if graph is None:
            return []

        node_ids: set[str] = set()
        for v in variants:
            nid = graph.resolve_entity(v)
            if nid is not None:
                node_ids.add(nid)

        if not node_ids:
            return []

        def _label(nid: str) -> str:
            node = graph.get_node(nid)
            return node.label if node is not None else nid

        relationships: list[RelationshipEntry] = []
        seen: set[tuple[str, str, str, str, str | None]] = set()

        for nid in sorted(node_ids):
            for _, _, data in graph.graph.out_edges(nid, data=True):
                edge = graph._edge_from_data(data)
                src_lbl = _label(edge.source)
                tgt_lbl = _label(edge.target)
                sig = (src_lbl, tgt_lbl, edge.predicate, "outgoing", edge.scene_id)
                if sig not in seen:
                    seen.add(sig)
                    relationships.append(
                        RelationshipEntry(
                            source=src_lbl,
                            target=tgt_lbl,
                            predicate=edge.predicate,
                            direction="outgoing",
                            scene_id=edge.scene_id,
                            source_segment=edge.source_segment,
                            confidence=edge.confidence,
                            evidence=edge.evidence,
                        )
                    )

            for _, _, data in graph.graph.in_edges(nid, data=True):
                edge = graph._edge_from_data(data)
                src_lbl = _label(edge.source)
                tgt_lbl = _label(edge.target)
                sig = (src_lbl, tgt_lbl, edge.predicate, "incoming", edge.scene_id)
                if sig not in seen:
                    seen.add(sig)
                    relationships.append(
                        RelationshipEntry(
                            source=src_lbl,
                            target=tgt_lbl,
                            predicate=edge.predicate,
                            direction="incoming",
                            scene_id=edge.scene_id,
                            source_segment=edge.source_segment,
                            confidence=edge.confidence,
                            evidence=edge.evidence,
                        )
                    )

        return relationships

    @staticmethod
    def _build_state_evolution(history: list[CharacterSnapshot]) -> list[StateEvolutionEntry]:
        evolution: list[StateEvolutionEntry] = []
        prev: CharacterSnapshot | None = None

        # Deduplicate consecutive snapshots in the same scene by keeping the latest one per scene_id
        by_scene_order: list[CharacterSnapshot] = []
        for snap in history:
            if by_scene_order and by_scene_order[-1].scene_id == snap.scene_id:
                by_scene_order[-1] = snap
            else:
                by_scene_order.append(snap)

        for snap in by_scene_order:
            changes: list[str] = []
            if prev is None:
                if not snap.is_alive:
                    changes.append("status: dead")
                for attr, obs in sorted(snap.physical_attributes.items()):
                    changes.append(f"{attr}: {obs.value}")
                for sk in sorted(snap.skills):
                    changes.append(f"skill: {sk}")
                for tr in sorted(snap.personality_traits):
                    changes.append(f"trait: {tr}")
                for f in sorted(snap.known_facts):
                    changes.append(f"learned: {f}")
            else:
                if prev.is_alive and not snap.is_alive:
                    changes.append("status: dead")
                elif not prev.is_alive and snap.is_alive:
                    changes.append("status: alive")
                for attr, obs in sorted(snap.physical_attributes.items()):
                    prev_obs = prev.physical_attributes.get(attr)
                    if prev_obs is None or prev_obs.value != obs.value:
                        changes.append(f"{attr}: {obs.value}")
                for sk in sorted(snap.skills):
                    if sk not in prev.skills:
                        changes.append(f"skill: {sk}")
                for tr in sorted(snap.personality_traits):
                    if tr not in prev.personality_traits:
                        changes.append(f"trait: {tr}")
                for f in sorted(snap.known_facts):
                    if f not in prev.known_facts:
                        changes.append(f"learned: {f}")

            evolution.append(
                StateEvolutionEntry(
                    scene_id=snap.scene_id,
                    chronological_order=snap.chronological_order,
                    alive=snap.is_alive,
                    physical_attributes={
                        k: v.value for k, v in sorted(snap.physical_attributes.items())
                    },
                    skills=sorted(snap.skills.keys()),
                    traits=sorted(snap.personality_traits.keys()),
                    knowledge_count=len(snap.known_facts),
                    changes=changes,
                )
            )
            prev = snap

        return evolution

    @staticmethod
    def _resolve_status(
        history: list[CharacterSnapshot],
        facts: list[FactTriple],
        name_keys: set[str],
        has_appearances: bool,
    ) -> CharacterStatus:
        if any(not snap.is_alive for snap in history):
            return "dead"
        for f in facts:
            if (
                _norm_key(f.subject) in name_keys
                and f.predicate.lower().strip() in ("state", "status", "has_status")
                and f.object.lower().strip() in _DEATH_STATUS_VALUES
            ):
                return "dead"
        if history or has_appearances:
            return "alive"
        for f in facts:
            if (
                _norm_key(f.subject) in name_keys
                and f.predicate.lower().strip() in ("state", "status", "has_status")
                and f.object.lower().strip() == "alive"
            ):
                return "alive"
        return "unknown"

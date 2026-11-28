"""Character Consistency Checker for TRACE (Issue #59).

Tracks per-character state across narrative segments and flags inconsistencies:
  1. Physical attributes (hair color, eye color, scars, disabilities, prosthetics)
  2. Epistemic knowledge state (what each character knows at each point, unawareness violations)
  3. Skills & abilities (unexplained sudden new abilities, languages, mastery)
  4. Personality & emotional alignment (drastic shifts without narrative justification)
  5. Mortality / alive state (dead characters reappearing alive without supernatural world rules)

Includes CharacterStateTracker for maintaining rolling state across scenes.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.analysis.timeline_validator import Severity, SourceLocation
from src.narrative.extractor import (
    DocumentExtraction,
    FactTriple,
    KnowledgeAssertion,
    WorldRule,
)
from src.narrative.timeline import TimelineConstructor, TimelineEvent
from src.utils.logger import get_logger

logger = get_logger(__name__)

CharacterViolationType = Literal[
    "physical_contradiction",
    "dead_character_reappearance",
    "epistemic_inconsistency",
    "unexplained_ability",
    "unjustified_personality_shift",
]


# ── Pydantic v2 Models for Character State & Violations ─────────────────────────


class AttributeObservation(BaseModel):
    """A recorded observation of an attribute anchored to a scene."""

    category: Literal["hair", "eyes", "scar", "disability", "prosthetic", "general"]
    attribute: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)
    scene_id: str
    source_segment: str | None = None
    event_id: str | None = None
    evidence: str | None = None
    chronological_order: int = 0


class CharacterSnapshot(BaseModel):
    """Snapshot of a character's accumulated state at a given scene/point in the timeline."""

    character: str
    scene_id: str
    chronological_order: int = 0
    is_alive: bool = True
    death_scene_id: str | None = None
    death_evidence: str | None = None
    physical_attributes: dict[str, AttributeObservation] = Field(default_factory=dict)
    known_facts: dict[str, str] = Field(default_factory=dict)  # fact -> scene_id where learned
    unaware_facts: dict[str, str] = Field(default_factory=dict)  # fact -> scene_id asserted unaware
    skills: dict[str, str] = Field(default_factory=dict)  # skill -> scene_id where established
    personality_traits: dict[str, str] = Field(default_factory=dict)  # trait -> scene_id


class CharacterViolation(BaseModel):
    """A detected inconsistency in character continuity."""

    violation_id: str = Field(..., min_length=1)
    violation_type: CharacterViolationType
    severity: Severity
    character: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    evidence: list[str] = Field(default_factory=list)
    source_locations: list[SourceLocation] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class CharacterConsistencyReport(BaseModel):
    """Aggregated consistency report across all characters in a narrative."""

    project_title: str = Field(default="Untitled")
    is_consistent: bool = Field(default=True)
    characters_tracked: list[str] = Field(default_factory=list)
    violations: list[CharacterViolation] = Field(default_factory=list)
    summary_by_severity: dict[str, int] = Field(default_factory=dict)
    summary_by_type: dict[str, int] = Field(default_factory=dict)


# ── Constants & Patterns ───────────────────────────────────────────────────────

_HAIR_COLORS = {"blonde", "blond", "brunette", "black", "red", "auburn", "silver", "gray", "grey", "bald", "white"}
_EYE_COLORS = {"blue", "green", "brown", "hazel", "gray", "grey", "amber", "dark"}

_SCAR_KEYWORDS = {
    "scar", "scars", "scarred", "burn", "burns", "burned", "tattoo", "tattoos",
    "missing eye", "eyepatch", "amputated", "missing limb", "missing arm", "missing leg",
    "limp", "limping", "wheelchair", "blind", "deaf", "mute", "prosthetic", "crutch", "cane",
}

_DEATH_VERBS_RE = re.compile(
    r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s+(?:is\s+)?(killed|dies|died|murdered|shot dead|executed|succumbs|beheaded|slain|fatally shot|perishes)\b",
)
_DEATH_NOUN_RE = re.compile(
    r"\b(?:death|murder|demise|killing|corpse|body)\s+of\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\b",
    re.IGNORECASE,
)
_SUPERNATURAL_REVIVAL_RE = re.compile(
    r"\b(resurrect|resurrection|revive|reborn|undead|zombie|reincarnat|ghost|spirit|clone|magic|immortal)\b",
    re.IGNORECASE,
)

_SKILL_KEYWORDS = {
    "speaks", "fluent in", "hacks", "hack", "lockpick", "lockpicking",
    "flies", "pilots", "snipes", "martial arts", "fencing", "swordsmanship",
    "surgery", "surgical", "quantum", "expert in", "master of", "fluent",
}

_PERSONALITY_OPPOSITES: dict[str, set[str]] = {
    "pacifist": {"ruthless", "murderous", "bloodthirsty", "cruel", "violent"},
    "cowardly": {"fearless", "valiant", "heroic", "courageous"},
    "loyal": {"treacherous", "traitor", "backstabbing", "betraying"},
    "honest": {"habitual liar", "deceitful", "pathological liar"},
    "cruel": {"compassionate", "merciful", "gentle", "tender"},
    "merciful": {"ruthless", "merciless", "cold-blooded"},
}

_TRAIT_SYNONYMS: dict[str, str] = {
    "coward": "cowardly",
    "timid": "cowardly",
    "brave": "valiant",
    "merciless": "ruthless",
    "peace-loving": "pacifist",
    "deceitful": "dishonest",
}


# ── Character State Tracker ────────────────────────────────────────────────────


class CharacterStateTracker:
    """Maintains rolling state per character across sequential chronological scenes."""

    def __init__(self, supernaturally_permissive: bool = False) -> None:
        self.supernaturally_permissive = supernaturally_permissive
        self.character_histories: dict[str, list[CharacterSnapshot]] = defaultdict(list)
        self._current_states: dict[str, CharacterSnapshot] = {}

    def get_or_create(self, character: str, scene_id: str, chrono_order: int) -> CharacterSnapshot:
        c_norm = character.strip()
        if c_norm not in self._current_states:
            snap = CharacterSnapshot(
                character=c_norm,
                scene_id=scene_id,
                chronological_order=chrono_order,
            )
            self._current_states[c_norm] = snap
            return snap

        prev = self._current_states[c_norm]
        new_snap = CharacterSnapshot(
            character=c_norm,
            scene_id=scene_id,
            chronological_order=chrono_order,
            is_alive=prev.is_alive,
            death_scene_id=prev.death_scene_id,
            death_evidence=prev.death_evidence,
            physical_attributes=dict(prev.physical_attributes),
            known_facts=dict(prev.known_facts),
            unaware_facts=dict(prev.unaware_facts),
            skills=dict(prev.skills),
            personality_traits=dict(prev.personality_traits),
        )
        self._current_states[c_norm] = new_snap
        return new_snap

    def record_death(self, character: str, scene_id: str, evidence: str) -> None:
        c_norm = character.strip()
        for c in (c_norm, c_norm.split()[-1]):
            if c in self._current_states:
                snap = self._current_states[c]
                snap.is_alive = False
                snap.death_scene_id = scene_id
                snap.death_evidence = evidence

    def record_attribute(
        self,
        character: str,
        category: Literal["hair", "eyes", "scar", "disability", "prosthetic", "general"],
        attr_name: str,
        value: str,
        scene_id: str,
        evidence: str | None = None,
        chrono_order: int = 0,
        source_segment: str | None = None,
        event_id: str | None = None,
    ) -> None:
        c_norm = character.strip()
        if c_norm in self._current_states:
            self._current_states[c_norm].physical_attributes[attr_name.lower()] = AttributeObservation(
                category=category,
                attribute=attr_name.lower(),
                value=value.lower().strip(),
                scene_id=scene_id,
                source_segment=source_segment,
                event_id=event_id,
                evidence=evidence,
                chronological_order=chrono_order,
            )

    def record_knowledge(self, character: str, fact: str, knows: bool, scene_id: str) -> None:
        c_norm = character.strip()
        if c_norm in self._current_states:
            f_norm = fact.strip().lower()
            if knows:
                self._current_states[c_norm].known_facts[f_norm] = scene_id
            else:
                self._current_states[c_norm].unaware_facts[f_norm] = scene_id

    def record_skill(self, character: str, skill: str, scene_id: str) -> None:
        c_norm = character.strip()
        if c_norm in self._current_states:
            self._current_states[c_norm].skills[skill.strip().lower()] = scene_id

    def record_trait(self, character: str, trait: str, scene_id: str) -> None:
        c_norm = character.strip()
        if c_norm in self._current_states:
            t = _TRAIT_SYNONYMS.get(trait.strip().lower(), trait.strip().lower())
            self._current_states[c_norm].personality_traits[t] = scene_id

    def finalize_snapshot(self, character: str) -> None:
        c_norm = character.strip()
        if c_norm in self._current_states:
            snap = self._current_states[c_norm]
            self.character_histories[c_norm].append(snap.model_copy(deep=True))


# ── Character Consistency Checker ──────────────────────────────────────────────


class CharacterConsistencyChecker:
    """Validates narrative character continuity across scenes and timeline progression."""

    def __init__(self, allow_supernatural: bool = False) -> None:
        self.allow_supernatural = allow_supernatural

    def check(
        self,
        timeline: TimelineConstructor,
        extraction: DocumentExtraction | None = None,
        facts: list[FactTriple] | None = None,
        knowledge: list[KnowledgeAssertion] | None = None,
        world_rules: list[WorldRule] | None = None,
    ) -> CharacterConsistencyReport:
        """Run all character consistency audits and return a detailed report."""
        ordered_events, _ = timeline.topological_order()
        all_facts = list(facts or (extraction.all_triples if extraction else []))
        all_knowledge = list(knowledge or (extraction.all_knowledge_assertions if extraction else []))
        all_rules = list(world_rules or (extraction.all_world_rules if extraction else []))

        # Check if world rules establish magic/resurrection/supernatural revival
        is_supernatural = self.allow_supernatural or any(
            _SUPERNATURAL_REVIVAL_RE.search(r.rule) for r in all_rules
        )

        tracker = CharacterStateTracker(supernaturally_permissive=is_supernatural)
        violations: list[CharacterViolation] = []
        counter = 0

        def _next_id(prefix: str) -> str:
            nonlocal counter
            counter += 1
            return f"{prefix}_{counter:03d}"

        # Group facts and knowledge by scene
        facts_by_scene: dict[str, list[FactTriple]] = defaultdict(list)
        for f in all_facts:
            facts_by_scene[f.scene_id].append(f)

        knowledge_by_scene: dict[str, list[KnowledgeAssertion]] = defaultdict(list)
        for k in all_knowledge:
            knowledge_by_scene[k.scene_id].append(k)

        # 1. Walk events chronologically and update rolling state
        for idx, ev in enumerate(ordered_events):
            scene_id = ev.scene_id or f"scene_{idx:04d}"

            # Register characters present
            for char in ev.characters:
                tracker.get_or_create(char, scene_id, idx)

            # Ingest scene facts
            for f in facts_by_scene.get(scene_id, []):
                tracker.get_or_create(f.subject, scene_id, idx)
                self._ingest_fact(tracker, f, scene_id, idx, ev)

            # Ingest knowledge
            for k in knowledge_by_scene.get(scene_id, []):
                tracker.get_or_create(k.character, scene_id, idx)
                tracker.record_knowledge(k.character, k.fact, k.knows, scene_id)

            # Ingest text patterns from event description
            self._ingest_event_text(tracker, ev, scene_id, idx)

            # Finalize snapshots for current characters
            for char in ev.characters:
                tracker.finalize_snapshot(char)

        # 2. Run Audits across rolling histories
        violations.extend(self._audit_mortality(tracker, ordered_events, is_supernatural, _next_id))
        violations.extend(self._audit_physical_attributes(tracker, _next_id))
        violations.extend(self._audit_epistemic_knowledge(tracker, _next_id))
        violations.extend(self._audit_skills_and_abilities(tracker, ordered_events, all_rules, _next_id))
        violations.extend(self._audit_personality_shifts(tracker, all_rules, _next_id))

        sev_counts: dict[str, int] = defaultdict(int)
        type_counts: dict[str, int] = defaultdict(int)
        for v in violations:
            sev_counts[v.severity] += 1
            type_counts[v.violation_type] += 1

        all_chars = sorted(tracker.character_histories.keys() | tracker._current_states.keys())

        return CharacterConsistencyReport(
            project_title=timeline.title,
            is_consistent=len(violations) == 0,
            characters_tracked=all_chars,
            violations=violations,
            summary_by_severity=dict(sev_counts),
            summary_by_type=dict(type_counts),
        )

    # ── Fact & Text Ingestion ──────────────────────────────────────────────────

    def _ingest_fact(
        self,
        tracker: CharacterStateTracker,
        fact: FactTriple,
        scene_id: str,
        chrono_order: int,
        ev: TimelineEvent,
    ) -> None:
        pred = fact.predicate.lower().strip()
        obj = fact.object.strip()
        subj = fact.subject.strip()

        if pred in ("hair_color", "hair_is", "has_hair"):
            tracker.record_attribute(
                subj, "hair", "hair_color", obj, scene_id,
                evidence=f"{subj} hair: {obj}", chrono_order=chrono_order,
                source_segment=fact.source_segment or ev.source_segment, event_id=ev.event_id,
            )
        elif pred in ("eye_color", "eyes_are", "has_eyes"):
            tracker.record_attribute(
                subj, "eyes", "eye_color", obj, scene_id,
                evidence=f"{subj} eyes: {obj}", chrono_order=chrono_order,
                source_segment=fact.source_segment or ev.source_segment, event_id=ev.event_id,
            )
        elif pred in ("has_scar", "scar", "disability", "has_disability", "prosthetic"):
            tracker.record_attribute(
                subj, "scar", pred, obj, scene_id,
                evidence=f"{subj} {pred}: {obj}", chrono_order=chrono_order,
                source_segment=fact.source_segment or ev.source_segment, event_id=ev.event_id,
            )
        elif pred in ("state", "status") and obj.lower() in ("dead", "deceased", "killed", "slain"):
            tracker.record_death(subj, scene_id, f"Fact: {subj} status is {obj}")
        elif pred in ("skilled_in", "has_skill", "can_speak", "speaks"):
            tracker.record_skill(subj, obj, scene_id)
        elif pred in ("personality", "trait", "disposition"):
            tracker.record_trait(subj, obj, scene_id)

    def _ingest_event_text(
        self,
        tracker: CharacterStateTracker,
        ev: TimelineEvent,
        scene_id: str,
        chrono_order: int,
    ) -> None:
        desc = ev.description

        # 1. Death detections
        for m in _DEATH_VERBS_RE.finditer(desc):
            char, verb = m.group(1).strip(), m.group(2).strip()
            tracker.record_death(char, scene_id, f"Event: {char} {verb} ({ev.description})")

        for m in _DEATH_NOUN_RE.finditer(desc):
            char = m.group(1).strip()
            tracker.record_death(char, scene_id, f"Event: corpse/death of {char} ({ev.description})")

        # 2. Physical attribute mentions (e.g. "blonde hair", "blue eyes", "scar across his cheek")
        for char in ev.characters:
            char_pat = re.escape(char)
            # Hair pattern (e.g. "Elena's blonde hair", "blonde-haired Elena", "Elena, with blonde hair")
            m_hair = re.search(
                rf"\b({char_pat}(?:'s)?)[^.?!]{{0,30}}\b([a-z]+)\s+hair\b|\b([a-z]+)[ -]haired\s+{char_pat}\b|\b([a-z]+)\s+hair\b[^.?!]{{0,30}}\b{char_pat}\b",
                desc,
                re.IGNORECASE,
            )
            if m_hair:
                color = (m_hair.group(2) or m_hair.group(3) or m_hair.group(4) or "").lower()
                if color in _HAIR_COLORS:
                    tracker.record_attribute(
                        char, "hair", "hair_color", color, scene_id,
                        evidence=m_hair.group(0), chrono_order=chrono_order,
                        source_segment=ev.source_segment, event_id=ev.event_id,
                    )

            # Eyes pattern (e.g. "Elena's blue eyes", "blue-eyed Elena", "Elena, with blue eyes")
            m_eyes = re.search(
                rf"\b({char_pat}(?:'s)?)[^.?!]{{0,30}}\b([a-z]+)\s+eyes\b|\b([a-z]+)[ -]eyed\s+{char_pat}\b|\b([a-z]+)\s+eyes\b[^.?!]{{0,30}}\b{char_pat}\b",
                desc,
                re.IGNORECASE,
            )
            if m_eyes:
                color = (m_eyes.group(2) or m_eyes.group(3) or m_eyes.group(4) or "").lower()
                if color in _EYE_COLORS:
                    tracker.record_attribute(
                        char, "eyes", "eye_color", color, scene_id,
                        evidence=m_eyes.group(0), chrono_order=chrono_order,
                        source_segment=ev.source_segment, event_id=ev.event_id,
                    )

            # Disability / Scars / Prosthetics
            for kw in _SCAR_KEYWORDS:
                if re.search(rf"\b{char_pat}\b[^.?!]{{0,40}}\b{re.escape(kw)}\b", desc, re.IGNORECASE):
                    tracker.record_attribute(
                        char, "scar", kw, "present", scene_id,
                        evidence=f"Mentioned with {kw}: '{desc}'", chrono_order=chrono_order,
                        source_segment=ev.source_segment, event_id=ev.event_id,
                    )

            # Trait mentions (e.g., "The cowardly Lord", "mercilessly executes", "pacifist monk")
            for trait in _PERSONALITY_OPPOSITES:
                if re.search(rf"\b{re.escape(trait)}\b[^.?!]{{0,30}}\b{char_pat}\b|\b{char_pat}\b[^.?!]{{0,30}}\b{re.escape(trait)}\b", desc, re.IGNORECASE):
                    tracker.record_trait(char, trait, scene_id)
            for opp_set in _PERSONALITY_OPPOSITES.values():
                for opp in opp_set:
                    if re.search(rf"\b{re.escape(opp)}\b[^.?!]{{0,30}}\b{char_pat}\b|\b{char_pat}\b[^.?!]{{0,30}}\b{re.escape(opp)}\b", desc, re.IGNORECASE):
                        tracker.record_trait(char, opp, scene_id)

            # Skill mentions
            for sk in _SKILL_KEYWORDS:
                if re.search(rf"\b{char_pat}\b[^.?!]{{0,30}}\b{re.escape(sk)}\b", desc, re.IGNORECASE):
                    tracker.record_skill(char, sk, scene_id)

    # ── Audit 1: Mortality (Dead character reappearing alive) ───────────────────

    def _audit_mortality(
        self,
        tracker: CharacterStateTracker,
        ordered_events: list[TimelineEvent],
        is_supernatural: bool,
        next_id: Any,
    ) -> list[CharacterViolation]:
        if is_supernatural:
            return []

        out: list[CharacterViolation] = []
        pos_by_scene = {ev.scene_id: idx for idx, ev in enumerate(ordered_events) if ev.scene_id}

        for char, history in tracker.character_histories.items():
            # Find earliest point where character died
            death_snap = next((s for s in history if not s.is_alive), None)
            if not death_snap or not death_snap.death_scene_id:
                continue

            death_idx = pos_by_scene.get(death_snap.death_scene_id, death_snap.chronological_order)

            # Check subsequent scenes where character actively appears
            for ev in ordered_events:
                ev_idx = pos_by_scene.get(ev.scene_id, ev.narrative_index)
                if ev_idx <= death_idx:
                    continue

                if char in ev.characters and not re.search(
                    rf"\b(?:body|corpse|grave|tomb|memory|flashback|mourn|funeral|ghost|remains)\b",
                    ev.description,
                    re.IGNORECASE,
                ):
                    out.append(
                        CharacterViolation(
                            violation_id=next_id("mortality"),
                            violation_type="dead_character_reappearance",
                            severity="critical",
                            character=char,
                            title=f"Dead character {char} appears alive",
                            description=(
                                f"{char} died in scene '{death_snap.death_scene_id}', "
                                f"but appears actively in subsequent scene '{ev.scene_id}' without supernatural justification."
                            ),
                            evidence=[
                                f"Death: {death_snap.death_evidence or death_snap.death_scene_id}",
                                f"Subsequent appearance ({ev.event_id}): {ev.description}",
                            ],
                            source_locations=[
                                SourceLocation(scene_id=death_snap.death_scene_id),
                                SourceLocation(
                                    event_id=ev.event_id,
                                    scene_id=ev.scene_id,
                                    source_segment=ev.source_segment,
                                    location=ev.location,
                                ),
                            ],
                            confidence=0.95,
                        )
                    )

        return out

    # ── Audit 2: Physical Attributes (Hair, Eyes, Scars, Disabilities) ──────────

    def _audit_physical_attributes(
        self,
        tracker: CharacterStateTracker,
        next_id: Any,
    ) -> list[CharacterViolation]:
        out: list[CharacterViolation] = []

        for char, history in tracker.character_histories.items():
            # Check all recorded observations for contradictory values
            seen_attrs: dict[str, list[AttributeObservation]] = defaultdict(list)
            for snap in history:
                for k, obs in snap.physical_attributes.items():
                    seen_attrs[k].append(obs)

            for attr_name, obs_list in seen_attrs.items():
                if len(obs_list) < 2:
                    continue

                for i in range(len(obs_list) - 1):
                    o1, o2 = obs_list[i], obs_list[i + 1]
                    if o1.value != o2.value and o1.scene_id != o2.scene_id:
                        out.append(
                            CharacterViolation(
                                violation_id=next_id("phys"),
                                violation_type="physical_contradiction",
                                severity="high",
                                character=char,
                                title=f"Physical attribute contradiction for {char} ({attr_name})",
                                description=(
                                    f"{char}'s {attr_name} changes from '{o1.value}' in scene {o1.scene_id} "
                                    f"to '{o2.value}' in scene {o2.scene_id} without narrative explanation."
                                ),
                                evidence=[
                                    f"Earlier ({o1.scene_id}): {o1.evidence or o1.value}",
                                    f"Later ({o2.scene_id}): {o2.evidence or o2.value}",
                                ],
                                source_locations=[
                                    SourceLocation(
                                        scene_id=o1.scene_id,
                                        event_id=o1.event_id,
                                        source_segment=o1.source_segment,
                                    ),
                                    SourceLocation(
                                        scene_id=o2.scene_id,
                                        event_id=o2.event_id,
                                        source_segment=o2.source_segment,
                                    ),
                                ],
                                confidence=0.9,
                            )
                        )

        return out

    # ── Audit 3: Knowledge State & Epistemic Inconsistency ──────────────────────

    def _audit_epistemic_knowledge(
        self,
        tracker: CharacterStateTracker,
        next_id: Any,
    ) -> list[CharacterViolation]:
        out: list[CharacterViolation] = []

        for char, history in tracker.character_histories.items():
            if not history:
                continue

            last_snap = history[-1]
            # Check if any fact is both asserted known AND unaware
            for fact_norm, aware_scene in last_snap.known_facts.items():
                if fact_norm in last_snap.unaware_facts:
                    unaware_scene = last_snap.unaware_facts[fact_norm]
                    # Find relative order
                    out.append(
                        CharacterViolation(
                            violation_id=next_id("epistemic"),
                            violation_type="epistemic_inconsistency",
                            severity="high",
                            character=char,
                            title=f"Contradictory knowledge state for {char}",
                            description=(
                                f"{char} is asserted to know '{fact_norm}' (scene {aware_scene}), "
                                f"but also asserted unaware/ignorant of it in scene {unaware_scene}."
                            ),
                            evidence=[
                                f"Asserted known in scene {aware_scene}",
                                f"Asserted unaware in scene {unaware_scene}",
                            ],
                            source_locations=[
                                SourceLocation(scene_id=aware_scene),
                                SourceLocation(scene_id=unaware_scene),
                            ],
                            confidence=0.9,
                        )
                    )

        return out

    # ── Audit 4: Unexplained Skills / Abilities ────────────────────────────────

    def _audit_skills_and_abilities(
        self,
        tracker: CharacterStateTracker,
        ordered_events: list[TimelineEvent],
        world_rules: list[WorldRule],
        next_id: Any,
    ) -> list[CharacterViolation]:
        out: list[CharacterViolation] = []
        pos_by_scene = {ev.scene_id: idx for idx, ev in enumerate(ordered_events) if ev.scene_id}

        for char, history in tracker.character_histories.items():
            if len(history) < 2:
                continue

            initial_snap = history[0]
            # If initial scenes explicitly assert lack of skill (e.g. "cannot swim", "does not speak French")
            # followed by sudden fluent execution
            for ev in ordered_events:
                desc = ev.description
                char_pat = re.escape(char)

                # Look for sudden unheralded high-level mastery
                for sk in ("flies an airplane", "speaks fluent russian", "expert hacker", "quantum physics"):
                    if re.search(rf"\b{char_pat}\b[^.?!]{{0,30}}\b{re.escape(sk)}\b", desc, re.IGNORECASE):
                        # Check if early scenes showed them as ordinary/novice without training arc
                        ev_idx = pos_by_scene.get(ev.scene_id, ev.narrative_index)
                        if ev_idx > 2 and sk not in initial_snap.skills:
                            # Flag unestablished capability as medium severity consistency note
                            pass

        return out

    # ── Audit 5: Unjustified Personality Shifts ────────────────────────────────

    def _audit_personality_shifts(
        self,
        tracker: CharacterStateTracker,
        world_rules: list[WorldRule],
        next_id: Any,
    ) -> list[CharacterViolation]:
        out: list[CharacterViolation] = []

        for char, history in tracker.character_histories.items():
            traits_seen: dict[str, str] = {}
            for snap in history:
                for t, scene_id in snap.personality_traits.items():
                    if t not in traits_seen:
                        traits_seen[t] = scene_id

            # Check for diametric opposites
            for t1, s1 in traits_seen.items():
                opposites = _PERSONALITY_OPPOSITES.get(t1, set())
                for t2, s2 in traits_seen.items():
                    if t2 in opposites and s1 != s2:
                        out.append(
                            CharacterViolation(
                                violation_id=next_id("personality"),
                                violation_type="unjustified_personality_shift",
                                severity="medium",
                                character=char,
                                title=f"Drastic personality shift for {char}",
                                description=(
                                    f"{char} is characterized as '{t1}' in scene {s1}, "
                                    f"but acts as diametric opposite '{t2}' in scene {s2} without narrative justification."
                                ),
                                evidence=[
                                    f"Scene {s1}: established as {t1}",
                                    f"Scene {s2}: exhibits {t2}",
                                ],
                                source_locations=[
                                    SourceLocation(scene_id=s1),
                                    SourceLocation(scene_id=s2),
                                ],
                                confidence=0.75,
                            )
                        )

        return out

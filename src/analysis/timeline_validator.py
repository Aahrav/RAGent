"""Timeline Validator for TRACE (Issue #58).

Checks a narrative Timeline DAG (and optional DocumentExtraction facts/rules)
for temporal impossibilities:
  1. Travel time violations (e.g. London at 2pm and New York at 3pm)
  2. Age inconsistencies (e.g. character is 25 in 1990 and 30 in 2025)
  3. Sequence errors (Event B references outcome of Event A, but B happens before A, or causal cycles)
  4. Duration errors (e.g. a siege declared to last three days spanning weeks of events)

Every violation is flagged with severity, concrete evidence, and source locations.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.narrative.extractor import (
    DocumentExtraction,
    FactTriple,
    KnowledgeAssertion,
    WorldRule,
)
from src.narrative.timeline import TimelineConstructor, TimelineEvent
from src.utils.logger import get_logger

logger = get_logger(__name__)

Severity = Literal["critical", "high", "medium", "low"]
ViolationType = Literal[
    "travel_time",
    "age_inconsistency",
    "sequence_error",
    "duration_error",
    "causal_cycle",
]


# ── Pydantic v2 Output Schemas ─────────────────────────────────────────────────


class SourceLocation(BaseModel):
    """Pinpoints where in the narrative a violating event or fact occurs."""

    event_id: str | None = None
    scene_id: str | None = None
    source_segment: str | None = None
    estimated_time: str | None = None
    location: str | None = None


class TimelineViolation(BaseModel):
    """A single temporal impossibility detected by TimelineValidator."""

    violation_id: str = Field(..., min_length=1)
    violation_type: ViolationType
    severity: Severity
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    evidence: list[str] = Field(default_factory=list)
    source_locations: list[SourceLocation] = Field(default_factory=list)
    characters: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class TimelineValidationReport(BaseModel):
    """Complete validation report for a project's narrative timeline."""

    project_title: str = Field(default="Untitled")
    is_valid: bool = Field(default=True)
    total_events_checked: int = Field(default=0, ge=0)
    violations: list[TimelineViolation] = Field(default_factory=list)
    summary_by_severity: dict[str, int] = Field(default_factory=dict)
    summary_by_type: dict[str, int] = Field(default_factory=dict)


# ── Geographic Gazetteer & Time/Unit Constants ─────────────────────────────────

_CITY_COORDS: dict[str, tuple[float, float]] = {
    "london": (51.5074, -0.1278),
    "new york": (40.7128, -74.0060),
    "nyc": (40.7128, -74.0060),
    "manhattan": (40.7831, -73.9712),
    "brooklyn": (40.6782, -73.9442),
    "paris": (48.8566, 2.3522),
    "tokyo": (35.6762, 139.6503),
    "los angeles": (34.0522, -118.2437),
    "chicago": (41.8781, -87.6298),
    "washington": (38.9072, -77.0369),
    "miami": (25.7617, -80.1918),
    "boston": (42.3601, -71.0589),
    "san francisco": (37.7749, -122.4194),
    "las vegas": (36.1699, -115.1398),
    "seattle": (47.6062, -122.3321),
    "rome": (41.9028, 12.4964),
    "sicily": (37.5999, 14.0154),
    "palermo": (38.1157, 13.3615),
    "corleone": (37.8116, 13.3005),
    "milan": (45.4642, 9.1900),
    "berlin": (52.5200, 13.4050),
    "moscow": (55.7558, 37.6173),
    "madrid": (40.4168, -3.7038),
    "beijing": (39.9042, 116.4074),
    "shanghai": (31.2304, 121.4737),
    "hong kong": (22.3193, 114.1694),
    "sydney": (-33.8688, 151.2093),
    "cairo": (30.0444, 31.2357),
    "mumbai": (19.0760, 72.8777),
    "delhi": (28.6139, 77.2090),
    "toronto": (43.6532, -79.3832),
    "dublin": (53.3498, -6.2603),
    "edinburgh": (55.9533, -3.1883),
    "amsterdam": (52.3676, 4.9041),
    "vienna": (48.2082, 16.3738),
    "athens": (37.9838, 23.7275),
    "istanbul": (41.0082, 28.9784),
    "dubai": (25.2048, 55.2708),
    "singapore": (1.3521, 103.8198),
    "seoul": (37.5665, 126.9780),
}

_WORD_NUMBERS: dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "several": 3,
    "few": 3,
    "couple": 2,
}

_UNIT_MINUTES: dict[str, int] = {
    "minute": 1,
    "minutes": 1,
    "hour": 60,
    "hours": 60,
    "day": 1440,
    "days": 1440,
    "week": 10080,
    "weeks": 10080,
    "month": 43200,
    "months": 43200,
    "year": 525600,
    "years": 525600,
}

_MINUTES_PER_YEAR = 525600

# Regex helpers
_SLUG_PREFIX_RE = re.compile(r"^(?:INT\.?/EXT\.?|EXT\.?/INT\.?|INT\.?|EXT\.?)\s+", re.IGNORECASE)
_SLUG_SUFFIX_RE = re.compile(
    r"\s+-\s+(?:DAY|NIGHT|MORNING|EVENING|AFTERNOON|CONTINUOUS|LATER|SAME\s+TIME).*$",
    re.IGNORECASE,
)
_CLOCK_12H_RE = re.compile(r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(am|pm)\b", re.IGNORECASE)
_CLOCK_24H_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_YEAR_RE = re.compile(r"\b(1\d{3}|20\d{2})\b")

# Age extraction patterns
_AGE_IS_RE = re.compile(
    r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s+(?:is|was|turns|turned|aged)\s+(\d{1,3})\b(?:\s*(?:years?\s+old))?",
)
_AGE_PAREN_RE = re.compile(
    r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s*(?:\(|,\s*)(\d{1,3})(?:\)|,)",
)
_AGE_PREFIX_RE = re.compile(
    r"\b(\d{1,3})[- ]year[- ]old\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\b",
)

# Duration extraction patterns
_ARC_NOUNS = (
    "siege|battle|trip|journey|voyage|storm|war|wait|festival|trial|"
    "lockdown|quarantine|investigation|mission|vacation|holiday|campaign|truce|celebration"
)
_DURATION_LASTED_RE = re.compile(
    rf"\b(?:the\s+)?({_ARC_NOUNS})\b[^.?!]{{0,50}}?\b(?:last(?:ed|ing|s)?|ran|took|spanning)\s+"
    r"(?:only\s+|just\s+|about\s+|for\s+)?(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|several|few|couple)\s+"
    r"(minutes?|hours?|days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)
_DURATION_HYPHEN_RE = re.compile(
    rf"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)[-\s]+"
    rf"(minute|hour|day|week|month|year)[-\s]+({_ARC_NOUNS})\b",
    re.IGNORECASE,
)

# Sequence / outcome patterns
_TERMINAL_OUTCOME_RE = re.compile(
    r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s+(?:is\s+)?(killed|dies|died|murdered|assassinated|executed|destroyed|burned\s+down)\b",
)
_OUTCOME_REF_RE = re.compile(
    r"\b(?:after|following|mourns?|avenges?|avenging|because\s+of|in\s+the\s+aftermath\s+of|recovering\s+from)\s+"
    r"(?:the\s+)?([A-Za-z0-9_' -]{3,40})",
    re.IGNORECASE,
)
_STOPWORDS = {
    "the", "a", "an", "and", "or", "in", "on", "at", "to", "of", "for", "with",
    "is", "was", "are", "were", "by", "from", "that", "this", "it", "his", "her", "their",
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 points."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _normalize_location(loc: str | None) -> str:
    if not loc:
        return ""
    cleaned = _SLUG_PREFIX_RE.sub("", loc.strip())
    cleaned = _SLUG_SUFFIX_RE.sub("", cleaned).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def _parse_clock_minutes(text: str | None) -> int | None:
    """Extract time-of-day in minutes from midnight if an explicit clock time appears."""
    if not text:
        return None
    m12 = _CLOCK_12H_RE.search(text)
    if m12:
        hour = int(m12.group(1))
        minute = int(m12.group(2) or 0)
        ampm = m12.group(3).lower()
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        return hour * 60 + minute
    m24 = _CLOCK_24H_RE.search(text)
    if m24:
        return int(m24.group(1)) * 60 + int(m24.group(2))
    return None


def _parse_year(text: str | None) -> int | None:
    if not text:
        return None
    m = _YEAR_RE.search(text)
    return int(m.group(1)) if m else None


# Generic screenplay period markers — these are *not* specific timestamps.
# Pattern covers slugline time-of-day tokens, seasonal year labels, and
# production shorthand.  Any ``estimated_time`` matching this is treated as
# temporally indeterminate for the purposes of bilocation detection.
_GENERIC_PERIOD_RE = re.compile(
    r"""^\s*(
        day | night | nite | morning | afternoon | evening
        | dusk | dawn | twilight | sunrise | sunset
        | continuous | cont'?d | later | moments?\s+later
        | same\s+time | simultaneously
        | (?:early|mid|late)[- ](?:day|morning|evening|night)
        | (?:summer|winter|spring|fall|autumn)(?:\s+\d{4})?
        | \d{4}                     # bare year like "1945" or "2001"
        | t\+\d+                    # offset notation like T+30
        | day\s+\d+                 # "Day 1", "Day 10", etc.
    )\s*$""",
    re.IGNORECASE | re.VERBOSE,
)


def _is_generic_period(text: str | None) -> bool:
    """Return True if *text* is a broad screenplay time marker, not a clock time.

    Examples that return True:  "DAY", "NIGHT", "SUMMER 1945", "1945",
    "CONTINUOUS", "DAY 1", "T+30", "MORNING".
    Examples that return False: "2pm", "14:35", "3:00 AM".
    """
    if not text:
        return True  # absence of time info is also indeterminate
    return bool(_GENERIC_PERIOD_RE.match(text.strip()))


def _to_loc(ev: TimelineEvent) -> SourceLocation:
    return SourceLocation(
        event_id=ev.event_id,
        scene_id=ev.scene_id,
        source_segment=ev.source_segment,
        estimated_time=ev.estimated_time,
        location=ev.location,
    )


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


# ── Timeline Validator ─────────────────────────────────────────────────────────


class TimelineValidator:
    """Validates a narrative TimelineConstructor for temporal impossibilities."""

    def __init__(
        self,
        max_speed_kmh: float = 950.0,
        age_tolerance_years: int = 1,
        duration_tolerance_factor: float = 1.5,
        custom_coords: dict[str, tuple[float, float]] | None = None,
        custom_distances_km: dict[tuple[str, str], float] | None = None,
    ) -> None:
        self.max_speed_kmh = max_speed_kmh
        self.age_tolerance_years = age_tolerance_years
        self.duration_tolerance_factor = duration_tolerance_factor
        self.coords: dict[str, tuple[float, float]] = dict(_CITY_COORDS)
        if custom_coords:
            for k, v in custom_coords.items():
                self.coords[k.strip().lower()] = v
        self.custom_distances_km: dict[tuple[str, str], float] = {}
        if custom_distances_km:
            for (a, b), dist in custom_distances_km.items():
                na, nb = a.strip().lower(), b.strip().lower()
                self.custom_distances_km[(na, nb)] = dist
                self.custom_distances_km[(nb, na)] = dist

    def validate(
        self,
        timeline: TimelineConstructor,
        extraction: DocumentExtraction | None = None,
        facts: list[FactTriple] | None = None,
        knowledge: list[KnowledgeAssertion] | None = None,
        world_rules: list[WorldRule] | None = None,
    ) -> TimelineValidationReport:
        """Run all temporal validation checks and return a structured report."""
        ordered_events, cycles = timeline.topological_order()
        all_facts = list(facts or (extraction.all_triples if extraction else []))
        all_knowledge = list(knowledge or (extraction.all_knowledge_assertions if extraction else []))
        all_rules = list(world_rules or (extraction.all_world_rules if extraction else []))

        violations: list[TimelineViolation] = []
        counter = 0

        def _next_id(prefix: str) -> str:
            nonlocal counter
            counter += 1
            return f"{prefix}_{counter:03d}"

        violations.extend(self._check_causal_cycles(timeline, cycles, _next_id))
        violations.extend(self._check_travel_times(ordered_events, _next_id))
        violations.extend(self._check_age_inconsistencies(ordered_events, all_facts, _next_id))
        violations.extend(
            self._check_sequence_errors(timeline, ordered_events, all_facts, all_knowledge, _next_id)
        )
        violations.extend(self._check_duration_errors(ordered_events, all_facts, all_rules, _next_id))

        sev_counts: dict[str, int] = defaultdict(int)
        type_counts: dict[str, int] = defaultdict(int)
        for v in violations:
            sev_counts[v.severity] += 1
            type_counts[v.violation_type] += 1

        return TimelineValidationReport(
            project_title=timeline.title,
            is_valid=len(violations) == 0,
            total_events_checked=len(ordered_events),
            violations=violations,
            summary_by_severity=dict(sev_counts),
            summary_by_type=dict(type_counts),
        )

    # ── 1. Causal Cycles ───────────────────────────────────────────────────────

    def _check_causal_cycles(
        self,
        timeline: TimelineConstructor,
        cycles: list[list[str]],
        next_id: Any,
    ) -> list[TimelineViolation]:
        out: list[TimelineViolation] = []
        for cycle in cycles:
            locs = [_to_loc(timeline.events[eid]) for eid in cycle if eid in timeline.events]
            cycle_str = " -> ".join([*cycle, cycle[0]]) if cycle else ""
            out.append(
                TimelineViolation(
                    violation_id=next_id("cycle"),
                    violation_type="causal_cycle",
                    severity="critical",
                    title="Temporal causal cycle detected",
                    description=f"Events form a contradictory temporal loop: {cycle_str}.",
                    evidence=[f"Cycle path: {cycle_str}"],
                    source_locations=locs,
                    confidence=1.0,
                )
            )
        return out

    # ── 2. Travel Time Violations ──────────────────────────────────────────────

    def _resolve_distance_km(self, loc_a: str, loc_b: str) -> float | None:
        na, nb = _normalize_location(loc_a), _normalize_location(loc_b)
        if not na or not nb or na == nb:
            return 0.0
        if (na, nb) in self.custom_distances_km:
            return self.custom_distances_km[(na, nb)]

        coord_a = self._match_coord(na)
        coord_b = self._match_coord(nb)
        if coord_a and coord_b:
            return _haversine_km(coord_a[0], coord_a[1], coord_b[0], coord_b[1])
        return None

    def _match_coord(self, norm_loc: str) -> tuple[float, float] | None:
        if norm_loc in self.coords:
            return self.coords[norm_loc]
        for city, coords in self.coords.items():
            if re.search(rf"\b{re.escape(city)}\b", norm_loc):
                return coords
        return None

    def _time_delta_minutes(self, e1: TimelineEvent, e2: TimelineEvent) -> int | None:
        """Return the absolute time difference in minutes between two events.

        Returns ``None`` when the difference is *indeterminate* — i.e. the two
        events share the same ``estimated_offset_minutes`` baseline AND neither
        carries an explicit clock time (``2pm``, ``14:35``, …).  Callers MUST
        treat ``None`` as "we don't know" and must NOT interpret it as zero.
        """
        if e1.estimated_offset_minutes != e2.estimated_offset_minutes:
            return abs(e2.estimated_offset_minutes - e1.estimated_offset_minutes)
        c1 = _parse_clock_minutes(e1.estimated_time)
        c2 = _parse_clock_minutes(e2.estimated_time)
        if c1 is not None and c2 is not None:
            return abs(c2 - c1)
        # Offsets are equal AND at least one event lacks an explicit clock time.
        # We cannot determine whether these two events are truly simultaneous —
        # do not return 0 (that would falsely indicate exact simultaneity).
        return None

    def _check_travel_times(
        self,
        ordered_events: list[TimelineEvent],
        next_id: Any,
    ) -> list[TimelineViolation]:
        out: list[TimelineViolation] = []
        char_events: dict[str, list[TimelineEvent]] = defaultdict(list)

        for ev in ordered_events:
            if not ev.location:
                continue
            for ch in ev.characters:
                char_events[ch.strip()].append(ev)

        for character, evs in char_events.items():
            evs_sorted = sorted(
                evs,
                key=lambda e: (
                    e.estimated_offset_minutes,
                    _parse_clock_minutes(e.estimated_time) or 0,
                    e.narrative_index,
                ),
            )
            for i in range(len(evs_sorted) - 1):
                e1, e2 = evs_sorted[i], evs_sorted[i + 1]
                n1, n2 = _normalize_location(e1.location), _normalize_location(e2.location)
                if not n1 or not n2 or n1 == n2 or n1 in n2 or n2 in n1:
                    continue

                dist_km = self._resolve_distance_km(n1, n2)
                delta_mins = self._time_delta_minutes(e1, e2)

                # ── Guard: indeterminate timing ──────────────────────────────
                # ``delta_mins is None`` means we cannot tell whether the two
                # events are simultaneous — both share the same offset baseline
                # and neither has an explicit clock time.  Screenplay slugline
                # markers like "DAY", "SUMMER 1945", "CONTINUOUS", or bare years
                # all fall into this category.  We must NOT infer simultaneity
                # from the absence of clock data, so skip the pair entirely.
                if delta_mins is None:
                    continue

                # Secondary guard: even if offsets happen to differ by a small
                # amount, if both time labels are generic periods we still can't
                # make a meaningful travel-speed claim.
                if delta_mins == 0 and (
                    _is_generic_period(e1.estimated_time)
                    or _is_generic_period(e2.estimated_time)
                ):
                    continue

                if dist_km is not None:
                    if dist_km <= 5.0:
                        continue
                    if delta_mins == 0:
                        # Both events have *explicit* clock times that are
                        # identical — this is a genuine simultaneity violation.
                        out.append(
                            TimelineViolation(
                                violation_id=next_id("travel"),
                                violation_type="travel_time",
                                severity="critical",
                                title=f"Impossible simultaneous presence for {character}",
                                description=(
                                    f"{character} appears in {e1.location} and {e2.location} "
                                    f"({dist_km:.0f} km apart) at the exact same time."
                                ),
                                evidence=[
                                    f"{e1.event_id}: {character} in {e1.location} at {e1.estimated_time or e1.estimated_offset_minutes}",
                                    f"{e2.event_id}: {character} in {e2.location} at {e2.estimated_time or e2.estimated_offset_minutes}",
                                    f"Geodesic distance: {dist_km:.0f} km in 0 minutes.",
                                ],
                                source_locations=[_to_loc(e1), _to_loc(e2)],
                                characters=[character],
                            )
                        )
                        continue

                    req_speed = dist_km / (delta_mins / 60.0)
                    if req_speed > self.max_speed_kmh:
                        sev: Severity = "critical" if req_speed > 2.0 * self.max_speed_kmh else "high"
                        out.append(
                            TimelineViolation(
                                violation_id=next_id("travel"),
                                violation_type="travel_time",
                                severity=sev,
                                title=f"Impossible travel speed for {character}",
                                description=(
                                    f"{character} cannot travel from {e1.location} to {e2.location} "
                                    f"({dist_km:.0f} km) in {delta_mins} minutes "
                                    f"(requires {req_speed:.0f} km/h vs max {self.max_speed_kmh:.0f} km/h)."
                                ),
                                evidence=[
                                    f"{e1.event_id}: {e1.location} @ {e1.estimated_time or f'T+{e1.estimated_offset_minutes}m'}",
                                    f"{e2.event_id}: {e2.location} @ {e2.estimated_time or f'T+{e2.estimated_offset_minutes}m'}",
                                    f"Distance {dist_km:.0f} km / {delta_mins / 60.0:.2f} h = {req_speed:.0f} km/h.",
                                ],
                                source_locations=[_to_loc(e1), _to_loc(e2)],
                                characters=[character],
                            )
                        )
                elif delta_mins == 0 and e1.scene_id != e2.scene_id:
                    # Unknown locations and both events have *explicit* clock
                    # times that are identical — plausible bilocation report.
                    out.append(
                        TimelineViolation(
                            violation_id=next_id("travel"),
                            violation_type="travel_time",
                            severity="high",
                            title=f"Simultaneous bilocation for {character}",
                            description=(
                                f"{character} appears simultaneously in '{e1.location}' and '{e2.location}'."
                            ),
                            evidence=[
                                f"{e1.event_id} ({e1.location}) and {e2.event_id} ({e2.location}) "
                                f"share time {e1.estimated_time or e1.estimated_offset_minutes}."
                            ],
                            source_locations=[_to_loc(e1), _to_loc(e2)],
                            characters=[character],
                            confidence=0.8,
                        )
                    )

        return out

    # ── 3. Age Inconsistencies ─────────────────────────────────────────────────

    def _check_age_inconsistencies(
        self,
        ordered_events: list[TimelineEvent],
        facts: list[FactTriple],
        next_id: Any,
    ) -> list[TimelineViolation]:
        # Tuple: (char_display, age, year_or_none, offset_minutes, source_loc, raw_evidence)
        observations: dict[str, list[tuple[str, int, int | None, int | None, SourceLocation, str]]] = defaultdict(list)
        birth_years: dict[str, tuple[str, int, SourceLocation, str]] = {}

        scene_year: dict[str, int] = {}
        scene_offset: dict[str, int] = {}
        scene_loc: dict[str, SourceLocation] = {}

        for ev in ordered_events:
            yr = _parse_year(ev.estimated_time) or _parse_year(ev.description)
            if ev.scene_id:
                if yr is not None:
                    scene_year[ev.scene_id] = yr
                scene_offset[ev.scene_id] = ev.estimated_offset_minutes
                scene_loc[ev.scene_id] = _to_loc(ev)

            for pattern, swap in ((_AGE_IS_RE, False), (_AGE_PAREN_RE, False), (_AGE_PREFIX_RE, True)):
                for m in pattern.finditer(ev.description):
                    char = (m.group(2) if swap else m.group(1)).strip()
                    age = int(m.group(1) if swap else m.group(2))
                    if 0 <= age <= 130:
                        observations[char.lower()].append(
                            (char, age, yr, ev.estimated_offset_minutes, _to_loc(ev), m.group(0))
                        )

        for fact in facts:
            pred = fact.predicate.lower()
            subj_key = fact.subject.strip().lower()
            loc = scene_loc.get(
                fact.scene_id,
                SourceLocation(scene_id=fact.scene_id),
            )
            if pred in ("born_in", "birth_year"):
                byr = _parse_year(fact.object)
                if byr is not None:
                    birth_years[subj_key] = (fact.subject.strip(), byr, loc, f"{fact.subject} {fact.predicate} {fact.object}")
            elif pred in ("age", "age_is", "has_age", "aged"):
                m_age = re.search(r"\b(\d{1,3})\b", fact.object)
                if m_age:
                    age = int(m_age.group(1))
                    yr = _parse_year(fact.object) or scene_year.get(fact.scene_id)
                    off = scene_offset.get(fact.scene_id)
                    observations[subj_key].append(
                        (fact.subject.strip(), age, yr, off, loc, f"{fact.subject} {fact.predicate} {fact.object}")
                    )

        out: list[TimelineViolation] = []
        for char_key, obs_list in observations.items():
            # Check against known birth year
            if char_key in birth_years:
                b_name, byr, b_loc, b_ev = birth_years[char_key]
                for c_name, age, yr, _off, loc, raw in obs_list:
                    if yr is not None:
                        expected_age = yr - byr
                        diff = abs(expected_age - age)
                        if diff > self.age_tolerance_years:
                            out.append(
                                TimelineViolation(
                                    violation_id=next_id("age"),
                                    violation_type="age_inconsistency",
                                    severity="high" if diff >= 3 else "medium",
                                    title=f"Age inconsistency vs birth year for {c_name}",
                                    description=(
                                        f"{c_name} is stated as age {age} in {yr}, "
                                        f"but birth year {byr} implies age {expected_age} (off by {diff} years)."
                                    ),
                                    evidence=[b_ev, raw],
                                    source_locations=[b_loc, loc],
                                    characters=[c_name],
                                )
                            )

            # Pairwise checks across observations
            for i in range(len(obs_list)):
                for j in range(i + 1, len(obs_list)):
                    c1, age1, yr1, off1, loc1, raw1 = obs_list[i]
                    c2, age2, yr2, off2, loc2, raw2 = obs_list[j]

                    if yr1 is not None and yr2 is not None:
                        expected_diff = yr2 - yr1
                        actual_diff = age2 - age1
                        discrepancy = abs(expected_diff - actual_diff)
                        if discrepancy > self.age_tolerance_years:
                            out.append(
                                TimelineViolation(
                                    violation_id=next_id("age"),
                                    violation_type="age_inconsistency",
                                    severity="high" if discrepancy >= 3 else "medium",
                                    title=f"Age inconsistency for {c1}",
                                    description=(
                                        f"{c1} is {age1} in {yr1} and {age2} in {yr2}: "
                                        f"{expected_diff} years elapsed, but age changed by {actual_diff}."
                                    ),
                                    evidence=[
                                        f"{raw1} (year {yr1})",
                                        f"{raw2} (year {yr2})",
                                        f"Discrepancy: {discrepancy} years.",
                                    ],
                                    source_locations=[loc1, loc2],
                                    characters=[c1],
                                )
                            )
                    elif off1 is not None and off2 is not None:
                        elapsed_years = (off2 - off1) / _MINUTES_PER_YEAR
                        if abs(elapsed_years) >= 2.0:
                            actual_diff = age2 - age1
                            discrepancy = abs(elapsed_years - actual_diff)
                            if discrepancy > max(1.5, float(self.age_tolerance_years)):
                                out.append(
                                    TimelineViolation(
                                        violation_id=next_id("age"),
                                        violation_type="age_inconsistency",
                                        severity="high" if discrepancy >= 3 else "medium",
                                        title=f"Age inconsistency across timeline span for {c1}",
                                        description=(
                                            f"{c1} is {age1} then {age2} across ~{elapsed_years:.1f} years of timeline offset."
                                        ),
                                        evidence=[raw1, raw2, f"Elapsed timeline years: {elapsed_years:.1f}"],
                                        source_locations=[loc1, loc2],
                                        characters=[c1],
                                        confidence=0.85,
                                    )
                                )

        return out

    # ── 4. Sequence Errors ─────────────────────────────────────────────────────

    def _check_sequence_errors(
        self,
        timeline: TimelineConstructor,
        ordered_events: list[TimelineEvent],
        facts: list[FactTriple],
        knowledge: list[KnowledgeAssertion],
        next_id: Any,
    ) -> list[TimelineViolation]:
        out: list[TimelineViolation] = []
        pos_by_id = {ev.event_id: idx for idx, ev in enumerate(ordered_events)}

        # 4a. Explicit TimelineLink vs estimated_offset_minutes contradiction
        for link in timeline.links:
            src = timeline.events.get(link.source_event_id)
            tgt = timeline.events.get(link.target_event_id)
            if not src or not tgt:
                continue
            if link.relation == "before" and src.estimated_offset_minutes > tgt.estimated_offset_minutes:
                out.append(
                    TimelineViolation(
                        violation_id=next_id("seq"),
                        violation_type="sequence_error",
                        severity="high",
                        title="Temporal link contradicts event timestamps",
                        description=(
                            f"'{src.description}' is linked BEFORE '{tgt.description}', "
                            f"but occurs at a later offset ({src.estimated_offset_minutes}m > {tgt.estimated_offset_minutes}m)."
                        ),
                        evidence=[f"Link: {src.event_id} --before--> {tgt.event_id} (cue={link.cue})"],
                        source_locations=[_to_loc(src), _to_loc(tgt)],
                        characters=list({*src.characters, *tgt.characters}),
                    )
                )
            elif link.relation == "after" and src.estimated_offset_minutes < tgt.estimated_offset_minutes:
                out.append(
                    TimelineViolation(
                        violation_id=next_id("seq"),
                        violation_type="sequence_error",
                        severity="high",
                        title="Temporal link contradicts event timestamps",
                        description=(
                            f"'{src.description}' is linked AFTER '{tgt.description}', "
                            f"but occurs at an earlier offset ({src.estimated_offset_minutes}m < {tgt.estimated_offset_minutes}m)."
                        ),
                        evidence=[f"Link: {src.event_id} --after--> {tgt.event_id} (cue={link.cue})"],
                        source_locations=[_to_loc(src), _to_loc(tgt)],
                        characters=list({*src.characters, *tgt.characters}),
                    )
                )

        # 4b. FactTriple causal dependency (caused_by / result_of / references_outcome_of)
        for fact in facts:
            if fact.predicate.lower() in ("caused_by", "result_of", "references_outcome_of", "depends_on"):
                ev_b = self._find_event_by_ref(timeline, fact.subject)
                ev_a = self._find_event_by_ref(timeline, fact.object)
                if ev_a and ev_b and self._is_strictly_before(ev_b, ev_a, pos_by_id):
                    out.append(
                        TimelineViolation(
                            violation_id=next_id("seq"),
                            violation_type="sequence_error",
                            severity="critical",
                            title="Effect precedes its cause",
                            description=(
                                f"Event '{ev_b.description}' depends on '{ev_a.description}' "
                                f"({fact.predicate}), but happens earlier in the timeline."
                            ),
                            evidence=[f"Fact: {fact.subject} {fact.predicate} {fact.object}"],
                            source_locations=[_to_loc(ev_b), _to_loc(ev_a)],
                            characters=list({*ev_a.characters, *ev_b.characters}),
                        )
                    )

        # 4c. Event B references outcome of Event A, but B happens before A
        terminal_events: list[tuple[TimelineEvent, str, str]] = []
        for ev in ordered_events:
            m_term = _TERMINAL_OUTCOME_RE.search(ev.description)
            if m_term:
                terminal_events.append((ev, m_term.group(1).strip(), m_term.group(2).strip()))

        for ev_a, target_entity, outcome_verb in terminal_events:
            target_tokens = _content_tokens(target_entity)
            for ev_b in ordered_events:
                if ev_b.event_id == ev_a.event_id:
                    continue
                if not self._is_strictly_before(ev_b, ev_a, pos_by_id):
                    continue
                for m_ref in _OUTCOME_REF_RE.finditer(ev_b.description):
                    ref_phrase = m_ref.group(1)
                    ref_tokens = _content_tokens(ref_phrase)
                    if target_tokens & ref_tokens and (
                        {"death", "murder", "killing", "loss", "destruction", "fall", "demise", "dead"}
                        & ref_tokens
                        or outcome_verb.lower() in ref_phrase.lower()
                    ):
                        out.append(
                            TimelineViolation(
                                violation_id=next_id("seq"),
                                violation_type="sequence_error",
                                severity="critical",
                                title="Event references future outcome before it occurs",
                                description=(
                                    f"Event '{ev_b.description}' references the outcome of "
                                    f"'{ev_a.description}', but occurs before it."
                                ),
                                evidence=[
                                    f"Earlier event ({ev_b.event_id}): {ev_b.description}",
                                    f"Later cause ({ev_a.event_id}): {ev_a.description}",
                                ],
                                source_locations=[_to_loc(ev_b), _to_loc(ev_a)],
                                characters=list({*ev_a.characters, *ev_b.characters}),
                            )
                        )
                        break

        # 4d. Epistemic outcome leak: KnowledgeAssertion at an earlier scene references a later terminal event
        for ka in knowledge:
            if not ka.knows:
                continue
            ka_tokens = _content_tokens(ka.fact)
            ev_b_list = [ev for ev in ordered_events if ev.scene_id == ka.scene_id]
            if not ev_b_list:
                continue
            ev_b = ev_b_list[0]
            for ev_a, target_entity, _verb in terminal_events:
                if self._is_strictly_before(ev_b, ev_a, pos_by_id):
                    if _content_tokens(target_entity) <= ka_tokens and (
                        {"dead", "died", "killed", "murdered", "destroyed"} & ka_tokens
                    ):
                        out.append(
                            TimelineViolation(
                                violation_id=next_id("seq"),
                                violation_type="sequence_error",
                                severity="high",
                                title=f"{ka.character} knows outcome before event occurs",
                                description=(
                                    f"{ka.character} knows '{ka.fact}' in scene {ka.scene_id}, "
                                    f"before '{ev_a.description}' takes place."
                                ),
                                evidence=[
                                    f"Knowledge ({ka.scene_id}): {ka.character} knows '{ka.fact}'",
                                    f"Later event ({ev_a.event_id}): {ev_a.description}",
                                ],
                                source_locations=[_to_loc(ev_b), _to_loc(ev_a)],
                                characters=[ka.character],
                            )
                        )

        return out

    def _find_event_by_ref(self, timeline: TimelineConstructor, ref: str) -> TimelineEvent | None:
        if ref in timeline.events:
            return timeline.events[ref]
        for ev in timeline.events.values():
            if ev.scene_id == ref:
                return ev
        return None

    def _is_strictly_before(
        self,
        ev_b: TimelineEvent,
        ev_a: TimelineEvent,
        pos_by_id: dict[str, int],
    ) -> bool:
        if ev_b.estimated_offset_minutes != ev_a.estimated_offset_minutes:
            return ev_b.estimated_offset_minutes < ev_a.estimated_offset_minutes
        return pos_by_id.get(ev_b.event_id, 0) < pos_by_id.get(ev_a.event_id, 0)

    # ── 5. Duration Errors ─────────────────────────────────────────────────────

    def _check_duration_errors(
        self,
        ordered_events: list[TimelineEvent],
        facts: list[FactTriple],
        world_rules: list[WorldRule],
        next_id: Any,
    ) -> list[TimelineViolation]:
        out: list[TimelineViolation] = []
        # Tuple: (arc_noun, declared_minutes, raw_statement, source_loc)
        declarations: list[tuple[str, int, str, SourceLocation]] = []

        def _scan_text(text: str, loc: SourceLocation) -> None:
            for m in _DURATION_LASTED_RE.finditer(text):
                arc, qty_raw, unit_raw = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
                qty = int(qty_raw) if qty_raw.isdigit() else _WORD_NUMBERS.get(qty_raw, 1)
                mins = qty * _UNIT_MINUTES.get(unit_raw, 1440)
                declarations.append((arc, mins, m.group(0), loc))
            for m in _DURATION_HYPHEN_RE.finditer(text):
                qty_raw, unit_raw, arc = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
                qty = int(qty_raw) if qty_raw.isdigit() else _WORD_NUMBERS.get(qty_raw, 1)
                mins = qty * _UNIT_MINUTES.get(unit_raw, 1440)
                declarations.append((arc, mins, m.group(0), loc))

        for ev in ordered_events:
            _scan_text(ev.description, _to_loc(ev))
        for fact in facts:
            _scan_text(f"{fact.subject} {fact.predicate} {fact.object}", SourceLocation(scene_id=fact.scene_id))
        for rule in world_rules:
            _scan_text(rule.rule, SourceLocation(scene_id=rule.established_in))

        seen_arcs: set[tuple[str, int]] = set()
        for arc, declared_mins, raw_stmt, decl_loc in declarations:
            if (arc, declared_mins) in seen_arcs:
                continue
            seen_arcs.add((arc, declared_mins))

            arc_re = re.compile(rf"\b{re.escape(arc)}\b", re.IGNORECASE)
            matching = [
                ev
                for ev in ordered_events
                if arc_re.search(ev.description)
                or (ev.scene_id and arc_re.search(ev.scene_id))
            ]
            if len(matching) < 2:
                continue

            min_ev = min(matching, key=lambda e: e.estimated_offset_minutes)
            max_ev = max(matching, key=lambda e: e.estimated_offset_minutes)
            actual_span = max_ev.estimated_offset_minutes - min_ev.estimated_offset_minutes

            if actual_span > declared_mins * self.duration_tolerance_factor:
                ratio = actual_span / max(declared_mins, 1)
                sev: Severity = "high" if ratio >= 2.0 else "medium"
                out.append(
                    TimelineViolation(
                        violation_id=next_id("duration"),
                        violation_type="duration_error",
                        severity=sev,
                        title=f"Duration mismatch for '{arc}'",
                        description=(
                            f"The '{arc}' is stated to last {declared_mins / 1440:.1f} days "
                            f"({declared_mins} min), but matching narrative events span "
                            f"{actual_span / 1440:.1f} days ({actual_span} min)."
                        ),
                        evidence=[
                            f"Declared duration: '{raw_stmt}' ({declared_mins} min)",
                            f"Earliest '{arc}' event ({min_ev.event_id}): {min_ev.estimated_time or f'T+{min_ev.estimated_offset_minutes}m'}",
                            f"Latest '{arc}' event ({max_ev.event_id}): {max_ev.estimated_time or f'T+{max_ev.estimated_offset_minutes}m'}",
                        ],
                        source_locations=[decl_loc, _to_loc(min_ev), _to_loc(max_ev)],
                        characters=list({c for ev in matching for c in ev.characters}),
                    )
                )

        return out

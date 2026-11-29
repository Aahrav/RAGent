"""Run the full end-to-end TRACE pipeline on The Godfather screenplay."""

import json
import os
import sys
import time

from src.analysis.character_checker import CharacterConsistencyChecker
from src.analysis.report_generator import PlotHoleReportGenerator
from src.analysis.timeline_validator import TimelineValidator
from src.narrative.extractor import NarrativeExtractor
from src.narrative.graph import NarrativeKnowledgeGraph
from src.narrative.parsers import get_parser
from src.narrative.segmenter import NarrativeSegmenter
from src.narrative.timeline import TimelineConstructor


def main():
    pdf_path = "docs/the-godfather.pdf"
    if not os.path.exists(pdf_path):
        print(f"Error: {pdf_path} not found.")
        sys.exit(1)

    print("=" * 80)
    print("1. PARSING THE GODFATHER SCREENPLAY")
    print("=" * 80)
    t0 = time.time()
    parser = get_parser(pdf_path)
    doc = parser.parse_file(pdf_path)
    print(f"   Parsed {len(doc.scenes)} scenes, {len(doc.all_characters)} characters in {time.time() - t0:.2f}s.")
    print(f"   Top characters: {doc.all_characters[:10]}")

    print("\n" + "=" * 80)
    print("2. NARRATIVE-AWARE SEGMENTATION")
    print("=" * 80)
    t0 = time.time()
    segmenter = NarrativeSegmenter(max_chars=2000, overlap_elements=1)
    segments = segmenter.segment(doc)
    print(f"   Generated {len(segments)} narrative segments in {time.time() - t0:.2f}s.")

    print("\n" + "=" * 80)
    print("3. TWO-TIER EXTRACTION (SYSTEM 1 FAST PASS & SEMANTIC EXTRACTOR)")
    print("=" * 80)
    t0 = time.time()
    extractor = NarrativeExtractor(mode="system1")
    extraction = extractor.extract_document(doc, segments)
    print(f"   Extraction completed in {time.time() - t0:.2f}s:")
    print(f"   - Facts / Triples: {len(extraction.all_triples)}")
    print(f"   - Narrative Events: {len([e for s in extraction.segments for e in s.events])}")
    print(f"   - Epistemic Knowledge Assertions: {len(extraction.all_knowledge_assertions)}")
    print(f"   - Temporal Markers: {len(extraction.all_temporal_markers)}")
    print(f"   - World Rules: {len(extraction.all_world_rules)}")

    print("\n" + "=" * 80)
    print("4. KNOWLEDGE GRAPH RECONSTRUCTION")
    print("=" * 80)
    t0 = time.time()
    graph = NarrativeKnowledgeGraph.from_extraction(extraction)
    graph_conflicts = graph.find_conflicting_edges()
    print(f"   Graph built in {time.time() - t0:.2f}s:")
    print(f"   - Nodes: {graph.graph.number_of_nodes()}")
    print(f"   - Edges: {graph.graph.number_of_edges()}")
    print(f"   - Predicate Contradictions: {len(graph_conflicts)}")

    print("\n" + "=" * 80)
    print("5. TIMELINE CONSTRUCTOR (DAG & TOPOLOGICAL SORT)")
    print("=" * 80)
    t0 = time.time()
    timeline = TimelineConstructor.from_extraction(extraction)
    ordered_events, cycles = timeline.topological_order()
    print(f"   Timeline constructed in {time.time() - t0:.2f}s:")
    print(f"   - Events: {len(timeline.events)}")
    print(f"   - Temporal Links: {len(timeline.links)}")
    print(f"   - Is Valid DAG: {len(cycles) == 0}")
    print(f"   - Causal Cycles Detected: {len(cycles)}")

    print("\n" + "=" * 80)
    print("6. TIMELINE VALIDATOR (PHYSICAL & CAUSAL AUDIT)")
    print("=" * 80)
    t0 = time.time()
    timeline_validator = TimelineValidator()
    timeline_report = timeline_validator.validate(timeline, extraction=extraction)
    print(f"   Timeline validated in {time.time() - t0:.2f}s:")
    print(f"   - Total Events Checked: {timeline_report.total_events_checked}")
    print(f"   - Violations: {len(timeline_report.violations)}")
    print(f"   - By Severity: {timeline_report.summary_by_severity}")
    print(f"   - By Type: {timeline_report.summary_by_type}")

    print("\n" + "=" * 80)
    print("7. CHARACTER CONSISTENCY CHECKER (STATE TRACKING)")
    print("=" * 80)
    t0 = time.time()
    char_checker = CharacterConsistencyChecker()
    char_report = char_checker.check(timeline, extraction=extraction)
    print(f"   Character consistency audited in {time.time() - t0:.2f}s:")
    print(f"   - Characters Tracked: {len(char_report.characters_tracked)}")
    print(f"   - Violations: {len(char_report.violations)}")
    print(f"   - By Severity: {char_report.summary_by_severity}")
    print(f"   - By Type: {char_report.summary_by_type}")

    print("\n" + "=" * 80)
    print("8. UNIFIED PLOT HOLE REPORT GENERATION & EXPORT")
    print("=" * 80)
    t0 = time.time()
    report_gen = PlotHoleReportGenerator()
    report = report_gen.build_report(
        project_id="godfather-screenplay-trace",
        project_title="The Godfather",
        graph_conflicts=graph_conflicts,
        timeline_report=timeline_report,
        character_report=char_report,
    )
    print(f"   Generated report in {time.time() - t0:.2f}s:")
    print(f"   - Total Findings: {report.total_findings}")
    print(f"   - By Severity: {report.summary_by_severity}")
    print(f"   - By Category: {report.summary_by_category}")

    # Export to JSON
    json_path = "reports/godfather_trace_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report.model_dump(), f, indent=2, default=str)
    print(f"   Saved JSON report to {json_path}")

    # Export to CSV
    csv_path = "reports/godfather_trace_report.csv"
    csv_data = report_gen.to_csv(report)
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(csv_data)
    print(f"   Saved CSV report to {csv_path}")

    # Export to PDF
    pdf_path = "reports/godfather_trace_report.pdf"
    pdf_data = report_gen.to_pdf(report)
    with open(pdf_path, "wb") as f:
        f.write(pdf_data)
    print(f"   Saved PDF report to {pdf_path}")

    print("\n" + "=" * 80)
    print("TOP CONTINUITY FINDINGS PREVIEW")
    print("=" * 80)
    for idx, f in enumerate(report.findings[:10], start=1):
        print(f"\n{idx}. [{f.severity.upper()}] ({f.category} / {f.sub_type})")
        print(f"   Title: {f.title}")
        print(f"   Description: {f.description}")
        if f.primary_location:
            print(f"   Location: {f.primary_location}")
        if f.characters:
            print(f"   Characters: {', '.join(f.characters)}")
        for ev in f.evidence[:2]:
            print(f"   Evidence: {ev}")

    print("\n" + "=" * 80)
    print("TRACE PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()

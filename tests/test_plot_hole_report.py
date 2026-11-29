"""Tests for Plot Hole Report Generator (Issue #60)."""

from __future__ import annotations

import csv
import io
import uuid

from pypdf import PdfReader

from src.narrative.extractor import (
    DocumentExtraction,
    FactTriple,
    NarrativeEvent,
    SegmentExtraction,
    save_extraction,
)
from src.storage.db.models import Document, DocumentAccess


def _seed_project_with_all_categories(db_session) -> uuid.UUID:
    doc_id = uuid.uuid4()
    db_session.add(Document(id=doc_id, filename="noir_mystery.fountain", raw_text="..."))
    db_session.add(DocumentAccess(document_id=doc_id, allowed_role="public"))
    db_session.commit()

    extraction = DocumentExtraction(
        title="noir_mystery.fountain",
        segments=[
            SegmentExtraction(
                segment_id="scene_0001_seg_0",
                scene_id="scene_0001",
                events=[
                    NarrativeEvent(
                        description="In 1990, Viktor is 25 years old and killed in the alley.",
                        characters=["Viktor"],
                        location="London",
                        source_segment="scene_0001_seg_0",
                        scene_id="scene_0001",
                    )
                ],
                triples=[
                    FactTriple(
                        subject="Viktor",
                        predicate="eye_color",
                        object="blue",
                        scene_id="scene_0001",
                        source_segment="scene_0001_seg_0",
                        evidence="Viktor had piercing blue eyes.",
                    )
                ],
            ),
            SegmentExtraction(
                segment_id="scene_0002_seg_0",
                scene_id="scene_0002",
                events=[
                    NarrativeEvent(
                        description="In 2025, Viktor is 30 years old and drinks at the bar.",
                        characters=["Viktor"],
                        location="New York",
                        source_segment="scene_0002_seg_0",
                        scene_id="scene_0002",
                    )
                ],
                triples=[
                    FactTriple(
                        subject="Viktor",
                        predicate="eye_color",
                        object="brown",
                        scene_id="scene_0002",
                        source_segment="scene_0002_seg_0",
                        evidence="Viktor's brown eyes narrowed.",
                    )
                ],
            ),
        ],
    )
    save_extraction(doc_id, extraction, db=db_session)
    return doc_id


def _auth_headers(client) -> dict[str, str]:
    token = client.post(
        "/auth/token",
        data={"username": "public_user", "password": "password123"},
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_api_report_aggregates_filters_and_sorts(client, db_session) -> None:
    doc_id = _seed_project_with_all_categories(db_session)
    headers = _auth_headers(client)

    # 1. Full aggregated report
    resp = client.get(f"/api/projects/{doc_id}/report", headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_findings"] >= 3
    categories = {f["category"] for f in body["findings"]}
    assert {"contradiction", "timeline", "character"} <= categories

    # Verify each finding has required fields
    for f in body["findings"]:
        assert f["description"]
        assert f["severity"] in {"critical", "high", "medium", "low"}
        assert len(f["evidence"]) >= 1
        assert len(f["source_locations"]) >= 1

    # 2. Filter by category
    resp_char = client.get(f"/api/projects/{doc_id}/report?category=character", headers=headers)
    assert resp_char.status_code == 200
    assert all(f["category"] == "character" for f in resp_char.json()["findings"])

    # 3. Filter by severity — age inconsistency for Viktor produces a "high" finding
    #    (25 in 1990 → 30 in 2025 is a 35-year gap with only 5 years of age change → high)
    resp_high = client.get(f"/api/projects/{doc_id}/report?severity=high", headers=headers)
    assert resp_high.status_code == 200
    assert resp_high.json()["filtered_findings"] >= 1
    assert all(f["severity"] == "high" for f in resp_high.json()["findings"])

    # 4. Filter by location + sort by location asc
    resp_loc = client.get(
        f"/api/projects/{doc_id}/report?location=London&sort_by=location&sort_order=asc",
        headers=headers,
    )
    assert resp_loc.status_code == 200
    assert resp_loc.json()["filtered_findings"] >= 1


def test_api_triage_finding_statuses_and_exports(client, db_session) -> None:
    doc_id = _seed_project_with_all_categories(db_session)
    headers = _auth_headers(client)

    findings = client.get(f"/api/projects/{doc_id}/report", headers=headers).json()["findings"]
    assert len(findings) >= 3

    # Mark first 3 findings as valid, intentional, wont_fix
    statuses = [
        ("valid", "Confirmed continuity bug."),
        ("intentional", "Intentional unreliable narrator plot twist."),
        ("wont_fix", "Minor continuity detail, keeping as-is."),
    ]
    for finding, (new_status, note) in zip(findings[:3], statuses):
        patch_resp = client.patch(
            f"/api/projects/{doc_id}/report/findings/{finding['finding_id']}",
            json={"status": new_status, "note": note},
            headers=headers,
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["status"] == new_status
        assert patch_resp.json()["note"] == note

    # Verify status filter returns the intentional plot twist
    twist_resp = client.get(f"/api/projects/{doc_id}/report?status=intentional", headers=headers)
    assert twist_resp.status_code == 200
    twist_body = twist_resp.json()
    assert twist_body["filtered_findings"] == 1
    assert twist_body["findings"][0]["status"] == "intentional"
    assert "plot twist" in twist_body["findings"][0]["status_note"]

    # Verify CSV export
    csv_resp = client.get(f"/api/projects/{doc_id}/report?format=csv", headers=headers)
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    rows = list(csv.reader(io.StringIO(csv_resp.text)))
    assert rows[0][0] == "finding_id"
    assert len(rows) == len(findings) + 1

    # Verify PDF export is valid PDF readable by pypdf
    pdf_resp = client.get(f"/api/projects/{doc_id}/report?format=pdf", headers=headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-1.4")
    reader = PdfReader(io.BytesIO(pdf_resp.content))
    assert len(reader.pages) >= 1
    extracted_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "TRACE Plot Hole Report" in extracted_text

"""RAG, rules engine, LLM orchestration and the human-in-the-loop approval workflow."""
import json

import pytest

from app.llm import providers
from app.llm.orchestrator import StructuredOutputError, generate_structured, guardrail_check
from app.llm.providers import LLMProvider, MockProvider
from app.models import TaskType
from app.rag.parser import chunk_text
from tests.conftest import patient_by_last_name


def _whitfield(client, h):
    p = patient_by_last_name(client, h, "Whitfield")
    return client.get(f"/api/patients/{p['id']}", headers=h).json()


def _submit(client, h, task_type, patient, appt=True):
    body = {"task_type": task_type, "patient_id": patient["id"],
            "appointment_id": patient["appointments"][0]["id"] if appt else None}
    r = client.post("/api/ai/tasks", headers=h, json=body)
    assert r.status_code == 202, r.text
    return r.json()


# ---------- rules engine ----------
def test_bottlenecks_detect_missing_preauth_and_labs(client, login):
    findings = client.get("/api/rules/bottlenecks", headers=login("coord.rivera")).json()
    codes = {(f["code"], f.get("field")) for f in findings}
    assert ("MISSING_PREAUTH", "preauthorization") in codes
    assert ("INCOMPLETE_LABS", "lab:BMP") in codes and ("INCOMPLETE_LABS", "lab:INR") in codes
    assert ("MISSING_INSURANCE", "insurance") in codes  # Delgado has none
    assert all(f["department_id"] == 1 for f in findings)


def test_resolving_gap_clears_finding(client, login):
    h = login("coord.rivera")
    appt = _whitfield(client, h)["appointments"][0]
    client.patch(f"/api/appointments/{appt['id']}", headers=h, json={"preauth_status": "approved"})
    findings = client.get("/api/rules/bottlenecks", headers=h).json()
    assert not any(f["code"] == "MISSING_PREAUTH" and f["appointment_id"] == appt["id"] for f in findings)


def test_scan_queues_tasks_once(client, login):
    h = login("coord.rivera")
    first = client.post("/api/rules/scan", headers=h).json()
    assert first["tasks_created"]
    assert client.post("/api/rules/scan", headers=h).json()["tasks_created"] == []  # no duplicates


# ---------- RAG ----------
def test_documents_are_indexed_masked(client, login):
    h = login("coord.rivera")
    docs = client.get("/api/documents", headers=h).json()
    assert docs and all(d["status"] == "INDEXED" and d["phi_entities_found"] > 0 for d in docs)
    masked = client.get(f"/api/documents/{docs[-1]['id']}", headers=h).json()
    assert "Whitfield" not in masked["text"] and not masked["revealed"]
    revealed = client.get(f"/api/documents/{docs[-1]['id']}?reveal=true", headers=h).json()
    assert "Whitfield" in revealed["text"]


def test_upload_text_document(client, login):
    h = login("coord.rivera")
    p = patient_by_last_name(client, h, "Raman")
    files = {"file": ("note.txt", b"Patient: Priya Raman. Intake questionnaire outstanding. Call 555-444-1212.")}
    r = client.post("/api/documents", headers=h, files=files, data={"patient_id": p["id"], "doc_type": "clinical_note"})
    assert r.status_code == 202 and r.json()["status"] == "INDEXED"
    text = client.get(f"/api/documents/{r.json()['id']}", headers=h).json()["text"]
    assert "Priya" not in text and "555-444-1212" not in text


def test_upload_rejects_unsupported_type(client, login):
    h = login("coord.rivera")
    p = patient_by_last_name(client, h, "Raman")
    r = client.post("/api/documents", headers=h, files={"file": ("x.exe", b"MZ")}, data={"patient_id": p["id"]})
    assert r.status_code == 415


def test_chunker_respects_size():
    chunks = chunk_text("\n\n".join(["word " * 60] * 10), size=300, overlap=40)
    assert len(chunks) > 3 and all(len(c) <= 300 + 45 for c in chunks)


# ---------- AI tasks + HITL ----------
@pytest.mark.parametrize("task_type", ["summary", "missing_info", "admin_note"])
def test_task_lands_in_pending_review(client, login, task_type):
    h = login("coord.rivera")
    task = _submit(client, h, task_type, _whitfield(client, h))
    assert task["status"] == "PENDING_REVIEW"
    detail = client.get(f"/api/reviews/{task['id']}", headers=login("dr.patel")).json()
    assert detail["ai_output"] and detail["llm_provider"] == "mock"


def test_prompt_sent_to_llm_contains_no_phi(client, login, monkeypatch):
    captured = []

    class SpyProvider(MockProvider):
        def generate(self, request, feedback=None):
            captured.append(request.system + request.prompt + json.dumps(request.context))
            return super().generate(request, feedback)

    monkeypatch.setattr(providers, "get_provider", lambda name=None: SpyProvider())
    monkeypatch.setattr("app.workflows.get_provider", lambda name=None: SpyProvider())
    h = login("coord.rivera")
    patient = _whitfield(client, h)
    for t in ("summary", "missing_info", "admin_note"):
        _submit(client, h, t, patient)
    assert len(captured) == 3
    for sent in captured:
        for secret in ("Eleanor", "Whitfield", "MRN-100231", "1956", "201-3344", "Maple"):
            assert secret not in sent, secret


def test_reviewer_sees_reidentified_output_auditor_sees_masked(client, login):
    h = login("coord.rivera")
    task = _submit(client, h, "admin_note", _whitfield(client, h))
    clinician = client.get(f"/api/reviews/{task['id']}?reveal=true", headers=login("dr.patel")).json()
    auditor = client.get(f"/api/reviews/{task['id']}?reveal=true", headers=login("auditor")).json()
    assert "Eleanor Whitfield" in clinician["ai_output"]["body"] and clinician["revealed"]
    assert "[PATIENT_NAME]" in auditor["ai_output"]["body"] and not auditor["revealed"]


def test_separation_of_duties(client, login):
    h = login("coord.rivera")
    task = _submit(client, h, "summary", _whitfield(client, h))
    # coordinators cannot decide at all; the requester cannot approve their own task
    assert client.post(f"/api/reviews/{task['id']}/decision", headers=h, json={"action": "approve"}).status_code == 403
    dr = login("dr.patel")
    own = _submit(client, dr, "summary", _whitfield(client, dr))
    assert client.post(f"/api/reviews/{own['id']}/decision", headers=dr, json={"action": "approve"}).status_code == 403


def test_cross_department_reviewer_blocked(client, login):
    h = login("coord.rivera")
    task = _submit(client, h, "summary", _whitfield(client, h))
    r = client.post(f"/api/reviews/{task['id']}/decision", headers=login("dr.okafor"), json={"action": "approve"})
    assert r.status_code == 404


def test_approve_modify_reject_and_metrics(client, login):
    h, dr = login("coord.rivera"), login("dr.patel")
    patient = _whitfield(client, h)
    t1, t2, t3 = (_submit(client, h, "admin_note", patient) for _ in range(3))

    ok = client.post(f"/api/reviews/{t1['id']}/decision", headers=dr, json={"action": "approve"}).json()
    assert ok["status"] == "APPROVED" and not ok["was_modified"]

    edited = client.get(f"/api/reviews/{t2['id']}?reveal=true", headers=dr).json()["ai_output"]
    edited["subject"] = "URGENT: " + edited["subject"]
    mod = client.post(f"/api/reviews/{t2['id']}/decision", headers=dr,
                      json={"action": "modify", "modified_output": edited, "comment": "tone"}).json()
    assert mod["status"] == "APPROVED" and mod["was_modified"] and mod["edit_similarity"] < 1
    assert mod["final_output"]["subject"].startswith("URGENT")
    # stored copy is re-masked: reviewer typed real names, DB keeps placeholders
    auditor_view = client.get(f"/api/reviews/{t2['id']}", headers=login("auditor")).json()
    assert "Whitfield" not in json.dumps(auditor_view["final_output"])

    assert client.post(f"/api/reviews/{t3['id']}/decision", headers=dr, json={"action": "reject"}).status_code == 422
    rej = client.post(f"/api/reviews/{t3['id']}/decision", headers=dr, json={"action": "reject", "comment": "wrong"}).json()
    assert rej["status"] == "REJECTED"
    assert client.post(f"/api/reviews/{t3['id']}/decision", headers=dr, json={"action": "approve"}).status_code == 409

    m = client.get("/api/reviews/metrics", headers=login("auditor")).json()["admin_note"]
    assert (m["approved_unmodified"], m["modified"], m["rejected"]) == (1, 1, 1)


def test_modify_rejects_schema_violation(client, login):
    h = login("coord.rivera")
    task = _submit(client, h, "admin_note", _whitfield(client, h))
    r = client.post(f"/api/reviews/{task['id']}/decision", headers=login("dr.patel"),
                    json={"action": "modify", "modified_output": {"subject": "x"}})
    assert r.status_code == 422


def test_llm_failure_marks_task_failed(client, login, monkeypatch):
    class Broken(LLMProvider):
        name = "broken"

        def generate(self, request, feedback=None):
            raise RuntimeError("provider down")

    monkeypatch.setattr("app.workflows.get_provider", lambda name=None: Broken())
    h = login("coord.rivera")
    task = _submit(client, h, "summary", _whitfield(client, h))
    detail = client.get(f"/api/reviews/{task['id']}", headers=login("dr.patel")).json()
    assert detail["status"] == "FAILED" and "provider down" in detail["error"]


# ---------- orchestrator units ----------
def test_structured_output_retries_then_succeeds():
    calls = []

    class Flaky(LLMProvider):
        def generate(self, request, feedback=None):
            calls.append(feedback)
            if len(calls) == 1:
                return '{"subject": "missing fields"}'
            return json.dumps({"subject": "s", "body": "b", "recipient_role": "coordinator", "action_items": []})

    out, _ = generate_structured(Flaky(), TaskType.ADMIN_NOTE, {})
    assert out.subject == "s" and calls[0] is None and calls[1]  # validation error fed back


def test_structured_output_gives_up():
    class AlwaysBad(LLMProvider):
        def generate(self, request, feedback=None):
            return "not json"

    with pytest.raises(StructuredOutputError):
        generate_structured(AlwaysBad(), TaskType.SUMMARY, {})


def test_guardrails_flag_diagnostic_language_and_invented_placeholders():
    flags = guardrail_check({"body": "Findings suggest a diagnosis of heart failure for [PATIENT_SSN]."},
                            {"[PATIENT_NAME]"})
    assert any(f.startswith("diagnostic_language") for f in flags)
    assert any("unknown_placeholders" in f for f in flags)


def test_stale_embeddings_are_reindexed(client, db):
    from app.models import DocumentChunk
    from app.rag.store import reindex_stale_chunks

    chunk = db.query(DocumentChunk).first()
    chunk.embedding_model, chunk.embedding = "some-old-model", [0.0]
    db.commit()
    assert reindex_stale_chunks(db) == 1
    db.refresh(chunk)
    assert chunk.embedding_model == "hashing-512" and len(chunk.embedding) == 512
    assert reindex_stale_chunks(db) == 0


def test_reviewer_added_identifiers_are_masked_and_reidentifiable(client, login):
    h, dr = login("coord.rivera"), login("dr.patel")
    task = _submit(client, h, "admin_note", _whitfield(client, h))
    edited = client.get(f"/api/reviews/{task['id']}?reveal=true", headers=dr).json()["ai_output"]
    edited["body"] += "\nCall the daughter on 555-777-1234 to confirm transport."
    client.post(f"/api/reviews/{task['id']}/decision", headers=dr, json={"action": "modify", "modified_output": edited})

    masked = client.get(f"/api/reviews/{task['id']}", headers=login("auditor")).json()["final_output"]["body"]
    assert "555-777-1234" not in masked and f"[PHONE_R{task['id']}_1]" in masked
    revealed = client.get(f"/api/reviews/{task['id']}?reveal=true", headers=dr).json()["final_output"]["body"]
    assert "555-777-1234" in revealed and "Eleanor Whitfield" in revealed


def test_huggingface_provider_requests_schema_constrained_json():
    from types import SimpleNamespace

    from app.llm.providers import HuggingFaceProvider

    calls = []

    class FakeInferenceClient:
        def chat_completion(self, **kwargs):
            calls.append(kwargs)
            body = {"subject": "s", "body": "b", "recipient_role": "coordinator", "action_items": []}
            message = SimpleNamespace(content="```json\n" + json.dumps(body) + "\n```")
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    out, prompt = generate_structured(HuggingFaceProvider(client=FakeInferenceClient()), TaskType.ADMIN_NOTE, {})
    assert out.subject == "s" and "TASK:" in prompt
    fmt = calls[0]["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["schema"]["title"] == "AdminNoteDraft"
    assert calls[0]["messages"][0]["role"] == "system"


def test_huggingface_provider_builds_real_client_without_network(monkeypatch):
    from app.config import get_settings
    from app.llm.providers import HuggingFaceProvider

    monkeypatch.setattr(get_settings(), "hf_base_url", "http://tgi.internal:8080")
    provider = HuggingFaceProvider()
    assert not provider.is_external and type(provider.client).__name__ == "InferenceClient"

"""RAGAS-style quality metrics and their integration with the HITL workflow."""
import json

import pytest

from app.evaluation.ragas_metrics import (
    EvalSample, HeuristicJudge, LLMJudge, average_precision, evaluate_sample, extract_claims,
)
from app.llm.providers import LLMProvider
from app.models import TaskType
from tests.conftest import patient_by_last_name

CONTEXT = [
    "Pre-authorization for Cardiac catheterization has not been submitted.",
    "Required lab 'BMP' has no result on file.",
]
CHUNKS = ["Weather was pleasant and the cafeteria menu changed.",
          "Outstanding: BMP and INR must be drawn before the procedure."]


def _note(body: str) -> dict:
    return {"subject": "s", "body": body, "recipient_role": "coordinator", "action_items": []}


def test_faithfulness_penalises_unsupported_claims():
    grounded = _note("Pre-authorization for Cardiac catheterization has not been submitted.")
    hallucinated = _note("Pre-authorization for Cardiac catheterization has not been submitted.\n"
                         "The patient requires an urgent surgical valve replacement tomorrow morning.")
    j = HeuristicJudge()
    assert evaluate_sample(EvalSample(TaskType.ADMIN_NOTE, "q", grounded, CONTEXT, []), j).faithfulness == 1.0
    r = evaluate_sample(EvalSample(TaskType.ADMIN_NOTE, "q", hallucinated, CONTEXT, []), j)
    assert r.faithfulness == 0.5
    assert r.details["unsupported_claims"] == ["The patient requires an urgent surgical valve replacement tomorrow morning."]


def test_context_precision_rewards_relevant_chunks_ranked_first():
    answer = _note("BMP and INR must be drawn before the procedure.")
    bad_rank = evaluate_sample(EvalSample(TaskType.ADMIN_NOTE, "q", answer, CHUNKS, CHUNKS), HeuristicJudge())
    good_rank = evaluate_sample(EvalSample(TaskType.ADMIN_NOTE, "q", answer, CHUNKS, CHUNKS[::-1]), HeuristicJudge())
    assert good_rank.context_precision == 1.0 and bad_rank.context_precision == 0.5


def test_average_precision():
    assert average_precision([True, False, True]) == round((1 + 2 / 3) / 2, 4)
    assert average_precision([False, False]) == 0.0 and average_precision([]) is None


def test_reference_metrics_only_with_ground_truth():
    answer = _note("Pre-authorization for Cardiac catheterization has not been submitted.")
    no_ref = evaluate_sample(EvalSample(TaskType.ADMIN_NOTE, "q", answer, CONTEXT, []), HeuristicJudge())
    assert no_ref.context_recall is None and no_ref.answer_correctness is None
    same = evaluate_sample(EvalSample(TaskType.ADMIN_NOTE, "q", answer, CONTEXT, [], reference=answer), HeuristicJudge())
    assert same.answer_correctness == pytest.approx(1.0, abs=0.01) and same.context_recall == 1.0
    edited = _note("Pre-authorization for Cardiac catheterization has not been submitted.\n"
                   "Parking validation tickets are available at the front desk kiosk.")
    diff = evaluate_sample(EvalSample(TaskType.ADMIN_NOTE, "q", answer, CONTEXT, [], reference=edited), HeuristicJudge())
    assert diff.answer_correctness < same.answer_correctness and diff.context_recall == 0.5


def test_answer_relevancy_flags_off_topic_claims():
    answer = _note("Required lab BMP has no result on file.\nThe cafeteria introduced a new vegetarian menu today.")
    r = evaluate_sample(EvalSample(TaskType.ADMIN_NOTE, "Draft a note about outstanding items.", answer, CONTEXT, []),
                        HeuristicJudge())
    assert r.answer_relevancy == 0.5 and "cafeteria" in r.details["off_topic_claims"][0]


def test_claim_extraction_skips_headings_and_calls_to_action():
    claims = extract_claims(TaskType.ADMIN_NOTE, _note(
        "Regarding [PATIENT_NAME]'s visit.\n\nThe following items are outstanding:\n"
        "- Required lab 'BMP' has no result on file.\n\nPlease action the items above."))
    assert claims == ["Required lab 'BMP' has no result on file."]


def test_llm_judge_uses_structured_verdicts():
    prompts = []

    class FakeJudgeLLM(LLMProvider):
        name = "fake"

        def generate(self, request, feedback=None):
            prompts.append(request.prompt)
            n = request.prompt.split("ITEMS:\n", 1)[1].count("\n") + 1
            return json.dumps({"verdicts": [{"index": i, "supported": i == 0} for i in range(n)]})

    answer = _note("Pre-authorization for Cardiac catheterization has not been submitted.\n"
                   "Required lab 'BMP' has no result on file.")
    r = evaluate_sample(EvalSample(TaskType.ADMIN_NOTE, "q", answer, CONTEXT, CHUNKS), LLMJudge(FakeJudgeLLM()))
    assert r.faithfulness == 0.5 and r.details["judge"] == "llm:fake"
    assert r.context_precision == 1.0  # judge marks chunk 0 relevant
    assert len(prompts) == 3  # support, relevance, chunk relevance


# ---------- workflow integration ----------
def _task(client, h, task_type):
    p = patient_by_last_name(client, h, "Whitfield")
    appt = client.get(f"/api/patients/{p['id']}", headers=h).json()["appointments"][0]
    return client.post("/api/ai/tasks", headers=h, json={"task_type": task_type, "patient_id": p["id"],
                                                         "appointment_id": appt["id"]}).json()


def test_generation_and_review_evaluations_are_recorded(client, login):
    co, dr = login("coord.rivera"), login("dr.patel")
    task = _task(client, co, "admin_note")
    evals = client.get(f"/api/reviews/{task['id']}", headers=dr).json()["evaluations"]
    assert [e["stage"] for e in evals] == ["generation"]
    assert evals[0]["faithfulness"] == 1.0 and evals[0]["context_recall"] is None

    edited = client.get(f"/api/reviews/{task['id']}?reveal=true", headers=dr).json()["ai_output"]
    edited["body"] += "\nThe radiology suite relocated to the east wing basement last spring."
    client.post(f"/api/reviews/{task['id']}/decision", headers=dr, json={"action": "modify", "modified_output": edited})
    evals = client.get(f"/api/reviews/{task['id']}", headers=dr).json()["evaluations"]
    review = next(e for e in evals if e["stage"] == "review")
    assert review["context_recall"] < 1.0 and review["answer_correctness"] < 1.0
    assert "Whitfield" not in json.dumps(evals)  # evaluation details are de-identified


def test_summary_rerun_and_dataset(client, login):
    co, dr, au = login("coord.rivera"), login("dr.patel"), login("auditor")
    t = _task(client, co, "summary")
    client.post(f"/api/reviews/{t['id']}/decision", headers=dr, json={"action": "approve"})

    summary = {(r["task_type"], r["stage"]): r for r in client.get("/api/evaluations/summary", headers=au).json()}
    assert summary[("summary", "review")]["evaluated_tasks"] == 1
    assert summary[("summary", "review")]["answer_correctness"] == pytest.approx(1.0, abs=0.01)

    rerun = client.post("/api/evaluations/run", headers=au, json={"task_ids": [t["id"]]}).json()
    assert len(rerun) == 1 and rerun[0]["stage"] == "review"

    rows = [json.loads(line) for line in client.get("/api/evaluations/dataset", headers=au).text.splitlines()]
    assert len(rows) == 1 and set(rows[0]) >= {"question", "answer", "contexts", "ground_truth"}
    assert rows[0]["contexts"] and "Whitfield" not in json.dumps(rows)

    assert client.post("/api/evaluations/run", headers=co, json={}).status_code == 403

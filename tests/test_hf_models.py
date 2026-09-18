"""Tests against the real Hugging Face models. Opt-in (downloads ~0.9 GB on first run):

    python -m pytest -m hf
"""
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.hf
pytest.importorskip("sentence_transformers")
pytest.importorskip("transformers")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NER_MODEL = "obi/deid_roberta_i2b2"
NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"


@pytest.fixture(scope="module")
def ner(monkeypatch_module):
    from app import phi

    detector = phi.NERDetector(NER_MODEL)
    monkeypatch_module.setattr(phi, "get_ner_detector", lambda: detector)
    return detector


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_ner_masks_free_text_identifiers_patterns_miss(ner):
    from app.phi import PHIMasker

    text = ("Seen with her husband Roberto Alvarez, who drove her from Dayton. She was previously treated at "
            "Mercy General. History of hypertension; echocardiogram and BMP are pending.")
    masked = PHIMasker().mask(text)
    for identifier in ("Roberto", "Alvarez", "Dayton", "Mercy"):
        assert identifier not in masked, identifier
    for clinical in ("hypertension", "echocardiogram", "BMP", "pending"):
        assert clinical in masked, clinical


def test_ner_merges_subword_fragments_into_one_token(ner):
    from app.phi import PHIMasker

    masker = PHIMasker(namespace="T")
    masked = masker.mask("Please ask Gregory Hale to confirm.")
    assert "Gregory" not in masked and "Hale" not in masked
    assert "Gregory Hale" in masker.mapping.values()  # one entity, not two tokens


def test_ner_keeps_known_identifier_tokens_intact(ner):
    from app.phi import PHIMasker

    patient = SimpleNamespace(first_name="Eleanor", last_name="Whitfield", mrn="MRN-100231", dob="1956-03-14",
                              phone=None, email=None, address=None, insurance_member_id=None)
    masked = PHIMasker.for_patient(patient).mask("Eleanor Whitfield was reviewed by Dr. Anika Patel.")
    assert masked.startswith("[PATIENT_NAME]") and "Anika" not in masked and "Patel" not in masked


def test_sentence_transformer_retrieval_is_semantic():
    from app.rag.embeddings import HashingEmbedder, SentenceTransformerEmbedder, cosine

    query = "Has the insurer approved the prior authorization?"
    relevant = "Pre-authorization request is pending with the payer."
    distractor = "The cafeteria will close early on Friday for maintenance."
    st = SentenceTransformerEmbedder(EMBEDDING_MODEL)
    q, r, d = st.embed([query, relevant, distractor])
    assert len(q) == 384 and cosine(q, r) > cosine(q, d) + 0.2
    # The lexical hashing baseline cannot separate them: no content words are shared.
    hq, hr, hd = HashingEmbedder().embed([query, relevant, distractor])
    assert abs(cosine(hq, hr) - cosine(hq, hd)) < 0.2


def test_nli_judge_rejects_contradiction_that_lexical_overlap_accepts():
    from app.evaluation.ragas_metrics import HeuristicJudge, NLIJudge

    context = ["Pre-authorization for Cardiac catheterization has not been submitted.",
               "Required lab 'BMP' has no result on file."]
    claims = ["The BMP result is still missing.",
              "Pre-authorization for Cardiac catheterization has been approved.",
              "The patient requires urgent valve replacement surgery."]
    assert NLIJudge(NLI_MODEL).claim_support(claims, context) == [True, False, False]
    assert HeuristicJudge().claim_support(claims, context)[1] is True  # the weakness NLI fixes


def test_nli_judge_scores_full_sample():
    from app.evaluation.ragas_metrics import EvalSample, NLIJudge, evaluate_sample
    from app.models import TaskType

    answer = {"subject": "s", "recipient_role": "coordinator", "action_items": [],
              "body": "Required lab 'BMP' has no result on file.\nThe patient requires urgent valve replacement surgery."}
    chunks = ["Outstanding: BMP and INR must be drawn before the procedure.", "Parking is free on weekends."]
    result = evaluate_sample(EvalSample(TaskType.ADMIN_NOTE, "Draft a note about outstanding items.", answer,
                                        ["Required lab 'BMP' has no result on file."] + chunks, chunks),
                             NLIJudge(NLI_MODEL))
    assert result.faithfulness == 0.5 and result.details["judge"] == "nli:nli-deberta-v3-xsmall"
    assert result.details["unsupported_claims"] == ["The patient requires urgent valve replacement surgery."]


def test_nli_judge_supports_verbatim_claims_inside_long_chunks():
    """Regression: whole 800-char chunks as premises made verbatim sentences look unsupported."""
    from app.evaluation.ragas_metrics import NLIJudge

    chunk = ("Admitted on [DATE_D1_1] with chest discomfort; discharged [DATE_D1_2] in stable condition. "
             "Documented history includes hypertension and type 2 diabetes. Echocardiogram during admission was "
             "reported by the cardiology team. Home medications were reconciled by pharmacy prior to discharge. "
             "Follow-up: Cardiac catheterization scheduled. Pre-authorization request is pending with the payer. "
             "Outstanding: BMP and INR must be drawn before the procedure. Procedure consent form not yet signed.")
    claims = ["Documented history includes hypertension and type 2 diabetes.",
              "Pre-authorization request is pending with the payer.",
              "Procedure consent form not yet signed."]
    assert NLIJudge(NLI_MODEL).claim_support(claims, [chunk]) == [True, True, True]

from types import SimpleNamespace

from app.phi import PHIMasker, contains_known_phi, unmask

PATIENT = SimpleNamespace(first_name="Eleanor", last_name="Whitfield", mrn="MRN-100231", dob="1956-03-14",
                          phone="(555) 201-3344", email="e.whitfield@example.com", address="42 Maple Street",
                          insurance_member_id="BCX-883120")

TEXT = """Patient: Eleanor Whitfield  MRN: MRN-100231  DOB: 03/14/1956
Call (555) 201-3344 or e.whitfield@example.com. SSN 123-45-6789.
Whitfield, Eleanor was seen on 2026-08-02 by Dr. Gregory Hale. Daughter phone 555-201-9876.
Lives at 42 Maple Street, Springfield, IL 62704. Member BCX-883120."""


def test_known_identifiers_and_patterns_are_masked():
    masked = PHIMasker.for_patient(PATIENT).mask(TEXT)
    for secret in ["Eleanor", "Whitfield", "MRN-100231", "03/14/1956", "201-3344", "e.whitfield",
                   "123-45-6789", "2026-08-02", "Gregory", "201-9876", "42 Maple", "62704", "BCX-883120"]:
        assert secret not in masked, secret
    assert "[PATIENT_NAME]" in masked and "[SSN_1]" in masked
    assert contains_known_phi(masked, PATIENT) == []


def test_masking_preserves_non_phi_content():
    masked = PHIMasker().mask("CBC and BMP pending. Pre-authorization submitted.")
    assert masked == "CBC and BMP pending. Pre-authorization submitted."


def test_unmask_round_trip():
    masker = PHIMasker.for_patient(PATIENT)
    masked = masker.mask(TEXT)
    assert unmask({"a": [masked]}, masker.mapping) == {"a": [TEXT]}


def test_namespaced_tokens_do_not_collide():
    a = PHIMasker(namespace="D1").mask("call 555-111-2222")
    b = PHIMasker(namespace="D2").mask("call 555-333-4444")
    assert a == "call [PHONE_D1_1]" and b == "call [PHONE_D2_1]"


def test_leak_detector_finds_identifiers():
    assert set(contains_known_phi("Eleanor's MRN-100231", PATIENT)) == {"first_name", "mrn"}

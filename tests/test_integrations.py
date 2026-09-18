"""FHIR R4 and HL7 v2 connectors."""
import asyncio
import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from app.integrations.fhir import FHIRClient
from app.integrations.hl7 import HL7Message, parse_ts
from app.integrations.mllp import END, START, serve
from tests.conftest import patient_by_last_name

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
BUNDLE = json.loads((SAMPLES / "fhir_bundle_cardiology.json").read_text())


def hl7(name: str) -> str:
    return (SAMPLES / "hl7" / name).read_text()


def _future_bundle(days: int = 3) -> dict:
    b = copy.deepcopy(BUNDLE)
    start = (datetime.now(timezone.utc) + timedelta(days=days)).replace(microsecond=0)
    for e in b["entry"]:
        if e["resource"]["resourceType"] == "Appointment":
            e["resource"]["start"] = start.isoformat()
    return b


# ---------- FHIR ----------
def test_fhir_bundle_import_maps_all_resources(client, login):
    h = login("coord.rivera")
    report = client.post("/api/integrations/fhir/import", headers=h, json=_future_bundle()).json()
    assert report["patients_created"] == 1 and report["appointments_created"] == 1
    assert report["labs_completed"] == 1 and report["documents_ingested"] == 1 and report["errors"] == []

    p = patient_by_last_name(client, h, "Osei")
    assert (p["mrn"], p["dob"], p["insurance_provider"], p["insurance_member_id"]) == \
        ("MRN-400812", "1990-02-11", "Aetna", "AET-771234")
    appt = client.get(f"/api/patients/{p['id']}", headers=h).json()["appointments"][0]
    assert appt["appointment_type"] == "Echocardiogram"
    assert (appt["requires_preauth"], appt["preauth_status"]) == (True, "submitted")
    assert appt["required_labs"] == ["TSH", "CBC"] and appt["completed_labs"] == ["CBC"]
    assert appt["requires_referral"] and not appt["referral_received"]  # referral request still draft
    assert appt["required_forms"] == ["Echocardiogram consent"]

    # The imported document is PHI-masked and indexed like an upload.
    doc = client.get(f"/api/documents?patient_id={p['id']}", headers=h).json()[0]
    text = client.get(f"/api/documents/{doc['id']}", headers=h).json()["text"]
    assert doc["status"] == "INDEXED" and "Amara" not in text and "amara.osei" not in text

    # Rules engine immediately sees the imported gaps.
    codes = {f["code"] for f in client.get("/api/rules/bottlenecks", headers=h).json() if f["patient_id"] == p["id"]}
    assert {"INCOMPLETE_LABS", "MISSING_REFERRAL", "MISSING_FORM", "MISSING_PREAUTH"} <= codes


def test_fhir_import_is_idempotent(client, login):
    h = login("coord.rivera")
    client.post("/api/integrations/fhir/import", headers=h, json=_future_bundle())
    again = client.post("/api/integrations/fhir/import", headers=h, json=_future_bundle()).json()
    assert again["patients_created"] == 0 and again["patients_updated"] == 1
    assert again["appointments_created"] == 0 and again["appointments_updated"] == 1
    assert again["documents_ingested"] == 0 and any("already ingested" in s for s in again["skipped"])


def test_fhir_import_respects_department_scope(client, login):
    b = _future_bundle()
    b["entry"][0]["resource"]["managingOrganization"]["display"] = "Oncology"
    report = client.post("/api/integrations/fhir/import", headers=login("coord.rivera"), json=b).json()
    assert report["patients_created"] == 0 and any("outside" in s for s in report["skipped"])


def test_fhir_import_rejects_non_bundle(client, login):
    r = client.post("/api/integrations/fhir/import", headers=login("coord.rivera"), json={"resourceType": "Patient"})
    assert r.status_code == 422


def test_integration_requires_permission(client, login):
    assert client.post("/api/integrations/fhir/import", headers=login("dr.patel"), json=BUNDLE).status_code == 403
    assert client.post("/api/integrations/hl7", headers=login("auditor"), content="MSH|^~\\&|").status_code == 403


def test_fhir_export_round_trips(client, login):
    h = login("coord.rivera")
    p = patient_by_last_name(client, h, "Whitfield")
    bundle = client.get(f"/api/integrations/fhir/Patient/{p['id']}/$everything", headers=h).json()
    types = [e["resource"]["resourceType"] for e in bundle["entry"]]
    assert types.count("Patient") == 1 and "Coverage" in types and types.count("Appointment") == 2
    assert bundle["entry"][0]["resource"]["identifier"][0]["value"] == "MRN-100231"
    # Exported bundle re-imports as an update of the same patient.
    report = client.post("/api/integrations/fhir/import", headers=login("admin"), json=bundle).json()
    assert report["patients_created"] == 0 and report["patients_updated"] == 1 and report["errors"] == []


def test_fhir_client_fetches_patient_bundle_with_paging():
    b = _future_bundle()
    by_type: dict[str, list] = {}
    for e in b["entry"]:
        by_type.setdefault(e["resource"]["resourceType"], []).append(e["resource"])
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        rtype = request.url.path.strip("/").split("/")[-1]
        if request.url.params.get("page") == "2":  # second page of ServiceRequest
            return httpx.Response(200, json={"resourceType": "Bundle",
                                             "entry": [{"resource": r} for r in by_type["ServiceRequest"][1:]]})
        items = by_type.get(rtype, [])
        body = {"resourceType": "Bundle", "entry": [{"resource": r} for r in items]}
        if rtype == "ServiceRequest":
            body["entry"] = body["entry"][:1]
            body["link"] = [{"relation": "next", "url": "https://fhir.test/ServiceRequest?page=2"}]
        return httpx.Response(200, json=body)

    client = FHIRClient("https://fhir.test", token="t0ken", transport=httpx.MockTransport(handler))
    bundle = client.fetch_patient_bundle(mrn="MRN-400812")
    types = sorted(e["resource"]["resourceType"] for e in bundle["entry"])
    assert types.count("ServiceRequest") == 3 and "Appointment" in types and "DocumentReference" in types
    assert any("identifier=MRN-400812" in c for c in calls)


def test_fhir_sync_requires_configuration(client, login):
    r = client.post("/api/integrations/fhir/sync", headers=login("coord.rivera"), json={"mrn": "MRN-1"})
    assert r.status_code == 400


# ---------- HL7 v2 ----------
def test_hl7_parser_fields_components_and_escapes():
    msg = HL7Message("MSH|^~\\&|A|B|C|D|20260101||ADT^A08|CTRL1|P|2.5.1\rPID|1||X1^^^H^MR~Y2^^^H^SS||O\\T\\Brien^Pat")
    assert msg.message_type == ("ADT", "A08") and msg.control_id == "CTRL1"
    pid = msg.first("PID")
    assert msg.get(pid, 3, 1, 1) == "Y2" and msg.get(pid, 5, 1) == "O&Brien"
    assert parse_ts("20261001093000-0500") == datetime(2026, 10, 1, 14, 30, tzinfo=timezone.utc)


def _post_hl7(client, h, name):
    return client.post("/api/integrations/hl7", headers={**h, "Content-Type": "text/plain"}, content=hl7(name)).json()


def test_hl7_full_patient_journey(client, login):
    h = login("coord.rivera")
    r = _post_hl7(client, h, "01_adt_a04_register.hl7")
    assert r["ack_code"] == "AA" and "MSA|AA|MSG0001" in r["ack"]
    p = patient_by_last_name(client, h, "Herrera")
    assert (p["first_name"], p["dob"], p["phone"], p["email"]) == \
        ("Tomas", "1967-04-15", "(555) 443-0192", "t.herrera@example.com")
    assert (p["insurance_provider"], p["insurance_member_id"]) == ("BlueCross", "BCX-555100")

    assert _post_hl7(client, h, "02_siu_s12_book.hl7")["report"]["appointments_created"] == 1
    appt = client.get(f"/api/patients/{p['id']}", headers=h).json()["appointments"][0]
    assert appt["appointment_type"] == "Nuclear stress test" and appt["preauth_status"] == "missing"
    assert appt["required_labs"] == ["BMP", "Troponin"] and appt["requires_referral"]

    assert _post_hl7(client, h, "03_oru_r01_lab.hl7")["report"]["labs_completed"] == 1
    appt = client.get(f"/api/patients/{p['id']}", headers=h).json()["appointments"][0]
    assert appt["completed_labs"] == ["BMP"]

    doc = _post_hl7(client, h, "04_mdm_t02_document.hl7")
    assert doc["ack_code"] == "AA" and doc["report"]["documents_ingested"] == 1
    d = client.get(f"/api/documents?patient_id={p['id']}", headers=h).json()[0]
    text = client.get(f"/api/documents/{d['id']}", headers=h).json()["text"]
    assert "Troponin draw is still outstanding" in text and "Herrera" not in text and "443-0192" not in text

    assert _post_hl7(client, h, "05_siu_s15_cancel.hl7")["ack_code"] == "AA"
    appt = client.get(f"/api/patients/{p['id']}", headers=h).json()["appointments"][0]
    assert appt["status"] == "cancelled"


def test_hl7_errors_are_acknowledged_not_raised(client, login):
    h = login("coord.rivera")
    unknown_patient = _post_hl7(client, h, "03_oru_r01_lab.hl7")  # ORU before any ADT
    assert unknown_patient["ack_code"] == "AE" and "Unknown patient" in unknown_patient["error"]
    unsupported = client.post("/api/integrations/hl7", headers=h,
                              json={"message": "MSH|^~\\&|A|B|C|D|2026||QRY^Q01|C9|P|2.5.1"}).json()
    assert unsupported["ack_code"] == "AR"
    garbage = client.post("/api/integrations/hl7", headers=h, json={"message": "not an hl7 message"}).json()
    assert garbage["ack_code"] == "AR"


def test_hl7_raw_ack_and_cross_department_rejection(client, login):
    msg = hl7("01_adt_a04_register.hl7").replace("PV1|1|O|Cardiology", "PV1|1|O|Oncology")
    r = client.post("/api/integrations/hl7", content=msg,
                    headers={**login("coord.rivera"), "Content-Type": "text/plain",
                             "Accept": "x-application/hl7-v2+er7"})
    assert r.text.startswith("MSH|") and "MSA|AR|MSG0001" in r.text


def test_hl7_messages_are_audited_without_phi(client, login):
    _post_hl7(client, login("coord.rivera"), "01_adt_a04_register.hl7")
    rows = client.get("/api/audit?action=hl7_message", headers=login("auditor")).json()
    assert rows and rows[0]["details"]["message_type"] == "ADT^A04"
    assert "Herrera" not in json.dumps(rows) and "MRN-300501" not in json.dumps(rows)


def test_mllp_listener_round_trip(db):
    async def scenario():
        server = await serve("127.0.0.1", 0, "admin")
        port = server.sockets[0].getsockname()[1]
        async with server:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            # two framed messages in one write, to exercise buffering
            writer.write(START + hl7("01_adt_a04_register.hl7").encode() + END +
                         START + hl7("02_siu_s12_book.hl7").encode() + END)
            await writer.drain()
            acks = [await reader.readuntil(END), await reader.readuntil(END)]
            writer.close()
            return [a.decode() for a in acks]

    acks = asyncio.run(scenario())
    assert "MSA|AA|MSG0001" in acks[0] and "MSA|AA|MSG0002" in acks[1]
    assert acks[0].startswith("\x0bMSH|")

"""FHIR R4 connector.

Inbound  - `FHIRImporter.import_bundle` maps a Bundle (from a file, a subscription webhook,
           or `FHIRClient.fetch_patient_bundle` against a live server) into local records.
Outbound - `export_patient_bundle` renders a patient + appointments as a FHIR `collection` Bundle.

Resource mapping
  Patient            -> Patient (MRN from identifier.system == FHIR_MRN_SYSTEM, else type code "MR")
  Coverage           -> Patient.insurance_provider / insurance_member_id
  Appointment        -> Appointment; basedOn ServiceRequests supply required labs & referral
  ServiceRequest     -> category "laboratory" = required lab; category/code "referral" = referral
  DiagnosticReport   -> final/amended/corrected result marks its lab complete
  DocumentReference  -> Document (inline base64 attachment, or fetched Binary), then PHI-masked & indexed
Pre-authorization is not a core Appointment element; it is read from the extension PREAUTH_EXT.
"""
import base64
from datetime import datetime, timezone

import httpx
from sqlalchemy.orm import Session

from app.config import get_settings
from app.integrations.common import (
    ImportReport, IntegrationError, OutOfScope, ingest_external_document, mark_lab_completed,
    resolve_department, upsert_appointment, upsert_patient,
)
from app.models import Patient, User
from app.rag.parser import UnsupportedDocument, extract_text

PREAUTH_EXT = "http://clinops.local/fhir/StructureDefinition/preauth-status"
REQUIRED_FORMS_EXT = "http://clinops.local/fhir/StructureDefinition/required-form"
LAB_CATEGORY_CODES = {"108252007", "laboratory"}  # SNOMED "Laboratory procedure", HL7 observation-category
REFERRAL_CODES = {"3457005", "referral"}  # SNOMED "Patient referral"
APPT_STATUS = {"proposed": "scheduled", "pending": "scheduled", "booked": "scheduled", "arrived": "scheduled",
               "checked-in": "scheduled", "waitlist": "scheduled", "fulfilled": "completed",
               "cancelled": "cancelled", "noshow": "no_show", "entered-in-error": "cancelled"}
FINAL_REPORT_STATUS = {"final", "amended", "corrected", "appended"}


# ---------- small FHIR helpers ----------
def _text(concept: dict | None) -> str | None:
    if not concept:
        return None
    if concept.get("text"):
        return concept["text"]
    for coding in concept.get("coding", []):
        if coding.get("display") or coding.get("code"):
            return coding.get("display") or coding.get("code")
    return None


def _codes(concepts: list[dict] | dict | None) -> set[str]:
    if isinstance(concepts, dict):
        concepts = [concepts]
    out = set()
    for c in concepts or []:
        out |= {str(x.get("code", "")).lower() for x in c.get("coding", [])}
        if c.get("text"):
            out.add(c["text"].lower())
    return out


def _ref_key(reference: str | None) -> str | None:
    """Normalise 'http://server/fhir/Patient/1', 'Patient/1/_history/2' or 'urn:uuid:x' to a lookup key."""
    if not reference:
        return None
    if reference.startswith("urn:"):
        return reference
    parts = reference.split("/_history")[0].rstrip("/").split("/")
    return "/".join(parts[-2:]) if len(parts) >= 2 else reference


def _parse_instant(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _mrn(patient: dict) -> str | None:
    system = get_settings().fhir_mrn_system
    identifiers = patient.get("identifier", [])
    for ident in identifiers:
        if system and ident.get("system") == system:
            return ident.get("value")
    for ident in identifiers:
        if "mr" in _codes(ident.get("type")):
            return ident.get("value")
    return identifiers[0].get("value") if identifiers and not system else None


def _telecom(patient: dict, system: str) -> str | None:
    return next((t.get("value") for t in patient.get("telecom", []) if t.get("system") == system), None)


# ---------- inbound ----------
class FHIRImporter:
    def __init__(self, db: Session, user: User, client: "FHIRClient | None" = None) -> None:
        self.db, self.user, self.client = db, user, client
        self.report = ImportReport()
        self._resources: dict[str, dict] = {}
        self._patients: dict[str, Patient] = {}  # FHIR key -> local patient

    def import_bundle(self, bundle: dict) -> ImportReport:
        if bundle.get("resourceType") != "Bundle":
            raise IntegrationError("Expected a FHIR Bundle")
        by_type: dict[str, list[dict]] = {}
        for entry in bundle.get("entry", []):
            res = entry.get("resource") or {}
            rtype, rid = res.get("resourceType"), res.get("id")
            if not rtype:
                continue
            if entry.get("fullUrl"):
                self._resources[_ref_key(entry["fullUrl"])] = res
            if rid:
                self._resources[f"{rtype}/{rid}"] = res
            by_type.setdefault(rtype, []).append(res)

        handlers = [("Patient", self._patient), ("Coverage", self._coverage), ("Appointment", self._appointment),
                    ("DiagnosticReport", self._diagnostic_report), ("DocumentReference", self._document)]
        for rtype, handler in handlers:
            for res in by_type.get(rtype, []):
                label = f"{rtype}/{res.get('id', '?')}"
                try:
                    handler(res)
                except OutOfScope as exc:
                    self.db.rollback()
                    self.report.skipped.append(f"{label}: {exc}")
                except (IntegrationError, ValueError, KeyError) as exc:
                    self.db.rollback()
                    self.report.errors.append(f"{label}: {exc}")
        self.db.commit()
        return self.report

    def _patient_for(self, reference: str | None) -> Patient:
        key = _ref_key(reference)
        if key in self._patients:
            return self._patients[key]
        res = self._resources.get(key)
        if res and res.get("resourceType") == "Patient":
            return self._patient(res)
        raise IntegrationError(f"Referenced patient {reference} is not in the bundle")

    def _patient(self, res: dict) -> Patient:
        key = f"Patient/{res.get('id')}"
        if key in self._patients:
            return self._patients[key]
        names = res.get("name") or [{}]
        name = next((n for n in names if n.get("use") == "official"), names[0])
        address = (res.get("address") or [{}])[0]
        org = (res.get("managingOrganization") or {}).get("display")
        patient = upsert_patient(
            self.db, self.user, self.report, mrn=_mrn(res), source="fhir", external_id=key, department_hint=org,
            first_name=(name.get("given") or [None])[0], last_name=name.get("family"), dob=res.get("birthDate"),
            phone=_telecom(res, "phone"), email=_telecom(res, "email"),
            address=", ".join(address.get("line", [])) or None,
        )
        self.db.commit()
        self._patients[key] = patient
        return patient

    def _coverage(self, res: dict) -> None:
        if res.get("status") not in (None, "active"):
            self.report.skipped.append(f"Coverage/{res.get('id')}: status {res.get('status')}")
            return
        patient = self._patient_for((res.get("beneficiary") or {}).get("reference"))
        payor = next((p.get("display") for p in res.get("payor", []) if p.get("display")), None)
        member = res.get("subscriberId") or next((i.get("value") for i in res.get("identifier", [])), None)
        if payor:
            patient.insurance_provider = payor
        if member:
            patient.insurance_member_id = member
        self.db.commit()

    def _service_requests(self, refs: list[dict]) -> tuple[list[str], bool, bool]:
        labs, requires_referral, referral_received = [], False, False
        for ref in refs:
            sr = self._resources.get(_ref_key(ref.get("reference")))
            if not sr or sr.get("resourceType") != "ServiceRequest":
                continue
            codes = _codes(sr.get("category")) | _codes(sr.get("code"))
            if codes & LAB_CATEGORY_CODES:
                labs.append(_text(sr.get("code")) or "Unnamed lab")
            elif codes & REFERRAL_CODES:
                requires_referral = True
                referral_received = referral_received or sr.get("status") in ("active", "completed")
        return labs, requires_referral, referral_received

    def _appointment(self, res: dict) -> None:
        actor = next((p["actor"]["reference"] for p in res.get("participant", [])
                      if "Patient/" in (p.get("actor") or {}).get("reference", "")
                      or (p.get("actor") or {}).get("reference", "").startswith("urn:")), None)
        patient = self._patient_for(actor)
        if not res.get("start"):
            raise IntegrationError("Appointment has no start time")
        specialty = _text((res.get("specialty") or [None])[0])
        dept = resolve_department(self.db, self.user, specialty, fallback_id=patient.department_id)
        labs, requires_referral, referral_received = self._service_requests(res.get("basedOn", []))
        preauth = next((e.get("valueCode") for e in res.get("extension", []) if e.get("url") == PREAUTH_EXT), None)
        forms = [e.get("valueString") for e in res.get("extension", []) if e.get("url") == REQUIRED_FORMS_EXT]
        kind = (_text((res.get("serviceType") or [None])[0]) or _text(res.get("appointmentType"))
                or res.get("description") or "Appointment")
        upsert_appointment(
            self.db, self.report, patient, source="fhir", external_id=f"Appointment/{res.get('id')}",
            department_id=dept.id, scheduled_at=_parse_instant(res["start"]), appointment_type=kind[:128],
            status=APPT_STATUS.get(res.get("status"), "scheduled"),
            requires_preauth=bool(preauth) if preauth else None,
            preauth_status=preauth if preauth else None,
            requires_referral=requires_referral or None, referral_received=referral_received or None,
            required_labs=labs or None, required_forms=[f for f in forms if f] or None,
        )
        self.db.commit()

    def _diagnostic_report(self, res: dict) -> None:
        if res.get("status") not in FINAL_REPORT_STATUS:
            self.report.skipped.append(f"DiagnosticReport/{res.get('id')}: status {res.get('status')}")
            return
        patient = self._patient_for((res.get("subject") or {}).get("reference"))
        names = []
        for ref in res.get("basedOn", []):
            sr = self._resources.get(_ref_key(ref.get("reference")))
            if sr and _text(sr.get("code")):
                names.append(_text(sr["code"]))
        if not names and _text(res.get("code")):
            names.append(_text(res["code"]))
        for name in names:
            mark_lab_completed(self.db, self.report, patient, name)
        self.db.commit()

    def _document(self, res: dict) -> None:
        if res.get("status") not in (None, "current"):
            self.report.skipped.append(f"DocumentReference/{res.get('id')}: status {res.get('status')}")
            return
        patient = self._patient_for((res.get("subject") or {}).get("reference"))
        attachment = ((res.get("content") or [{}])[0]).get("attachment", {})
        content_type = attachment.get("contentType", "text/plain")
        if attachment.get("data"):
            data = base64.b64decode(attachment["data"])
        elif attachment.get("url") and self.client:
            data = self.client.binary(attachment["url"])
        else:
            raise IntegrationError("DocumentReference has no inline data and no fetchable url")
        filename = attachment.get("title") or f"DocumentReference-{res.get('id')}"
        if "pdf" in content_type and not filename.lower().endswith(".pdf"):
            filename += ".pdf"
        elif "pdf" not in content_type and not filename.lower().endswith((".txt", ".md")):
            filename += ".txt"
        try:
            text = extract_text(filename, data)
        except UnsupportedDocument as exc:
            raise IntegrationError(str(exc)) from exc
        ingest_external_document(self.db, self.user, self.report, patient, source="fhir",
                                 external_id=f"DocumentReference/{res.get('id')}", filename=filename,
                                 doc_type=_text(res.get("type")) or "clinical_note", text=text)


# ---------- live server client ----------
class FHIRClient:
    """Minimal FHIR REST client (search with paging, read, Binary fetch)."""

    def __init__(self, base_url: str, token: str | None = None, transport: httpx.BaseTransport | None = None,
                 max_pages: int = 10) -> None:
        headers = {"Accept": "application/fhir+json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(base_url=self.base_url, headers=headers, timeout=30, transport=transport)
        self.max_pages = max_pages

    def read(self, reference: str) -> dict:
        r = self.http.get(f"/{_ref_key(reference)}")
        r.raise_for_status()
        return r.json()

    def search(self, resource_type: str, **params) -> list[dict]:
        resources, url, page = [], f"/{resource_type}", 0
        query: dict | None = params
        while url and page < self.max_pages:
            r = self.http.get(url, params=query)
            r.raise_for_status()
            bundle = r.json()
            resources += [e["resource"] for e in bundle.get("entry", []) if "resource" in e]
            url = next((link["url"] for link in bundle.get("link", []) if link.get("relation") == "next"), None)
            query, page = None, page + 1
        return resources

    def binary(self, url: str) -> bytes:
        r = self.http.get(url if url.startswith("http") else f"/{url.lstrip('/')}",
                          headers={"Accept": "application/octet-stream"})
        r.raise_for_status()
        if "json" in r.headers.get("content-type", ""):
            return base64.b64decode(r.json().get("data", ""))  # Binary resource as JSON
        return r.content

    def fetch_patient_bundle(self, mrn: str | None = None, fhir_patient_id: str | None = None) -> dict:
        """Gather everything the coordinator needs about one patient into a single collection Bundle."""
        if fhir_patient_id:
            patients = [self.read(f"Patient/{fhir_patient_id}")]
        elif mrn:
            system = get_settings().fhir_mrn_system
            patients = self.search("Patient", identifier=f"{system}|{mrn}" if system else mrn)
        else:
            raise IntegrationError("Provide an MRN or a FHIR patient id")
        if not patients:
            raise IntegrationError("No matching patient on the FHIR server")

        resources = list(patients)
        for p in patients:
            ref = f"Patient/{p['id']}"
            resources += self.search("Coverage", beneficiary=ref)
            appts = self.search("Appointment", patient=ref, date=f"ge{datetime.now(timezone.utc):%Y-%m-%d}")
            resources += appts
            resources += self.search("ServiceRequest", subject=ref)
            resources += self.search("DiagnosticReport", subject=ref)
            resources += self.search("DocumentReference", subject=ref)
        return {"resourceType": "Bundle", "type": "collection",
                "entry": [{"fullUrl": f"{self.base_url}/{r['resourceType']}/{r['id']}", "resource": r}
                          for r in resources]}


# ---------- outbound ----------
def export_patient_bundle(patient: Patient) -> dict:
    pid = f"clinops-{patient.id}"
    p = {
        "resourceType": "Patient", "id": pid,
        "identifier": [{"type": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/v2-0203",
                                             "code": "MR"}]}, "value": patient.mrn}],
        "name": [{"use": "official", "family": patient.last_name, "given": [patient.first_name]}],
        "birthDate": patient.dob,
        "telecom": [t for t in ({"system": "phone", "value": patient.phone} if patient.phone else None,
                                {"system": "email", "value": patient.email} if patient.email else None) if t],
        "managingOrganization": {"display": patient.department.name},
    }
    if patient.address:
        p["address"] = [{"line": [patient.address]}]
    entries = [p]
    if patient.insurance_provider:
        entries.append({"resourceType": "Coverage", "id": f"{pid}-coverage", "status": "active",
                        "beneficiary": {"reference": f"Patient/{pid}"},
                        "payor": [{"display": patient.insurance_provider}],
                        "subscriberId": patient.insurance_member_id})
    reverse_status = {"scheduled": "booked", "completed": "fulfilled", "cancelled": "cancelled", "no_show": "noshow"}
    for a in patient.appointments:
        appt = {
            "resourceType": "Appointment", "id": f"clinops-appt-{a.id}",
            "status": reverse_status.get(a.status, "booked"),
            "serviceType": [{"text": a.appointment_type}],
            "start": (a.scheduled_at if a.scheduled_at.tzinfo else a.scheduled_at.replace(tzinfo=timezone.utc))
            .isoformat(),
            "participant": [{"actor": {"reference": f"Patient/{pid}"}, "status": "accepted"}],
        }
        if a.requires_preauth:
            appt["extension"] = [{"url": PREAUTH_EXT, "valueCode": a.preauth_status}]
        entries.append(appt)
    return {"resourceType": "Bundle", "type": "collection", "timestamp": datetime.now(timezone.utc).isoformat(),
            "entry": [{"fullUrl": f"urn:clinops:{e['resourceType']}/{e['id']}", "resource": e} for e in entries]}

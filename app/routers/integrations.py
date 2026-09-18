"""FHIR R4 and HL7 v2 integration endpoints."""
import httpx
from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from sqlalchemy.orm import Session

from app.audit import log_event
from app.config import get_settings
from app.database import get_db
from app.integrations.common import IntegrationError
from app.integrations.fhir import FHIRClient, FHIRImporter, export_patient_bundle
from app.integrations.hl7 import HL7Processor
from app.models import User
from app.rbac import Permission, get_authorized_patient, require
from app.schemas import FHIRSync, HL7Submit

router = APIRouter(prefix="/api/integrations", tags=["integrations (FHIR / HL7)"])


def _audit_import(db, user, request, channel: str, report: dict) -> None:
    # Counts only; the audit log never holds PHI.
    log_event(db, user, "fhir_import" if channel.startswith("fhir") else "hl7_message", "integration", None,
              {"channel": channel, **{k: v for k, v in report.items() if k not in ("skipped", "errors")},
               "skipped": len(report.get("skipped", [])), "errors": len(report.get("errors", []))},
              outcome="success" if not report.get("errors") else "partial", request=request)


@router.post("/fhir/import")
def fhir_import(request: Request, bundle: dict = Body(..., description="FHIR R4 Bundle (collection/transaction)"),
                db: Session = Depends(get_db), user: User = Depends(require(Permission.INTEGRATION_RUN))):
    try:
        report = FHIRImporter(db, user).import_bundle(bundle).to_dict()
    except IntegrationError as exc:
        raise HTTPException(422, str(exc)) from exc
    _audit_import(db, user, request, "fhir_bundle", report)
    return report


@router.post("/fhir/sync")
def fhir_sync(body: FHIRSync, request: Request, db: Session = Depends(get_db),
              user: User = Depends(require(Permission.INTEGRATION_RUN))):
    """Pull one patient's record (demographics, coverage, upcoming appointments, orders, reports,
    documents) from the configured FHIR server."""
    settings = get_settings()
    if not settings.fhir_base_url:
        raise HTTPException(400, "FHIR_BASE_URL is not configured")
    client = FHIRClient(settings.fhir_base_url, settings.fhir_bearer_token or None)
    try:
        bundle = client.fetch_patient_bundle(body.mrn, body.fhir_patient_id)
        report = FHIRImporter(db, user, client).import_bundle(bundle).to_dict()
    except IntegrationError as exc:
        raise HTTPException(422, str(exc)) from exc
    except httpx.HTTPError as exc:
        log_event(db, user, "fhir_import", "integration", None, {"channel": "fhir_sync", "error": type(exc).__name__},
                  outcome="failure", request=request)
        raise HTTPException(502, f"FHIR server error: {exc}") from exc
    _audit_import(db, user, request, "fhir_sync", report)
    return report


@router.get("/fhir/Patient/{patient_id}/$everything")
def fhir_export(patient_id: int, request: Request, db: Session = Depends(get_db),
                user: User = Depends(require(Permission.PHI_VIEW))):
    patient = get_authorized_patient(db, user, patient_id)
    log_event(db, user, "fhir_export", "patient", patient.id, request=request)
    return JSONResponse(export_patient_bundle(patient), media_type="application/fhir+json")


@router.post("/hl7")
async def hl7_submit(request: Request, db: Session = Depends(get_db),
                     user: User = Depends(require(Permission.INTEGRATION_RUN))):
    """Accepts one HL7 v2 message as `text/plain` (or JSON `{"message": ...}`) and returns the result
    plus an HL7 ACK. Send `Accept: x-application/hl7-v2+er7` to receive only the raw ACK."""
    if "json" in request.headers.get("content-type", ""):
        raw = HL7Submit.model_validate(await request.json()).message
    else:
        raw = (await request.body()).decode("utf-8", errors="replace")
    result = HL7Processor(db, user).process(raw)
    log_event(db, user, "hl7_message", "integration", result.control_id,
              {"channel": "http", "message_type": result.message_type, "ack": result.ack_code,
               "report": {k: v for k, v in result.report.items() if k not in ("skipped", "errors")},
               "error": result.error},
              outcome="success" if result.ack_code == "AA" else "failure", request=request)
    if "hl7" in request.headers.get("accept", ""):
        return PlainTextResponse(result.ack, media_type="x-application/hl7-v2+er7")
    return {"message_type": result.message_type, "control_id": result.control_id, "ack_code": result.ack_code,
            "error": result.error, "report": result.report, "ack": result.ack}

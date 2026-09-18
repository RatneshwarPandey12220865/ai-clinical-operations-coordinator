"""HL7 v2.x connector (pipe-delimited messages, typically delivered over MLLP).

Supported messages
  ADT^A01/A04/A05/A08/A28/A31  register / update patient      (PID, PV1, IN1)
  SIU^S12/S13/S14/S15/S26      book / reschedule / modify / cancel / no-show   (SCH, PID, AIS, AIL, ZPA)
  ORU^R01                      lab result -> marks required lab complete      (PID, OBR)
  MDM^T02/T04/T06/T08/T10      clinical document -> masked & indexed          (PID, TXA, OBX)

Site-specific Z-segment for pre-visit requirements (SIU only):
  ZPA|<preauth status>|<lab~lab>|<form~form>|<requires referral Y/N>|<referral received Y/N>
"""
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.integrations.common import (
    ImportReport, IntegrationError, OutOfScope, find_patient_by_mrn, ingest_external_document,
    mark_lab_completed, resolve_department, upsert_appointment, upsert_patient,
)
from app.models import Appointment, User
from app.rbac import GLOBAL_SCOPE_ROLES

_ESCAPES = {"F": "|", "S": "^", "T": "&", "R": "~", "E": "\\", ".br": "\n"}


class HL7ParseError(IntegrationError):
    pass


class HL7Message:
    def __init__(self, raw: str) -> None:
        raw = raw.strip().strip("\x0b\x1c")
        if not raw.startswith("MSH"):
            raise HL7ParseError("Message must start with an MSH segment")
        self.field_sep = raw[3]
        enc = raw[4:8]
        self.comp_sep, self.rep_sep, self.esc, self.sub_sep = (list(enc) + ["^", "~", "\\", "&"][len(enc):])[:4]
        self.segments: list[list[str]] = []
        for line in re.split(r"\r\n|\r|\n", raw):
            if line.strip():
                self.segments.append(line.split(self.field_sep))

    # MSH-1 is the separator itself, so MSH field n lives at list index n-1; other segments at index n.
    def _index(self, seg: list[str], n: int) -> int:
        return n - 1 if seg[0] == "MSH" else n

    def all(self, name: str) -> list[list[str]]:
        return [s for s in self.segments if s[0] == name]

    def first(self, name: str) -> list[str] | None:
        return next((s for s in self.segments if s[0] == name), None)

    def unescape(self, value: str) -> str:
        return re.sub(re.escape(self.esc) + r"(F|S|T|R|E|\.br)" + re.escape(self.esc),
                      lambda m: _ESCAPES[m.group(1)], value)

    def get(self, seg: list[str] | None, n: int, comp: int = 1, rep: int = 0) -> str:
        """Field n, component `comp` (1-based), repetition `rep`; '' when absent."""
        if seg is None:
            return ""
        i = self._index(seg, n)
        if i >= len(seg):
            return ""
        reps = seg[i].split(self.rep_sep) if not (seg[0] == "MSH" and n == 2) else [seg[i]]
        if rep >= len(reps):
            return ""
        comps = reps[rep].split(self.comp_sep)
        return self.unescape(comps[comp - 1]) if comp - 1 < len(comps) else ""

    def reps(self, seg: list[str] | None, n: int) -> int:
        if seg is None or self._index(seg, n) >= len(seg):
            return 0
        return len(seg[self._index(seg, n)].split(self.rep_sep))

    @property
    def msh(self) -> list[str]:
        return self.segments[0]

    @property
    def message_type(self) -> tuple[str, str]:
        return self.get(self.msh, 9, 1), self.get(self.msh, 9, 2)

    @property
    def control_id(self) -> str:
        return self.get(self.msh, 10)


def parse_ts(value: str) -> datetime | None:
    """HL7 TS/DTM: YYYY[MM[DD[HH[MM[SS[.S]]]]]][+/-ZZZZ]. Naive values are treated as UTC."""
    m = re.fullmatch(r"(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?(?:\.\d+)?([+-]\d{4})?", value.strip())
    if not m:
        return None
    y, mo, d, h, mi, s, tz = m.groups()
    offset = timezone.utc
    if tz:
        sign = 1 if tz[0] == "+" else -1
        offset = timezone(sign * timedelta(hours=int(tz[1:3]), minutes=int(tz[3:5])))
    return datetime(int(y), int(mo or 1), int(d or 1), int(h or 0), int(mi or 0), int(s or 0), tzinfo=offset)


def build_ack(msg: HL7Message | None, code: str, text: str = "") -> str:
    now = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    if msg is None:
        return f"MSH|^~\\&|CLINOPS|CLINOPS|||{now}||ACK|ACK{now}|P|2.5.1\rMSA|{code}||{text[:80]}"
    trigger = msg.message_type[1]
    sending_app, sending_fac = msg.get(msg.msh, 3), msg.get(msg.msh, 4)
    version = msg.get(msg.msh, 12) or "2.5.1"
    text = text.replace("|", "/").replace("\r", " ").replace("\n", " ")[:80]
    return (f"MSH|^~\\&|CLINOPS|CLINOPS|{sending_app}|{sending_fac}|{now}||ACK^{trigger}^ACK|ACK{msg.control_id}|P|{version}"
            f"\rMSA|{code}|{msg.control_id}|{text}")


@dataclass
class HL7Result:
    message_type: str
    control_id: str
    ack_code: str  # AA accept | AE error | AR reject
    ack: str
    report: dict = field(default_factory=dict)
    error: str | None = None


class HL7Processor:
    ADT_EVENTS = {"A01", "A04", "A05", "A08", "A28", "A31"}
    SIU_EVENTS = {"S12", "S13", "S14", "S15", "S26"}
    MDM_EVENTS = {"T02", "T04", "T06", "T08", "T10"}

    def __init__(self, db: Session, user: User) -> None:
        self.db, self.user = db, user

    def process(self, raw: str) -> HL7Result:
        try:
            msg = HL7Message(raw)
        except HL7ParseError as exc:
            return HL7Result("?", "", "AR", build_ack(None, "AR", str(exc)), error=str(exc))
        mtype, event = msg.message_type
        label = f"{mtype}^{event}"
        report = ImportReport()
        try:
            if mtype == "ADT" and event in self.ADT_EVENTS:
                self._adt(msg, report)
            elif mtype == "SIU" and event in self.SIU_EVENTS:
                self._siu(msg, report, event)
            elif mtype == "ORU" and event == "R01":
                self._oru(msg, report)
            elif mtype == "MDM" and event in self.MDM_EVENTS:
                self._mdm(msg, report)
            else:
                return HL7Result(label, msg.control_id, "AR",
                                 build_ack(msg, "AR", f"Unsupported message type {label}"),
                                 error=f"Unsupported message type {label}")
            self.db.commit()
        except OutOfScope as exc:
            self.db.rollback()
            return HL7Result(label, msg.control_id, "AR", build_ack(msg, "AR", str(exc)), error=str(exc))
        except (IntegrationError, ValueError) as exc:
            self.db.rollback()
            return HL7Result(label, msg.control_id, "AE", build_ack(msg, "AE", str(exc)),
                             report=report.to_dict(), error=str(exc))
        return HL7Result(label, msg.control_id, "AA", build_ack(msg, "AA"), report=report.to_dict())

    # ---------- segment mappers ----------
    @staticmethod
    def _mrn(msg: HL7Message, pid: list[str]) -> str:
        for rep in range(msg.reps(pid, 3)):
            if msg.get(pid, 3, 5, rep).upper() == "MR":
                return msg.get(pid, 3, 1, rep)
        return msg.get(pid, 3, 1)

    def _department_hint(self, msg: HL7Message) -> str | None:
        pv1 = msg.first("PV1")
        return msg.get(pv1, 3, 1) or msg.get(pv1, 10) or None

    def _patient_fields(self, msg: HL7Message, pid: list[str]) -> dict:
        dob = parse_ts(msg.get(pid, 7))
        phone = email = None
        for rep in range(msg.reps(pid, 13)):
            use, kind = msg.get(pid, 13, 2, rep).upper(), msg.get(pid, 13, 3, rep).upper()
            if (use == "NET" or kind == "INTERNET") and msg.get(pid, 13, 4, rep):
                email = email or msg.get(pid, 13, 4, rep)
            elif not phone:
                area, local = msg.get(pid, 13, 6, rep), msg.get(pid, 13, 7, rep)
                phone = (f"({area}) {local[:3]}-{local[3:]}" if area and len(local) == 7
                         else msg.get(pid, 13, 1, rep) or None)
        in1 = msg.first("IN1")
        return {
            "first_name": msg.get(pid, 5, 2) or None, "last_name": msg.get(pid, 5, 1) or None,
            "dob": dob.date().isoformat() if dob else None, "phone": phone, "email": email,
            "address": msg.get(pid, 11, 1) or None,
            "insurance_provider": msg.get(in1, 4, 1) or None, "insurance_member_id": msg.get(in1, 36) or None,
        }

    def _upsert_from_pid(self, msg: HL7Message, report: ImportReport):
        pid = msg.first("PID")
        if pid is None:
            raise IntegrationError("Message has no PID segment")
        mrn = self._mrn(msg, pid)
        return upsert_patient(self.db, self.user, report, mrn=mrn, source="hl7", external_id=f"PID/{mrn}",
                              department_hint=self._department_hint(msg), **self._patient_fields(msg, pid))

    def _existing_patient(self, msg: HL7Message):
        pid = msg.first("PID")
        if pid is None:
            raise IntegrationError("Message has no PID segment")
        patient = find_patient_by_mrn(self.db, self._mrn(msg, pid))
        if patient is None:
            raise IntegrationError("Unknown patient; send an ADT registration first")
        if self.user.role not in GLOBAL_SCOPE_ROLES and patient.department_id != self.user.department_id:
            raise OutOfScope("Patient belongs to another department")
        return patient

    def _adt(self, msg: HL7Message, report: ImportReport) -> None:
        self._upsert_from_pid(msg, report)

    def _siu(self, msg: HL7Message, report: ImportReport, event: str) -> None:
        sch, ais, ail = msg.first("SCH"), msg.first("AIS"), msg.first("AIL")
        if sch is None:
            raise IntegrationError("SIU message has no SCH segment")
        appt_id = msg.get(sch, 2) or msg.get(sch, 1)
        if not appt_id:
            raise IntegrationError("SCH has no appointment identifier")
        external_id = f"SCH/{appt_id}"

        if event in ("S15", "S26"):  # cancel / no-show: only touch an existing appointment
            appt = self.db.query(Appointment).filter(Appointment.source == "hl7",
                                                     Appointment.external_id == external_id).first()
            if appt is None:
                raise IntegrationError(f"Unknown appointment {appt_id}")
            self._existing_patient(msg)
            appt.status = "cancelled" if event == "S15" else "no_show"
            report.appointments_updated += 1
            return

        patient = self._upsert_from_pid(msg, report)
        start = parse_ts(msg.get(ais, 4)) or parse_ts(msg.get(sch, 11, 4))
        if start is None:
            raise IntegrationError("No appointment start time (AIS-4 or SCH-11.4)")
        kind = msg.get(ais, 3, 2) or msg.get(ais, 3, 1) or msg.get(sch, 8, 2) or msg.get(sch, 7, 2) or "Appointment"
        location = msg.get(ail, 3, 1) or self._department_hint(msg)
        dept = resolve_department(self.db, self.user, location, fallback_id=patient.department_id)
        status = "cancelled" if msg.get(sch, 25, 1).lower() == "cancelled" else "scheduled"

        extra = {}
        zpa = msg.first("ZPA")
        if zpa is not None:
            split = lambda n: [x for x in (zpa[n].split(msg.rep_sep) if n < len(zpa) else []) if x]  # noqa: E731
            if msg.get(zpa, 1):
                extra.update(requires_preauth=msg.get(zpa, 1) != "not_required", preauth_status=msg.get(zpa, 1))
            if split(2):
                extra["required_labs"] = split(2)
            if split(3):
                extra["required_forms"] = split(3)
            if msg.get(zpa, 4):
                extra["requires_referral"] = msg.get(zpa, 4).upper() == "Y"
            if msg.get(zpa, 5):
                extra["referral_received"] = msg.get(zpa, 5).upper() == "Y"

        upsert_appointment(self.db, report, patient, source="hl7", external_id=external_id,
                           department_id=dept.id, scheduled_at=start, appointment_type=kind[:128],
                           status=status, **extra)

    def _oru(self, msg: HL7Message, report: ImportReport) -> None:
        patient = self._existing_patient(msg)
        obrs = msg.all("OBR")
        if not obrs:
            raise IntegrationError("ORU message has no OBR segment")
        for obr in obrs:
            if msg.get(obr, 25) not in ("F", "C"):
                report.skipped.append(f"OBR {msg.get(obr, 4, 1)}: result status '{msg.get(obr, 25)}' not final")
                continue
            for name in {msg.get(obr, 4, 2), msg.get(obr, 4, 1)} - {""}:
                mark_lab_completed(self.db, report, patient, name)

    def _mdm(self, msg: HL7Message, report: ImportReport) -> None:
        patient = self._existing_patient(msg)
        txa = msg.first("TXA")
        if txa is None:
            raise IntegrationError("MDM message has no TXA segment")
        doc_number = msg.get(txa, 12, 1) or msg.control_id
        lines = [msg.get(obx, 5) for obx in msg.all("OBX") if msg.get(obx, 2) in ("TX", "FT", "ST", "")]
        text = "\n".join(lines)
        doc_type = (msg.get(txa, 2, 2) or msg.get(txa, 2, 1) or "clinical_note").lower().replace(" ", "_")
        ingest_external_document(self.db, self.user, report, patient, source="hl7", external_id=f"TXA/{doc_number}",
                                 filename=f"hl7-{doc_number}.txt", doc_type=doc_type, text=text)

"""Role-Based Access Control.

Two layers are enforced on every request:
  1. Permission check  - does the user's role grant the action at all?
  2. Scope check       - is the target resource inside the user's department?
Admins and auditors have organisation-wide scope; auditors, however, hold no
PHI-bearing permissions, so everything they can reach is de-identified.
"""
import enum

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Patient, Role, User
from app.security import decode_access_token

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/token")


class Permission(str, enum.Enum):
    PATIENT_READ = "patient:read"
    PATIENT_WRITE = "patient:write"
    PHI_VIEW = "phi:view"  # see unmasked identifiers
    DOCUMENT_UPLOAD = "document:upload"
    DOCUMENT_READ = "document:read"
    AI_RUN = "ai:run"
    REVIEW_READ = "review:read"
    REVIEW_DECIDE = "review:decide"
    AUDIT_READ = "audit:read"
    USER_MANAGE = "user:manage"
    RULES_RUN = "rules:run"
    METRICS_READ = "metrics:read"
    INTEGRATION_RUN = "integration:run"  # push/pull FHIR & HL7 data
    EVAL_RUN = "eval:run"  # (re)score AI outputs, export evaluation datasets


P = Permission
ROLE_PERMISSIONS: dict[Role, set[Permission]] = {
    Role.ADMIN: set(Permission),
    Role.CLINICIAN: {
        P.PATIENT_READ, P.PHI_VIEW, P.DOCUMENT_UPLOAD, P.DOCUMENT_READ, P.AI_RUN,
        P.REVIEW_READ, P.REVIEW_DECIDE, P.RULES_RUN, P.METRICS_READ,
    },
    Role.COORDINATOR: {
        P.PATIENT_READ, P.PATIENT_WRITE, P.PHI_VIEW, P.DOCUMENT_UPLOAD, P.DOCUMENT_READ,
        P.AI_RUN, P.REVIEW_READ, P.RULES_RUN, P.INTEGRATION_RUN,
    },
    # Auditors see masked records and the audit trail, never raw PHI.
    Role.AUDITOR: {P.AUDIT_READ, P.REVIEW_READ, P.METRICS_READ, P.EVAL_RUN},
}


GLOBAL_SCOPE_ROLES = {Role.ADMIN, Role.AUDITOR}


def has_permission(user: User, permission: Permission) -> bool:
    return permission in ROLE_PERMISSIONS.get(user.role, set())


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    payload = decode_access_token(token)
    if not payload:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token",
                            headers={"WWW-Authenticate": "Bearer"})
    user = db.query(User).filter(User.username == payload.get("sub")).first()
    if not user or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Inactive or unknown user")
    return user


def require(permission: Permission):
    """FastAPI dependency factory: 403 unless the user's role grants `permission`."""

    def checker(request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> User:
        if not has_permission(user, permission):
            from app.audit import log_event

            log_event(db, user, "access_denied", details={"permission": permission.value,
                                                          "path": request.url.path},
                      outcome="denied", request=request)
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Missing permission: {permission.value}")
        return user

    return checker


def can_access_department(user: User, department_id: int | None) -> bool:
    return user.role in GLOBAL_SCOPE_ROLES or (department_id is not None and user.department_id == department_id)


def get_authorized_patient(db: Session, user: User, patient_id: int) -> Patient:
    patient = db.get(Patient, patient_id)
    # Return 404 (not 403) for out-of-scope patients so record existence is not leaked.
    if not patient or not can_access_department(user, patient.department_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Patient not found")
    return patient

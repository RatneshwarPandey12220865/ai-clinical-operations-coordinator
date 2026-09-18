"""Authentication, RBAC, department isolation, encryption at rest, audit integrity."""
from sqlalchemy import text

from app.audit import verify_chain
from tests.conftest import patient_by_last_name


def test_login_rejects_bad_password(client):
    r = client.post("/api/auth/token", data={"username": "dr.patel", "password": "wrong"})
    assert r.status_code == 401


def test_requests_without_token_are_rejected(client):
    assert client.get("/api/patients").status_code == 401


def test_coordinator_sees_only_own_department(client, login):
    patients = client.get("/api/patients", headers=login("coord.rivera")).json()
    assert {p["last_name"] for p in patients} == {"Whitfield", "Delgado", "Raman"}


def test_cross_department_patient_returns_404(client, login):
    onc = patient_by_last_name(client, login("coord.nguyen"), "Jensen")
    r = client.get(f"/api/patients/{onc['id']}", headers=login("dr.patel"))
    assert r.status_code == 404  # existence is not leaked


def test_admin_sees_all_departments(client, login):
    assert len(client.get("/api/patients", headers=login("admin")).json()) == 5


def test_auditor_cannot_read_patients_but_can_read_audit(client, login):
    h = login("auditor")
    assert client.get("/api/patients", headers=h).status_code == 403
    assert client.get("/api/audit", headers=h).status_code == 200


def test_clinician_cannot_read_audit_or_manage_users(client, login):
    h = login("dr.patel")
    assert client.get("/api/audit", headers=h).status_code == 403
    assert client.get("/api/users", headers=h).status_code == 403


def test_denied_access_is_audited(client, login):
    client.get("/api/audit", headers=login("dr.patel"))
    rows = client.get("/api/audit?action=access_denied", headers=login("auditor")).json()
    assert rows and rows[0]["username"] == "dr.patel"


def test_phi_is_encrypted_at_rest(client, db):
    raw = db.execute(text("SELECT first_name, mrn FROM patients")).fetchall()
    assert raw and all("Whitfield" not in r[0] and not r[1].startswith("MRN-") for r in raw)


def test_mrn_lookup_via_blind_index(client, login):
    r = client.get("/api/patients?mrn=MRN-100231", headers=login("coord.rivera")).json()
    assert [p["last_name"] for p in r] == ["Whitfield"]


def test_audit_chain_detects_tampering(client, login, db):
    login("dr.patel")
    assert verify_chain(db)["valid"]
    db.execute(text("UPDATE audit_logs SET username = 'mallory' WHERE id = 1"))
    db.commit()
    result = verify_chain(db)
    assert not result["valid"] and result["first_invalid_id"] == 1


def test_admin_can_create_user(client, login):
    r = client.post("/api/users", headers=login("admin"), json={
        "username": "coord.new", "full_name": "New Coord", "password": "S3curePass!",
        "role": "coordinator", "department_id": 1})
    assert r.status_code == 201
    assert client.post("/api/auth/token", data={"username": "coord.new", "password": "S3curePass!"}).status_code == 200


def test_health_reports_active_ml_components(client):
    from app.ml_status import warm_up

    warm_up()
    models = client.get("/api/health").json()["models"]
    assert models == {"embedding": "hashing-512", "phi_ner": "disabled", "eval_judge": "heuristic"}

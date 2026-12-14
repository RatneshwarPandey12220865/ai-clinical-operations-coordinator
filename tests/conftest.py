import os
import tempfile

# Configure before any app import: isolated DB, synchronous task execution, mock LLM.
_tmpdir = tempfile.mkdtemp(prefix="clinops-test-")
os.environ["DATABASE_URL"] = f"sqlite:///{_tmpdir}/test.db"
os.environ["TASK_EXECUTION"] = "sync"
os.environ["LLM_PROVIDER"] = "mock"
os.environ["SEED_DEMO_DATA"] = "false"
os.environ["EMBEDDING_BACKEND"] = "hashing"  # fast, deterministic; HF models are tested in test_hf_models.py
os.environ["PHI_NER_MODEL"] = ""
os.environ["EVAL_MODE"] = "heuristic"
os.environ["AUTO_MIGRATE"] = "false"  # tests rebuild tables per test; migrations are tested in test_migrations.py

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.database import Base, SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.seed import DEMO_PASSWORD, seed  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_login_guard():
    from app.login_guard import get_login_guard

    get_login_guard().reset()
    yield
    get_login_guard().reset()


@pytest.fixture()
def db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    session = SessionLocal()
    seed(session)
    yield session
    session.close()


@pytest.fixture()
def client(db):
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def login(client):
    def _login(username: str) -> dict:
        r = client.post("/api/auth/token", data={"username": username, "password": DEMO_PASSWORD})
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['access_token']}"}

    return _login


def patient_by_last_name(client, headers, last_name):
    return next(p for p in client.get("/api/patients", headers=headers).json() if p["last_name"] == last_name)

from app.audit import verify_chain
from app.login_guard import LoginGuard, get_login_guard
from app.models import AuditLog
from app.seed import DEMO_PASSWORD


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _attempt(client, username, password):
    return client.post("/api/auth/token", data={"username": username, "password": password})


def test_guard_locks_after_max_failures_and_unlocks_after_window():
    clock = FakeClock()
    guard = LoginGuard(max_failures=3, window_seconds=60, clock=clock)
    for _ in range(2):
        guard.record_failure("dr.patel")
    assert guard.retry_after("dr.patel") == 0
    guard.record_failure("DR.PATEL ")  # usernames are normalised
    assert guard.retry_after("dr.patel") == 60
    clock.now += 45
    assert guard.retry_after("dr.patel") == 15
    clock.now += 15
    assert guard.retry_after("dr.patel") == 0


def test_success_clears_the_counter():
    guard = LoginGuard(max_failures=2, window_seconds=60, clock=FakeClock())
    guard.record_failure("auditor")
    guard.record_success("auditor")
    guard.record_failure("auditor")
    assert guard.retry_after("auditor") == 0


def test_zero_disables_the_guard():
    guard = LoginGuard(max_failures=0, window_seconds=60, clock=FakeClock())
    for _ in range(10):
        guard.record_failure("admin")
    assert guard.retry_after("admin") == 0


def test_api_returns_429_after_repeated_failures_even_with_the_right_password(client):
    limit = get_login_guard().max_failures
    for _ in range(limit):
        assert _attempt(client, "coord.rivera", "wrong-password").status_code == 401

    locked = _attempt(client, "coord.rivera", DEMO_PASSWORD)
    assert locked.status_code == 429
    assert int(locked.headers["Retry-After"]) > 0

    # other accounts are unaffected
    assert _attempt(client, "dr.patel", DEMO_PASSWORD).status_code == 200


def test_lockouts_are_audited_and_the_chain_stays_valid(client, db):
    for _ in range(get_login_guard().max_failures + 1):
        _attempt(client, "admin", "nope")
    db.expire_all()
    outcomes = [row.outcome for row in db.query(AuditLog).filter(AuditLog.action == "login").all()]
    assert outcomes.count("locked") == 1
    assert verify_chain(db)["valid"] is True

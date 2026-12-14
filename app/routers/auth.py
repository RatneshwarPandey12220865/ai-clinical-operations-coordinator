from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from app.audit import log_event
from app.database import get_db
from app.login_guard import get_login_guard
from app.models import Department, User
from app.rbac import ROLE_PERMISSIONS, Permission, get_current_user, require
from app.schemas import DepartmentOut, MeOut, Token, UserCreate, UserOut
from app.security import create_access_token, hash_password, verify_password

router = APIRouter(prefix="/api", tags=["auth & users"])


@router.post("/auth/token", response_model=Token)
def login(request: Request, form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    guard = get_login_guard()
    if wait := guard.retry_after(form.username):
        # Checked before the password so a locked account can't be used as a password oracle.
        log_event(db, None, "login", "user", None, outcome="locked", request=request, username=form.username)
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                            "Too many failed sign-in attempts. Try again later.",
                            headers={"Retry-After": str(wait)})
    user = db.query(User).filter(User.username == form.username).first()
    if not user or not user.is_active or not verify_password(form.password, user.hashed_password):
        guard.record_failure(form.username)
        log_event(db, None, "login", "user", None, outcome="failure", request=request, username=form.username)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect username or password",
                            headers={"WWW-Authenticate": "Bearer"})
    guard.record_success(form.username)
    log_event(db, user, "login", "user", user.id, request=request)
    return Token(access_token=create_access_token(user.username, user.role.value, user.department_id),
                 role=user.role, username=user.username)


@router.get("/auth/me", response_model=MeOut)
def me(user: User = Depends(get_current_user)):
    return MeOut(**UserOut.model_validate(user).model_dump(),
                 permissions=sorted(p.value for p in ROLE_PERMISSIONS[user.role]),
                 department_name=user.department.name if user.department else None)


@router.get("/departments", response_model=list[DepartmentOut])
def departments(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return db.query(Department).order_by(Department.name).all()


@router.get("/users", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db), _: User = Depends(require(Permission.USER_MANAGE))):
    return db.query(User).order_by(User.username).all()


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(body: UserCreate, request: Request, db: Session = Depends(get_db),
                admin: User = Depends(require(Permission.USER_MANAGE))):
    if db.query(User).filter(User.username == body.username).first():
        raise HTTPException(409, "Username already exists")
    if body.department_id is not None and not db.get(Department, body.department_id):
        raise HTTPException(422, "Unknown department")
    user = User(username=body.username, full_name=body.full_name, role=body.role,
                department_id=body.department_id, hashed_password=hash_password(body.password))
    db.add(user)
    db.commit()
    log_event(db, admin, "user_created", "user", user.id, {"role": body.role.value}, request=request)
    return user

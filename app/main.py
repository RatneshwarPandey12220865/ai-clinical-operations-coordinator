import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.database import SessionLocal, init_db
from app.ml_status import STATUS, start_warm_up
from app.rag.embeddings import get_embedder
from app.rag.store import reindex_stale_chunks
from app.routers import auth, documents, evaluations, integrations, ops, patients, tasks

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    if get_settings().seed_demo_data:
        from app.seed import seed

        with SessionLocal() as db:
            if seed(db):
                logging.getLogger(__name__).info("Seeded demo data")
    with SessionLocal() as db:
        if n := reindex_stale_chunks(db):
            logging.getLogger(__name__).info("Re-embedded %d chunks with %s", n, get_embedder().name)
    start_warm_up()
    yield


settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    description="Non-diagnostic assistant for healthcare administrative workflows, "
                "with RBAC, PHI masking, RAG and human-in-the-loop approval.",
    version="1.0.0",
    lifespan=lifespan,
)

for r in (auth.router, patients.router, documents.router, tasks.router, ops.router, integrations.router,
          evaluations.router):
    app.include_router(r)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store"  # never cache PHI responses
    return response


@app.get("/api/health", tags=["system"])
def health():
    return {"status": "ok", "llm_provider": settings.llm_provider, "models": dict(STATUS)}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")

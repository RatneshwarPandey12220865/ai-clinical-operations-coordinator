"""Drop all tables and re-seed the demo data.  Usage: python -m scripts.reset_demo"""
from app.database import Base, SessionLocal, engine
from app.seed import DEMO_PASSWORD, seed

if __name__ == "__main__":
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        seed(db)
    print(f"Demo data reset. All demo users use password: {DEMO_PASSWORD}")

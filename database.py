
# Database Connector

from sqlmodel import create_engine, Session
from pathlib import Path

# Root directory
BASE_DIR = Path(__file__).parent.resolve()

# Database file location
DB_PATH = BASE_DIR / "test.db"

DATABASE_URL = f"sqlite:///{DB_PATH}"

# Database engine
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=True,
)

# Session dependency
def get_session():
    with Session(engine) as session:
        yield session

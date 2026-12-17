# database

import json
import logging
from sqlalchemy import event
from sqlmodel import Session, SQLModel, create_engine, select

from settings import BASE_DIR, DATABASE_PATH

# Database file location
DB_PATH = DATABASE_PATH

DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,
)


@event.listens_for(engine, "connect")
def _enable_sqlite_foreign_keys(connection, _record):
    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


DEFAULT_REQUIREMENTS = (
    ("Resume", [".pdf", ".docx", ".doc", ".jpg", ".jpeg", ".png"]),
    ("NOC", [".pdf", ".docx"]),
    ("Academic Transcript", [".pdf", ".docx"]),
    ("Marksheet", [".pdf", ".jpg", ".jpeg", ".png"]),
    ("Degree / Provisional Certificate", [".pdf", ".jpg", ".jpeg", ".png"]),
    ("Identity Proof", [".pdf", ".jpg", ".jpeg"]),
    ("Experience / Internship Certificate", [".pdf", ".docx", ".jpg", ".jpeg"]),
)


def init_db() -> None:
    """Create missing tables and seed missing default checklist categories."""
    from models import Requirement

    DB_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    SQLModel.metadata.create_all(engine)
    try:
        DB_PATH.chmod(0o600)
    except OSError:
        logging.warning("Could not restrict permissions on the SQLite database file.")

    with Session(engine) as session:
        existing_names = {
            requirement.name.casefold()
            for requirement in session.exec(select(Requirement)).all()
        }
        for name, extensions in DEFAULT_REQUIREMENTS:
            if name.casefold() not in existing_names:
                session.add(
                    Requirement(
                        name=name,
                        allowed_extensions=json.dumps(extensions),
                    )
                )
        session.commit()


def fail_interrupted_uploads() -> None:
    """Mark work left pending by a previous process as failed, not in-progress."""
    from models import UploadedFile, ValResult

    with Session(engine) as session:
        interrupted = session.exec(
            select(UploadedFile).where(
                UploadedFile.status.in_(("uploaded", "processing"))
            )
        ).all()
        for uploaded in interrupted:
            uploaded.status = "processing_failed"
            session.add(uploaded)
            reason = json.dumps({
                "reason": (
                    "Validation was interrupted before the previous "
                    "application process completed."
                ),
            })
            prior = session.exec(
                select(ValResult)
                .where(ValResult.file_id == uploaded.id)
                .order_by(ValResult.id.desc())
            ).first()
            if prior is None:
                session.add(
                    ValResult(
                        file_id=uploaded.id,
                        decision="processing_failed",
                        reasons=reason,
                    )
                )
            else:
                prior.detected_type = None
                prior.confidence = None
                prior.decision = "processing_failed"
                prior.reasons = reason
                session.add(prior)
        session.commit()


def get_session():
    with Session(engine) as session:
        yield session

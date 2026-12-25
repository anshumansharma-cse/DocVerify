"""Append the standard visual-only sample requirements when they are absent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlmodel import Session, select

from database import engine, init_db
from models import Requirement

VISUAL_REQUIREMENTS = {
    "Bottle": [".jpg", ".jpeg"],
    "Monitor": [".jpg", ".jpeg"],
    "Fire Extinguisher": [".jpg", ".jpeg"],
}


def main() -> None:
    init_db()
    with Session(engine) as session:
        existing = {
            requirement.name.casefold()
            for requirement in session.exec(select(Requirement)).all()
        }
        added: list[str] = []
        for name, extensions in VISUAL_REQUIREMENTS.items():
            if name.casefold() not in existing:
                session.add(
                    Requirement(
                        name=name,
                        allowed_extensions=json.dumps(extensions),
                    )
                )
                added.append(name)
        session.commit()
        print(
            json.dumps(
                {
                    "added": added,
                    "preserved_existing_rows": True,
                    "visual_requirements": list(VISUAL_REQUIREMENTS),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

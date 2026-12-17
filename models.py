# Data Model file
# Pydantic-like data models

from sqlmodel import SQLModel, Field
from datetime import datetime
from sqlalchemy import Column, DateTime, Text, text


# Requirements table — DB checklist
class Requirement(SQLModel, table=True):
    __tablename__ = "Requirements"

    id: int | None = Field(default=None, primary_key=True)
    name: str
    allowed_extensions: str = Field(
        default="[]",
        sa_column=Column(Text, nullable=False)
    )


# UploadedFile table
class UploadedFile(SQLModel, table=True):
    __tablename__ = "UploadedFile"

    id: str = Field(primary_key=True)
    original_filename: str
    stored_filename: str
    extension: str
    storage_path: str
    status: str = "uploaded"

    uploaded_at: datetime | None = Field(
        default=None,
        sa_column=Column(
            DateTime,
            server_default=text("CURRENT_TIMESTAMP")
        )
    )


# ValResults table
class ValResult(SQLModel, table=True):
    __tablename__ = "ValResults"

    id: int | None = Field(default=None, primary_key=True)
    file_id: str = Field(foreign_key="UploadedFile.id", index=True)
    detected_type: str | None = None
    confidence: float | None = None
    decision: str
    reasons: str | None = None

    validation_time: datetime | None = Field(
        default=None,
        sa_column=Column(
            DateTime,
            server_default=text("CURRENT_TIMESTAMP"),
            onupdate=text("CURRENT_TIMESTAMP"),
        )
    )

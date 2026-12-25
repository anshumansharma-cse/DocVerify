# frontend

import json
import logging
import sqlite3
from pathlib import Path

import requests
import streamlit as st
from settings import API_URL, DATABASE_PATH
from frontend_visuals import ranked_visual_candidates


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DB = DATABASE_PATH
API = API_URL

st.set_page_config(
    page_title="DOCVERIFY",
    page_icon="📁",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background-color: #101827;
        color: #f1f5f9;
    }

    .block-container {
        padding-top: 2rem;
        max-width: 1250px;
    }

    [data-testid="stMetric"] {
        background: #1d293b;
        padding: 18px;
        border: 1px solid #344256;
        border-radius: 12px;
    }

    [data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    [data-testid="stMetricLabel"] {
        color: #cbd5e1;
    }

    h1 {
        letter-spacing: -1px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# DATABASE FUNCTIONS
# --------------------------------------------------

def read_db(query, params=()):
    """Execute a read-only SQLite query."""

    if not DB.exists():
        raise FileNotFoundError(
            f"Database not found: {DB}"
        )

    with sqlite3.connect(
        f"{DB.as_uri()}?mode=ro",
        uri=True,
        timeout=10,
    ) as connection:

        connection.row_factory = sqlite3.Row

        return [
            dict(row)
            for row in connection.execute(query, params)
        ]


def get_allowed_extensions():
    """Read permitted upload extensions from Requirements."""

    requirements = read_db(
        """
        SELECT allowed_extensions
        FROM Requirements
        """
    )

    extensions = set()

    for requirement in requirements:

        try:
            configured = json.loads(
                requirement["allowed_extensions"] or "[]"
            )

            if isinstance(configured, list):
                for extension in configured:
                    extension = str(extension).lower().strip()

                    if extension.startswith("."):
                        extension = extension[1:]

                    if extension:
                        extensions.add(extension)

        except (json.JSONDecodeError, TypeError):
            continue

    return sorted(extensions)


def get_dashboard_counts():
    """Count the latest state of every uploaded file, including failures."""

    result = read_db(
        """
        SELECT
            COUNT(CASE WHEN current_status = 'matched'
                THEN 1 END) AS valid,

            COUNT(CASE WHEN current_status = 'needs_review'
                THEN 1 END) AS review,

            COUNT(CASE WHEN current_status = 'invalid'
                THEN 1 END) AS invalid,

            COUNT(CASE WHEN current_status = 'processing_failed'
                THEN 1 END) AS failed

        FROM (
            SELECT
                u.id,
                CASE
                    WHEN u.status = 'uploaded' AND v.decision IS NOT NULL
                        THEN v.decision
                    ELSE COALESCE(u.status, v.decision)
                END AS current_status

            FROM UploadedFile u

            LEFT JOIN (
                SELECT v1.*
                FROM ValResults v1

                INNER JOIN (
                    SELECT file_id, MAX(id) AS latest_id
                    FROM ValResults
                    GROUP BY file_id
                ) latest

                ON v1.id = latest.latest_id
            ) v

            ON u.id = v.file_id
        )
        """
    )

    return result[0]


def get_upload_history():
    """Return one latest validation result per uploaded file."""

    return read_db(
        """
        SELECT
            u.id,
            u.original_filename,
            u.extension,
            u.status,
            u.uploaded_at,

            v.detected_type,
            v.confidence,
            v.decision,
            v.reasons,
            v.validation_time

        FROM UploadedFile u

        LEFT JOIN (
            SELECT v1.*
            FROM ValResults v1

            INNER JOIN (
                SELECT file_id, MAX(id) AS latest_id
                FROM ValResults
                GROUP BY file_id
            ) latest

            ON v1.id = latest.latest_id
        ) v

        ON u.id = v.file_id

        ORDER BY u.uploaded_at DESC
        LIMIT 30
        """
    )


# --------------------------------------------------
# VALIDATION DETAILS
# --------------------------------------------------

def parse_validation_details(raw_reasons):
    """Safely parse validation JSON stored in SQLite."""

    if not raw_reasons:
        return {}

    try:
        details = json.loads(raw_reasons)

        if isinstance(details, dict):
            return details

        return {}

    except (json.JSONDecodeError, TypeError):
        return {}


def get_status_display(item):
    """Determine the current status of an uploaded file."""

    decision = item["decision"]
    status = item["status"]

    current = (
        decision
        if status in (None, "uploaded") and decision
        else status or decision or "uploaded"
    )

    status_map = {
        "matched": ("🟢", "VALID", "success"),
        "needs_review": ("🟡", "NEEDS REVIEW", "warning"),
        "invalid": ("🔴", "INVALID", "error"),
        "processing": ("🔄", "PROCESSING", "info"),
        "uploaded": ("⏳", "UPLOADED", "info"),
        "processing_failed": ("🔴", "PROCESSING FAILED", "error"),
    }

    return status_map.get(
        current,
        ("⚪", current.upper(), "info"),
    )


# --------------------------------------------------
# LOAD DASHBOARD DATA
# --------------------------------------------------

try:
    counts = get_dashboard_counts()
    history = get_upload_history()
    allowed_extensions = get_allowed_extensions()

except (sqlite3.Error, FileNotFoundError):
    logging.exception("Could not load dashboard data")
    st.error("Could not load dashboard data. Check that the API initialized the database.")
    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

left, right = st.columns([4, 1])

with left:
    st.title("📁 DOCVERIFY")
    st.caption(
        "AUTOMATED DOCUMENT VALIDATION SYSTEM"
    )

with right:
    if st.button(
        "↻ Refresh",
        use_container_width=True,
    ):
        st.rerun()

st.divider()


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

st.subheader("Dashboard Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "✓ Valid",
    counts["valid"],
)

col2.metric(
    "◷ Needs Review",
    counts["review"],
)

col3.metric(
    "✕ Invalid",
    counts["invalid"],
)

col4.metric(
    "⚠ Failed",
    counts["failed"],
)

st.divider()


# --------------------------------------------------
# UPLOAD SECTION
# --------------------------------------------------

st.subheader("Upload Documents")

if not allowed_extensions:

    st.warning(
        "No allowed file extensions are configured "
        "in the Requirements table."
    )

else:

    st.caption(
        "Allowed formats: "
        + ", ".join(
            f".{extension}"
            for extension in allowed_extensions
        )
    )

    files = st.file_uploader(
        "Choose documents to upload",
        type=allowed_extensions,
        accept_multiple_files=True,
        help="Select one or more documents.",
    )

    if st.button(
        "Upload & Validate",
        type="primary",
        disabled=not files,
        use_container_width=True,
    ):

        uploaded_count = 0
        failed_count = 0

        progress = st.progress(0)

        for index, file in enumerate(files):

            try:
                response = requests.post(
                    f"{API}/upload",

                    files={
                        "file": (
                            file.name,
                            file.getvalue(),
                            file.type or "application/octet-stream",
                        )
                    },

                    timeout=120,
                )

                response.raise_for_status()

                result = response.json()

                st.info(
                    f"Accepted for validation: {file.name}"
                    f" | Status: {result.get('status', 'uploaded')}"
                )

                uploaded_count += 1

            except requests.RequestException as error:

                failed_count += 1

                error_message = str(error)

                if error.response is not None:
                    try:
                        error_message = error.response.json().get(
                            "detail",
                            error_message,
                        )
                    except (ValueError, AttributeError):
                        pass

                st.error(
                    f"Upload failed: {file.name} — {error_message}"
                )

            progress.progress(
                (index + 1) / len(files)
            )

        if uploaded_count:
            st.caption(
                f"{uploaded_count} file(s) accepted. They may remain uploaded "
                "or processing until validation finishes; refresh for persisted results."
            )

        if failed_count:
            st.warning(
                f"{failed_count} file(s) could not be uploaded."
            )


st.divider()


# --------------------------------------------------
# RECENT ACTIVITY
# --------------------------------------------------

st.subheader("Recent Activity")

if not history:

    st.info(
        "No documents uploaded yet. "
        "Upload your first document to get started."
    )

else:

    for item in history:

        icon, label, status_type = get_status_display(item)

        with st.container():

            left, right = st.columns([4, 1])

            with left:

                st.write(
                    f"**{item['original_filename']}**"
                )

                uploaded_extension = (
                    item["extension"]
                    or Path(item["original_filename"]).suffix
                    or "N/A"
                )

                st.caption(
                    f"Uploaded: {item['uploaded_at'] or 'Unknown'}"
                    f" | Extension: {uploaded_extension}"
                )

            with right:

                st.write(f"{icon} **{label}**")

            # --------------------------------------------------
            # VALIDATION DETAILS
            # --------------------------------------------------

            with st.expander("View validation details"):

                st.write("**File ID:**", item["id"])
                details = parse_validation_details(item["reasons"])

                uploaded_extension = (
                    details.get("extension")
                    or item["extension"]
                    or Path(item["original_filename"]).suffix
                    or "N/A"
                )
                st.write("**Uploaded extension:**", uploaded_extension)
                st.write(
                    "**Detected category:**",
                    item["detected_type"] or "Not identified",
                )

                if details:
                    method = details.get("validation_method")
                    method_labels = {
                        "filename_rules": "Rule-based filename matching",
                        "filename_semantic": "Semantic filename matching",
                    }
                    st.write(
                        "**Validation method:**",
                        method_labels.get(method, "Not available"),
                    )

                    if method == "filename_rules":
                        st.write(
                            "**Matched filename term:**",
                            details.get("matched_alias") or "No match",
                        )
                    elif method == "filename_semantic":
                        similarity = details.get("similarity")
                        if similarity is not None:
                            st.write(
                                "**Filename semantic similarity:**",
                                f"{similarity:.4f}",
                            )
                        suggested_type = details.get("suggested_type")
                        if suggested_type:
                            st.write(
                                "**Filename suggested category (unconfirmed):**",
                                suggested_type,
                            )
                        matches = details.get("matches", [])
                        if matches:
                            st.write("**Top filename matches:**")
                            for match in matches[:3]:
                                category = match.get(
                                    "category",
                                    match.get("requirement", "Unknown"),
                                )
                                score = match.get("similarity")
                                if score is not None:
                                    st.write(f"- {category}: {score:.4f}")

                    extensions = details.get("allowed_extensions", [])
                    if not isinstance(extensions, list):
                        extensions = []
                    st.write(
                        "**Category allowed extensions:**",
                        ", ".join(extensions) if extensions else "N/A",
                    )

                    # A suggestion is not a confirmed category. Only
                    # confirmed categories receive a final extension result.
                    decision = item["decision"] or item["status"]
                    detected_category = item["detected_type"]
                    if not detected_category or decision == "needs_review":
                        extension_status = "Not evaluated — category not confirmed"
                    elif not extensions:
                        extension_status = "Cannot evaluate — no allowlist configured"
                    else:
                        normalized_extension = str(uploaded_extension).casefold().strip()
                        if (
                            normalized_extension != "N/A"
                            and not normalized_extension.startswith(".")
                        ):
                            normalized_extension = f".{normalized_extension}"
                        normalized_allowed = {
                            str(ext).casefold().strip()
                            if str(ext).strip().startswith(".")
                            else f".{str(ext).casefold().strip()}"
                            for ext in extensions
                            if str(ext).strip()
                        }
                        extension_status = (
                            "Allowed"
                            if normalized_extension in normalized_allowed
                            else "Not allowed"
                        )
                    st.write("**Extension check:**", extension_status)
                    st.write(
                        "**Validation reason:**",
                        details.get("reason", "Not available"),
                    )

                    visual_info = details.get("visual_validation")
                    if isinstance(visual_info, dict):
                        st.markdown("---")
                        st.write("**Visual validation evidence**")
                        st.write(
                            "**Visual analysis status:**",
                            visual_info.get("visual_status", "not available"),
                        )
                        visual_candidates = ranked_visual_candidates(visual_info)
                        if visual_info.get("visual_executed") and visual_candidates:
                            top_candidate = visual_candidates[0]
                            st.write(
                                "**Suggested visual category (unconfirmed):** "
                                f"{top_candidate['requirement_name']} "
                                f"(cosine similarity: {top_candidate['similarity']})"
                            )
                            st.write(
                                "**Visual ranking (cosine similarity; not calibrated confidence):**"
                            )
                            for candidate in visual_candidates:
                                st.write(
                                    f"- {candidate['requirement_name']}: "
                                    f"{candidate['similarity']}"
                                )
                            margin = visual_info.get("visual_top1_top2_margin")
                            if margin is not None:
                                st.write("**Top-two visual margin:**", margin)
                        reconciliation = details.get("reconciliation")
                        visual_decision_reason = (
                            reconciliation.get("explanation")
                            if isinstance(reconciliation, dict)
                            else None
                        )
                        st.write(
                            "**Visual decision reason:**",
                            visual_decision_reason
                            or visual_info.get("reason")
                            or "Not available",
                        )

                    content_info = details.get("content_validation")
                    if isinstance(content_info, dict) and content_info.get("executed"):
                        st.markdown("---")
                        st.write("**Extraction and Content Identification**")
                        st.write(
                            "**Extraction method:**",
                            content_info.get("extraction_method") or "Not available",
                        )
                        st.write(
                            "**Source format:**",
                            content_info.get("source_format") or "Not available",
                        )
                        st.write(
                            "**Extraction status:**",
                            f"{content_info.get('extraction_status', 'unknown')} "
                            f"({content_info.get('characters', 0)} chars)",
                        )
                        st.write(
                            "**OCR executed:**",
                            "Yes" if content_info.get("ocr_used") else "No",
                        )
                        confidence = content_info.get("ocr_confidence")
                        if confidence is not None:
                            st.write(
                                "**OCR mean word confidence:**",
                                f"{confidence:.2f} / 100 (raw Tesseract score; not calibrated probability)",
                            )
                        page_count = content_info.get("page_count")
                        if page_count is not None:
                            st.write("**Pages:**", page_count)
                        for warning in content_info.get("extraction_warnings", [])[:5]:
                            st.warning(warning)
                        page_diagnostics = content_info.get("pages", [])
                        if page_diagnostics:
                            with st.expander("Page extraction diagnostics"):
                                for page in page_diagnostics:
                                    st.write(
                                        f"Page {page.get('page_number')}: "
                                        f"{page.get('method')} — {page.get('status')}, "
                                        f"{page.get('characters')} characters"
                                    )
                                    if page.get("confidence") is not None:
                                        st.caption(
                                            "Raw Tesseract confidence: "
                                            f"{page['confidence']:.2f} / 100"
                                        )
                                    if page.get("warning"):
                                        st.warning(page["warning"])
                        st.write(
                            "**Content identified category:**",
                            content_info.get("content_detected_type") or "Not identified",
                        )
                        content_suggested = content_info.get("content_suggested_type")
                        if content_suggested:
                            st.write("**Content suggested category:**", content_suggested)
                        content_sim = content_info.get("content_similarity")
                        if content_sim is not None:
                            st.write("**Content semantic similarity:**", f"{content_sim:.4f}")
                        matched_cues = content_info.get("matched_cues") or []
                        if matched_cues:
                            st.write("**Matched content cues:**", ", ".join(matched_cues))
                        if content_info.get("content_reason"):
                            st.write("**Content reason:**", content_info.get("content_reason"))

                    requirement_eval = details.get("requirement_evaluation")
                    if isinstance(requirement_eval, dict):
                        st.markdown("---")
                        st.write("**Requirement Schema Diagnostics (informational — does not affect the validation decision)**")
                        if requirement_eval.get("error"):
                            st.write("**Status:**", requirement_eval["error"])
                        elif requirement_eval.get("schema_lookup"):
                            lookup = requirement_eval["schema_lookup"]
                            st.write(
                                "**Detected category:**",
                                requirement_eval.get("category", "Not identified"),
                            )
                            st.write(
                                "**Requirement schema:**",
                                lookup.get("schema_status") or "not configured",
                            )
                            if lookup.get("reason"):
                                st.write("**Schema reason:**", lookup["reason"])
                        else:
                            st.write(
                                "**Detected category:**",
                                requirement_eval.get("category", "Not identified"),
                            )
                            st.write(
                                "**Requirement decision:**",
                                requirement_eval.get("overall_decision", "unknown"),
                            )
                            if requirement_eval.get("overall_reason"):
                                st.write(
                                    "**Requirement summary:**",
                                    requirement_eval["overall_reason"],
                                )
                            problem_fields = [
                                fe
                                for fe in requirement_eval.get("field_evaluations", [])
                                if fe.get("outcome") in ("missing", "uncertain")
                            ]
                            for fe in problem_fields[:5]:
                                st.write(
                                    f"- **{fe.get('label', fe.get('field_id'))}** "
                                    f"({fe.get('outcome')}): {fe.get('reason')}"
                                )
                            problem_groups = [
                                ge
                                for ge in requirement_eval.get(
                                    "alternative_group_evaluations", []
                                )
                                if ge.get("outcome") in ("missing", "uncertain")
                            ]
                            for ge in problem_groups[:5]:
                                st.write(
                                    f"- **{ge.get('label', ge.get('group_id'))}** "
                                    f"({ge.get('outcome')}): {ge.get('reason')}"
                                )
                else:
                    st.info(
                        "Validation is pending or no structured "
                        "validation details are available."
                    )

            st.divider()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.caption(
    "DOCVERIFY | Hybrid document validation | "
    "Filename matching + Semantic analysis | "
    "FastAPI + SQLite + Streamlit"
)

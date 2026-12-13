
import sqlite3
import json
from pathlib import Path

import requests
import streamlit as st


# CONFIG
DB = Path(__file__).parent / "test.db"
API = "http://127.0.0.1:8000"

EXTENSIONS = ["pdf", "docx", "doc", "txt", "jpg", "jpeg", "png"]

st.set_page_config(
    page_title="DOCVERIFY",
    page_icon="📁",
    layout="wide"
)


# STYLE
st.markdown("""
<style>
.stApp {
    background: #101827;
    color: #f1f5f9;
}

.block-container {
    padding-top: 2rem;
    max-width: 1200px;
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

h1 {
    letter-spacing: -1px;
}
</style>
""", unsafe_allow_html=True)


# DATABASE
def read_db(query, params=()):
    with sqlite3.connect(
        f"{DB.as_uri()}?mode=ro",
        uri=True
    ) as con:

        con.row_factory = sqlite3.Row

        return [
            dict(row)
            for row in con.execute(query, params)
        ]


# DASHBOARD DATA
try:
    counts = read_db("""
        SELECT
            COUNT(CASE WHEN decision='matched' THEN 1 END) AS valid,
            COUNT(CASE WHEN decision='needs_review' THEN 1 END) AS review,
            COUNT(CASE WHEN decision='invalid' THEN 1 END) AS invalid
        FROM ValResults
    """)[0]

    history = read_db("""
        SELECT
            u.id,
            u.original_filename,
            u.status,
            u.uploaded_at,
            v.detected_type,
            v.confidence,
            v.decision,
            v.reasons
        FROM UploadedFile u
        LEFT JOIN ValResults v ON u.id = v.file_id
        ORDER BY u.uploaded_at DESC
        LIMIT 20
    """)

except sqlite3.Error as e:
    st.error(f"Database error: {e}")
    st.stop()


# HEADER
left, right = st.columns([4, 1])

with left:
    st.title("DOCVERIFY")
    st.caption("AUTOMATED DOCUMENT VALIDATION")

with right:
    st.write("")

    if st.button("↻ Refresh", use_container_width=True):
        st.rerun()

st.divider()


# METRICS
st.subheader("Overview")

a, b, c = st.columns(3)

a.metric("✓ Valid", counts["valid"])
b.metric("◷ Needs Review", counts["review"])
c.metric("✕ Invalid", counts["invalid"])

st.divider()


# UPLOAD
st.subheader("Upload documents")

files = st.file_uploader(
    "Choose files",
    type=EXTENSIONS,
    accept_multiple_files=True,
    label_visibility="collapsed"
)

if st.button(
    "Upload & Validate",
    type="primary",
    disabled=not files,
    use_container_width=True
):

    for file in files:

        try:
            response = requests.post(
                f"{API}/upload",
                files={
                    "file": (
                        file.name,
                        file.getvalue(),
                        file.type or "application/octet-stream"
                    )
                },
                timeout=60
            )

            response.raise_for_status()

            st.success(f"Uploaded: {file.name}")

        except requests.RequestException as e:
            st.error(f"{file.name}: {e}")

    st.info(
        "Validation runs in the background. "
        "Refresh shortly to see the results."
    )

st.divider()


# RECENT ACTIVITY
st.subheader("Recent activity")

if not history:

    st.info("No documents uploaded yet.")

else:

    for item in history:

        decision = (
            item["decision"]
            or item["status"]
            or "pending"
        )

        styles = {
            "matched": ("🟢", "VALID"),
            "needs_review": ("🟡", "REVIEW"),
            "invalid": ("🔴", "INVALID"),
            "processing": ("🔄", "PROCESSING"),
            "uploaded": ("⏳", "PENDING"),
            "processing_failed": ("🔴", "FAILED")
        }

        icon, label = styles.get(
            decision,
            ("⚪", decision.upper())
        )

        col1, col2 = st.columns([4, 1])

        with col1:
            st.write(f"**{item['original_filename']}**")
            st.caption(item["uploaded_at"])

        with col2:
            st.write(f"{icon} {label}")

        # VALIDATION DETAILS
        with st.expander("View validation details"):

            st.write(
                "**Detected category:**",
                item["detected_type"] or "Unknown"
            )

            confidence = item["confidence"]

            if confidence is not None:
                st.write(
                    "**Semantic similarity:**",
                    f"{confidence:.4f}"
                )
            else:
                st.write("**Semantic similarity:** N/A")

            if item["reasons"]:

                try:
                    details = json.loads(item["reasons"])

                    st.write(
                        "**Validation reason:**",
                        details.get("reason", "Not available")
                    )

                    st.write(
                        "**File extension:**",
                        details.get("extension", "N/A")
                    )

                    st.write(
                        "**Allowed extensions:**",
                        ", ".join(
                            details.get("allowed_extensions", [])
                        ) or "N/A"
                    )

                    if details.get("semantic_result"):
                        st.write("**Semantic matching details**")
                        st.json(details["semantic_result"])

                except (json.JSONDecodeError, TypeError):
                    st.write(item["reasons"])

            else:
                st.info(
                    "Validation details are not available yet."
                )

        st.divider()

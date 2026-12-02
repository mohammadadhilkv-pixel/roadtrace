from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from database import audit_count, init_db, recent_audits, save_audit
from detector import (
    count_by_severity,
    detect_classical,
    detect_yolo,
    draw_detections,
    severity_score,
)

st.set_page_config(
    page_title="RoadTrace — Pothole Audit",
    page_icon="🛣️",
    layout="wide",
)

init_db()


@st.cache_resource(show_spinner=False)
def load_yolo(weights_path: str):
    from ultralytics import YOLO

    return YOLO(weights_path)


def write_uploaded_weights(uploaded_file) -> Path:
    payload = uploaded_file.getvalue()
    digest = hashlib.sha1(payload).hexdigest()[:12]
    destination = Path(tempfile.gettempdir()) / f"roadtrace_{digest}.pt"
    if not destination.exists():
        destination.write_bytes(payload)
    return destination


st.title("RoadTrace")
st.caption(
    "Pothole detection, severity scoring, and an inspection audit trail — "
    "classical OpenCV baseline with optional custom YOLO weights."
)

with st.sidebar:
    st.header("Detection settings")
    engine = st.radio(
        "Engine",
        ["Classical CV baseline", "YOLO custom weights"],
        help=(
            "The classical engine needs no model. YOLO needs a .pt file trained "
            "on a pothole dataset."
        ),
    )

    if engine == "Classical CV baseline":
        threshold = st.slider(
            "Dark-object threshold",
            min_value=20,
            max_value=160,
            value=80,
            step=5,
            help="Lower values catch more dark regions but also more shadows.",
        )
        min_area_percent = st.slider(
            "Minimum pothole area (% of frame)",
            min_value=0.1,
            max_value=5.0,
            value=0.2,
            step=0.1,
        )
        min_area_ratio = min_area_percent / 100.0
        weights_file = None
        yolo_confidence = 0.25
    else:
        weights_file = st.file_uploader("YOLO weights (.pt)", type=["pt"])
        yolo_confidence = st.slider(
            "YOLO confidence",
            min_value=0.10,
            max_value=0.90,
            value=0.25,
            step=0.05,
        )
        threshold = 80
        min_area_ratio = 0.002

    st.divider()
    st.caption(
        "The classical baseline is a transparency-first starting point. "
        "Use custom YOLO weights for stronger detection after training."
    )
    st.metric("Saved audits", audit_count())

uploaded = st.file_uploader(
    "Upload a road image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Use a clear photo taken from a safe position. Do not photograph while driving.",
)

if uploaded is None:
    st.info(
        "Upload a road image to begin. For a quick test, use any photo of a "
        "damaged road or a dark patch on asphalt."
    )
    st.stop()

if engine == "YOLO custom weights" and weights_file is None:
    st.warning("Upload a `.pt` YOLO weights file or switch back to the classical engine.")
    st.stop()

image = Image.open(uploaded).convert("RGB")
image_bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

with st.spinner("Analysing road image…"):
    if engine == "Classical CV baseline":
        detections = detect_classical(
            image_bgr,
            min_area_ratio=min_area_ratio,
            threshold=threshold,
        )
    else:
        weights_path = write_uploaded_weights(weights_file)
        try:
            model = load_yolo(str(weights_path))
            detections = detect_yolo(
                image_bgr,
                model,
                confidence=yolo_confidence,
            )
        except Exception as exc:  # pragma: no cover - depends on optional install
            st.error(f"Could not run YOLO: {exc}")
            st.stop()

annotated_bgr = draw_detections(image_bgr, detections)
annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
counts = count_by_severity(detections)
score = severity_score(detections)
detection_rows = [item.to_dict() for item in detections]
detection_frame = pd.DataFrame(detection_rows)

st.subheader("Inspection result")

left, right = st.columns(2)
with left:
    st.image(image, caption="Uploaded road image", use_container_width=True)
with right:
    st.image(annotated_rgb, caption="RoadTrace detections", use_container_width=True)

metric_cols = st.columns(4)
metric_cols[0].metric("Potholes", len(detections))
metric_cols[1].metric("Severity score", f"{score:.1f}/100")
metric_cols[2].metric("High severity", counts.get("high", 0))
metric_cols[3].metric("Engine", "Classical" if engine.startswith("Classical") else "YOLO")

st.progress(min(max(score / 100.0, 0.0), 1.0))

if detections:
    st.dataframe(
        detection_frame,
        use_container_width=True,
        hide_index=True,
    )
    csv_payload = detection_frame.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download detection CSV",
        data=csv_payload,
        file_name="roadtrace_detections.csv",
        mime="text/csv",
    )
else:
    st.success("No pothole-like regions passed the current settings.")
    st.caption(
        "If the image clearly contains damage, lower the threshold or minimum area. "
        "If it is a clean road, this is the expected result."
    )

st.divider()
st.subheader("Save inspection audit")

with st.form("audit_form"):
    road_name = st.text_input(
        "Road or location label",
        placeholder="e.g. NH 66 near Kottakkal",
    )
    coordinate_cols = st.columns(2)
    latitude = coordinate_cols[0].number_input(
        "Latitude (optional)",
        value=0.0,
        format="%.6f",
    )
    longitude = coordinate_cols[1].number_input(
        "Longitude (optional)",
        value=0.0,
        format="%.6f",
    )
    submitted = st.form_submit_button("Save audit to SQLite")

if submitted:
    audit_id = save_audit(
        road_name=road_name,
        latitude=latitude,
        longitude=longitude,
        engine=engine,
        pothole_count=len(detections),
        severity_score=score,
        detections=detection_rows,
    )
    st.success(f"Audit #{audit_id} saved to `audit.db`.")
    st.rerun()

st.subheader("Recent audits")
recent = recent_audits(limit=10)
if recent:
    st.dataframe(pd.DataFrame(recent), use_container_width=True, hide_index=True)
else:
    st.caption("No audits saved yet. Fill the form above to create the first record.")

st.caption(
    "RoadTrace is an inspection aid. It does not replace a qualified road "
    "engineer or a formal safety assessment."
)

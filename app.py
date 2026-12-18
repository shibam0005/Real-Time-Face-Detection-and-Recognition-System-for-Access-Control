from __future__ import annotations

from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from face_engine import FaceEngine
from gallery import (
    PROFILE_FIELDS,
    add_embedding,
    gallery_embeddings,
    load_gallery,
    update_profile,
)


GALLERY_PATH = Path(__file__).parent / "data" / "gallery.json"


@st.cache_resource
def get_engine() -> FaceEngine:
    return FaceEngine()


class RecognitionProcessor(VideoProcessorBase):
    def __init__(
        self,
        engine: FaceEngine,
        gallery: dict[str, list[list[float]]],
        threshold: float,
    ) -> None:
        self.engine = engine
        self.gallery = gallery
        self.threshold = threshold

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        annotated, _ = self.engine.analyze(image, self.gallery, self.threshold)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


def decode_image(contents: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file could not be decoded as an image.")
    return image


def main() -> None:
    st.set_page_config(page_title="Face Access Prototype", page_icon="🔐", layout="wide")
    st.title("Real-Time Face Detection & Recognition")
    st.caption("Local prototype using OpenCV YuNet detection and SFace embeddings.")
    st.warning(
        "Prototype only: face matching can be inaccurate and biased. Use only with "
        "informed consent; do not connect this demo to locks or production access decisions."
    )
    profile_message = st.session_state.pop("profile_message", None)
    if profile_message:
        st.success(profile_message)

    try:
        engine = get_engine()
        gallery = load_gallery(GALLERY_PATH)
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"Could not initialize the face recognition prototype: {error}")
        st.stop()
    embeddings_by_name = gallery_embeddings(gallery)

    threshold = st.sidebar.slider(
        "Cosine similarity threshold",
        min_value=0.20,
        max_value=0.80,
        value=0.363,
        step=0.001,
        help="Higher thresholds reduce false matches but can reject genuine matches.",
    )
    st.sidebar.metric("Enrolled identities", len(gallery))
    st.sidebar.caption("Profiles and embeddings are stored locally in data/gallery.json.")
    st.sidebar.markdown("---")
    st.sidebar.caption("Designed and developed by **Shibam**")

    live_tab, image_tab, profiles_tab = st.tabs(
        ["Live webcam", "Image / enrollment", "Manage profiles"]
    )

    with live_tab:
        st.subheader("Live recognition")
        st.write("Allow camera access in your browser to start the live video stream.")
        if not gallery:
            st.info("Enroll at least one face in Image / enrollment to test recognition.")
        webrtc_streamer(
            key="face-recognition",
            video_processor_factory=lambda: RecognitionProcessor(
                engine, embeddings_by_name, threshold
            ),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

    with image_tab:
        st.subheader("Analyze an image or enroll a face")
        uploaded = st.file_uploader(
            "Choose a face image",
            type=["jpg", "jpeg", "png", "bmp"],
            help="Use a clear, consented image. Enrollment stores only the face embedding.",
        )
        if uploaded is None:
            st.info("Upload an image to preview detections, test matching, or enroll a face.")
        else:
            try:
                image = decode_image(uploaded.getvalue())
                annotated, observations = engine.analyze(
                    image,
                    embeddings_by_name,
                    threshold,
                )
            except (ValueError, cv2.error) as error:
                st.error(f"Could not analyze this image: {error}")
            else:
                st.image(
                    annotated,
                    channels="BGR",
                    caption="Detected faces and match results",
                )
                if not observations:
                    st.warning("No face was detected. Try a clear, front-facing image.")
                else:
                    for index, observation in enumerate(observations, start=1):
                        label = observation.name or "Unknown"
                        st.write(
                            f"Face {index}: **{label}** — cosine similarity "
                            f"{observation.similarity:.3f}"
                        )
                        if observation.name:
                            details = [
                                (
                                    f"{field.replace('_', ' ').title()}: "
                                    f"{gallery[observation.name][field]}"
                                )
                                for field in PROFILE_FIELDS
                                if gallery[observation.name][field]
                            ]
                            if details:
                                st.caption(" · ".join(details))

                    st.divider()
                    st.markdown("#### Enroll a face")
                    name = st.text_input("Identity label", max_chars=80)
                    face_index = st.selectbox(
                        "Face to enroll",
                        options=range(len(observations)),
                        format_func=lambda index: f"Face {index + 1}",
                    )
                    if st.button("Save face embedding", type="primary"):
                        try:
                            add_embedding(
                                GALLERY_PATH,
                                name,
                                observations[face_index].embedding,
                            )
                        except (OSError, ValueError) as error:
                            st.error(f"Could not save this embedding: {error}")
                        else:
                            st.success(f"Saved an embedding for {name.strip()}.")
                            st.rerun()

    with profiles_tab:
        st.subheader("Manage enrolled profiles")
        if not gallery:
            st.info("Enroll a face first; its profile will appear here.")
        else:
            selected_name = st.selectbox("Profile", options=list(gallery))
            profile = gallery[selected_name]
            st.caption(
                f"{len(profile['embeddings'])} face sample(s) stored for this profile."
            )
            with st.form(f"edit-profile-{selected_name}"):
                new_name = st.text_input(
                    "Name",
                    value=selected_name,
                    max_chars=80,
                    key=f"profile-name-{selected_name}",
                )
                employee_id = st.text_input(
                    "Employee ID",
                    value=profile["employee_id"],
                    max_chars=80,
                    key=f"profile-employee-id-{selected_name}",
                )
                department = st.text_input(
                    "Department",
                    value=profile["department"],
                    max_chars=100,
                    key=f"profile-department-{selected_name}",
                )
                role = st.text_input(
                    "Role",
                    value=profile["role"],
                    max_chars=100,
                    key=f"profile-role-{selected_name}",
                )
                notes = st.text_area(
                    "Notes",
                    value=profile["notes"],
                    max_chars=500,
                    key=f"profile-notes-{selected_name}",
                )
                save_profile = st.form_submit_button("Save profile")

            if save_profile:
                try:
                    update_profile(
                        GALLERY_PATH,
                        selected_name,
                        new_name,
                        {
                            "employee_id": employee_id,
                            "department": department,
                            "role": role,
                            "notes": notes,
                        },
                    )
                except (OSError, ValueError) as error:
                    st.error(f"Could not update this profile: {error}")
                else:
                    st.session_state["profile_message"] = (
                        f"Saved profile for {new_name.strip()}."
                    )
                    st.rerun()


if __name__ == "__main__":
    main()

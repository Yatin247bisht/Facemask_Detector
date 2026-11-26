"""Streamlit presentation demo for the face-mask image classifier."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from facemask.data import LABEL_TO_CLASS
from facemask.live import annotate_frame, load_face_detector
from facemask.metadata import load_metadata
from facemask.model import load_saved_model
from facemask.paths import model_artifact_paths
from facemask.predict import interpret_probability, predict_probability
from facemask.webrtc import rtc_configuration


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH, METADATA_PATH = model_artifact_paths(PROJECT_ROOT)

st.set_page_config(
    page_title="Face-mask classifier",
    page_icon="😷",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1120px; padding-top: 2rem; padding-bottom: 3rem; }
    .hero {
        padding: 2rem 2.2rem; border-radius: 20px;
        background: linear-gradient(120deg, #123E3A 0%, #167D75 100%);
        color: #FFFFFF; margin-bottom: 1.4rem;
    }
    .hero h1 { color: #FFFFFF; margin: 0 0 .45rem 0; font-size: 2.25rem; }
    .hero p { color: #E4F4F1; margin: 0; font-size: 1.04rem; }
    .result-card {
        padding: 1.2rem 1.4rem; border-radius: 16px;
        background: #FFFFFF; border: 1px solid #DDE7E4;
        margin: .5rem 0 1rem 0;
    }
    .eyebrow {
        color: #58716C; font-size: .78rem; font-weight: 700;
        letter-spacing: .08em; text-transform: uppercase;
    }
    .small-note { color: #58716C; font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the trained classifier…")
def get_model(model_path: str, image_size: int, modified_ns: int):
    del modified_ns
    return load_saved_model(model_path, image_size=image_size)


def display_training_metrics(metadata: dict) -> None:
    accuracy = metadata.get("test_accuracy")
    loss = metadata.get("test_loss")
    split_sizes = metadata.get("split_sizes", {})
    if accuracy is not None or loss is not None:
        metric_columns = st.columns(2)
        if accuracy is not None:
            metric_columns[0].metric("Held-out test accuracy", f"{float(accuracy):.1%}")
        if loss is not None:
            metric_columns[1].metric("Held-out test loss", f"{float(loss):.4f}")
    if isinstance(split_sizes, dict) and split_sizes:
        known_splits = {
            name: int(split_sizes[name])
            for name in ("train", "validation", "test")
            if name in split_sizes
        }
        if known_splits:
            with st.expander("Training data snapshot"):
                st.bar_chart(
                    {
                        "Split": list(known_splits),
                        "Images": list(known_splits.values()),
                    },
                    x="Split",
                    y="Images",
                    color="#167D75",
                )
                st.caption("Counts saved when this model was trained.")


with st.sidebar:
    st.markdown("## Demo guide")
    st.markdown(
        "1. Start **Live camera** and allow browser access.\n"
        "2. Upload a clear **cropped face image** for a still prediction.\n"
        "3. Compare the class scores and model snapshot."
    )
    st.divider()
    st.markdown("### What this demo does")
    st.caption(
        "Classifies one supplied image crop. It does not locate faces in a full scene "
        "or identify whether a mask is worn incorrectly."
    )
    st.caption(
        "Scores below the configured display threshold are shown as uncertain; "
        "even higher scores are uncalibrated model estimates, not guarantees."
    )
    st.markdown("### Privacy")
    st.caption("The upload is processed in memory for this prediction and is not saved by this app.")

st.markdown(
    """
    <div class="hero">
      <h1>😷 Face-mask classifier</h1>
      <p>Live face detection and optional mask classification, plus image upload predictions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

metadata = None
model = None
model_error = None
if MODEL_PATH.is_file():
    try:
        metadata = load_metadata(METADATA_PATH)
        model = get_model(
            str(MODEL_PATH), metadata["image_size"], MODEL_PATH.stat().st_mtime_ns
        )
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        model_error = str(exc)

st.subheader("Live camera")
st.caption(
    "Allow camera access to see face boxes in real time. If trained weights are available, "
    "each detected face is also classified as with mask or without mask."
)
camera_col, camera_help_col = st.columns([1.5, 0.8], gap="large")
with camera_col:
    try:
        import av
        import cv2
        from streamlit_webrtc import WebRtcMode, VideoProcessorBase, webrtc_streamer
    except ImportError:
        st.warning(
            "Live camera dependencies are not installed. Run "
            "`python -m pip install -r requirements-live-demo.txt`, then restart the app."
        )
    else:
        try:
            cv2, face_detector = load_face_detector(cv2)
        except RuntimeError as exc:
            st.error(str(exc))
        else:
            class FaceMaskVideoProcessor(VideoProcessorBase):
                def __init__(self):
                    self.face_detector = face_detector

                def recv(self, frame):
                    image = frame.to_ndarray(format="bgr24")
                    annotated, _ = annotate_frame(
                        image,
                        self.face_detector,
                        cv2,
                        model=model,
                        image_size=metadata["image_size"] if metadata else 128,
                        threshold=metadata["threshold"] if metadata else 0.5,
                        display_confidence_threshold=(
                            metadata["display_confidence_threshold"] if metadata else 0.8
                        ),
                    )
                    return av.VideoFrame.from_ndarray(annotated, format="bgr24")

            camera = webrtc_streamer(
                key="face-mask-live-camera",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=FaceMaskVideoProcessor,
                media_stream_constraints={"video": True, "audio": False},
                rtc_configuration=rtc_configuration(),
            )
            if camera.state.playing:
                st.success("Camera is live")
            else:
                st.info("Select **START** in the camera panel and allow browser camera access.")
with camera_help_col:
    st.markdown("#### What you will see")
    if model is not None and metadata is not None:
        st.success("Face detection and mask classification are ready.")
    elif model_error:
        st.warning(f"Face detection can still run; classifier unavailable: {model_error}")
    else:
        st.info("Face boxes work without weights. Classification appears after model training.")
    st.caption(
        "Face numbers and boxes are per-frame only, not person identities or persistent tracking. "
        "The dataset only supports with-mask / without-mask; it cannot judge incorrect fit. "
        "Scores below the configured display threshold show as uncertain. Frames are processed "
        "in memory and not saved."
    )
    st.caption(
        "If the panel stays blank, check browser camera permission and close other apps "
        "using the camera. Remote deployments may require WebRTC/TURN network configuration."
    )

st.divider()

left, right = st.columns([1.05, 0.95], gap="large")
with left:
    st.subheader("Try an image")
    uploaded_file = st.file_uploader(
        "Choose a face image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="For best results, upload one clearly visible, already-cropped face.",
    )
    if uploaded_file is not None:
        try:
            with Image.open(uploaded_file) as decoded:
                decoded.verify()
            uploaded_file.seek(0)
            with Image.open(uploaded_file) as decoded:
                image = decoded.convert("RGB")
            st.image(image, caption="Uploaded image", use_container_width=True)
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            image = None
            st.error(f"That file could not be opened as an image. Try another file. Details: {exc}")
    else:
        image = None
        st.info("Upload a face crop to see a prediction.")

with right:
    st.subheader("Prediction")
    if not MODEL_PATH.is_file():
        st.warning(
            "No trained model was found yet. Run the training command below, then refresh this page."
        )
    elif model_error:
        st.error(f"Model unavailable: {model_error}")
    else:
        st.success("Trained model loaded")

    if image is not None and model is not None and metadata is not None:
        try:
            probability = predict_probability(model, image, metadata["image_size"])
            threshold = metadata["threshold"]
            predicted_label, confidence, uncertain = interpret_probability(
                probability,
                threshold=threshold,
                display_confidence_threshold=metadata["display_confidence_threshold"],
            )
            predicted_name = LABEL_TO_CLASS[predicted_label].replace("_", " ")
            headline = (
                f"Uncertain · leans {predicted_name.title()}"
                if uncertain
                else predicted_name.title()
            )
            st.markdown(
                f"""
                <div class="result-card">
                  <div class="eyebrow">Model estimate</div>
                  <h2 style="margin:.35rem 0 0 0;">{headline}</h2>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if uncertain:
                st.warning(
                    f"Low separation: the model leans {predicted_name} at {confidence:.1%}, "
                    "but this is below the display threshold. Treat as uncertain."
                )
            st.metric("Top-class score (not calibrated)", f"{confidence:.1%}")
            st.progress(confidence, text="Top-class score (not a reliability guarantee)")
            st.markdown("**Class scores**")
            st.progress(1.0 - probability, text=f"Without mask · {(1.0 - probability):.1%}")
            st.progress(probability, text=f"With mask · {probability:.1%}")
            st.caption(
                f"Decision threshold: {threshold:.0%}; below {metadata['display_confidence_threshold']:.0%} "
                "top-class score, the app reports uncertainty. Scores are not calibrated and "
                "do not guarantee correctness."
            )
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Prediction failed: {exc}")
    elif image is not None and model is None:
        st.info("Once a trained model is available, this image can be classified here.")

    if metadata is not None:
        st.divider()
        st.markdown("### Model snapshot")
        display_training_metrics(metadata)

with st.expander("How to start the demo"):
    st.markdown(
        "From the project directory, install the dependencies, train once, and launch Streamlit:"
    )
    st.code(
        "python -m pip install -r requirements.txt\n"
        "python -m facemask.train\n"
        "python -m streamlit run app.py",
        language="powershell",
    )

st.divider()
st.markdown(
    '<p class="small-note">Educational demonstration only — not for medical, safety, '
    "or access-control decisions. The training dataset has only two labels: "
    "<code>with_mask</code> and <code>without_mask</code>.</p>",
    unsafe_allow_html=True,
)

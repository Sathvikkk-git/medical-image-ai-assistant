"""
Medical Image AI Assistant - Streamlit web interface.

Run with:   streamlit run app.py

Upload a Brain CT, Brain MRI, Lung CT or Lung X-ray image. The app
  1. classifies the image type with the Level-1 router model, then
  2. sends it to the Level-2 specialist model for that image type
and shows the diagnosis with class probabilities.

All model logic lives in pipeline.py; this file is only the user interface.
"""

import io

import streamlit as st
from PIL import Image

# --- Streamlit page configuration (must be the first Streamlit command) ---
st.set_page_config(
    page_title="Medical Image AI Assistant",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded",
)

import pipeline  # noqa: E402  (imports TensorFlow, so it comes after set_page_config)


# --------------------------------------------------------------------------- #
#  Load all five models once and cache them for every user / rerun            #
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading AI models (first run takes ~30-60 s)...")
def get_models():
    return pipeline.load_all_models()


models = get_models()

# --- Sidebar: model loading status ---
st.sidebar.subheader("Model Loading Status")
for spec in pipeline.ALL_SPECS:
    result = models.get(spec.key)
    if isinstance(result, Exception):
        level = "🔴 ERROR" if spec.key == pipeline.ROUTER.key else "🟠 WARNING"
        st.sidebar.markdown(f"**{level}:** {spec.display_name} failed to load: {result}")
    else:
        st.sidebar.markdown(f"🟢 {spec.display_name} model loaded.")
st.sidebar.markdown("---")

with st.sidebar.expander("How it works"):
    st.markdown(
        "**Level 1 – Router** (EfficientNetV2B0) detects the image type: "
        "Brain CT, Brain MRI, Lung CT or Lung X-ray.\n\n"
        "**Level 2 – Specialist** model for that type gives the diagnosis:\n"
        "- Lung X-ray → Lung Opacity / Normal (EfficientNetV2B0)\n"
        "- Lung CT → Normal / Tumor (MobileNetV2)\n"
        "- Brain MRI → Healthy / Tumor (custom CNN)\n"
        "- Brain CT → No Stroke / Stroke (Xception)"
    )


# --------------------------------------------------------------------------- #
#  Main page                                                                   #
# --------------------------------------------------------------------------- #
st.title("⚕️ Medical Image AI Assistant")
st.markdown(
    "Upload a medical image to automatically **classify its type** (CT, MRI, X-ray) "
    "and receive a **specialized diagnostic prediction** using deep learning models."
)
st.markdown("---")

uploaded_file = st.file_uploader(
    "Upload an image for analysis",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
)

if uploaded_file is None:
    st.info("Upload an image file (JPG, JPEG, PNG, BMP or TIF) to get started!")
else:
    try:
        image_pil = Image.open(io.BytesIO(uploaded_file.getvalue()))
        image_pil.load()
    except Exception as exc:
        st.error(f"Could not read this file as an image: {exc}")
        st.stop()

    st.subheader("Uploaded Image")
    st.image(image_pil, caption=f"Original: {uploaded_file.name}", use_container_width=True)
    st.markdown("---")

    st.subheader("Classification Results")

    router_model = models.get(pipeline.ROUTER.key)
    if router_model is None or isinstance(router_model, Exception):
        st.error("Cannot proceed: the Image-Type Router model is not loaded. Check the sidebar.")
        st.stop()

    # ---------------- Step 1: which kind of scan is this? ----------------
    with st.spinner("Step 1/2: Classifying image type..."):
        image_type = pipeline.predict(router_model, image_pil, pipeline.ROUTER)

    type_name = pipeline.ROUTER_LABEL_NAMES.get(image_type.label, image_type.label)
    st.success(f"**Image Type Detected:** **`{type_name.upper()}`**")
    st.markdown("##### Type Prediction Confidence:")
    for label, prob in image_type.sorted_probabilities():
        st.write(f"**{pipeline.ROUTER_LABEL_NAMES.get(label, label)}:** `{prob:.2%}`")
        if label == image_type.label:
            st.progress(float(prob))

    st.markdown("---")

    # ---------------- Step 2: specialist diagnosis ----------------
    st.subheader("Deep Learning Diagnosis:")
    spec = pipeline.SPECIALISTS.get(image_type.label)
    specialist = models.get(image_type.label)

    if spec is None:
        st.info(f"No specialized model available for `{type_name}` yet.")
    elif specialist is None or isinstance(specialist, Exception):
        st.info(f"{spec.display_name} diagnosis model is not available.")
    else:
        with st.spinner(f"Step 2/2: Running the {spec.display_name} specialist model..."):
            diagnosis = pipeline.predict(specialist, image_pil, spec)

        st.metric(
            label=f"{spec.display_name} Diagnosis",
            value=diagnosis.label,
            delta=f"{diagnosis.confidence:.2%} confidence",
            delta_color="off",
        )
        st.markdown("###### Detailed Probabilities:")
        for label, prob in diagnosis.sorted_probabilities():
            st.write(f"- **{label}:** `{prob:.2%}`")
        st.caption(f"Model: {spec.architecture}")

st.markdown("---")
st.caption(
    "Disclaimer: This tool is for educational and research purposes only and should not be "
    "used for actual medical diagnosis. Consult a qualified medical professional for any "
    "health concerns."
)
st.caption("Developed by Sathvik Adimulam. © 2025")

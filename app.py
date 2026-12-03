
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import io
from PIL import Image
from pathlib import Path

# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="VisionAI | Intelligent Imaging",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_PATH = Path(__file__).parent / "best_model.keras"

CLASS_NAMES = [
    "COVID",
    "Normal",
    "Lung Opacity",
    "Viral Pneumonia"
]

MAX_FILE_SIZE = 10 * 1024 * 1024

# =========================================================
# 2. PREMIUM UI DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #101C23;
    --surface: #182831;
    --surface2: #20343D;
    --border: #30454D;
    --text: #E7F0EF;
    --muted: #9BACB0;
    --accent: #70C9B6;
    --accent-dark: #20473F;
}

.stApp {
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1250px;
    padding: 2rem 2rem 4rem;
}

#MainMenu, footer, header {
    visibility: hidden;
}

h1, h2, h3, h4 {
    color: var(--text) !important;
    font-family: 'Manrope', sans-serif !important;
    letter-spacing: -0.8px;
}

p, li {
    color: var(--muted);
    line-height: 1.75;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 26px;
    font-weight: 800;
    letter-spacing: -1.4px;
    color: var(--text);
}

.brand span {
    color: var(--accent);
}

.brand-sub {
    color: var(--muted);
    font-size: 10px;
    letter-spacing: 2px;
    margin-top: 2px;
}

.header-status {
    color: var(--accent);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    text-align: right;
    padding-top: 12px;
}

.divider {
    border-bottom: 1px solid var(--border);
    margin: 22px 0 38px;
}

.eyebrow {
    color: var(--accent);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 15px;
}

.hero-title {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(36px, 5vw, 54px);
    font-weight: 700;
    line-height: 1.15;
    letter-spacing: -2px;
    color: var(--text);
}

.hero-desc {
    color: var(--muted);
    font-size: 15px;
    line-height: 1.8;
    max-width: 650px;
    margin-top: 15px;
}

.surface {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px;
    margin-bottom: 16px;
}

.surface-title {
    font-size: 15px;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 8px;
}

.section-label {
    color: var(--accent);
    font-size: 11px;
    letter-spacing: 1.6px;
    font-weight: 700;
    margin-bottom: 15px;
}

.metric {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    min-height: 105px;
}

.metric-label {
    font-size: 11px;
    color: var(--muted);
    letter-spacing: 1px;
    text-transform: uppercase;
}

.metric-value {
    color: var(--accent);
    font-size: 24px;
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
    margin-top: 9px;
}

.result {
    background: linear-gradient(125deg, #1B393B, #1B303C);
    border: 1px solid #416B64;
    border-radius: 14px;
    padding: 27px;
    margin-bottom: 18px;
}

.result-tag {
    color: var(--accent);
    font-size: 10px;
    letter-spacing: 1.5px;
    font-weight: 700;
}

.result-name {
    color: #EFF8F4;
    font-family: 'Manrope', sans-serif;
    font-size: 31px;
    font-weight: 700;
    margin: 12px 0;
}

.result-note {
    color: #B5CBC5;
    font-size: 13px;
}

.status-dot {
    display: inline-block;
    height: 7px;
    width: 7px;
    background: var(--accent);
    border-radius: 50%;
    margin-right: 7px;
}

.stButton > button {
    background: var(--accent);
    color: #102620;
    border: 1px solid var(--accent);
    border-radius: 8px;
    min-height: 45px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #8ADAC9;
    border-color: #8ADAC9;
    color: #102620;
    transform: translateY(-1px);
}

.stFileUploader {
    background: var(--surface);
    border: 1px dashed #53736D;
    border-radius: 12px;
    padding: 12px;
}

div[data-testid="stFileUploaderDropzone"] {
    background: var(--surface);
    border: none;
}

div[data-testid="stFileUploaderDropzone"] button {
    background: var(--accent-dark);
    color: var(--accent);
    border: 1px solid #53736D;
}

div[data-testid="stProgressBar"] {
    background: var(--surface2);
    border-radius: 10px;
}

div[data-testid="stProgressBar"] > div > div {
    background: var(--accent);
    border-radius: 10px;
}

div[role="radiogroup"] {
    gap: 8px;
}

div[role="radiogroup"] label {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 15px;
    color: var(--text);
}

div[role="radiogroup"] label:has(input:checked) {
    background: var(--accent-dark);
    border-color: var(--accent);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 18px;
    border-bottom: 1px solid var(--border);
}

.stTabs [data-baseweb="tab"] {
    color: var(--muted);
}

.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
}

div[data-testid="stAlert"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    color: var(--text);
}

div[data-testid="stImage"] img {
    border-radius: 10px;
    border: 1px solid var(--border);
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
}

.footer {
    border-top: 1px solid var(--border);
    padding-top: 22px;
    margin-top: 55px;
    color: var(--muted);
    font-size: 12px;
    line-height: 1.9;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# =========================================================
# 4. PREPROCESSING
# =========================================================

def preprocess_image(image_bytes):

    image = tf.io.decode_image(
        image_bytes,
        channels=1,
        expand_animations=False
    )

    image = tf.image.resize(
        image,
        [224, 224],
        method="bilinear"
    )

    image = tf.image.grayscale_to_rgb(image)

    image = tf.cast(image, tf.float32)

    image = tf.keras.applications.mobilenet_v2.preprocess_input(
        image
    )

    return tf.expand_dims(image, axis=0)


# =========================================================
# 5. SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "result" not in st.session_state:
    st.session_state.result = None

if "uploaded_name" not in st.session_state:
    st.session_state.uploaded_name = None


# =========================================================
# 6. HEADER
# =========================================================

header1, header2 = st.columns([3, 1])

with header1:
    st.markdown("""
    <div class="brand">Vision<span>AI</span></div>
    <div class="brand-sub">INTELLIGENT IMAGING · CLEARER INSIGHTS</div>
    """, unsafe_allow_html=True)

with header2:
    st.markdown("""
    <div class="header-status">
    <span class="status-dot"></span>
    RESEARCH PLATFORM
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


# =========================================================
# 7. HERO
# =========================================================

st.markdown("""
<div class="eyebrow">COMPUTER VISION / MEDICAL IMAGING</div>

<div class="hero-title">
Intelligent imaging.<br>
Clearer insights.
</div>

<div class="hero-desc">
Explore chest X-ray patterns through deep learning.
VisionAI uses a MobileNetV2-based classification model
to analyse images across four research categories.
</div>
""", unsafe_allow_html=True)

st.write("")


# =========================================================
# 8. NAVIGATION
# =========================================================

page = st.radio(
    "Navigation",
    [
        "Image Analysis",
        "Model Insights",
        "Methodology",
        "Analysis History"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


# =========================================================
# 9. IMAGE ANALYSIS
# =========================================================

if page == "Image Analysis":

    st.markdown("## Image Analysis")

    st.caption(
        "Upload a frontal chest X-ray image to begin your analysis."
    )

    left, right = st.columns(
        [1.05, 0.95],
        gap="large"
    )

    with left:

        st.markdown(
            '<div class="section-label">01 / IMAGE INPUT</div>',
            unsafe_allow_html=True
        )

        uploaded = st.file_uploader(
            "Upload chest X-ray",
            type=["jpg", "jpeg", "png"],
            help="JPG and PNG supported. Maximum file size: 10 MB."
        )

        if uploaded:

            image_bytes = uploaded.getvalue()

            if len(image_bytes) > MAX_FILE_SIZE:
                st.error("Image exceeds the 10 MB limit.")
                st.stop()

            try:
                original = Image.open(
                    io.BytesIO(image_bytes)
                ).convert("RGB")
            except Exception:
                st.error("Invalid image file.")
                st.stop()

            if st.session_state.uploaded_name != uploaded.name:
                st.session_state.result = None
                st.session_state.uploaded_name = uploaded.name

            st.image(
                original,
                use_container_width=True
            )

            st.caption(
                f"{uploaded.name} · {original.width} × {original.height} px"
            )

            analyse = st.button(
                "Analyse Image  →",
                use_container_width=True
            )

            if analyse:

                try:
                    with st.spinner(
                        "Processing image and running AI analysis..."
                    ):

                        model = load_model()

                        processed = preprocess_image(
                            image_bytes
                        )

                        predictions = model.predict(
                            processed,
                            verbose=0
                        )[0]

                        if len(predictions) != 4:
                            raise ValueError(
                                "Model output must contain four classes."
                            )

                        if not np.isfinite(predictions).all():
                            raise ValueError(
                                "Invalid model output."
                            )

                        index = int(np.argmax(predictions))

                        result = {
                            "class": CLASS_NAMES[index],
                            "scores": predictions.tolist(),
                            "filename": uploaded.name,
                            "preview": original
                        }

                        st.session_state.result = result

                        st.session_state.history.insert(
                            0,
                            {
                                "filename": uploaded.name,
                                "prediction": result["class"],
                                "score": float(predictions[index]) * 100
                            }
                        )

                        st.session_state.history = (
                            st.session_state.history[:10]
                        )

                except Exception as e:
                    st.error(f"Analysis failed: {e}")

        else:
            st.markdown("""
            <div class="surface" style="text-align:center;padding:40px 15px;">
                <div style="font-size:38px;color:#70C9B6;">◈</div>
                <div class="surface-title">Ready for image input</div>
                <p>Upload an image to start exploring the model output.</p>
            </div>
            """, unsafe_allow_html=True)

    with right:

        st.markdown(
            '<div class="section-label">02 / MODEL OUTPUT</div>',
            unsafe_allow_html=True
        )

        result = st.session_state.result

        if result:

            top_score = max(result["scores"]) * 100

            st.markdown(f"""
            <div class="result">
                <div class="result-tag">PREDICTED CLASS</div>
                <div class="result-name">{result["class"]}</div>
                <div class="result-note">
                    Highest model output score: {top_score:.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

            c1, c2 = st.columns(2)

            with c1:
                st.markdown(f"""
                <div class="metric">
                    <div class="metric-label">Top class</div>
                    <div class="metric-value">{result["class"]}</div>
                </div>
                """, unsafe_allow_html=True)

            with c2:
                st.markdown(f"""
                <div class="metric">
                    <div class="metric-label">Highest score</div>
                    <div class="metric-value">{top_score:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            st.write("")

            st.markdown("**Class-wise output scores**")

            for name, score in zip(
                CLASS_NAMES,
                result["scores"]
            ):

                col1, col2 = st.columns([3, 1])

                with col1:
                    st.markdown(f"**{name}**")

                with col2:
                    st.markdown(
                        f"<div style='text-align:right;color:#70C9B6;font-weight:700'>{score*100:.1f}%</div>",
                        unsafe_allow_html=True
                    )

                st.progress(
                    float(np.clip(score, 0, 1))
                )

        else:

            st.markdown("""
            <div class="surface" style="min-height:230px;">
                <div class="result-tag">AWAITING ANALYSIS</div>
                <div class="result-name" style="font-size:23px;">
                    No results yet
                </div>
                <p>
                Your predicted category and output scores
                will appear here after analysis.
                </p>
            </div>
            """, unsafe_allow_html=True)

    if st.session_state.result:

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        st.markdown("### Detailed Results")

        result = st.session_state.result

        chart_data = pd.DataFrame({
            "Category": CLASS_NAMES,
            "Score (%)": [
                score * 100 for score in result["scores"]
            ]
        }).set_index("Category")

        st.bar_chart(
            chart_data,
            horizontal=True,
            color="#70C9B6"
        )

        with st.expander("View uploaded image details"):
            st.image(
                result["preview"],
                width=400,
                caption=result["filename"]
            )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    st.markdown("**Research and medical disclaimer**")

    st.warning(
        "VisionAI is an educational research prototype, not a medical "
        "device. Its output scores are not calibrated clinical probabilities. "
        "Never use its predictions to diagnose, rule out or treat a disease. "
        "Consult a qualified healthcare professional."
    )


# =========================================================
# 10. MODEL INSIGHTS
# =========================================================

elif page == "Model Insights":

    st.markdown("## Model Insights")

    st.caption(
        "An overview of the trained deep learning architecture."
    )

    c1, c2, c3 = st.columns(3)

    metrics = [
        ("Architecture", "MobileNetV2"),
        ("Input resolution", "224 × 224"),
        ("Output classes", "04")
    ]

    for col, (label, value) in zip(
        [c1, c2, c3],
        metrics
    ):
        with col:
            st.markdown(f"""
            <div class="metric">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")

    st.markdown("### Classification Categories")

    for i, name in enumerate(CLASS_NAMES, 1):

        st.markdown(f"""
        <div class="surface" style="padding:16px 20px;">
            <span style="color:#70C9B6;font-weight:700;">
                0{i}
            </span>
            &nbsp;&nbsp; {name}
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.markdown("### Network Architecture")

    st.markdown("""
    <div class="surface">
        <div class="section-label">MODEL PIPELINE</div>
        <p>01 &nbsp; Input Layer — 224 × 224 × 3</p>
        <p>02 &nbsp; MobileNetV2 — Feature Extraction</p>
        <p>03 &nbsp; Global Average Pooling</p>
        <p>04 &nbsp; Dropout — 30%</p>
        <p>05 &nbsp; Dense — 4 Output Neurons</p>
        <p>06 &nbsp; Softmax Classification</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Load model information"):

        try:
            model = load_model()

            st.success("Model loaded successfully.")

            st.write("Input shape:", model.input_shape)
            st.write("Output shape:", model.output_shape)
            st.write("Total parameters:", f"{model.count_params():,}")

        except Exception as e:
            st.error(str(e))


# =========================================================
# 11. METHODOLOGY
# =========================================================

elif page == "Methodology":

    st.markdown("## Methodology")

    st.caption(
        "The processing workflow used before model inference."
    )

    steps = [
        ("01", "Image Acquisition",
         "Upload a chest X-ray in JPG or PNG format."),

        ("02", "Grayscale Conversion",
         "Convert the image into a single grayscale channel."),

        ("03", "Image Resizing",
         "Resize the image to 224 × 224 pixels."),

        ("04", "RGB Conversion",
         "Convert the grayscale image into three channels."),

        ("05", "Normalization",
         "Apply MobileNetV2 preprocessing to the pixel values."),

        ("06", "Classification",
         "Generate four class scores using the trained model.")
    ]

    for number, title, description in steps:

        st.markdown(f"""
        <div class="surface">
            <div class="section-label">STEP {number}</div>
            <div class="surface-title">{title}</div>
            <p>{description}</p>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 12. ANALYSIS HISTORY
# =========================================================

elif page == "Analysis History":

    st.markdown("## Analysis History")

    st.caption(
        "Recent analyses from your current browser session."
    )

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        history_df.columns = [
            "File",
            "Predicted Category",
            "Highest Score (%)"
        ]

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        if st.button("Clear analysis history"):

            st.session_state.history = []
            st.session_state.result = None
            st.rerun()

    else:

        st.markdown("""
        <div class="surface">
            <div class="surface-title">No previous analyses</div>
            <p>
            Your recent analysis activity will appear here.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 13. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <div class="brand">Vision<span>AI</span></div>
    <br>
    Intelligent Imaging · Clearer Insights
    <br>
    Built using TensorFlow · MobileNetV2 · Streamlit
    <br><br>
    Academic Research Project · Not intended for clinical diagnosis
</div>
""", unsafe_allow_html=True)

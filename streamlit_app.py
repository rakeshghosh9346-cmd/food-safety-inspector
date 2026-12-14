
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import io
import os
import uuid
import datetime
from fpdf import FPDF

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="SafeBite Food Safety Inspector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# PREMIUM GREEN / WHITE / BLACK DESIGN
# =====================================================

st.markdown("""
<style>
#MainMenu, footer, header {
    visibility: hidden;
}

.stApp {
    background: #101A15;
    color: #F5FFF8;
}

.block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4, p, label, li {
    color: #F5FFF8 !important;
}

.sb-hero {
    background: linear-gradient(120deg, #064E32, #16834A);
    padding: 32px;
    border-radius: 22px;
    margin-bottom: 22px;
    box-shadow: 0 8px 25px #00000055;
}

.sb-hero h1 {
    color: white !important;
    font-size: 2.1rem;
    margin-bottom: 8px;
}

.sb-hero p {
    color: #E0FCEB !important;
}

.sb-card {
    background: #1C2923;
    border: 1px solid #31513F;
    padding: 22px;
    border-radius: 18px;
    min-height: 150px;
    margin-bottom: 12px;
}

.sb-card h3 {
    color: #70E69A !important;
}

.sb-card p {
    color: #D6E8DC !important;
}

div[data-testid="stRadio"] {
    background: #17241C;
    padding: 16px;
    border-radius: 16px;
    border: 1px solid #31513F;
    margin-bottom: 20px;
}

div[role="radiogroup"] {
    display: flex;
    flex-direction: column;
    gap: 8px;
}

div[role="radiogroup"] label {
    background: #1C2923;
    border: 1px solid #31513F;
    border-radius: 10px;
    padding: 12px;
    width: 100%;
}

div[role="radiogroup"] label:has(input:checked) {
    background: #14532D;
    border-color: #4ADE80;
}

.stButton > button,
.stDownloadButton > button {
    background: #16834A;
    color: white;
    border: none;
    border-radius: 11px;
    min-height: 45px;
    font-weight: 700;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #11683B;
    color: white;
}

div[data-testid="stFileUploader"],
div[data-testid="stCameraInput"],
div[data-testid="stMetric"] {
    background: #1C2923;
    border: 1px solid #31513F;
    border-radius: 14px;
    padding: 12px;
}

hr {
    border-color: #31513F;
}

.sb-footer {
    text-align: center;
    color: #A7BDAE;
    padding: 20px;
    font-size: 13px;
}

@media(max-width: 600px) {
    .sb-hero {
        padding: 20px;
    }
    .sb-hero h1 {
        font-size: 1.5rem;
    }
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# CONSTANTS
# =====================================================

FRESHNESS = [
    "Fit for Consumption (Safe)",
    "Unfit for Consumption (Spoiled / Risk Detected)"
]

FOOD_KEYWORDS = {
    "food", "dish", "meal", "soup", "curry", "pizza",
    "burger", "bread", "fruit", "vegetable", "meat",
    "poultry", "chicken", "fish", "seafood", "rice",
    "noodle", "pasta", "salad", "banana", "apple",
    "orange", "lemon", "broccoli", "cauliflower",
    "cabbage", "carrot", "potato", "mushroom", "egg",
    "cake", "sandwich", "hotdog", "cookie", "tomato",
    "pepper", "pineapple", "mango", "strawberry"
}

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================================
# SESSION STORAGE
# =====================================================

if "safe_bite_report" not in st.session_state:
    st.session_state.safe_bite_report = None

if "safe_bite_pdf" not in st.session_state:
    st.session_state.safe_bite_pdf = None

if "safe_bite_image" not in st.session_state:
    st.session_state.safe_bite_image = None

if "safe_bite_history" not in st.session_state:
    st.session_state.safe_bite_history = []

if "safe_bite_selected_image" not in st.session_state:
    st.session_state.safe_bite_selected_image = None

# =====================================================
# AI MODEL LOADING - ONLY WHEN REQUIRED
# =====================================================

@st.cache_resource
def load_food_detector():

    weights = models.MobileNet_V3_Small_Weights.DEFAULT

    model = models.mobilenet_v3_small(weights=weights)
    model.eval()

    return model, weights.meta["categories"]


class MultiTaskFoodModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.backbone = models.mobilenet_v3_small(
            weights=None
        )

        features = self.backbone.classifier[0].in_features

        self.backbone.classifier = nn.Identity()

        self.cuisine_head = nn.Linear(features, 7)
        self.freshness_head = nn.Linear(features, 2)

    def forward(self, x):

        features = self.backbone(x)

        return (
            self.cuisine_head(features),
            self.freshness_head(features)
        )


@st.cache_resource
def load_quality_model():

    model = MultiTaskFoodModel()

    weight_path = "multitask_food_weights.pth"

    if not os.path.exists(weight_path):
        raise FileNotFoundError(
            "multitask_food_weights.pth was not found. "
            "Please upload the trained model weights to GitHub."
        )

    state = torch.load(
        weight_path,
        map_location="cpu"
    )

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state)
    model.eval()

    return model


# =====================================================
# FOOD VERIFICATION
# =====================================================

def verify_is_food(image):

    detector, categories = load_food_detector()

    tensor = TRANSFORM(image).unsqueeze(0)

    with torch.no_grad():

        output = detector(tensor)

        probs = torch.softmax(output, dim=1)[0]

        top_indices = torch.topk(
            probs,
            k=5
        ).indices.tolist()

    for index in top_indices:

        label = categories[index].lower().replace("_", " ")

        for keyword in FOOD_KEYWORDS:

            if keyword in label:
                return True, label

    label = categories[top_indices[0]].lower()

    return False, label


# =====================================================
# VISUAL CONDITION ANALYSIS
# =====================================================

def analyze_visual_decay(image):

    img = np.array(
        image.resize((128, 128))
    ).astype(np.float32) / 255.0

    red = img[:, :, 0]
    green = img[:, :, 1]
    blue = img[:, :, 2]

    maximum = np.maximum(
        np.maximum(red, green),
        blue
    )

    minimum = np.minimum(
        np.minimum(red, green),
        blue
    )

    saturation = np.where(
        maximum == 0,
        0,
        (maximum - minimum) / (maximum + 1e-6)
    )

    avg_saturation = float(np.mean(saturation))

    dark_patches = np.mean(
        (maximum < 0.28) & (saturation < 0.25)
    )

    reasons = []
    score = 0.0

    if dark_patches > 0.06:
        score += 0.55
        reasons.append(
            "Concentrated dark patches or discoloration detected."
        )

    if avg_saturation < 0.25:
        score += 0.35
        reasons.append(
            "Low color saturation observed."
        )

    return score, reasons


# =====================================================
# PDF REPORT
# =====================================================

def generate_pdf_report(
    audit_id,
    timestamp,
    verdict,
    confidence,
    is_fit,
    reasons,
    image
):

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_fill_color(6, 78, 50)
    pdf.rect(0, 0, 210, 38, "F")

    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 17)

    pdf.cell(
        0, 14,
        "SAFE BITE FOOD INSPECTION REPORT",
        align="C",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    pdf.set_font("Helvetica", "", 10)

    pdf.cell(
        0, 7,
        "AI-Assisted Visual Screening",
        align="C",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    pdf.ln(12)

    pdf.set_text_color(20, 40, 30)
    pdf.set_font("Helvetica", "B", 12)

    pdf.cell(
        0, 10,
        "Inspection Details",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    details = [
        ("Audit ID", audit_id),
        ("Date & Time", timestamp),
        ("Verdict", verdict),
        ("Confidence", f"{confidence:.1f}%"),
        ("Inspection Type", "Visual Image Screening")
    ]

    for label, value in details:

        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(55, 9, label, border=1)

        pdf.set_font("Helvetica", "", 10)
        pdf.cell(
            125, 9, str(value),
            border=1,
            new_x="LMARGIN",
            new_y="NEXT"
        )

    pdf.ln(8)

    pdf.set_font("Helvetica", "B", 12)

    pdf.cell(
        0, 9,
        "Inspected Food Image",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    buffer = io.BytesIO()

    image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)

    pdf.image(
        buffer,
        x=15,
        y=pdf.get_y(),
        w=75
    )

    pdf.ln(65)

    pdf.set_font("Helvetica", "B", 12)

    pdf.cell(
        0, 9,
        "Visual Observations",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    pdf.set_font("Helvetica", "", 10)

    observation = (
        " ".join(reasons)
        if reasons
        else "No obvious visual warning was detected."
    )

    pdf.multi_cell(180, 6, observation)

    pdf.ln(5)

    pdf.set_font("Helvetica", "I", 8)

    pdf.multi_cell(
        180, 5,
        "Disclaimer: This is an AI-assisted visual screening report. "
        "It cannot detect bacteria, toxins, or guarantee food safety."
    )

    return bytes(pdf.output())


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="sb-hero">
    <div style="letter-spacing:3px;font-size:12px;color:#D1FAE5;">
        FOOD QUALITY • VISUAL SCREENING
    </div>
    <h1>🛡️ SafeBite Food Safety Inspector</h1>
    <p>
        AI-assisted visual food inspection platform.
        Inspect, review and download your reports.
    </p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# NAVIGATION
# =====================================================

page = st.radio(
    "Navigation",
    [
        "Home",
        "Camera & Upload",
        "AI Result",
        "Reports",
        "History",
        "About"
    ],
    format_func=lambda item: {
        "Home": "🏠  Home",
        "Camera & Upload": "📷  Camera Access & Upload",
        "AI Result": "🔬  AI Result",
        "Reports": "📄  Reports",
        "History": "🕘  History",
        "About": "ℹ️  About"
    }[item],
    horizontal=False,
    label_visibility="collapsed",
    key="safe_bite_navigation"
)

st.divider()

# =====================================================
# HOME
# =====================================================

if page == "Home":

    st.title("Welcome to SafeBite")

    st.write(
        "Your AI-assisted food inspection workspace."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="sb-card">
            <h3>📷 Camera</h3>
            <p>Capture or upload food images.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="sb-card">
            <h3>🤖 AI Analysis</h3>
            <p>Review AI-assisted visual screening.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="sb-card">
            <h3>📄 PDF Reports</h3>
            <p>Generate and download inspection reports.</p>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("How to use SafeBite")

    st.markdown("""
    1. Open Camera Access & Upload.
    2. Capture a photo or upload an image.
    3. Click Inspect Food.
    4. Open AI Result to view the analysis.
    5. Open Reports to download the PDF.
    6. Check previous inspections in History.
    """)

    st.info(
        "Camera permission is requested only when you open "
        "the Camera & Upload section."
    )

# =====================================================
# CAMERA & UPLOAD
# =====================================================

elif page == "Camera & Upload":

    st.title("📷 Camera Access & Image Upload")

    st.write(
        "Take a food photograph or select an existing image."
    )

    camera_file = st.camera_input(
        "Open camera and capture food image"
    )

    uploaded_file = st.file_uploader(
        "Or upload an image",
        type=["jpg", "jpeg", "png"],
        key="safe_bite_upload"
    )

    selected_file = (
        camera_file
        if camera_file is not None
        else uploaded_file
    )

    if selected_file is not None:

        try:

            image = Image.open(selected_file).convert("RGB")

            st.session_state.safe_bite_selected_image = image

            st.image(
                image,
                caption="Selected Food Image",
                use_container_width=True
            )

            if st.button(
                "🔍 Inspect Food",
                type="primary",
                use_container_width=True
            ):

                try:

                    with st.spinner("Loading AI model..."):

                        is_food, food_label = verify_is_food(image)

                    if not is_food:

                        st.error(
                            "This image may not contain a recognizable "
                            f"food item. Detected: {food_label}"
                        )

                    else:

                        with st.spinner("Analyzing food image..."):

                            quality_model = load_quality_model()

                            tensor = TRANSFORM(image).unsqueeze(0)

                            with torch.no_grad():

                                _, freshness_logits = quality_model(tensor)

                                probabilities = torch.softmax(
                                    freshness_logits,
                                    dim=1
                                )[0]

                                predicted = torch.argmax(
                                    probabilities
                                ).item()

                                model_confidence = (
                                    probabilities[predicted].item()
                                )

                            decay_score, reasons = (
                                analyze_visual_decay(image)
                            )

                            if predicted == 1 or decay_score > 0.3:

                                is_fit = False
                                verdict = FRESHNESS[1]

                                confidence = max(
                                    model_confidence,
                                    decay_score
                                ) * 100

                            else:

                                is_fit = True
                                verdict = FRESHNESS[0]

                                confidence = model_confidence * 100

                            audit_id = str(uuid.uuid4())[:8].upper()

                            timestamp = datetime.datetime.now().strftime(
                                "%d-%m-%Y %H:%M:%S"
                            )

                            pdf_data = generate_pdf_report(
                                audit_id,
                                timestamp,
                                verdict,
                                confidence,
                                is_fit,
                                reasons,
                                image
                            )

                            image_buffer = io.BytesIO()

                            image.save(
                                image_buffer,
                                format="JPEG",
                                quality=90
                            )

                            st.session_state.safe_bite_report = {
                                "audit_id": audit_id,
                                "timestamp": timestamp,
                                "verdict": verdict,
                                "confidence": confidence,
                                "is_fit": is_fit,
                                "reasons": reasons,
                                "food_name": food_label
                            }

                            st.session_state.safe_bite_pdf = pdf_data

                            st.session_state.safe_bite_image = (
                                image_buffer.getvalue()
                            )

                            st.session_state.safe_bite_history.append({
                                "audit_id": audit_id,
                                "timestamp": timestamp,
                                "verdict": verdict,
                                "confidence": confidence
                            })

                        st.success(
                            "Inspection completed successfully! "
                            "Open AI Result or Reports."
                        )

                except Exception as error:

                    st.error(
                        f"AI analysis could not complete: {error}"
                    )

                    st.info(
                        "Check that the model weights and requirements "
                        "are available in your GitHub repository."
                    )

        except Exception as error:

            st.error(f"Could not read image: {error}")

    else:

        st.info(
            "No image selected. Use the camera or upload a food image."
        )

# =====================================================
# AI RESULT
# =====================================================

elif page == "AI Result":

    st.title("🔬 AI Inspection Result")

    report = st.session_state.safe_bite_report

    if report is None:

        st.info(
            "No result available. First inspect an image "
            "from Camera & Upload."
        )

    else:

        st.caption(
            f"Audit ID: {report['audit_id']} | "
            f"{report['timestamp']}"
        )

        st.metric(
            "Detected Food",
            report["food_name"]
        )

        st.metric(
            "Model Confidence",
            f"{report['confidence']:.1f}%"
        )

        if report["is_fit"]:

            st.success(
                "✅ Visual screening did not flag this sample."
            )

        else:

            st.error(
                "⚠️ Possible visual spoilage risk detected."
            )

        if report["reasons"]:

            st.subheader("Visual Observations")

            for reason in report["reasons"]:
                st.write("• " + reason)

        if st.session_state.safe_bite_image is not None:

            st.image(
                st.session_state.safe_bite_image,
                caption="Inspected Food Sample",
                use_container_width=True
            )

        st.warning(
            "A photograph cannot detect bacteria, toxins or "
            "invisible food hazards. This is not a food safety certificate."
        )

# =====================================================
# REPORTS
# =====================================================

elif page == "Reports":

    st.title("📄 Inspection Reports")

    report = st.session_state.safe_bite_report

    if report is None:

        st.info(
            "No report available. Inspect a food image first."
        )

    else:

        st.subheader("Latest Inspection")

        st.write("**Audit ID:**", report["audit_id"])

        st.write("**Date:**", report["timestamp"])

        st.write("**Food:**", report["food_name"])

        st.write("**Result:**", report["verdict"])

        st.metric(
            "Confidence",
            f"{report['confidence']:.1f}%"
        )

        if report["is_fit"]:
            st.success("No visual spoilage flag.")
        else:
            st.error("Visual spoilage risk detected.")

        if st.session_state.safe_bite_image is not None:

            st.image(
                st.session_state.safe_bite_image,
                use_container_width=True
            )

        if st.session_state.safe_bite_pdf is not None:

            st.download_button(
                "⬇️ Download Inspection Report PDF",
                data=st.session_state.safe_bite_pdf,
                file_name=(
                    f"SafeBite_Report_{report['audit_id']}.pdf"
                ),
                mime="application/pdf",
                use_container_width=True
            )

    st.caption(
        "Reports are stored in the current Streamlit session only."
    )

# =====================================================
# HISTORY
# =====================================================

elif page == "History":

    st.title("🕘 Inspection History")

    history = st.session_state.safe_bite_history

    if not history:

        st.info("No inspection history available yet.")

    else:

        for item in reversed(history):

            with st.container(border=True):

                st.markdown(
                    f"### 🧾 Audit ID: {item['audit_id']}"
                )

                st.write("**Date:**", item["timestamp"])

                st.write("**Result:**", item["verdict"])

                st.write(
                    "**Confidence:**",
                    f"{item['confidence']:.1f}%"
                )

        if st.button("Clear Current Session History"):

            st.session_state.safe_bite_history = []
            st.rerun()

    st.caption(
        "History is stored only for the current Streamlit session. "
        "It is not a permanent database."
    )

# =====================================================
# ABOUT
# =====================================================

elif page == "About":

    st.title("ℹ️ About SafeBite")

    st.markdown("""
    <div class="sb-card">
        <h3>SafeBite Food Safety Inspector</h3>
        <p>
            An AI-assisted visual food inspection application
            designed to help users review food images.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Features")

    st.markdown("""
    - Camera access and image upload
    - AI-assisted food image classification
    - Visual condition analysis
    - PDF inspection report
    - Inspection history
    - Green and white premium interface
    """)

    st.warning(
        "SafeBite is an experimental visual screening tool. "
        "It is not a laboratory test and cannot guarantee food safety."
    )

    st.write(
        "**Developed by:** Rakesh Ghosh & Sayantan Chakraborty"
    )

# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<div class="sb-footer">
    © SafeBite Food Safety Inspector<br>
    AI-Assisted Visual Food Screening
</div>
""", unsafe_allow_html=True)


import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import io
import os
import datetime
import uuid
from fpdf import FPDF

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SafeBite Food Safety Inspector",
    page_icon="🛡️",
    layout="wide"
)

st.set_option("client.toolbarMode", "minimal")

# ---------------- PREMIUM DARK UI ----------------

st.markdown("""
<style>
#MainMenu, footer, header { display:none !important; }

[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
.stDeployButton {
    display:none !important;
}

.stApp {
    background:#111B17 !important;
    color:#E8F5EC !important;
}

.block-container {
    max-width:1180px;
    padding-top:1.5rem;
    padding-bottom:2rem;
}

h1,h2,h3,p,label,li {
    color:#E8F5EC !important;
}

.sb-hero {
    background:linear-gradient(120deg,#064E32,#16834A);
    padding:2rem 2.2rem;
    border-radius:22px;
    color:white;
    margin-bottom:1.2rem;
    box-shadow:0 10px 28px #00000030;
}

.sb-hero h1,.sb-hero p,.sb-hero span {
    color:white !important;
}

.sb-eyebrow {
    color:#D1FAE5 !important;
    font-size:.76rem;
    letter-spacing:.14em;
    font-weight:700;
}

.sb-card {
    background:#1C2923 !important;
    border:1px solid #31513F !important;
    border-radius:18px;
    padding:1.2rem;
    min-height:145px;
    color:#FFFFFF !important;
}

.sb-card h3 {
    margin-top:.3rem;
    color:#E8F5EC !important;
}

.sb-muted {
    color:#B8C9BE !important;
    font-size:.92rem;
}

div.stButton > button,
div.stDownloadButton > button {
    background:#16834A !important;
    color:white !important;
    border:0 !important;
    border-radius:11px;
    font-weight:700;
    min-height:2.7rem;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    background:#11683B !important;
    color:white !important;
}

[data-testid="stMetric"],
[data-testid="stFileUploader"],
[data-testid="stCameraInput"] {
    background:#1C2923 !important;
    border:1px solid #31513F !important;
    padding:1rem;
    border-radius:15px;
}

/* VERTICAL NAVIGATION BELOW HEADER */

[data-testid="stRadio"] {
    position:relative !important;
    background:transparent !important;
    border:none !important;
    box-shadow:none !important;
    padding:8px 0 !important;
    margin:0 0 15px 0 !important;
}

[data-testid="stRadio"] > label {
    display:none !important;
}

[data-testid="stRadio"] div[role="radiogroup"] {
    display:flex !important;
    flex-direction:column !important;
    gap:9px !important;
}

[data-testid="stRadio"] div[role="radiogroup"] label {
    background:#1C2923 !important;
    border:1px solid #31513F !important;
    border-radius:12px;
    padding:12px 16px;
    width:100%;
    min-height:48px;
    color:#E8F5EC !important;
}

[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background:#174D32 !important;
    border:1px solid #4ADE80 !important;
    color:#4ADE80 !important;
    font-weight:700;
}

hr {
    border-color:#31513F !important;
}

[data-testid="stAlert"] {
    border-radius:12px;
}

@media (max-width:600px) {
    .sb-hero {
        padding:1.25rem;
    }

    .sb-hero h1 {
        font-size:1.55rem;
    }
}
</style>
""", unsafe_allow_html=True)


# ---------------- CONSTANTS ----------------

FRESHNESS = [
    "Fit for Consumption (Safe)",
    "Unfit for Consumption (Spoiled / Risk Detected)"
]


# ---------------- FOOD DETECTION MODEL ----------------

@st.cache_resource
def load_food_detector():

    weights = models.MobileNet_V3_Small_Weights.DEFAULT

    model = models.mobilenet_v3_small(weights=weights)

    model.eval()

    categories = weights.meta["categories"]

    return model, categories


# ---------------- FOOD QUALITY MODEL ----------------

class MultiTaskFoodModel(nn.Module):

    def __init__(self, num_cuisines=7, num_freshness=2):

        super().__init__()

        self.backbone = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT
        )

        in_features = self.backbone.classifier[0].in_features

        self.backbone.classifier = nn.Identity()

        self.cuisine_head = nn.Linear(
            in_features,
            num_cuisines
        )

        self.freshness_head = nn.Linear(
            in_features,
            num_freshness
        )

    def forward(self, x):

        features = self.backbone(x)

        return (
            self.cuisine_head(features),
            self.freshness_head(features)
        )


@st.cache_resource
def load_quality_model():

    model = MultiTaskFoodModel()

    weights_path = "multitask_food_weights.pth"

    if os.path.exists(weights_path):

        try:

            state = torch.load(
                weights_path,
                map_location="cpu"
            )

            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]

            model.load_state_dict(
                state,
                strict=False
            )

        except Exception:
            pass

    model.eval()

    return model


detector_model, imagenet_classes = load_food_detector()

quality_model = load_quality_model()


# ---------------- IMAGE TRANSFORMATION ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------- FOOD KEYWORDS ----------------

FOOD_KEYWORDS = {
    "food", "dish", "meal", "soup", "curry", "pizza", "burger",
    "bread", "fruit", "vegetable", "meat", "poultry", "chicken",
    "mutton", "fish", "seafood", "rice", "noodle", "pasta",
    "salad", "banana", "apple", "orange", "lemon", "broccoli",
    "cauliflower", "cabbage", "carrot", "potato", "mushroom",
    "egg", "pie", "sandwich", "hotdog", "bagel", "pretzel",
    "cookie", "cake", "tart", "burrito", "taco", "spaghetti",
    "potpie", "dough", "guacamole", "consomme", "trifle",
    "ice cream"
}


def verify_is_food(tensor_img):

    with torch.no_grad():

        logits = detector_model(tensor_img)

        probs = torch.softmax(logits, dim=1)[0]

        top_indices = torch.topk(
            probs,
            k=5
        ).indices.tolist()

    for idx in top_indices:

        label = imagenet_classes[idx].lower().replace("_", " ")

        for kw in FOOD_KEYWORDS:

            if kw in label:

                return True, label

    detected_label = (
        imagenet_classes[top_indices[0]]
        .lower()
        .replace("_", " ")
    )

    return False, detected_label


# ---------------- VISUAL DECAY ANALYSIS ----------------

def analyze_visual_decay(image_pil):

    img_rgb = np.array(
        image_pil.resize((128, 128))
    ).astype(np.float32) / 255.0

    r = img_rgb[:, :, 0]
    g = img_rgb[:, :, 1]
    b = img_rgb[:, :, 2]

    cmax = np.maximum(np.maximum(r, g), b)

    cmin = np.minimum(np.minimum(r, g), b)

    delta = cmax - cmin

    sat = np.where(
        cmax == 0,
        0,
        delta / (cmax + 1e-6)
    )

    avg_sat = float(np.mean(sat))

    decay_patches = np.sum(
        (cmax < 0.28) & (sat < 0.25)
    ) / (128 * 128)

    reasons = []

    spoilage_score = 0.0

    if decay_patches > 0.06:

        spoilage_score += 0.55

        reasons.append(
            "Concentrated discoloration or dark patches detected."
        )

    if avg_sat < 0.25:

        spoilage_score += 0.35

        reasons.append(
            "Low color saturation observed in the image."
        )

    return spoilage_score, reasons


# ---------------- PDF REPORT GENERATION ----------------

def generate_pdf_report(
    audit_id,
    timestamp,
    verdict_str,
    conf_score,
    is_fit,
    reasons,
    image_pil
):

    pdf = FPDF(format="A4")

    pdf.set_auto_page_break(
        auto=True,
        margin=15
    )

    pdf.add_page()

    pdf.set_fill_color(30, 41, 59)

    pdf.rect(0, 0, 210, 36, "F")

    pdf.set_text_color(255, 255, 255)

    pdf.set_font("Helvetica", "B", 18)

    pdf.cell(
        0,
        14,
        "FOOD QUALITY & HYGIENE AUDIT REPORT",
        align="C",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    pdf.set_font("Helvetica", size=10)

    pdf.cell(
        0,
        6,
        "SafeBite Automated Visual Inspection",
        align="C",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    pdf.ln(12)

    status_bg = (
        (220, 252, 231)
        if is_fit
        else (254, 226, 226)
    )

    status_fg = (
        (22, 101, 52)
        if is_fit
        else (153, 27, 27)
    )

    pdf.set_fill_color(*status_bg)

    pdf.set_draw_color(*status_fg)

    pdf.set_line_width(0.5)

    pdf.rect(15, 42, 180, 16, "DF")

    pdf.set_xy(15, 44)

    pdf.set_text_color(*status_fg)

    pdf.set_font("Helvetica", "B", 14)

    summary_text = (
        "PASSED: Visual Screening"
        if is_fit
        else "WARNING: Spoilage Risk"
    )

    pdf.cell(
        180,
        12,
        summary_text,
        align="C",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    pdf.ln(12)

    pdf.set_text_color(30, 41, 59)

    pdf.set_font("Helvetica", "B", 11)

    pdf.cell(
        0,
        8,
        "Inspection Metadata:",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    metadata = [
        ("Audit Reference ID", str(audit_id)),
        ("Inspection Timestamp", str(timestamp)),
        ("Freshness Verdict", verdict_str),
        ("Analysis Confidence", f"{conf_score:.1f}%"),
        ("Inspection Type", "Visual Image Screening")
    ]

    for label, value in metadata:

        pdf.set_fill_color(248, 250, 252)

        pdf.set_font("Helvetica", "B", 10)

        pdf.set_text_color(71, 85, 105)

        pdf.cell(
            55,
            8,
            f"  {label}",
            border=1,
            fill=True
        )

        pdf.set_fill_color(255, 255, 255)

        pdf.set_font("Helvetica", "", 10)

        pdf.set_text_color(15, 23, 42)

        pdf.cell(
            125,
            8,
            f"  {value}",
            border=1,
            fill=True,
            new_x="LMARGIN",
            new_y="NEXT"
        )

    pdf.ln(8)

    pdf.set_font("Helvetica", "B", 11)

    pdf.cell(
        0,
        8,
        "Photographic Sample Evidence:",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    img_buf = io.BytesIO()

    image_pil.save(
        img_buf,
        format="JPEG",
        quality=90
    )

    img_buf.seek(0)

    current_y = pdf.get_y()

    pdf.image(
        img_buf,
        x=15,
        y=current_y,
        w=75
    )

    pdf.set_y(current_y + 60)

    pdf.ln(6)

    pdf.set_font("Helvetica", "B", 11)

    pdf.cell(
        0,
        8,
        "Visual Observations:",
        new_x="LMARGIN",
        new_y="NEXT"
    )

    pdf.set_font("Helvetica", "", 10)

    if reasons:

        diagnostics = " ".join(reasons)

    else:

        diagnostics = "No obvious visual warning was detected."

    pdf.multi_cell(
        180,
        6,
        diagnostics
    )

    pdf.ln(5)

    pdf.set_font("Helvetica", "I", 8)

    pdf.multi_cell(
        180,
        5,
        "Disclaimer: This is an AI-assisted visual screening "
        "report only. It cannot detect bacteria, toxins, or "
        "confirm that food is safe to consume."
    )

    return bytes(pdf.output())


# ---------------- SESSION STORAGE ----------------

if "safe_bite_report" not in st.session_state:

    st.session_state.safe_bite_report = None

if "safe_bite_pdf" not in st.session_state:

    st.session_state.safe_bite_pdf = None

if "safe_bite_image" not in st.session_state:

    st.session_state.safe_bite_image = None

if "safe_bite_history" not in st.session_state:

    st.session_state.safe_bite_history = []


# ---------------- PREMIUM HEADER ----------------

st.markdown(
    """
    <div class="sb-hero">
        <div class="sb-eyebrow">
            FOOD QUALITY • VISUAL SCREENING
        </div>

        <h1>🛡️ SafeBite Food Safety Inspector</h1>

        <p>
            AI-assisted visual inspection to help you
            make more informed food choices.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------- VERTICAL NAVIGATION ----------------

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
        "Camera & Upload": "📷  Camera",
        "AI Result": "🔬  Result",
        "Reports": "📄  Reports",
        "History": "🕘  History",
        "About": "ℹ️  About"
    }[item],
    horizontal=False,
    key="safe_bite_vertical_navigation",
    label_visibility="collapsed"
)

st.divider()


# ---------------- HOME PAGE ----------------

if page == "Home":

    st.subheader("Welcome to SafeBite")

    st.write(
        "Your workspace for AI-assisted food image screening."
    )

    home_a, home_b, home_c = st.columns(3)

    with home_a:

        st.markdown("""
        <div class="sb-card">
            <h3>📷 Camera & Upload</h3>
            <p class="sb-muted">
                Capture a photo or upload an existing food image.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with home_b:

        st.markdown("""
        <div class="sb-card">
            <h3>🔬 AI Result</h3>
            <p class="sb-muted">
                Review the latest screening result and visual observations.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with home_c:

        st.markdown("""
        <div class="sb-card">
            <h3>📄 PDF Report</h3>
            <p class="sb-muted">
                Download a PDF record of your latest inspection.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.write(
        "Inspect a food sample using your camera or upload "
        "an existing image. Your latest inspection result "
        "and PDF report will be available in Reports."
    )

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### 📷 Camera Inspection")

            st.write(
                "Open the camera only when you choose "
                "the Camera & Upload section."
            )

    with col2:

        with st.container(border=True):

            st.markdown("### 📄 Inspection Reports")

            st.write(
                "View your latest result and download "
                "its PDF report."
            )

    st.markdown("### How it works")

    st.markdown("""
    1. Open **Camera & Upload**.
    2. Take a food photo or choose an image.
    3. Tap **Inspect Food** to run the AI analysis.
    4. Open **Reports** to view the result and download the PDF.
    """)

    st.info(
        "Camera access is not requested on this Home page. "
        "It is requested only when you open Camera & Upload."
    )


# ---------------- CAMERA & UPLOAD PAGE ----------------

elif page == "Camera & Upload":

    st.subheader("Food Sample")

    st.write(
        "Take a photo now, or upload an existing JPG or PNG image."
    )

    camera_input = st.camera_input(
        "Open camera and take a food photo"
    )

    st.markdown("**Or upload an image**")

    file_input = st.file_uploader(
        "Choose a food image",
        type=["jpg", "jpeg", "png"],
        key="safe_bite_image_upload"
    )

    img_file = (
        camera_input
        if camera_input is not None
        else file_input
    )

    if img_file is not None:

        image = Image.open(img_file).convert("RGB")

        st.image(
            image,
            caption="Selected Food Sample",
            use_container_width=True
        )

        if st.button(
            "🔍 Inspect Food",
            type="primary",
            use_container_width=True,
            key="safe_bite_inspect_button"
        ):

            tensor_img = transform(image).unsqueeze(0)

            with st.spinner(
                "Checking whether the image contains food..."
            ):

                is_food, detected_item = verify_is_food(tensor_img)

            if not is_food:

                st.error(
                    f"Invalid target detected: {detected_item}. "
                    "Please select a photo of food, fruit, vegetables, or a meal."
                )

            else:

                with st.spinner(
                    "Analyzing food quality and visual condition..."
                ):

                    with torch.no_grad():

                        _, f_logits = quality_model(tensor_img)

                        f_probs = torch.softmax(
                            f_logits,
                            dim=1
                        )[0]

                        f_idx = torch.argmax(
                            f_logits,
                            dim=1
                        ).item()

                        model_conf = f_probs[f_idx].item()

                    decay_score, reasons = analyze_visual_decay(image)

                    if decay_score > 0.3 or f_idx == 1:

                        is_fit = False

                        f_pred = FRESHNESS[1]

                        final_conf = max(
                            model_conf,
                            decay_score
                        ) * 100

                    else:

                        is_fit = True

                        f_pred = FRESHNESS[0]

                        final_conf = model_conf * 100

                audit_id = str(uuid.uuid4())[:8].upper()

                timestamp = datetime.datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                pdf_bytes = generate_pdf_report(
                    audit_id,
                    timestamp,
                    f_pred,
                    final_conf,
                    is_fit,
                    reasons,
                    image
                )

                st.session_state.safe_bite_report = {
                    "audit_id": audit_id,
                    "timestamp": timestamp,
                    "verdict": f_pred,
                    "confidence": final_conf,
                    "is_fit": is_fit,
                    "reasons": reasons
                }

                st.session_state.safe_bite_pdf = pdf_bytes

                image_buffer = io.BytesIO()

                image.save(
                    image_buffer,
                    format="JPEG",
                    quality=90
                )

                st.session_state.safe_bite_image = (
                    image_buffer.getvalue()
                )

                st.session_state.safe_bite_history.append({
                    "audit_id": audit_id,
                    "timestamp": timestamp,
                    "verdict": f_pred,
                    "confidence": final_conf
                })

                st.success(
                    "Inspection completed. Open AI Result to review "
                    "the result, or Reports to download the PDF."
                )

    else:

        st.info(
            "No image selected yet. Use the camera or "
            "upload an image to begin."
        )


# ---------------- AI RESULT PAGE ----------------

elif page == "AI Result":

    st.subheader("AI Inspection Result")

    report = st.session_state.safe_bite_report

    if report is None:

        st.info(
            "No result is available yet. Open Camera & Upload "
            "and inspect a food image first."
        )

    else:

        st.caption(
            f"Audit ID: {report['audit_id']} • {report['timestamp']}"
        )

        if report["is_fit"]:

            st.success(
                "✅ Visual screening did not flag this sample"
            )

            st.write(
                "This does not guarantee that the food is safe to consume."
            )

        else:

            st.error(
                "⚠️ Visual spoilage risk detected"
            )

            st.write(
                "Avoid consuming questionable food. "
                "Image-only analysis cannot confirm food safety."
            )

        st.metric(
            "Model confidence",
            f"{report['confidence']:.1f}%"
        )

        if report["reasons"]:

            st.markdown("**Visual observations**")

            for reason in report["reasons"]:

                st.write(f"• {reason}")

        if st.session_state.safe_bite_image is not None:

            st.markdown("**Inspected sample**")

            st.image(
                st.session_state.safe_bite_image,
                width=420
            )

        st.warning(
            "SafeBite performs visual screening only. It cannot "
            "detect or rule out bacteria, toxins, or other invisible hazards."
        )


# ---------------- REPORTS PAGE ----------------

elif page == "Reports":

    st.subheader("Inspection Reports")

    report = st.session_state.safe_bite_report

    if report is None:

        st.info(
            "No inspection report is available yet. "
            "Go to Camera & Upload and inspect a food image first."
        )

    else:

        st.markdown("### Latest AI Result")

        if report["is_fit"]:

            st.success(
                "✅ Visual screening did not flag this sample"
            )

        else:

            st.error(
                "⚠️ Visual spoilage risk detected"
            )

        st.metric(
            "Model confidence",
            f"{report['confidence']:.1f}%"
        )

        for reason in report["reasons"]:

            st.write(f"• {reason}")

        if st.session_state.safe_bite_image is not None:

            st.image(
                st.session_state.safe_bite_image,
                width=420
            )

        st.warning(
            "Visual screening cannot detect or rule out bacteria, "
            "toxins, or other invisible hazards."
        )

        st.divider()

        st.markdown(
            f"**Audit ID:** `{report['audit_id']}`"
        )

        st.markdown(
            f"**Inspection time:** {report['timestamp']}"
        )

        if report["is_fit"]:

            st.success("✅ NO VISUAL SPOILAGE FLAG")

            st.markdown(
                "**Result:** Visual screening did not flag the sample. "
                "This is not a guarantee of food safety."
            )

        else:

            st.error("⚠️ VISUAL SPOILAGE RISK")

            st.markdown(
                "**Result:** Visual spoilage risk detected. "
                "Do not rely on an image-only assessment "
                "to determine food safety."
            )

        if report["reasons"]:

            st.markdown("**Visual observations**")

            for reason in report["reasons"]:

                st.write(f"• {reason}")

        if st.session_state.safe_bite_image is not None:

            st.markdown("**Inspected Sample**")

            st.image(
                st.session_state.safe_bite_image,
                use_container_width=True
            )

        if st.session_state.safe_bite_pdf is not None:

            st.download_button(
                label="⬇️ Download Inspection Report (PDF)",
                data=st.session_state.safe_bite_pdf,
                file_name=(
                    f"SafeBite_Audit_{report['audit_id']}.pdf"
                ),
                mime="application/pdf",
                use_container_width=True
            )

    st.caption(
        "Reports are kept in the current Streamlit session. "
        "They are not permanently stored in a database."
    )


# ---------------- HISTORY PAGE ----------------

elif page == "History":

    st.subheader("🕘 Inspection History")

    history = st.session_state.safe_bite_history

    if not history:

        st.info("No inspection history available yet.")

    else:

        for item in reversed(history):

            with st.container(border=True):

                st.write(f"**Audit ID:** {item['audit_id']}")

                st.write(f"**Date:** {item['timestamp']}")

                st.write(f"**Result:** {item['verdict']}")

                st.write(
                    f"**Confidence:** {item['confidence']:.1f}%"
                )

    st.caption(
        "History is stored only during the current session."
    )


# ---------------- ABOUT PAGE ----------------

elif page == "About":

    st.subheader("About SafeBite")

    st.write(
        "SafeBite Food Safety Inspector is an AI-assisted "
        "application for visual food-image screening."
    )

    st.markdown("""
    **Features**

    - Camera capture and image upload
    - AI-assisted food image classification
    - Basic visual discoloration screening
    - Downloadable PDF inspection report
    - Inspection history
    """)

    st.warning(
        "This application is not a laboratory test or certified "
        "food-safety assessment. A photo cannot establish "
        "microbiological safety."
    )

    st.caption(
        "Developed by Rakesh Ghosh & Sayantan Chakraborty"
    )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "© SafeBite Food Safety Inspector | AI-assisted visual screening"
)

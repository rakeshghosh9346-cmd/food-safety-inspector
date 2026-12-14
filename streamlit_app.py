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
#MainMenu, footer, header {
    display: none !important;
}

[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
.stDeployButton {
    display: none !important;
}

.stApp {
    background: #111B17 !important;
    color: #E8F5EC !important;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

h1, h2, h3, p, label, li {
    color: #E8F5EC !important;
}

.sb-hero {
    background: linear-gradient(120deg, #064E32, #16834A);
    padding: 2rem 2.2rem;
    border-radius: 22px;
    color: white;
    margin-bottom: 1.2rem;
    box-shadow: 0 10px 28px #00000030;
}

.sb-hero h1,
.sb-hero p,
.sb-hero span {
    color: white !important;
}

.sb-eyebrow {
    color: #D1FAE5 !important;
    font-size: .76rem;
    letter-spacing: .14em;
    font-weight: 700;
}

.sb-card {
    background: #1C2923 !important;
    border: 1px solid #31513F !important;
    border-radius: 18px;
    padding: 1.2rem;
    min-height: 145px;
    color: #FFFFFF !important;
}

.sb-card h3 {
    margin-top: .3rem;
    color: #E8F5EC !important;
}

.sb-muted {
    color: #B8C9BE !important;
    font-size: .92rem;
}

div.stButton > button,
div.stDownloadButton > button {
    background: #16834A !important;
    color: white !important;
    border: 0 !important;
    border-radius: 11px;
    font-weight: 700;
    min-height: 2.7rem;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    background: #11683B !important;
    color: white !important;
}

[data-testid="stMetric"],
[data-testid="stFileUploader"],
[data-testid="stCameraInput"] {
    background: #1C2923 !important;
    border: 1px solid #31513F !important;
    padding: 1rem;
    border-radius: 15px;
}

/* VERTICAL NAVIGATION */

[data-testid="stRadio"] {
    position: relative !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 8px 0 !important;
    margin: 0 0 15px 0 !important;
}

[data-testid="stRadio"] > label {
    display: none !important;
}

[data-testid="stRadio"] div[role="radiogroup"] {
    display: flex !important;
    flex-direction: column !important;
    gap: 9px !important;
}

[data-testid="stRadio"] div[role="radiogroup"] label {
    background: #1C2923 !important;
    border: 1px solid #31513F !important;
    border-radius: 12px;
    padding: 12px 16px;
    width: 100%;
    min-height: 48px;
    color: #E8F5EC !important;
}

[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: #174D32 !important;
    border: 1px solid #4ADE80 !important;
    color: #4ADE80 !important;
    font-weight: 700;
}

hr {
    border-color: #31513F !important;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

@media (max-width: 600px) {
    .sb-hero {
        padding: 1.25rem;
    }

    .sb-hero h1 {
        font-size: 1.55rem;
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

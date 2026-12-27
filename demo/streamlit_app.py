"""
CS446 Member 3 Gate 7: Streamlit demo.

WHAT:
    Upload knee X-ray -> predicted KL grade + probabilities + Grad-CAM.

WHY:
    Sir/viva demo must show the model working live, not only numbers.

RUN:
    streamlit run demo/streamlit_app.py

REAL MODEL LATER:
    Put best checkpoint path in sidebar, for example resnet18_best.pt.
    Without checkpoint, app uses untrained practice model and warns clearly.

IMPORTANT:
    Research demo only. Not medical advice, not a doctor replacement.
"""

import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

# Allow imports from neural/ when running from repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "neural"))

from custom_cnn import CustomCNN
from gradcam import GradCAM
from resnet18_finetune import ResNet18KL

GRADE_NAMES = {
    0: "KL0 - Normal",
    1: "KL1 - Doubtful",
    2: "KL2 - Mild",
    3: "KL3 - Moderate",
    4: "KL4 - Severe",
}


@st.cache_resource
def load_model(architecture, checkpoint_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (CustomCNN() if architecture == "custom"
             else ResNet18KL(pretrained=False)).to(device)
    loaded = False
    if checkpoint_path and Path(checkpoint_path).exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state)
        loaded = True
    model.eval()
    return model, device, loaded


def make_overlay(image_array, cam):
    height, width = image_array.shape
    cam_image = Image.fromarray((cam * 255).astype(np.uint8)).resize(
        (width, height), Image.BILINEAR)
    cam_resized = np.asarray(cam_image).astype(np.float32) / 255.0
    base = np.stack([image_array] * 3, axis=-1).astype(np.float32)
    red = np.zeros_like(base)
    red[..., 0] = 255.0
    alpha = (0.55 * cam_resized)[..., None]
    overlay = base * (1 - alpha) + red * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


def main():
    st.set_page_config(page_title="Knee OA KL Grade Demo", layout="wide")
    st.title("Knee Osteoarthritis KL Grade Demo")
    st.write(
        "Upload a knee X-ray. The model predicts Kellgren-Lawrence "
        "grade 0-4 with probabilities and a Grad-CAM heatmap."
    )
    st.warning(
        "Research demo only. This is not medical advice and does not "
        "replace a doctor."
    )

    architecture = st.sidebar.selectbox(
        "Model architecture", ["resnet18", "custom"])
    checkpoint_path = st.sidebar.text_input(
        "Checkpoint path", value="resnet18_best.pt")
    image_size = st.sidebar.selectbox("Image size", [224, 160, 128], index=0)

    model, device, loaded = load_model(architecture, checkpoint_path)
    if loaded:
        st.sidebar.success("Checkpoint loaded")
    else:
        st.sidebar.error(
            "Checkpoint not found. Untrained practice model is being used; "
            "predictions are not valid yet."
        )

    uploaded = st.file_uploader(
        "Upload knee X-ray", type=["png", "jpg", "jpeg"])

    if uploaded is None:
        st.info("Upload an X-ray image to start.")
        return

    image = Image.open(uploaded).convert("L").resize((image_size, image_size))
    image_array = np.asarray(image).astype(np.float32)
    tensor = torch.from_numpy(image_array / 255.0).unsqueeze(0).unsqueeze(0)

    target_layer = (model.block3 if architecture == "custom"
                    else model.backbone.layer4[-1])
    gradcam = GradCAM(model, target_layer)
    try:
        cam, predicted, probabilities = gradcam.generate(tensor.to(device))
    finally:
        gradcam.close()

    left, right = st.columns(2)
    with left:
        st.subheader("Uploaded X-ray")
        st.image(image, use_container_width=True)
    with right:
        st.subheader("Grad-CAM heatmap")
        st.image(make_overlay(image_array, cam), use_container_width=True)
        st.caption(
            "Red area influenced prediction most. Check joint/bone focus, "
            "not borders or text."
        )

    st.subheader(f"Prediction: {GRADE_NAMES[predicted]}")
    for grade in range(5):
        st.write(f"{GRADE_NAMES[grade]}: {probabilities[grade] * 100:.2f}%")
        st.progress(float(probabilities[grade]))


if __name__ == "__main__":
    main()
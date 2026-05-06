from io import BytesIO
from typing import Dict, List, Optional, Tuple

import streamlit as st
import torch
from PIL import Image

from face_model import (
    compute_embedding,
    cosine_similarity,
    get_device,
    load_model,
    load_templates,
    save_templates,
)


st.set_page_config(page_title="FaceID App", page_icon="🧠", layout="wide")

CHECKPOINT_PATH = "siamese_faceid_best.pth"
TEMPLATE_DB_PATH = "db/face_templates.pt"


@st.cache_resource
def get_runtime() -> Tuple[torch.nn.Module, torch.device]:
    device = get_device()
    model = load_model(CHECKPOINT_PATH, device)
    return model, device


def image_from_upload(uploaded_file) -> Optional[Image.Image]:
    if uploaded_file is None:
        return None
    return Image.open(uploaded_file).convert("RGB")


def image_from_camera(camera_file) -> Optional[Image.Image]:
    if camera_file is None:
        return None
    return Image.open(BytesIO(camera_file.getvalue())).convert("RGB")


def choose_input_image(prefix: str) -> Optional[Image.Image]:
    mode = st.radio(
        f"{prefix} input method",
        ["Upload", "Camera"],
        horizontal=True,
        key=f"{prefix}_mode",
    )

    if mode == "Upload":
        uploaded = st.file_uploader(
            f"Upload image for {prefix}",
            type=["jpg", "jpeg", "png"],
            key=f"{prefix}_upload",
        )
        return image_from_upload(uploaded)

    camera = st.camera_input(f"Capture image for {prefix}", key=f"{prefix}_camera")
    return image_from_camera(camera)


def register_user(
    name: str,
    images: List[Image.Image],
    model,
    device: torch.device,
    templates: Dict[str, torch.Tensor],
) -> None:
    embs = [compute_embedding(model, img, device) for img in images]
    template = torch.stack(embs, dim=0).mean(dim=0)
    template = torch.nn.functional.normalize(template, p=2, dim=0)
    templates[name] = template.cpu()
    save_templates(TEMPLATE_DB_PATH, templates)


def verify_claimed_identity(
    query_image: Image.Image,
    claimed_name: str,
    model,
    device: torch.device,
    templates: Dict[str, torch.Tensor],
    threshold: float,
) -> Tuple[bool, float]:
    query_emb = compute_embedding(model, query_image, device)
    score = cosine_similarity(query_emb, templates[claimed_name])
    return score >= threshold, score


def identify_best_match(
    query_image: Image.Image,
    model,
    device: torch.device,
    templates: Dict[str, torch.Tensor],
) -> Tuple[str, float]:
    query_emb = compute_embedding(model, query_image, device)
    best_name = ""
    best_score = -1.0

    for name, template in templates.items():
        score = cosine_similarity(query_emb, template)
        if score > best_score:
            best_score = score
            best_name = name

    return best_name, best_score


def main() -> None:
    st.title("FaceID Registration and Verification")
    st.caption("Register a person with multiple images, then verify from camera or upload.")

    try:
        model, device = get_runtime()
    except Exception as ex:
        st.error(
            "Could not load the trained checkpoint. The app will stop and will NOT run with random or uninitialized weights. Ensure siamese_faceid_best.pth is available and valid."
        )
        st.exception(ex)
        st.stop()

    templates = load_templates(TEMPLATE_DB_PATH)

    left, right = st.columns([2, 1])
    with right:
        st.subheader("System")
        st.write(f"Device: {device}")
        st.write(f"Registered identities: {len(templates)}")
        if templates:
            st.write(", ".join(sorted(templates.keys())))

    tabs = st.tabs(["Register", "Verify", "Manage"])

    with tabs[0]:
        st.subheader("Register New Face")
        name = st.text_input("Identity name", placeholder="e.g. omar")

        st.write("Add multiple images (recommended: 5 to 20).")
        uploads = st.file_uploader(
            "Upload one or more images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="register_uploads",
        )

        camera_img = st.camera_input("Optional: capture one extra image", key="register_camera")

        reg_images: List[Image.Image] = []
        if uploads:
            reg_images.extend([Image.open(u).convert("RGB") for u in uploads])
        cam_image = image_from_camera(camera_img)
        if cam_image is not None:
            reg_images.append(cam_image)

        if reg_images:
            cols = st.columns(min(4, len(reg_images)))
            for idx, img in enumerate(reg_images[:4]):
                cols[idx % len(cols)].image(img, caption=f"Sample {idx + 1}", use_container_width=True)

        if st.button("Register identity", type="primary"):
            if not name.strip():
                st.warning("Enter a non-empty identity name.")
            elif len(reg_images) == 0:
                st.warning("Provide at least one image.")
            else:
                register_user(name.strip(), reg_images, model, device, templates)
                st.success(f"Saved template for '{name.strip()}' using {len(reg_images)} image(s).")

    with tabs[1]:
        st.subheader("Verify Face")

        if not templates:
            st.info("No registered identities yet. Register at least one person first.")
        else:
            threshold = st.slider(
                "Decision threshold",
                min_value=0.40,
                max_value=0.95,
                value=0.70,
                step=0.01,
                help="Higher threshold reduces false accepts but may increase false rejects.",
            )

            verify_mode = st.radio(
                "Verification mode",
                ["Claimed identity", "Find best match"],
                horizontal=True,
            )

            query = choose_input_image("verification")
            if query is not None:
                st.image(query, caption="Query image", use_container_width=False)

            if verify_mode == "Claimed identity":
                claimed_name = st.selectbox("Claimed identity", sorted(templates.keys()))

                if st.button("Verify", type="primary"):
                    if query is None:
                        st.warning("Provide a query image first.")
                    else:
                        accepted, score = verify_claimed_identity(
                            query, claimed_name, model, device, templates, threshold
                        )
                        st.metric("Similarity", f"{score:.4f}")
                        if accepted:
                            st.success(f"Verified as {claimed_name}.")
                        else:
                            st.error("Not verified.")

            else:
                if st.button("Find match", type="primary"):
                    if query is None:
                        st.warning("Provide a query image first.")
                    else:
                        best_name, best_score = identify_best_match(query, model, device, templates)
                        st.metric("Best similarity", f"{best_score:.4f}")
                        if best_score >= threshold:
                            st.success(f"Best match: {best_name}")
                        else:
                            st.error("No confident match found.")

    with tabs[2]:
        st.subheader("Manage Identities")

        if not templates:
            st.info("No identities saved yet.")
        else:
            selected = st.selectbox("Select identity", sorted(templates.keys()))
            if st.button("Delete selected identity"):
                del templates[selected]
                save_templates(TEMPLATE_DB_PATH, templates)
                st.success(f"Deleted '{selected}'.")
                st.rerun()


if __name__ == "__main__":
    main()

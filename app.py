
import os
import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image
from huggingface_hub import hf_hub_download


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="BrainTumor Attention U-Net",
    page_icon="🧠",
    layout="wide",
)

MODEL_REPO = "Yohan1200/braintumor-attention-unet-model"
MODEL_FILENAME = "model.keras"

IMG_SIZE = 512
NUM_CLASSES = 4

CLASS_NAMES = [
    "Background",
    "Glioma",
    "Meningioma",
    "Pituitary",
]

CLASS_COLORS = np.array(
    [
        [0, 0, 0],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
    ],
    dtype=np.uint8,
)


# ============================================================
# CUSTOM ATTENTION GATE
# Must match the training architecture
# ============================================================

class AttentionGate(tf.keras.layers.Layer):

    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)

        self.filters = filters

        self.Wg = tf.keras.layers.Conv2D(
            filters,
            1,
            padding="same",
            use_bias=True,
            kernel_initializer="he_normal",
        )

        self.Wx = tf.keras.layers.Conv2D(
            filters,
            1,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal",
        )

        self.psi = tf.keras.layers.Conv2D(
            1,
            1,
            padding="same",
            use_bias=True,
            kernel_initializer="he_normal",
        )

        self.relu = tf.keras.layers.Activation("relu")
        self.sig = tf.keras.layers.Activation("sigmoid")

    def call(self, inputs):
        x, g = inputs

        act = self.relu(
            self.Wg(g) + self.Wx(x)
        )

        psi = self.sig(self.psi(act))

        return x * psi

    def get_config(self):
        config = super().get_config()
        config.update({"filters": self.filters})
        return config


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model():

    token = st.secrets["HF_TOKEN"]

    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILENAME,
        repo_type="model",
        token=token,
    )

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "AttentionGate": AttentionGate,
        },
        compile=False,
    )

    if model.output_shape[-1] != NUM_CLASSES:
        raise ValueError(
            "Model harus menghasilkan 4 kelas."
        )

    if tuple(model.input_shape[1:]) != (
        IMG_SIZE,
        IMG_SIZE,
        3,
    ):
        raise ValueError(
            f"Input model tidak sesuai: {model.input_shape}"
        )

    return model


# ============================================================
# PREPROCESSING
# Must match the training preprocessing
# ============================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        (IMG_SIZE, IMG_SIZE),
        Image.Resampling.BILINEAR,
    )

    image_array = np.asarray(
        image,
        dtype=np.float32,
    )

    image_array = image_array / 255.0

    return np.expand_dims(image_array, axis=0)


# ============================================================
# INFERENCE
# ============================================================

def predict_segmentation(model, image):

    input_tensor = preprocess_image(image)

    prediction = model.predict(
        input_tensor,
        verbose=0,
    )

    if (
        prediction.ndim != 4
        or prediction.shape[-1] != NUM_CLASSES
    ):
        raise ValueError(
            "Output model tidak sesuai dengan 4 kelas."
        )

    semantic_mask = np.argmax(
        prediction[0],
        axis=-1,
    ).astype(np.uint8)

    return semantic_mask


# ============================================================
# VISUALIZATION
# ============================================================

def create_overlay(image, mask):

    resized_image = image.convert("RGB").resize(
        (IMG_SIZE, IMG_SIZE),
        Image.Resampling.BILINEAR,
    )

    image_array = np.asarray(
        resized_image,
        dtype=np.uint8,
    )

    colored_mask = CLASS_COLORS[mask]

    overlay = (
        0.6 * image_array.astype(np.float32)
        + 0.4 * colored_mask.astype(np.float32)
    )

    return (
        image_array,
        colored_mask,
        overlay.clip(0, 255).astype(np.uint8),
    )


# ============================================================
# USER INTERFACE
# ============================================================

st.title("🧠 BrainTumor Segmentation")
st.subheader("Attention U-Net")

st.write(
    "Research demonstration for 2D brain MRI "
    "tumor segmentation using Attention U-Net."
)

st.info(
    "Model input: 512 × 512 RGB | "
    "Output: 4 semantic classes | "
    "Framework: TensorFlow / Keras"
)

uploaded_file = st.file_uploader(
    "Upload MRI Image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Original MRI",
        width=512,
    )

    if st.button(
        "Run Attention U-Net",
        type="primary",
        use_container_width=True,
    ):

        try:

            with st.spinner(
                "Loading model and running inference..."
            ):

                model = load_model()

                mask = predict_segmentation(
                    model,
                    image,
                )

                original, colored_mask, overlay = (
                    create_overlay(image, mask)
                )

            st.success("Inference completed.")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.image(
                    original,
                    caption="Original MRI",
                    use_container_width=True,
                )

            with col2:
                st.image(
                    colored_mask,
                    caption="Predicted Segmentation",
                    use_container_width=True,
                )

            with col3:
                st.image(
                    overlay,
                    caption="Overlay",
                    use_container_width=True,
                )

            st.subheader("Segmentation Statistics")

            total_pixels = mask.size

            cols = st.columns(4)

            for index, class_name in enumerate(CLASS_NAMES):

                count = int(
                    np.count_nonzero(mask == index)
                )

                percentage = (
                    count / total_pixels
                ) * 100

                with cols[index]:

                    st.metric(
                        class_name,
                        f"{percentage:.2f}%",
                    )

            st.caption(
                "Research demonstration only. "
                "Results are not intended for clinical diagnosis."
            )

        except Exception as error:

            st.error(
                f"Inference failed: {error}"
            )

st.divider()

st.caption(
    "BrainTumor-Segmentation | Attention U-Net | Research Demo"
)

"""Streamlit demo: organic vs recyclable waste classification with the trained CNN.

Run:  streamlit run app.py
Model: model/waste_classifier_cnn.h5 (Keras, input 128x128x3, softmax over [organic, recyclable]).
"""
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

HERE = Path(__file__).parent
MODEL_PATH = HERE / "model" / "waste_classifier_cnn.h5"
CLASSES = ["organic", "recyclable"]  # flow_from_directory sorts class folders alphabetically
LABELS_AR = {"organic": "نفايات عضوية", "recyclable": "قابلة لإعادة التدوير"}
IMG_SIZE = (128, 128)
SAMPLES = ["plastic_bottle.jpg", "vegetable_scraps.jpg", "glass_bottle.jpg", "food_scraps.jpg", "water_bottle_photo.jpg"]
SAMPLES_DIR = HERE / "samples"

st.set_page_config(page_title="Waste Classification", layout="wide")
# Right-to-left layout for the Arabic interface; inputs, code, tables and sliders stay left-to-right
st.markdown("""<style>
.stApp, [data-testid="stSidebar"] { direction: rtl; }
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp label { text-align: right; }
.stApp input, .stApp textarea, .stApp code, .stApp pre, .stApp [data-baseweb="select"],
.stApp [data-testid="stDataFrame"], .stApp [data-testid="stTable"], .stApp [data-testid="stSlider"],
.stApp [data-testid="stFileUploaderDropzone"], .stApp [data-testid="stVegaLiteChart"], .stApp video { direction: ltr; }
[data-baseweb="tab-highlight"] { display: none; }
[data-baseweb="tab"][aria-selected="true"] { box-shadow: inset 0 -2px 0 #ff4b4b; }
</style>""", unsafe_allow_html=True)
st.title("تصنيف النفايات بشبكة CNN")
st.caption("شبكة CNN مبنية من الصفر (3 طبقات Conv) ومتدرّبة على 24,705 صورة. دقة الاختبار 91.3%، و AUC 0.97.")


@st.cache_resource(show_spinner="جاري تحميل النموذج...")
def load_model():
    import tensorflow as tf  # heavy import, only once
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def predict(img: Image.Image):
    x = np.asarray(img.convert("RGB").resize(IMG_SIZE), dtype="float32")[None] / 255.0  # same as notebook
    probs = load_model().predict(x, verbose=0)[0]
    return dict(zip(CLASSES, probs.tolist()))


if not MODEL_PATH.exists():
    st.error(f"ملف النموذج مش موجود: `{MODEL_PATH}`")
    st.stop()

tab_try, tab_results = st.tabs(["جرّب صورة", "نتائج التدريب"])

with tab_try:
    left, right = st.columns([1, 1])
    with left:
        up = st.file_uploader("ارفع صورة نفايات", type=["jpg", "jpeg", "png", "webp"])
        sample = st.selectbox("أو اختار صورة تجريبية", ["—"] + [s for s in SAMPLES if (SAMPLES_DIR / s).exists()])
        img = Image.open(up) if up else (Image.open(SAMPLES_DIR / sample) if sample != "—" else None)
        if img:
            st.image(img, width=320)
    with right:
        if img:
            probs = predict(img)
            best = max(probs, key=probs.get)
            st.subheader(LABELS_AR[best])
            st.metric("الثقة", f"{probs[best]:.1%}")
            for c in CLASSES:
                st.progress(probs[c], text=f"{c}: {probs[c]:.1%}")
        else:
            st.info("ارفع صورة أو اختار وحدة من الأمثلة.")

with tab_results:
    shots = sorted((HERE / "screenshots").glob("waste_*.png"), key=lambda p: int(p.stem.split("_")[1]))
    if shots:
        cols = st.columns(2)
        for i, p in enumerate(shots):
            cols[i % 2].image(str(p), use_container_width=True)
    st.markdown("""
| المقياس | القيمة |
|---|---|
| دقة الاختبار | **91.29%** |
| AUC | **0.971** |
| عدد الإيبوكات | 20 |
| حجم الصورة | 128×128 |
""")

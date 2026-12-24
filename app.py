import numpy as np
import streamlit as st
import tensorflow as tf
from pathlib import Path
from PIL import Image, ImageOps

# set_page_config harus jadi perintah Streamlit pertama
st.set_page_config(page_title="Deteksi Kesegaran Ikan", page_icon="🐟", layout="wide")
st.markdown(
    """
<style>
.stApp { background-color: #FFFDF0; }
h1, h2, h3, p, label { color: #46302B !important; }
h1 { text-align: center; }
[data-testid="stFileUploaderDropzone"] {
    background-color: #FDF6CF;
    border: 2px dashed #A97456;
}
.stProgress > div > div > div > div { background-color: #A97456; }
</style>
""",
    unsafe_allow_html=True,
)

CLASS_NAMES = ["segar", "tidak_segar"]
MODEL_PATH = Path(__file__).parent / "best_model_ft.keras"

@st.cache_resource  # model cukup dimuat sekali
def muat_model():
    return tf.keras.models.load_model(MODEL_PATH)


st.title("🐟 Mendeteksi Kesegaran Ikan")
utama, kanan = st.columns([3, 1], gap="large")

with kanan:
    with st.container(border=True):
        st.subheader("Anggota Kelompok")
    
        for nama, peran in [
            ("Samratul Wara", "Project Manager & Model Developer"),
            ("Milatul Salwa", "dokumentasi dan pengumpulan data"),
            ("Jahira Sabilla", "Penyusunan laporan"),
            ("Rizka Azzuhra", "Editing video dan poster"),
        ]:
            st.markdown(f"**{nama}**  \n{peran}")
    st.caption("Proyek Akhir Pengolahan Citra, Teknik Informatika, Universitas Jabal Ghafur")

with utama:
    st.write("Unggah atau ambil foto mata, insang, daging atau badan ikan untuk menilai kesegarannya.")

    sumber = st.radio("Sumber gambar", ["Unggah file", "Kamera"], horizontal=True)
    if sumber == "Unggah file":
        file = st.file_uploader("Pilih foto ikan...", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Ambil foto ikan")

    if file:
        gambar = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        st.image(gambar, width=350)

        x = tf.image.resize(np.array(gambar), (224, 224)).numpy()
        p = muat_model().predict(np.expand_dims(x, axis=0), verbose=0)[0]
        i = int(np.argmax(p))
        teks = f"Hasil: {CLASS_NAMES[i].replace('_', ' ').upper()} ({p[i]:.0%})"

        if CLASS_NAMES[i] == "segar":
            st.success(teks)
        else:
            st.error(teks)

        for nama, nilai in zip(CLASS_NAMES, p):
            label = nama.replace("_", " ")
            st.progress(float(nilai), text=f"{label}: {nilai:.0%}")
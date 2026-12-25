import numpy as np
import streamlit as st
import tensorflow as tf
from pathlib import Path
from PIL import Image, ImageOps
from ultralytics import YOLO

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


@st.cache_resource
def muat_detektor():
    # YOLOv8 pralatih (Open Images V7), punya kelas "Fish"
    return YOLO("yolov8n-oiv7.pt")


def cari_ikan(gambar, ambang):
    detektor = muat_detektor()
    id_ikan = [i for i, n in detektor.names.items() if n == "Fish"]
    hasil = detektor.predict(
        gambar, classes=id_ikan, conf=ambang, iou=0.5,
        agnostic_nms=True, verbose=False
    )[0]
    kotak = [tuple(int(v) for v in b) for b in hasil.boxes.xyxy.tolist()]
    return sorted(kotak)  # urut dari kiri ke kanan


def nilai_kesegaran(potongan):
    x = tf.image.resize(np.array(potongan), (224, 224)).numpy()
    return muat_model().predict(np.expand_dims(x, axis=0), verbose=0)[0]


def tampilkan_hasil(p):
    i = int(np.argmax(p))
    teks = f"Hasil: {CLASS_NAMES[i].replace('_', ' ').upper()} ({p[i]:.0%})"
    if CLASS_NAMES[i] == "segar":
        st.success(teks)
    else:
        st.error(teks)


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
    st.write("Unggah atau ambil foto satu atau beberapa ikan untuk menilai kesegarannya.")

    sumber = st.radio("Sumber gambar", ["Unggah file", "Kamera"], horizontal=True)
    if sumber == "Unggah file":
        file = st.file_uploader("Pilih foto ikan...", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Ambil foto ikan")

    if file:
        gambar = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        st.image(gambar, width=500)

        # Tiap ikan dinilai di belakang layar, lalu dirangkum jadi satu hasil
        kotak = cari_ikan(gambar, 0.20)
        potongan = [gambar.crop(k) for k in kotak] or [gambar]
        nilai = [nilai_kesegaran(g) for g in potongan]
        jumlah = len(nilai)
        tidak = sum(int(np.argmax(p) == 1) for p in nilai)

        if tidak == 0:
            st.success("Hasil: SEGAR")
        elif tidak == jumlah:
            st.error("Hasil: TIDAK SEGAR")
        else:
            st.warning(f"Hasil: CAMPURAN, {tidak} dari {jumlah} bagian terdeteksi tidak segar")

        # Rata-rata probabilitas dari semua bagian yang dinilai
        for nama, n in zip(CLASS_NAMES, np.mean(nilai, axis=0)):
            st.progress(float(n), text=f"{nama.replace('_', ' ')}: {n:.0%}")

        if not kotak:
            st.caption("Ikan satuan tidak ditemukan, jadi seluruh foto dinilai sekaligus.")

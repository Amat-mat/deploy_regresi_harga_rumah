
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# ==============================
# KONFIGURASI APLIKASI
# ==============================

st.set_page_config(
    page_title="Prediksi Harga Rumah",
    page_icon="🏠",
    layout="centered"
)

# ==============================
# LOAD MODEL
# ==============================

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    model_path = BASE_DIR / "regresi_harga_rumah.joblib"

    if not model_path.exists():
        st.error("File model tidak ditemukan!")
        st.stop()

    return joblib.load(model_path)

model = load_model()

# ==============================
# TAMPILAN APLIKASI
# ==============================

st.title("🏠 PREDIKSI HARGA RUMAH")

st.markdown(
    "<p style='text-align: center;'>"
    "Masukkan Data Rumah Untuk Memprediksi Harga"
    "</p>",
    unsafe_allow_html=True
)

st.divider()

# ==============================
# INPUT DATA RUMAH
# ==============================

st.subheader("Data Rumah")

with st.form("form_prediksi"):

    col1, col2 = st.columns(2)

    with col1:
        luas_m2 = st.number_input(
            "Luas Rumah (m²)",
            min_value=1,
            value=1,
            step=1,
            help="Masukkan luas rumah dalam meter persegi."
        )

        kamar = st.number_input(
            "Jumlah Kamar Tidur",
            min_value=1,
            value=1,
            step=1
        )

        kamar_mandi = st.number_input(
            "Jumlah Kamar Mandi",
            min_value=1,
            value=1,
            step=1
        )

    with col2:
        usia_rumah = st.number_input(
            "Usia Rumah (tahun)",
            min_value=0,
            value=0,
            step=1
        )

        jarak_kota_km = st.number_input(
            "Jarak ke Kota (km)",
            min_value=0.0,
            value=0.0,
            step=0.1,
            format="%.1f"
        )

    st.divider()

    tombol_prediksi = st.form_submit_button(
        "🔍 Prediksi Harga",
        use_container_width=True
    )

# ==============================
# PROSES PREDIKSI
# ==============================

if tombol_prediksi:

    databaru = pd.DataFrame([{
        "luas_m2": luas_m2,
        "kamar": kamar,
        "kamar_mandi": kamar_mandi,
        "usia_rumah": usia_rumah,
        "jarak_kota_km": jarak_kota_km
    }])

    try:
        hasil = model.predict(databaru)

        st.divider()
        st.subheader("Hasil Prediksi")

        st.success(
            f"Estimasi Harga Rumah: Rp {hasil[0]:,.2f} Juta"
        )

        with st.expander("Lihat Data Rumah"):
            st.dataframe(
                databaru,
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:
        st.error(f"Terjadi kesalahan: {e}")

# ==============================
# FOOTER
# ==============================

st.divider()

st.caption(
    "Prediksi Harga Rumah | Machine Learning - Regresi"
)

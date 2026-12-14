
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# Konfigurasi aplikasi
st.set_page_config(
    page_title="Prediksi Harga Rumah",
    page_icon="🏠",
    layout="centered"
)

# Load model
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "regresi_harga_rumah.joblib")

model = load_model()

# CSS sederhana
st.markdown("""
<style>
    .main {
        max-width: 850px;
    }
    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #287a5b;
        color: white;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("🏠 PREDIKSI HARGA RUMAH")
st.markdown(
    "<p style='text-align:center;'>"
    "Masukkan Data Rumah Untuk Memprediksi Harga"
    "</p>",
    unsafe_allow_html=True
)

st.divider()

# Input data
st.subheader("Data Rumah")

with st.form("form_prediksi"):

    col1, col2 = st.columns(2)

    with col1:
        luas_m2 = st.number_input(
            "Luas Rumah (m²)",
            min_value=1,
            value=None,
            placeholder="Masukkan luas rumah"
        )

        kamar = st.number_input(
            "Jumlah Kamar Tidur",
            min_value=1,
            value=None,
            placeholder="Masukkan jumlah kamar"
        )

        kamar_mandi = st.number_input(
            "Jumlah Kamar Mandi",
            min_value=1,
            value=None,
            placeholder="Masukkan jumlah kamar mandi"
        )

    with col2:
        usia_rumah = st.number_input(
            "Usia Rumah (tahun)",
            min_value=0,
            value=None,
            placeholder="Masukkan usia rumah"
        )

        jarak_kota_km = st.number_input(
            "Jarak ke Kota (km)",
            min_value=0.0,
            value=None,
            step=0.1,
            placeholder="Contoh: 2.5"
        )

    tombol_prediksi = st.form_submit_button(
        "🔍 Prediksi Harga",
        use_container_width=True
    )

# Proses prediksi
if tombol_prediksi:

    if any(x is None for x in [
        luas_m2, kamar, kamar_mandi,
        usia_rumah, jarak_kota_km
    ]):
        st.warning("⚠️ Tolong lengkapi semua data rumah!")

    else:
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

# Footer
st.divider()
st.caption("Prediksi Harga Rumah | Machine Learning - Regresi")

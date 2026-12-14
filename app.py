import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------
# Konfigurasi aplikasi
# ---------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Harga Rumah",
    page_icon="🏠",
    layout="centered",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "regresi_harga_rumah.joblib"

# Urutan fitur harus sama dengan saat model dilatih
FITUR = ["luas_m2", "kamar", "kamar_mandi", "usia_rumah", "jarak_kota_km"]


# ---------------------------------------------------------------
# Fungsi bantu
# ---------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def format_angka_id(nilai: float, desimal: int = 2) -> str:
    """Format angka gaya Indonesia: 1.234,56"""
    teks = f"{nilai:,.{desimal}f}"
    return teks.replace(",", "X").replace(".", ",").replace("X", ".")


def format_harga(juta: float) -> str:
    """Harga dalam satuan juta -> tampil dalam Juta atau Miliar."""
    if juta >= 1000:
        return f"Rp {format_angka_id(juta / 1000)} Miliar"
    return f"Rp {format_angka_id(juta)} Juta"


# ---------------------------------------------------------------
# Load model (dengan penanganan error)
# ---------------------------------------------------------------
if not MODEL_PATH.exists():
    st.error(f"File model tidak ditemukan: `{MODEL_PATH.name}`. "
             "Pastikan berada di folder yang sama dengan app.py.")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# ---------------------------------------------------------------
# CSS
# ---------------------------------------------------------------
st.markdown(
    """
    <style>
        div.stButton > button,
        div.stFormSubmitButton > button {
            background-color: #287a5b;
            color: white;
            border-radius: 8px;
            border: none;
        }
        div.stButton > button:hover,
        div.stFormSubmitButton > button:hover {
            background-color: #1f6049;
            color: white;
        }
        h1, .subjudul { text-align: center; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
st.title("🏠 Prediksi Harga Rumah")
st.markdown(
    "<p class='subjudul'>Masukkan data rumah untuk memprediksi harga</p>",
    unsafe_allow_html=True,
)
st.divider()

# ---------------------------------------------------------------
# Form input
# ---------------------------------------------------------------
st.subheader("Data Rumah")

with st.form("form_prediksi"):
    col1, col2 = st.columns(2)

    with col1:
        luas_m2 = st.number_input(
            "Luas Rumah (m²)",
            min_value=1.0,
            value=None,
            step=1.0,
            placeholder="Contoh: 90",
        )
        kamar = st.number_input(
            "Jumlah Kamar Tidur",
            min_value=1,
            value=None,
            step=1,
            placeholder="Contoh: 3",
        )
        kamar_mandi = st.number_input(
            "Jumlah Kamar Mandi",
            min_value=1,
            value=None,
            step=1,
            placeholder="Contoh: 2",
        )

    with col2:
        usia_rumah = st.number_input(
            "Usia Rumah (tahun)",
            min_value=0,
            value=None,
            step=1,
            placeholder="Contoh: 5",
        )
        jarak_kota_km = st.number_input(
            "Jarak ke Kota (km)",
            min_value=0.0,
            value=None,
            step=0.1,
            format="%.1f",
            placeholder="Contoh: 2.5",
        )

    tombol_prediksi = st.form_submit_button(
        "🔍 Prediksi Harga",
        width="stretch",
    )

# ---------------------------------------------------------------
# Proses prediksi
# ---------------------------------------------------------------
if tombol_prediksi:
    nilai_input = {
        "luas_m2": luas_m2,
        "kamar": kamar,
        "kamar_mandi": kamar_mandi,
        "usia_rumah": usia_rumah,
        "jarak_kota_km": jarak_kota_km,
    }

    if any(v is None for v in nilai_input.values()):
        st.warning("⚠️ Tolong lengkapi semua data rumah!")
    else:
        data_baru = pd.DataFrame([nilai_input])[FITUR]

        try:
            hasil = float(model.predict(data_baru)[0])

            st.divider()
            st.subheader("Hasil Prediksi")

            if hasil <= 0:
                st.warning(
                    "Model menghasilkan nilai tidak wajar "
                    f"({format_angka_id(hasil)}). Coba periksa kembali data input."
                )
            else:
                st.success(f"Estimasi Harga Rumah: **{format_harga(hasil)}**")

            with st.expander("Lihat Data Rumah"):
                st.dataframe(data_baru, width="stretch", hide_index=True)

        except Exception as e:
            st.error(f"Terjadi kesalahan saat prediksi: {e}")

# ---------------------------------------------------------------
# Footer
# ---------------------------------------------------------------
st.divider()
st.caption("Prediksi Harga Rumah | Machine Learning - Regresi")
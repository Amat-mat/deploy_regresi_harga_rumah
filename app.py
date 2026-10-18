import streamlit as st
import joblib
import pandas as pd

model = joblib.load("regresi_harga_rumah.joblib")

st.title ("PREDIKSI HARGA RUMAH", text_alignment="center")
st.markdown(
    "<p style='text-align: center;'>Masukkan Data Rumah Untuk Memprediksi Harga</p>",
    unsafe_allow_html=True
)

#Input Data
with st.form ("form_prediksi"):
    luas_m2 = st.number_input("Luas Rumah (m²)", min_value=1.0, value=None, placeholder="Masukkan luas rumah")
    kamar = st.number_input("Jumlah Kamar Tidur", min_value=1, value=None, placeholder="Masukkan jumlah kamar")
    kamar_mandi = st.number_input("Jumlah Kamar Mandi", min_value=1, value=None, placeholder="Masukkan jumlah kamar mandi")
    usia_rumah = st.number_input("Usia Rumah (tahun)", min_value=0, value=None, placeholder="Masukkan usia rumah")
    jarak_kota_km = st.number_input("Jarak ke Kota (km)", min_value=0.0, value=None, placeholder="Contoh: 2.5")

    tombol_prediksi = st.form_submit_button(
        "Prediksi Harga",
        use_container_width=True
    )

#Proses Prediksi
if tombol_prediksi:

    if any(fiture is None for fiture in [luas_m2,kamar,kamar_mandi,usia_rumah,jarak_kota_km]):
        st.warning("Tolong Lengkapi Data Anda")

    else:
        databaru = pd.DataFrame([{
            "luas_m2" : luas_m2 ,
            "kamar" : kamar,
            "kamar_mandi" : kamar_mandi,
            "usia_rumah" : usia_rumah,
            "jarak_kota_km" : jarak_kota_km
        }])
        hasil= model.predict(databaru)
        st.success (f"Hasil Prediksi Harga Rumah  : Rp.{hasil[0]:,.2f} Juta")

# ==============================================================================
# Deskripsi: UI Web Profesional (Deteksi Mutlak: Fresh vs Spoiled)
# ==============================================================================

import streamlit as st
import cv2
import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
import joblib

st.set_page_config(page_title="Sistem Inspeksi Daging", page_icon="🥩", layout="wide")

st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .main-header { font-size: 38px; color: #991B1B; font-weight: 800; text-align: center; margin-bottom: 5px;}
    .sub-header { font-size: 18px; color: #4B5563; text-align: center; margin-bottom: 35px; font-weight: 500;}
    </style>
""", unsafe_allow_html=True)

def extract_features(image_cv):
    img_resized = cv2.resize(image_cv, (256, 256))
    
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(gray, distances=[1, 3], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], 
                        levels=256, symmetric=True, normed=True)
    
    contrast = graycoprops(glcm, 'contrast').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    energy = graycoprops(glcm, 'energy').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    h_mean, s_mean, v_mean = cv2.mean(hsv)[:3]
    
    return np.array([contrast, homogeneity, energy, correlation, h_mean, s_mean, v_mean]).reshape(1, -1)

@st.cache_resource
def load_model_package():
    try:
        return joblib.load('model_svm_final.pkl')
    except:
        return None

package = load_model_package()

with st.sidebar:
    st.markdown("""
<div style="text-align: center;">
    <img src="https://cdn-icons-png.flaticon.com/512/1046/1046769.png" width="100" style="margin-bottom: 10px;">
    <h2 style="margin-top: 0px;">Info Sistem</h2>
</div>
<hr>
<ul style="padding-left: 20px; font-size: 14px; color: #D1D5DB;">
    <li style="margin-bottom: 5px;"><b>Kategori:</b> Fresh & Spoiled</li>
    <li style="margin-bottom: 5px;"><b>Fitur:</b> GLCM (Tekstur) + HSV (Warna)</li>
    <li><b>Algoritma:</b> SVM <i>(Kernel RBF)</i></li>
</ul>
<hr>
<h3>👨‍💻 Tim Pengembang</h3>
<div style="padding: 12px; border-radius: 8px; border: 1px solid #4B5563; background-color: rgba(255, 255, 255, 0.05);">
<strong style="color: #EF4444; font-size: 16px;">Heru Purnomo</strong><br>
<span style="font-size: 14px; color: #9CA3AF;">NPM: 065123060</span><br>
<span style="font-size: 14px; color: #9CA3AF;">Universitas Pakuan</span>
<hr style="border-top: 1px solid #4B5563; margin: 12px 0;">
<strong style="color: #EF4444; font-size: 16px;">Yogha Aditya Kencana</strong><br>
<span style="font-size: 14px; color: #9CA3AF;">NPM: 065123055</span><br>
<span style="font-size: 14px; color: #9CA3AF;">Universitas Pakuan</span>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🥩 Sistem Cerdas Inspeksi Daging Sapi</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Deteksi Kondisi Daging Berbasis Ekstraksi Hibrida</div>', unsafe_allow_html=True)

if package is None:
    st.error("⚠️ SISTEM TERHENTI: File 'model_svm_final.pkl' tidak ditemukan. Jalankan 'train_model.py' terlebih dahulu.")
else:
    scaler = package['scaler']
    model = package['model']
    
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.markdown("### 📤 Panel Input Citra")
        uploaded_file = st.file_uploader("Pilih foto sampel daging sapi...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            image_pil = Image.open(uploaded_file)
            st.image(image_pil, caption="Pratinjau Citra Daging", use_container_width=True)

    with col2:
        st.markdown("### 📊 Dasbor Analisis")
        
        if uploaded_file is None:
            st.info("👈 Silakan unggah citra pada panel di sebelah kiri.")
        else:
            image_cv = np.array(image_pil)
            image_cv = cv2.cvtColor(image_cv, cv2.COLOR_RGBA2BGR) if image_cv.shape[2] == 4 else cv2.cvtColor(image_cv, cv2.COLOR_RGB2BGR)
                
            with st.spinner('Menganalisis matriks tekstur dan pigmen warna...'):
                raw_features = extract_features(image_cv)
                scaled_features = scaler.transform(raw_features)
                
                prediction = model.predict(scaled_features)[0]
                probabilities = model.predict_proba(scaled_features)[0]
                
                st.markdown("#### 🎯 Keputusan Final:")
                
                # Eksekusi absolut kelas Fresh dan Spoiled
                if prediction == "Fresh":
                    st.success("## 🥩 FRESH (SEGAR)\n\n✅ **Keterangan:** Serat daging padat dan pigmen warna ideal. Daging aman dikonsumsi.")
                elif prediction == "Spoiled":
                    st.error("## ⚠️ SPOILED (TIDAK SEGAR)\n\n❌ **Keterangan:** Terdeteksi kerusakan tekstur atau perubahan warna. Daging tidak layak.")
                
                st.markdown("---")
                
                st.markdown("#### 📈 Probabilitas Prediksi:")
                p_cols = st.columns(len(model.classes_))
                for i, (cls, prob) in enumerate(zip(model.classes_, probabilities)):
                    with p_cols[i]:
                        st.metric(label=f"Kelas {cls}", value=f"{prob * 100:.1f}%")
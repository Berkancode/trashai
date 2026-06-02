import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os

# -- AYARLAR --
ADVANCED_MODEL_PATH = 'waste_classifier_advanced.keras'
MODEL_PATH = 'waste_classifier.keras'
IMG_SIZE = (224, 224)

# Sınıfları otomatik olarak klasörden okuyalım (Yeni klasör eklendiğinde kod bozulmasın)
def get_class_names():
    try:
        classes = [d for d in os.listdir('black') if os.path.isdir(os.path.join('black', d))]
        return sorted(classes)
    except Exception:
        return ['glass', 'metal', 'paper', 'plastic'] # Klasör yoksa varsayılan

CLASS_NAMES = get_class_names()

st.set_page_config(
    page_title="Akıllı Kutu - Çöp Sınıflandırma",
    page_icon="♻️",
    layout="centered"
)

# Custom CSS for Dark Theme & Aesthetics
st.markdown("""
<style>
    .stApp {
        background-color: #1E1E1E;
        color: #FFFFFF;
    }
    .main-title {
        text-align: center;
        font-family: 'Inter', sans-serif;
        background: -webkit-linear-gradient(45deg, #00C9FF, #92FE9D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0px;
    }
    .sub-title {
        text-align: center;
        color: #A0A0A0;
        font-size: 1.2rem;
        margin-bottom: 30px;
    }
    .prediction-box {
        background-color: #2D2D2D;
        border-radius: 15px;
        padding: 20px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        border: 1px solid #404040;
    }
    .class-name {
        font-size: 2.5rem;
        font-weight: bold;
        color: #00C9FF;
        margin: 10px 0;
    }
    .confidence {
        font-size: 1.2rem;
        color: #92FE9D;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    if os.path.exists(ADVANCED_MODEL_PATH):
        st.sidebar.success("🚀 Gelişmiş Model Kullanılıyor")
        return tf.keras.models.load_model(ADVANCED_MODEL_PATH)
    elif os.path.exists(MODEL_PATH):
        st.sidebar.info("📌 Temel Model Kullanılıyor")
        return tf.keras.models.load_model(MODEL_PATH)
    return None

def predict_image(img, model):
    # Görüntüyü modele uygun formata getir
    img = img.resize(IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Batch boyutu ekle
    
    # Tahmin yap
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0]) # Softmax ile yüzdeliklere çevir
    
    class_idx = np.argmax(predictions[0])
    confidence = 100 * np.max(predictions[0])
    
    return CLASS_NAMES[class_idx], confidence

# -- UI EKRANI --
st.markdown('<p class="main-title">Akıllı Kutu</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">AI Tabanlı Atık Sınıflandırma Sistemi</p>', unsafe_allow_html=True)

model = load_model()

if model is None:
    st.error("⚠️ Model dosyası (`waste_classifier.keras`) bulunamadı! Lütfen önce modeli eğitin.")
else:
    # Sekmeler (Dosya Yükleme veya Kamera)
    tab1, tab2 = st.tabs(["📁 Dosya Yükle", "📸 Kameradan Çek"])
    
    uploaded_file = None
    
    with tab1:
        uploaded_file = st.file_uploader("Atık fotoğrafı yükleyin (Siyah arka plan önerilir)", type=['png', 'jpg', 'jpeg'])
    
    with tab2:
        camera_image = st.camera_input("Atığı kameraya gösterin")
        if camera_image:
            uploaded_file = camera_image
            
    if uploaded_file is not None:
        # Fotoğrafı göster
        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            img = Image.open(uploaded_file)
            st.image(img, caption='Yüklenen Görüntü', use_column_width=True, channels="RGB")
            
        with st.spinner("Yapay Zeka analiz ediyor..."):
            predicted_class, confidence = predict_image(img, model)
            
            # Sınıfa göre Türkçe isimler ve emojiler
            tr_names = {
                'glass': 'Cam 🍾',
                'metal': 'Metal 🥫',
                'plastic': 'Plastik 🥤',
                'paper': 'Kağıt 📄'
            }
            
            st.markdown(f"""
            <div class="prediction-box">
                <p style="color:#A0A0A0; font-size:1.1rem; margin:0;">Tespit Edilen Atık Türü</p>
                <p class="class-name">{tr_names.get(predicted_class, predicted_class)}</p>
                <p class="confidence">Güven Skoru: <b>%{confidence:.2f}</b></p>
            </div>
            """, unsafe_allow_html=True)

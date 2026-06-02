# Akıllı Kutu: AI Tabanlı Çöp Sınıflandırma Sistemi

Bu proje, "Derin Öğrenme Uygulamaları" dersi bitirme projesi kapsamında geliştirilmiş, uçtan uca çalışabilen bir yapay zeka ve web arayüzü uygulamasıdır. 

Sistem; kapalı, siyah zeminli ve aydınlatmalı bir "Akıllı Kutu" sensörü simüle edilerek eğitilmiştir. Atılan çöplerin cam, metal veya plastik kategorilerinden hangisine ait olduğunu tespit eder.

## 🚀 Proje Yapısı

- `black/`: Eğitimde kullanılan siyah/gri arka planlı orijinal atık fotoğrafları.
- `train.py`: Veri artırma (Data Augmentation), modelin eğitilmesi ve hata analiz grafiklerini (Confusion Matrix vs.) oluşturan kod.
- `app.py`: Eğitilmiş modelin son kullanıcıya sunulduğu (Webcam ve dosya yükleme destekli) Streamlit web arayüzü.
- `waste_classifier.keras`: Eğitilmiş yapay zeka modelinin ağırlıkları.
- `training_history.png` / `confusion_matrix.png`: Eğitim sonuçlarının görsel haritaları.

## 🧠 Mimari Kararlar ve Mühendislik

### 1. Neden MobileNetV2?
Projenin gerçek bir "Akıllı Çöp Kutusu" içerisindeki Raspberry Pi / Jetson Nano gibi düşük donanımlı cihazlarda çalışacağı varsayımıyla, hem inanılmaz derecede hafif hem de çok hızlı çıkarım (inference) yapabilen **MobileNetV2** mimarisi kullanılmıştır.

Ağırlıklar sıfırdan eğitilmek yerine, ImageNet üzerinde eğitilmiş ön ağırlıklar kullanılarak **Transfer Learning (Transfer Öğrenme)** yöntemi uygulanmıştır. Bu sayede model nesne kenarlarını, yansımaları ve şekilleri çok daha hızlı kavrayabilmiştir.

### 2. Aşırı Öğrenme (Overfitting) Nasıl Çözüldü?
Modelin sadece koyduğumuz resimleri ezberlemesini önlemek için şu yöntemler kullanıldı:
- **Data Augmentation (Veri Artırma):** `train.py` içerisinde `RandomFlip`, `RandomRotation(0.2)` ve `RandomZoom(0.2)` kullanılarak, çöplerin farklı açılardan da geldiği senaryolar (örn: buruşuk şişe veya ters duran kutu) simüle edilmiştir.
- **Dropout:** Tam bağlantılı (Dense) katmandan önce `%50 Dropout` (Katman seyrelterek öğrenme) işlemi uygulanarak modelin belirli düğümlere (nöronlara) aşırı bağımlı olması engellenmiştir.
- **Early Stopping:** Model 3 tur (epoch) boyunca ilerleme kaydetmezse, en iyi ağırlıkları kaydederek eğitimi erkenden durduracak şekilde yapılandırılmıştır.

### 3. Veri Seti Dengesizliği 
Veri havuzu titizlikle hazırlandığı için sınıflar (Cam: 366, Metal: 332, Plastik: 331) arasında büyük bir dengesizlik yoktur. Toplam 1029 görsel eksiksiz biçimde kullanılmıştır.

## 💻 Kurulum ve Canlı Demo

Proje sanal ortam (virtual environment) ile paketlenmiştir. Arayüzü başlatmak için terminalden şu komutları girebilirsiniz:

```bash
# Gerekli sanal ortamı aktif et (Mac/Linux)
source venv311/bin/activate

# Arayüzü çalıştır
streamlit run app.py
```

Streamlit açıldığında "Kameradan Çek" sekmesine geçerek modelin eğitimde hiç görmediği bir çöpü (veya telefonunuzdan açtığınız bir resmi) kameraya okutarak canlı olarak test edebilirsiniz.

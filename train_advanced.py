import os
import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns

# -- AYARLAR --
DATA_DIR = 'black'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
INITIAL_EPOCHS = 10   # Sadece üst katmanın eğitileceği tur
FINE_TUNE_EPOCHS = 10 # İnce ayar turu (Toplam 20 tur)
MODEL_NAME = 'waste_classifier_advanced.keras'

def main():
    print("🚀 Gelişmiş Eğitim Başlatılıyor...")
    
    train_dataset = image_dataset_from_directory(DATA_DIR, validation_split=0.2, subset="training", seed=123, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='categorical')
    val_dataset = image_dataset_from_directory(DATA_DIR, validation_split=0.2, subset="validation", seed=123, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='categorical')
    class_names = train_dataset.class_names

    AUTOTUNE = tf.data.AUTOTUNE
    train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
    val_dataset = val_dataset.prefetch(buffer_size=AUTOTUNE)

    # 1. Agresif Veri Artırma (Gerçek Dünya Koşulları)
    data_augmentation = tf.keras.Sequential([
      layers.RandomFlip("horizontal_and_vertical"),
      layers.RandomRotation(0.3), # Daha fazla dönüş
      layers.RandomZoom(0.3),
      layers.RandomTranslation(height_factor=0.1, width_factor=0.1), # Sağa sola kayma toleransı
      layers.RandomContrast(factor=0.2), # Işık/Gölge toleransı
      layers.RandomBrightness(factor=0.2), # Flaş parlaması toleransı
    ])

    # 2. Temel Model Kurulumu
    base_model = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights='imagenet')
    base_model.trainable = False # Önce dondur

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x) # Overfitting kalkanı
    outputs = layers.Dense(len(class_names), activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs)

    # Callbacks (Öğrenme hızını düşürücü eklendi)
    early_stop = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
    checkpoint = ModelCheckpoint(MODEL_NAME, monitor='val_accuracy', save_best_only=True)
    # Loss grafiği duraksarsa öğrenme hızını yarıya düşür
    lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)

    # ==========================================
    # AŞAMA 1: Sadece Üst Katmanı Eğitme
    # ==========================================
    print("\n--- AŞAMA 1: Isınma (Warm-up) ---")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    
    history1 = model.fit(train_dataset, validation_data=val_dataset, epochs=INITIAL_EPOCHS, callbacks=[checkpoint])

    # ==========================================
    # AŞAMA 2: Fine-Tuning (İnce Ayar)
    # ==========================================
    print("\n--- AŞAMA 2: İnce Ayar (Fine-Tuning) ---")
    base_model.trainable = True # Tüm buzları çöz
    
    # Ancak ilk 100 katmanı tekrar dondur, sadece son 50 katmanı eğit (aşırı ezberlemeyi önler)
    fine_tune_at = 100
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    # Çok daha düşük bir öğrenme hızı (1e-5) ile hassas ayar yap
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    
    history2 = model.fit(train_dataset, validation_data=val_dataset, 
                         epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS, 
                         initial_epoch=history1.epoch[-1], # Kaldığı yerden devam et
                         callbacks=[early_stop, checkpoint, lr_scheduler])

    print("\n🎉 Gelişmiş eğitim tamamlandı! 'waste_classifier_advanced.keras' kaydedildi.")

if __name__ == '__main__':
    main()

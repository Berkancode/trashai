import os
import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# -- AYARLAR --
DATA_DIR = 'black'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
MODEL_NAME = 'waste_classifier.keras'

def main():
    print("🚀 Veri seti yükleniyor...")
    
    # 1. Veri Yükleme (Veriyi %80 Eğitim, %20 Doğrulama olarak ayırıyoruz)
    train_dataset = image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='categorical'
    )

    val_dataset = image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='categorical'
    )

    class_names = train_dataset.class_names
    print(f"📦 Bulunan Sınıflar: {class_names}")

    # Performans için önbellekleme
    AUTOTUNE = tf.data.AUTOTUNE
    train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
    val_dataset = val_dataset.prefetch(buffer_size=AUTOTUNE)

    # 2. Veri Artırma (Data Augmentation) - Overfitting'i önlemek için
    data_augmentation = tf.keras.Sequential([
      layers.RandomFlip("horizontal_and_vertical"),
      layers.RandomRotation(0.2),
      layers.RandomZoom(0.2),
    ])

    print("🧠 Model mimarisi oluşturuluyor (MobileNetV2)...")
    # 3. Model Mimarisi (Transfer Learning)
    # MobileNetV2 kullanıyoruz, ImageNet ağırlıkları ile başlatıyoruz.
    base_model = MobileNetV2(input_shape=IMG_SIZE + (3,),
                             include_top=False,
                             weights='imagenet')
    
    # Başlangıçta base_model katmanlarını donduruyoruz
    base_model.trainable = False

    # Yeni sınıflandırıcı katmanları ekliyoruz
    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    # MobileNetV2 girişlerini [-1, 1] aralığına normalize eder
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x) # Overfitting'i önlemek için %50 Dropout
    outputs = layers.Dense(len(class_names), activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs)

    # 4. Modeli Derleme
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    # Callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    checkpoint = ModelCheckpoint(MODEL_NAME, monitor='val_accuracy', save_best_only=True)

    print("⏳ Eğitim başlıyor...")
    # 5. Eğitimi Başlat
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        callbacks=[early_stop, checkpoint]
    )

    # 6. Eğitim Sonuçlarını Görselleştirme ve Kaydetme
    print("📊 Sonuçlar görselleştiriliyor...")
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(acc, label='Eğitim Doğruluğu')
    plt.plot(val_acc, label='Doğrulama Doğruluğu')
    plt.legend(loc='lower right')
    plt.title('Doğruluk (Accuracy)')

    plt.subplot(1, 2, 2)
    plt.plot(loss, label='Eğitim Kaybı')
    plt.plot(val_loss, label='Doğrulama Kaybı')
    plt.legend(loc='upper right')
    plt.title('Kayıp (Loss)')
    plt.savefig('training_history.png')
    
    # 7. Confusion Matrix
    print("🧮 Karmaşıklık Matrisi (Confusion Matrix) hesaplanıyor...")
    y_true = []
    y_pred = []
    for images, labels in val_dataset:
        y_true.extend(np.argmax(labels.numpy(), axis=-1))
        preds = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(preds, axis=-1))
        
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Tahmin Edilen (Predicted)')
    plt.ylabel('Gerçek (True)')
    plt.title('Karmaşıklık Matrisi (Confusion Matrix)')
    plt.savefig('confusion_matrix.png')

    print(f"🎉 İşlem tamamlandı! Model '{MODEL_NAME}' olarak kaydedildi.")
    print("Grafikler 'training_history.png' ve 'confusion_matrix.png' olarak kaydedildi.")

if __name__ == '__main__':
    main()

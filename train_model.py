# ==============================================================================
# Deskripsi: Pelatihan SVM Biner Absolut (Hanya Kelas 'Fresh' dan 'Spoiled')
# ==============================================================================

import os
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib

def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    img = cv2.resize(img, (256, 256))
    
    # 1. Ekstraksi GLCM (Tekstur)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(gray, distances=[1, 3], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], 
                        levels=256, symmetric=True, normed=True)
    
    contrast = graycoprops(glcm, 'contrast').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    energy = graycoprops(glcm, 'energy').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    
    # 2. Ekstraksi HSV (Warna)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h_mean, s_mean, v_mean = cv2.mean(hsv)[:3]
    
    return [contrast, homogeneity, energy, correlation, h_mean, s_mean, v_mean]

def main():
    dataset_dir = "dataset"
    # Mengunci target hanya pada dua kelas ini
    target_classes = ["Fresh", "Spoiled"] 
    X, y = [], []
    
    print(f"Mencari gambar pada folder: {target_classes}...")
    
    for label in target_classes:
        class_dir = os.path.join(dataset_dir, label)
        
        if not os.path.exists(class_dir):
            print(f"ERROR: Folder '{label}' tidak ditemukan di dalam '{dataset_dir}'!")
            return
            
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            features = extract_features(img_path)
            if features is not None:
                X.append(features)
                y.append(label) # Label mutlak akan menjadi 'Fresh' atau 'Spoiled'

    if len(X) == 0:
        print("Data kosong! Pastikan ada gambar di dalam folder Fresh dan Spoiled.")
        return

    X = np.array(X)
    y = np.array(y)

    print(f"Total data siap diproses: {len(X)} gambar.")
    print(f"Kelas yang akan dilatih: {np.unique(y)}")

    # Split & Scalling
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Training dengan GridSearch untuk akurasi maksimal
    print("Melatih model SVM (mohon tunggu)...")
    param_grid = {'C': [1, 10, 100], 'gamma': ['scale', 'auto'], 'kernel': ['rbf']}
    base_svm = SVC(probability=True, class_weight='balanced', random_state=42)
    
    grid_search = GridSearchCV(base_svm, param_grid, cv=5, scoring='accuracy')
    grid_search.fit(X_train_scaled, y_train)

    best_svm = grid_search.best_estimator_
    y_pred = best_svm.predict(X_test_scaled)

    print("\n" + "="*30)
    print(f"AKURASI MODEL : {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print("="*30)
    print("\nLaporan Klasifikasi:\n", classification_report(y_test, y_pred))

    # Simpan model
    joblib.dump({'scaler': scaler, 'model': best_svm}, 'model_svm_final.pkl')
    print("\nModel mutlak tersimpan sebagai 'model_svm_final.pkl'")

if __name__ == "__main__":
    main()
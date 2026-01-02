import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

# --- CONFIGURACIÓN ---
dataset_path = './Dataset'
IMG_SIZE = 224

def save_data():
    X = []
    y = []
    
    print("--- 1. CARGANDO IMÁGENES (MODO BINARIO) ---")
    if not os.path.exists(dataset_path):
        print(f"ERROR: La ruta '{dataset_path}' no existe.")
        return

    # Mapeo manual para asegurar el orden correcto
    labels_map = {
        'Healthy': 0,      # Clase Negativa
        'BrainTumor': 1   # Clase Positiva
    }
    
    found_folders = os.listdir(dataset_path)
    print(f"Carpetas encontradas: {found_folders}")

    for folder_name, label_idx in labels_map.items():
        class_dir = os.path.join(dataset_path, folder_name)
        
        # Verificación simple por si los nombres difieren (ej. mayúsculas/minúsculas)
        if not os.path.exists(class_dir):
            matching = [d for d in found_folders if d.lower() == folder_name.lower()]
            if matching:
                class_dir = os.path.join(dataset_path, matching[0])
            else:
                print(f"ADVERTENCIA: No se encontró la carpeta para '{folder_name}'")
                continue
        
        print(f"Procesando clase: {folder_name} -> Etiqueta: {label_idx}")
        
        count = 0
        for file in os.listdir(class_dir):
            file_path = os.path.join(class_dir, file)
            try:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img = cv2.imread(file_path)
                    if img is None: continue
                    
                    # Preprocesamiento
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    img = img / 255.0 
                    
                    X.append(img)
                    y.append(label_idx)
                    count += 1
            except Exception:
                pass
        print(f"   -> Imágenes cargadas: {count}")

    X = np.array(X)
    y = np.array(y)

    print(f"Total de archivos encontrados: {len(X)}")
    
    # --- 2. DIVISIÓN DE DATOS ---
    print("\n--- 2. CREANDO PARTICIONES ---")
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

    print(f"Train Set (Entrenamiento): {X_train.shape[0]} imágenes ({X_train.shape[0]/len(X):.1%})")
    print(f"Validation Set (Ajuste):   {X_val.shape[0]} imágenes ({X_val.shape[0]/len(X):.1%})")
    print(f"Test Set (Evaluación final): {X_test.shape[0]} imágenes ({X_test.shape[0]/len(X):.1%})")

    # --- 3. GUARDADO ---
    print("--- 3. GUARDANDO ARCHIVOS .NPY ---")
    np.save('X_train.npy', X_train)
    np.save('y_train.npy', y_train)
    np.save('X_val.npy', X_val)
    np.save('y_val.npy', y_val)
    np.save('X_test.npy', X_test)
    np.save('y_test.npy', y_test)
    print("¡Archivos guardados!")

if __name__ == "__main__":
    save_data()
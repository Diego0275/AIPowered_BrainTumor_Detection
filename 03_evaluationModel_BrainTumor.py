import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

# --- CONFIGURACIÓN ---
THRESHOLD = 0.5 

print("--- CARGANDO DATOS DE PRUEBA Y MODELO ---")
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')
model = tf.keras.models.load_model('modelo_binario_tumor.keras')

print(f"Evaluando sobre {len(X_test)} imágenes que el modelo NUNCA ha visto...")

# --- PREDICCIÓN ---
# Obtenemos probabilidades (valores entre 0 y 1)
y_pred_prob = model.predict(X_test)
# Convertimos a clases binarias (0 o 1) según el umbral
y_pred = (y_pred_prob > THRESHOLD).astype(int)

# --- CÁLCULO DE MÉTRICAS (CLAIM Items 35 y 36) ---
print("\n--- REPORTE DE CLASIFICACIÓN ---")
print(classification_report(y_test, y_pred, target_names=['Sano (0)', 'Tumor (1)']))

# Matriz de Confusión
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

# Cálculo manual de métricas clínicas
sensibilidad = tp / (tp + fn) # Recall
especificidad = tn / (tn + fp) # Capacidad de identificar sanos correctamente
vpp = tp / (tp + fp) # Valor Predictivo Positivo
vpn = tn / (tn + fn) # Valor Predictivo Negativo

print(f"--- MÉTRICAS CLÍNICAS DETALLADAS ---")
print(f"Sensibilidad (Detectar Enfermos): {sensibilidad:.4f}")
print(f"Especificidad (Descartar Sanos):  {especificidad:.4f}")
print(f"Valor Predictivo Positivo (VPP):  {vpp:.4f}")
print(f"Valor Predictivo Negativo (VPN):  {vpn:.4f}")

# --- VISUALIZACIÓN 1: MATRIZ DE CONFUSIÓN (CLAIM Item 37) ---
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Pred: Sano', 'Pred: Tumor'],
            yticklabels=['Real: Sano', 'Real: Tumor'])
plt.title('Matriz de Confusión')
plt.ylabel('Verdad Fundamental (Ground Truth)')
plt.xlabel('Predicción del Modelo')
plt.tight_layout()
plt.savefig('matriz_confusion.png') # Guardar para el paper
print("Gráfica guardada: matriz_confusion.png")
plt.show()

# --- VISUALIZACIÓN 2: CURVA ROC (CLAIM Item 36) ---
fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Curva ROC (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Tasa de Falsos Positivos (1 - Especificidad)')
plt.ylabel('Tasa de Verdaderos Positivos (Sensibilidad)')
plt.title('Curva ROC (Receiver Operating Characteristic)')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig('curva_roc.png')
print("Gráfica guardada: curva_roc.png")
plt.show()
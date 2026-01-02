import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.metrics import Precision, Recall

# Configuración
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.0001

print("--- CARGANDO DATOS ---")
X_train = np.load('X_train.npy')
y_train = np.load('y_train.npy')
X_val = np.load('X_val.npy')
y_val = np.load('y_val.npy')

print("--- CONSTRUYENDO ARQUITECTURA BINARIA (VGG16) ---")
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))

# Congelamos capas base
for layer in base_model.layers:
    layer.trainable = False

model = Sequential()
model.add(base_model)
model.add(Flatten())
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))

# --- CAMBIO CLAVE PARA BINARIO ---
# Una sola neurona con sigmoide:
# Salida -> 0 (Sano) a 1 (Tumor)
model.add(Dense(1, activation='sigmoid')) 

# Compilación
optimizer = Adam(learning_rate=LEARNING_RATE)
model.compile(optimizer=optimizer,
              loss='binary_crossentropy', # Pérdida para clasificación binaria
              metrics=['accuracy', Precision(name='precision'), Recall(name='sensitivity')])

model.summary()

# Callbacks
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
checkpoint = ModelCheckpoint('modelo_binario_tumor.keras', monitor='val_accuracy', save_best_only=True)

print("--- ENTRENANDO ---")
history = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=[early_stop, checkpoint],
    verbose=1
)

np.save('history_binario.npy', history.history)
print("Entrenamiento finalizado.")
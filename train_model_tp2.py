

"""
TP2 - Amélioration des Réseaux de Neurones Profonds
ENSPY - 5GI - Septembre 2025
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import regularizers
import numpy as np
import mlflow
import matplotlib.pyplot as plt
# !pip install mlflow

# ============================================
# CONFIGURATION GÉNÉRALE
# ============================================

EPOCHS = 10
BATCH_SIZE = 128
MLFLOW_TRACKING_URI = "file:///tmp/mlruns"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Ensure no active MLflow run is left from previous execution
if mlflow.active_run():
    mlflow.end_run()

# ============================================
# CHARGEMENT ET PRÉPARATION DES DONNÉES MNIST
# ============================================

print("=" * 60)
print("CHARGEMENT ET PRÉPARATION DES DONNÉES MNIST")
print("=" * 60)

(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.mnist.load_data()

x_val = x_train_full[54000:]
y_val = y_train_full[54000:]
x_train = x_train_full[:54000]
y_train = y_train_full[:54000]

x_train = x_train.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = x_train.reshape(-1, 784)
x_val = x_val.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# ============================================
# EXERCICE 1 : MODÈLE DE BASE
# ============================================

mlflow.set_experiment("TP2_Diagnostic_Bias_Variance")

with mlflow.start_run(run_name="Modele_Base_Sans_Regularisation"):
    model_base = keras.Sequential([
        keras.layers.Dense(512, activation="relu", input_shape=(784,)),
        keras.layers.Dense(10, activation="softmax")
    ])

    model_base.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history_base = model_base.fit(
        x_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(x_val, y_val),
        verbose=1
    )

    test_loss_base, test_acc_base = model_base.evaluate(x_test, y_test, verbose=0)

    mlflow.log_metric("test_accuracy", test_acc_base)

    # GRAPHIQUES
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history_base.history['accuracy'], label='Train')
    plt.plot(history_base.history['val_accuracy'], label='Validation')
    plt.title('Accuracy - Modèle de base')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history_base.history['loss'], label='Train')
    plt.plot(history_base.history['val_loss'], label='Validation')
    plt.title('Loss - Modèle de base')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
    plt.close()

# ============================================
# EXERCICE 2 : RÉGULARISATION
# ============================================

with mlflow.start_run(run_name="Modele_Avec_Regularisation"):
    model_reg = keras.Sequential([
        keras.layers.Dense(512, activation="relu",
                           kernel_regularizer=regularizers.l2(0.001),
                           input_shape=(784,)),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(10, activation="softmax")
    ])

    model_reg.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history_reg = model_reg.fit(
        x_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(x_val, y_val),
        verbose=1
    )

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history_base.history['val_accuracy'], '--', label='Sans régularisation')
    plt.plot(history_reg.history['val_accuracy'], label='Avec L2 + Dropout')
    plt.title('Validation Accuracy')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history_base.history['val_loss'], '--', label='Sans régularisation')
    plt.plot(history_reg.history['val_loss'], label='Avec L2 + Dropout')
    plt.title('Validation Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
    plt.close()

# ============================================
# EXERCICE 3 : COMPARAISON DES OPTIMISEURS
# ============================================

mlflow.set_experiment("TP2_Comparaison_Optimiseurs")

optimizers_config = {
    "SGD_Momentum": keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    "RMSprop": keras.optimizers.RMSprop(learning_rate=0.001),
    "Adam": keras.optimizers.Adam(learning_rate=0.001)
}

results = {}

for name, opt in optimizers_config.items():
    with mlflow.start_run(run_name=name):
        model = keras.Sequential([
            keras.layers.Dense(512, activation="relu",
                               kernel_regularizer=regularizers.l2(0.001),
                               input_shape=(784,)),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(10, activation="softmax")
        ])

        model.compile(
            optimizer=opt,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        history = model.fit(
            x_train, y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_data=(x_val, y_val),
            verbose=0
        )

        results[name] = history

plt.figure(figsize=(10, 6))
for name, hist in results.items():
    plt.plot(hist.history['val_accuracy'], label=name)

plt.title("Comparaison des Optimiseurs")
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.grid(True)
plt.show()
plt.close()

# ============================================
# EXERCICE 4 : BATCH NORMALIZATION
# ============================================

mlflow.set_experiment("TP2_BatchNormalization")

with mlflow.start_run(run_name="Modele_Avec_BatchNorm"):
    model_bn = keras.Sequential([
        keras.layers.Dense(512, activation="relu",
                           kernel_regularizer=regularizers.l2(0.001),
                           input_shape=(784,)),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(10, activation="softmax")
    ])

    model_bn.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history_bn = model_bn.fit(
        x_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(x_val, y_val),
        verbose=1
    )

plt.figure(figsize=(10, 5))
plt.plot(history_reg.history['val_accuracy'], '--', label='Sans BatchNorm')
plt.plot(history_bn.history['val_accuracy'], label='Avec BatchNorm')
plt.title("Impact de Batch Normalization")
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.grid(True)
plt.show()
plt.close()

mlflow.log_artifact("ex4_batchnorm_effect.png")

# ============================================
# FIN
# ============================================

print("\nTP2 TERMINÉ AVEC SUCCÈS ✅")
print("Tous les graphiques sont affichés et sauvegardés.")
print("Clic droit → Enregistrer l’image dans Google Colab.")
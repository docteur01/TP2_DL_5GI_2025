"""
TP2 - Amélioration des Réseaux de Neurones Profonds
ENSPY - 5GI - Septembre 2025

Ce script implémente tous les exercices du TP2 :
- Diagnostic bias/variance sur MNIST
- Régularisation L2 + Dropout
- Comparaison d'optimiseurs (SGD+momentum, RMSprop, Adam)
- Batch Normalization
Avec tracking complet via MLflow et visualisations pour le rapport.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import regularizers
import numpy as np
import mlflow
import matplotlib.pyplot as plt

# ============================================
# CONFIGURATION GÉNÉRALE
# ============================================

EPOCHS = 10  # Augmenté à 10 pour mieux observer les phénomènes (overfitting, convergence)
BATCH_SIZE = 128
MLFLOW_TRACKING_URI = "file:///tmp/mlruns"  # Local pour Colab

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# ============================================
# CHARGEMENT ET PRÉPARATION DES DONNÉES MNIST
# ============================================

print("=" * 60)
print("CHARGEMENT ET PRÉPARATION DES DONNÉES MNIST")
print("=" * 60)

(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.mnist.load_data()

# Séparation explicite : 54 000 train + 6 000 validation (comme indiqué dans le TP)
x_val = x_train_full[54000:]
y_val = y_train_full[54000:]
x_train = x_train_full[:54000]
y_train = y_train_full[:54000]

# Normalisation [0, 1]
x_train = x_train.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Reshape en vecteurs (784 features)
x_train = x_train.reshape(-1, 784)
x_val = x_val.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

print(f"Train     : {x_train.shape} → {len(y_train)} échantillons")
print(f"Validation: {x_val.shape} → {len(y_val)} échantillons")
print(f"Test      : {x_test.shape} → {len(y_test)} échantillons")

# ============================================
# EXERCICE 1 : MODÈLE DE BASE - DIAGNOSTIC BIAS/VARIANCE
# ============================================

print("\n" + "=" * 60)
print("EXERCICE 1 : Modèle de base - Diagnostic Bias/Variance")
print("=" * 60)

mlflow.set_experiment("TP2_Diagnostic_Bias_Variance")

with mlflow.start_run(run_name="Modele_Base_Sans_Regularisation"):
    # Modèle simple sans régularisation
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
    
    # Évaluation finale
    test_loss_base, test_acc_base = model_base.evaluate(x_test, y_test, verbose=0)
    
    train_acc_final = history_base.history['accuracy'][-1]
    val_acc_final = history_base.history['val_accuracy'][-1]
    
    print(f"\nRésultats Modèle de Base :")
    print(f"Accuracy Train final     : {train_acc_final:.4f}")
    print(f"Accuracy Validation final: {val_acc_final:.4f}")
    print(f"Accuracy Test            : {test_acc_base:.4f}")
    
    # Log MLflow
    mlflow.log_param("modele", "base")
    mlflow.log_param("regularisation", "aucune")
    mlflow.log_metric("train_accuracy_final", train_acc_final)
    mlflow.log_metric("val_accuracy_final", val_acc_final)
    mlflow.log_metric("test_accuracy", test_acc_base)
    
    # Graphique
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history_base.history['accuracy'], label='Train')
    plt.plot(history_base.history['val_accuracy'], label='Validation')
    plt.title('Accuracy - Modèle de base')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history_base.history['loss'], label='Train')
    plt.plot(history_base.history['val_loss'], label='Validation')
    plt.title('Loss - Modèle de base')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("ex1_modele_base_curves.png")
    plt.close()
    mlflow.log_artifact("ex1_modele_base_curves.png")

# ============================================
# EXERCICE 2 : RÉGULARISATION L2 + DROPOUT
# ============================================

print("\n" + "=" * 60)
print("EXERCICE 2 : Régularisation L2 + Dropout")
print("=" * 60)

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
    
    test_loss_reg, test_acc_reg = model_reg.evaluate(x_test, y_test, verbose=0)
    
    print(f"\nRésultats Avec Régularisation :")
    print(f"Accuracy Train final     : {history_reg.history['accuracy'][-1]:.4f}")
    print(f"Accuracy Validation final: {history_reg.history['val_accuracy'][-1]:.4f}")
    print(f"Accuracy Test            : {test_acc_reg:.4f}")
    
    # Log MLflow
    mlflow.log_param("modele", "regularise")
    mlflow.log_param("l2_lambda", 0.001)
    mlflow.log_param("dropout_rate", 0.2)
    mlflow.log_metric("train_accuracy_final", history_reg.history['accuracy'][-1])
    mlflow.log_metric("val_accuracy_final", history_reg.history['val_accuracy'][-1])
    mlflow.log_metric("test_accuracy", test_acc_reg)
    
    # Graphique
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history_base.history['val_accuracy'], label='Sans régularisation', linestyle='--')
    plt.plot(history_reg.history['val_accuracy'], label='Avec L2 + Dropout')
    plt.title('Comparaison Validation Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history_base.history['val_loss'], label='Sans régularisation', linestyle='--')
    plt.plot(history_reg.history['val_loss'], label='Avec L2 + Dropout')
    plt.title('Comparaison Validation Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("ex2_regularisation_comparison.png")
    plt.close()
    mlflow.log_artifact("ex2_regularisation_comparison.png")

# ============================================
# EXERCICE 3 : COMPARAISON DES OPTIMISEURS
# ============================================

print("\n" + "=" * 60)
print("EXERCICE 3 : Comparaison des Optimiseurs")
print("=" * 60)

mlflow.set_experiment("TP2_Comparaison_Optimiseurs")

optimizers_config = {
    "SGD_with_momentum": keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    "RMSprop": keras.optimizers.RMSprop(learning_rate=0.001),
    "Adam": keras.optimizers.Adam(learning_rate=0.001)
}

results_optimizers = {}

for opt_name, opt in optimizers_config.items():
    print(f"\nEntraînement avec l'optimiseur : {opt_name}")
    
    with mlflow.start_run(run_name=f"Optimiseur_{opt_name}"):
        # Modèle identique (avec régularisation pour cohérence)
        model_opt = keras.Sequential([
            keras.layers.Dense(512, activation="relu",
                               kernel_regularizer=regularizers.l2(0.001),
                               input_shape=(784,)),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(10, activation="softmax")
        ])
        
        model_opt.compile(
            optimizer=opt,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        history_opt = model_opt.fit(
            x_train, y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_data=(x_val, y_val),
            verbose=0
        )
        
        test_loss_opt, test_acc_opt = model_opt.evaluate(x_test, y_test, verbose=0)
        
        results_optimizers[opt_name] = {
            "val_acc_final": history_opt.history['val_accuracy'][-1],
            "test_acc": test_acc_opt,
            "history": history_opt
        }
        
        print(f"→ Validation Accuracy finale : {history_opt.history['val_accuracy'][-1]:.4f}")
        print(f"→ Test Accuracy             : {test_acc_opt:.4f}")
        
        # Log MLflow
        mlflow.log_param("optimizer", opt_name)
        mlflow.log_metric("val_accuracy_final", history_opt.history['val_accuracy'][-1])
        mlflow.log_metric("test_accuracy", test_acc_opt)

# Graphique comparatif des optimizers
plt.figure(figsize=(10, 6))
for opt_name, res in results_optimizers.items():
    plt.plot(res["history"].history['val_accuracy'], label=opt_name)
plt.title('Comparaison des Optimiseurs - Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Validation Accuracy')
plt.legend()
plt.grid(True)
plt.savefig("ex3_optimizers_comparison.png")
plt.close()
mlflow.log_artifact("ex3_optimizers_comparison.png")

# ============================================
# EXERCICE 4 : BATCH NORMALIZATION
# ============================================

print("\n" + "=" * 60)
print("EXERCICE 4 : Batch Normalization")
print("=" * 60)

mlflow.set_experiment("TP2_BatchNormalization")

with mlflow.start_run(run_name="Modele_Avec_BatchNorm"):
    model_bn = keras.Sequential([
        keras.layers.Dense(512, activation="relu",
                           kernel_regularizer=regularizers.l2(0.001),
                           input_shape=(784,)),
        keras.layers.BatchNormalization(),  # Ajout clé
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
    
    test_loss_bn, test_acc_bn = model_bn.evaluate(x_test, y_test, verbose=0)
    
    print(f"\nRésultats Avec Batch Normalization :")
    print(f"Validation Accuracy finale : {history_bn.history['val_accuracy'][-1]:.4f}")
    print(f"Test Accuracy             : {test_acc_bn:.4f}")
    
    # Log MLflow
    mlflow.log_param("batch_normalization", "oui")
    mlflow.log_metric("val_accuracy_final", history_bn.history['val_accuracy'][-1])
    mlflow.log_metric("test_accuracy", test_acc_bn)
    
    # Comparaison convergence avec modèle régularisé sans BN
    plt.figure(figsize=(10, 5))
    plt.plot(history_reg.history['val_accuracy'], label='Avec L2+Dropout (sans BN)', linestyle='--')
    plt.plot(history_bn.history['val_accuracy'], label='Avec BatchNorm')
    plt.title('Impact de Batch Normalization sur la Convergence')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig("ex4_batchnorm_effect.png")
    plt.close()
    mlflow.log_artifact("ex4_batchnorm_effect.png")

# ============================================
# SYNTHÈSE FINALE ET SAUVEGARDE
# ============================================

print("\n" + "=" * 80)
print("SYNTHÈSE FINALE DU TP2")
print("=" * 80)
print(f"{'Configuration':35} | {'Val Acc Final':15} | {'Test Acc':12}")
print("-" * 80)
print(f"{'Modèle de base':35} | {val_acc_final:15.4f} | {test_acc_base:12.4f}")
print(f"{'Avec L2 + Dropout':35} | {history_reg.history['val_accuracy'][-1]:15.4f} | {test_acc_reg:12.4f}")
print(f"{'Meilleur optimiseur':35} | {max(r['val_acc_final'] for r in results_optimizers.values()):15.4f} | {max(r['test_acc'] for r in results_optimizers.values()):12.4f}")
print(f"{'Avec BatchNorm':35} | {history_bn.history['val_accuracy'][-1]:15.4f} | {test_acc_bn:12.4f}")
print("=" * 80)

# Sauvegarde du meilleur modèle
best_model = model_bn
best_model.save("meilleur_modele_tp2_mnist.h5")
print("\n Modèle final avec BatchNorm sauvegardé : 'meilleur_modele_tp2_mnist.h5'")
print(" Toutes les courbes sont sauvegardées pour le rapport.")
print(" Toutes les expériences sont trackées dans MLflow.")
print("TP2 terminé avec succès ! Prêt pour le rapport.")
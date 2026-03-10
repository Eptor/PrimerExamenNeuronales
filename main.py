import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("Cargando y procesando datos...")
df = pd.read_csv("Student_performance_data.csv")

df = df.drop(columns=["StudentID", "GPA"])
df = pd.get_dummies(df, columns=["Ethnicity"], drop_first=False)

X = df.drop(columns=["GradeClass"])
y = df["GradeClass"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

input_dim = X_train_scaled.shape[1]
num_classes = len(np.unique(y))

pesos_array = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
pesos_dict = dict(enumerate(pesos_array))
print(f"Pesos de castigo asignados: {pesos_dict}")


def build_model_1(learning_rate=0.001):
    model = Sequential(
        [
            Input(shape=(input_dim,)),
            Dense(200, activation="relu"),
            Dropout(0.2),
            Dense(200, activation="relu"),
            Dropout(0.2),
            Dense(150, activation="relu"),
            Dropout(0.2),
            Dense(200, activation="relu"),
            Dropout(0.2),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_2(learning_rate=0.001, dropout_rate=0.2):
    model = Sequential(
        [
            Input(shape=(input_dim,)),
            Dense(256, activation="relu"),
            Dropout(dropout_rate),
            Dense(128, activation="relu"),
            Dropout(dropout_rate),
            Dense(64, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


print("\n--- INICIANDO BÚSQUEDA DE HIPERPARÁMETROS (GRID SEARCH) ---")
param_grid = {
    "learning_rate": [0.01, 0.001, 0.005],
    "batch_size": [16, 32],
    "dropout_rate": [0.1, 0.2, 0.3],
}

best_acc = 0
best_params = {}

es_search = EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)

for params in ParameterGrid(param_grid):
    print(f"Probando: {params}...")
    temp_model = build_model_2(
        learning_rate=params["learning_rate"], dropout_rate=params["dropout_rate"]
    )

    history = temp_model.fit(
        X_train_scaled,
        y_train,
        epochs=15,
        batch_size=params["batch_size"],
        validation_split=0.2,
        class_weight=pesos_dict,
        callbacks=[es_search],
        verbose=0,
    )

    val_acc = max(history.history["val_accuracy"])
    if val_acc > best_acc:
        best_acc = val_acc
        best_params = params

print(
    f"\n🏆 ¡Búsqueda Terminada! Mejores hiperparámetros: {best_params} (Val Acc: {best_acc:.4f})"
)

epochs = 150
early_stopping = EarlyStopping(
    monitor="val_accuracy", patience=15, restore_best_weights=True
)
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss", factor=0.5, patience=5, min_lr=0.00001, verbose=0
)

print("\n--- ENTRENANDO MODELOS FINALES ---")
print("Entrenando Modelo 1 (Base PDF)...")
model1 = build_model_1(learning_rate=0.001)
history1 = model1.fit(
    X_train_scaled,
    y_train,
    epochs=epochs,
    batch_size=32,
    validation_data=(X_test_scaled, y_test),
    class_weight=pesos_dict,
    callbacks=[early_stopping, reduce_lr],
    verbose=0,
)

print(f"\nEntrenando Modelo 2 (Propuesto con hiperparámetros ganadores)...")
model2 = build_model_2(
    learning_rate=best_params["learning_rate"], dropout_rate=best_params["dropout_rate"]
)
history2 = model2.fit(
    X_train_scaled,
    y_train,
    epochs=epochs,
    batch_size=best_params["batch_size"],
    validation_data=(X_test_scaled, y_test),
    class_weight=pesos_dict,
    callbacks=[early_stopping, reduce_lr],
    verbose=0,
)

def evaluate_and_plot(model, model_name):
    loss, acc = model.evaluate(X_test_scaled, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test_scaled, verbose=0), axis=1)

    print(f"\n--- Resultados {model_name} ---")
    print(f"✅ Accuracy Global en Test: {acc:.4f} ({(acc*100):.2f}%)")
    print(classification_report(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred, normalize="true")
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=["A(0)", "B(1)", "C(2)", "D(3)", "F(4)"],
        yticklabels=["A(0)", "B(1)", "C(2)", "D(3)", "F(4)"],
    )
    plt.title(f"Matriz de Confusión Normalizada - {model_name}")
    plt.ylabel("Etiqueta Verdadera")
    plt.xlabel("Etiqueta Predicha")
    plt.tight_layout()
    plt.show()


evaluate_and_plot(model1, "Modelo 1 (Base PDF)")
evaluate_and_plot(model2, "Modelo 2 (Propuesto)")

# =========================================
# IMPORTS
# =========================================
import os
import random
import joblib
import numpy as np

import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset,
    random_split
)

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

import matplotlib.pyplot as plt

# =========================================
# CONFIGURACIÓN
# =========================================
DATA_DIR = "data_cnn_lstm_bimano"
MODELS_DIR = "models"

MODEL_PATH = os.path.join(
    MODELS_DIR,
    "modelo_cnn_lstm_bimanual.pth"
)

LABELS_PATH = os.path.join(
    MODELS_DIR,
    "labels_bimano.pkl"
)

SEQ_LEN = 50
FEATURES = 126

BATCH_SIZE = 16
EPOCHS = 60

LR = 0.0006
VALID_SPLIT = 0.2
SEED = 42

os.makedirs(MODELS_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# =========================================
# CARGA DE DATOS
# =========================================
X_list = []
y_list = []

labels = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
])

if not labels:
    raise SystemExit(
        f"No se encontraron clases en {DATA_DIR}"
    )

label_to_id = {
    lbl: i for i, lbl in enumerate(labels)
}

id_to_label = {
    i: lbl for lbl, i in label_to_id.items()
}

joblib.dump(id_to_label, LABELS_PATH)

print("Clases encontradas:")
print(label_to_id)

# =========================================
# CARGAR SECUENCIAS
# =========================================
for lbl in labels:

    folder = os.path.join(DATA_DIR, lbl)

    files = sorted([
        f for f in os.listdir(folder)
        if f.endswith(".npy")
    ])

    for f in files:

        arr = np.load(
            os.path.join(folder, f)
        )

        if arr.shape != (SEQ_LEN, FEATURES):
            print(
                f"Ignorado {f} en {lbl}: shape {arr.shape}"
            )
            continue

        # =========================================
        # NORMALIZACIÓN
        # =========================================
        arr = arr.astype(np.float32)

        arr = (
            arr - arr.mean()
        ) / (
            arr.std() + 1e-6
        )

        X_list.append(arr)
        y_list.append(label_to_id[lbl])

# =========================================
# VALIDACIÓN
# =========================================
if len(X_list) == 0:
    raise SystemExit(
        "No hay secuencias válidas para entrenar."
    )

X = np.stack(X_list)

y = np.array(
    y_list,
    dtype=np.int64
)

print("\nDataset:")
print(X.shape, y.shape)

# =========================================
# TENSORES
# =========================================
X_tensor = torch.tensor(X)
y_tensor = torch.tensor(y)

dataset = TensorDataset(
    X_tensor,
    y_tensor
)

# =========================================
# SPLIT TRAIN / VALID
# =========================================
val_len = int(
    len(dataset) * VALID_SPLIT
)

train_len = len(dataset) - val_len

train_ds, val_ds = random_split(
    dataset,
    [train_len, val_len]
)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# =========================================
# MODELO CNN + BiLSTM
# =========================================
class CNN1D_LSTM(nn.Module):

    def __init__(
        self,
        features,
        hidden_lstm=128,
        num_classes=2
    ):
        super().__init__()

        self.conv1 = nn.Conv1d(
            features,
            64,
            3,
            padding=1
        )

        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(
            64,
            128,
            3,
            padding=1
        )

        self.bn2 = nn.BatchNorm1d(128)

        self.conv3 = nn.Conv1d(
            128,
            128,
            3,
            padding=1
        )

        self.bn3 = nn.BatchNorm1d(128)

        self.relu = nn.ReLU()

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_lstm,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.35)

        self.fc = nn.Linear(
            hidden_lstm * 2,
            num_classes
        )

    def forward(self, x):

        x = x.permute(0, 2, 1)

        x = self.relu(
            self.bn1(
                self.conv1(x)
            )
        )

        x = self.relu(
            self.bn2(
                self.conv2(x)
            )
        )

        x = self.relu(
            self.bn3(
                self.conv3(x)
            )
        )

        x = x.permute(0, 2, 1)

        x, _ = self.lstm(x)

        x = x[:, -1, :]

        x = self.dropout(x)

        return self.fc(x)

# =========================================
# DEVICE
# =========================================
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("\nDevice:", device)

# =========================================
# MODELO
# =========================================
model = CNN1D_LSTM(
    FEATURES,
    hidden_lstm=128,
    num_classes=len(labels)
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR,
    weight_decay=1e-5
)

criterion = nn.CrossEntropyLoss()

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    patience=3,
    factor=0.5
)

# =========================================
# ENTRENAMIENTO
# =========================================
best_val_acc = 0.0

patience = 10
patience_counter = 0

# =========================================
# MÉTRICAS
# =========================================
train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

# =========================================
# LOOP
# =========================================
for epoch in range(1, EPOCHS + 1):

    # =====================================
    # TRAIN
    # =====================================
    model.train()

    total_loss = 0.0

    correct = 0
    total = 0

    for xb, yb in train_loader:

        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()

        out = model(xb)

        loss = criterion(out, yb)

        loss.backward()

        # =====================================
        # EVITAR EXPLOSIÓN DE GRADIENTES
        # =====================================
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=2.0
        )

        optimizer.step()

        total_loss += (
            loss.item() * xb.size(0)
        )

        preds = out.argmax(dim=1)

        correct += (
            preds == yb
        ).sum().item()

        total += xb.size(0)

    train_acc = correct / total

    train_loss = total_loss / total

    # =====================================
    # VALIDACIÓN
    # =====================================
    model.eval()

    val_correct = 0
    val_total = 0

    val_loss = 0.0

    with torch.no_grad():

        for xb, yb in val_loader:

            xb = xb.to(device)
            yb = yb.to(device)

            out = model(xb)

            loss = criterion(out, yb)

            val_loss += loss.item()

            val_correct += (
                out.argmax(1) == yb
            ).sum().item()

            val_total += xb.size(0)

    val_acc = val_correct / val_total

    val_loss /= len(val_loader)

    # =====================================
    # GUARDAR MÉTRICAS
    # =====================================
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    scheduler.step(val_loss)

    print(
        f"\nEpoch {epoch}/{EPOCHS}"
        f" | loss:{train_loss:.4f}"
        f" acc:{train_acc:.3f}"
        f" | val_loss:{val_loss:.4f}"
        f" val_acc:{val_acc:.3f}"
    )

    # =====================================
    # EARLY STOPPING
    # =====================================
    if val_acc > best_val_acc + 1e-4:

        best_val_acc = val_acc

        patience_counter = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("✔ Modelo mejorado guardado.")

    else:

        patience_counter += 1

        print(
            f"Patience: "
            f"{patience_counter}/{patience}"
        )

        if patience_counter >= patience:

            print("\n✖ Early stopping.")
            break

# =========================================
# FINAL
# =========================================
print(
    "\n✓ Entrenamiento finalizado."
)

print(
    f"Mejor val_acc: {best_val_acc:.4f}"
)

# =========================================
# EVALUACIÓN FINAL
# =========================================
print("\n📊 Evaluación final...")

model.load_state_dict(
    torch.load(MODEL_PATH)
)

model.eval()

all_preds = []
all_labels = []

with torch.no_grad():

    for xb, yb in val_loader:

        xb = xb.to(device)

        out = model(xb)

        preds = out.argmax(
            dim=1
        ).cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(yb.numpy())

# =========================================
# MÉTRICAS FINALES
# =========================================
precision = precision_score(
    all_labels,
    all_preds,
    average="weighted"
)

recall = recall_score(
    all_labels,
    all_preds,
    average="weighted"
)

f1 = f1_score(
    all_labels,
    all_preds,
    average="weighted"
)

print(f"\n🎯 Precision : {precision:.4f}")
print(f"🎯 Recall    : {recall:.4f}")
print(f"🎯 F1 Score  : {f1:.4f}")

# =========================================
# REPORTE POR CLASE
# =========================================
print("\n📄 Classification Report:\n")

print(
    classification_report(
        all_labels,
        all_preds,
        target_names=labels
    )
)

# =========================================
# MATRIZ DE CONFUSIÓN
# =========================================
cm = confusion_matrix(
    all_labels,
    all_preds
)

print("\n🧩 Matriz de confusión:\n")
print(cm)

# =========================================
# GRÁFICO LOSS
# =========================================
plt.figure(figsize=(10, 5))

plt.plot(
    train_losses,
    label="Train Loss"
)

plt.plot(
    val_losses,
    label="Val Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("Loss del modelo")

plt.legend()

plt.grid()

plt.savefig("loss_curve.png")

# =========================================
# GRÁFICO ACCURACY
# =========================================
plt.figure(figsize=(10, 5))

plt.plot(
    train_accuracies,
    label="Train Accuracy"
)

plt.plot(
    val_accuracies,
    label="Val Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.title("Accuracy del modelo")

plt.legend()

plt.grid()

plt.savefig("accuracy_curve.png")

print("\n📈 Gráficos guardados:")
print(" - loss_curve.png")
print(" - accuracy_curve.png")

print("\n✅ Modelo guardado en:")
print(MODEL_PATH)

print("\n✅ Labels guardados en:")
print(LABELS_PATH)
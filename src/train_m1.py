# 4.2. Cargar CNN10 y descongelar el bloque 4
import sys
import torch
import torch.nn as nn

sys.path.insert(0, "/content/PANNs/pytorch")
sys.path.insert(0, "/content/PANNs/utils")

from models import Cnn10

device = torch.device("cuda")

cnn10 = Cnn10(
    sample_rate=32000,
    window_size=1024,
    hop_size=320,
    mel_bins=64,
    fmin=50,
    fmax=14000,
    classes_num=527
)

checkpoint = torch.load(
    "/content/Cnn10.pth",
    map_location="cpu",
    weights_only=True
)

cnn10.load_state_dict(checkpoint["model"])

# Congelar todos los parámetros
for p in cnn10.parameters():
    p.requires_grad = False

# Descongelar únicamente el último bloque
for p in cnn10.conv_block4.parameters():
    p.requires_grad = True

cnn10 = cnn10.to(device)

print("=== MODELO M1 ===")
print("CNN10 cargada correctamente")

print("Parámetros totales:",
      sum(p.numel() for p in cnn10.parameters()))

print("Parámetros entrenables de CNN10:",
      sum(p.numel() for p in cnn10.parameters()
          if p.requires_grad))


estado_m0 = torch.load(
    "/content/SIAAR/resultados/M0_mejor.pth",
    map_location="cpu",
    weights_only=True
)


import time
import random
import numpy as np
import pandas as pd
import librosa
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    classification_report, confusion_matrix
)
from tqdm.auto import tqdm

# Configuración
SEMILLA = 42
random.seed(SEMILLA)
np.random.seed(SEMILLA)
torch.manual_seed(SEMILLA)
torch.cuda.manual_seed_all(SEMILLA)

BASE = Path("/content/SIAAR")
AUDIO = Path("/content/UrbanSound8K/audio")
SALIDA = Path("/content/SIAAR/eval")
SALIDA.mkdir(exist_ok=True)

assert AUDIO.exists(), "Esperar a que termine la extracción del dataset."

class UrbanDataset(Dataset):

    def __init__(self, archivo):
        self.df = pd.read_csv(archivo)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):

        fila = self.df.iloc[i]

        ruta = AUDIO / f"fold{fila['fold']}" / fila["slice_file_name"]

        y, _ = librosa.load(ruta, sr=32000, mono=True)

        y = librosa.util.fix_length(y, size=128000)

        return (
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(int(fila["classID"])),
            fila["slice_file_name"]
        )

train = UrbanDataset(BASE / "data/particion_train.csv")
val = UrbanDataset(BASE / "data/particion_val.csv")
test = UrbanDataset(BASE / "data/particion_test.csv")

print("Particiones:", len(train), len(val), len(test))

assert (len(train), len(val), len(test)) == (7000, 816, 837)

train_loader = DataLoader(train, batch_size=32,
                         shuffle=True, num_workers=2)

val_loader = DataLoader(val, batch_size=32,
                       num_workers=2)

test_loader = DataLoader(test, batch_size=32,
                        num_workers=2)

# Recuperar el clasificador entrenado M0
clasificador = nn.Linear(512, 10).to(device)
clasificador.load_state_dict(estado_m0)

# Ajuste fino parcial: bloque 4 + clasificador
optimizador = torch.optim.AdamW([
    {"params": cnn10.conv_block4.parameters(), "lr": 1e-5},
    {"params": clasificador.parameters(), "lr": 1e-4}
])

criterio = nn.CrossEntropyLoss()

# Mantener estadísticas BN y dropout fijos.
# Los parámetros descongelados sí reciben gradientes.
cnn10.eval()
clasificador.train()

torch.cuda.reset_peak_memory_stats()
inicio = time.time()

perdidas = []

for x, y, _ in tqdm(train_loader, desc="M1 - Época 1"):

    x, y = x.to(device), y.to(device)

    optimizador.zero_grad()

    embedding = cnn10(x, None)["embedding"]
    salida = clasificador(embedding)

    loss = criterio(salida, y)
    loss.backward()
    optimizador.step()

    perdidas.append(loss.item())

tiempo_entrenamiento = time.time() - inicio
memoria_gpu = torch.cuda.max_memory_allocated() / 1024**3

print("Loss entrenamiento:", np.mean(perdidas))
print("Tiempo entrenamiento:", tiempo_entrenamiento)
print("Memoria GPU máxima GiB:", memoria_gpu)

@torch.no_grad()
def evaluar(loader):

    cnn10.eval()
    clasificador.eval()

    reales, predichas, nombres = [], [], []

    for x, y, archivos in tqdm(loader):

        x = x.to(device)

        salida = clasificador(
            cnn10(x, None)["embedding"]
        )

        reales.extend(y.numpy())
        predichas.extend(salida.argmax(1).cpu().numpy())
        nombres.extend(archivos)

    return reales, predichas, nombres

# Validación
yv, pv, _ = evaluar(val_loader)

f1_val = f1_score(yv, pv, average="macro")

print("F1 macro validación:", f1_val)

torch.save({
    "cnn10": cnn10.state_dict(),
    "clasificador": clasificador.state_dict()
}, "/content/M1_mejor.pth")

# Prueba final: una única evaluación
yt, pt, archivos = evaluar(test_loader)

metricas = {
    "accuracy": accuracy_score(yt, pt),
    "precision_macro": precision_score(
        yt, pt, average="macro", zero_division=0
    ),
    "recall_macro": recall_score(
        yt, pt, average="macro"
    ),
    "f1_macro": f1_score(
        yt, pt, average="macro"
    ),
    "tiempo_entrenamiento_seg": tiempo_entrenamiento,
    "memoria_gpu_GiB": memoria_gpu
}

pd.DataFrame([metricas]).to_csv(
    SALIDA / "metricas_M1.csv", index=False
)

pd.DataFrame({
    "slice_file_name": archivos,
    "real": yt,
    "prediccion": pt
}).to_csv(SALIDA / "predicciones_M1.csv", index=False)

pd.DataFrame(classification_report(
    yt, pt, labels=list(range(10)),
    output_dict=True, zero_division=0
)).T.to_csv(SALIDA / "reporte_M1.csv")

pd.DataFrame(confusion_matrix(
    yt, pt, labels=list(range(10))
)).to_csv(SALIDA / "matriz_M1.csv")

pd.DataFrame({
    "epoca": [1],
    "loss_train": [np.mean(perdidas)],
    "f1_macro_val": [f1_val]
}).to_csv(SALIDA / "historial_M1.csv", index=False)

print("\n=== RESULTADOS FINALES M1 ===")
print(pd.DataFrame([metricas]).T)
"""
SIAAR - CP2: Preparación de datos UrbanSound8K.
Grupo g07 - Inteligencia Artificial - UPeU.
"""

from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import librosa

SR = 32000
DURACION = 4
N_MUESTRAS = SR * DURACION


def preprocesar_audio(ruta):
    """Convierte el audio a mono, 32 kHz y 4 segundos."""

    y, _ = librosa.load(ruta, sr=SR, mono=True)

    y = librosa.util.fix_length(y, size=N_MUESTRAS)

    return y.astype(np.float32)


def preparar_datos(ruta_dataset, salida):

    base = Path(ruta_dataset)

    df = pd.read_csv(
        base / "metadata" / "UrbanSound8K.csv"
    )

    # Verificación de calidad
    print("Registros originales:", len(df))
    print("Valores nulos:", df.isnull().sum().sum())

    df["ruta_audio"] = df.apply(
        lambda r: str(
            base / "audio" / f"fold{r['fold']}"
            / r["slice_file_name"]
        ),
        axis=1
    )

    faltantes = sum(
        not Path(p).is_file() for p in df["ruta_audio"]
    )

    print("Archivos faltantes:", faltantes)

    if faltantes:
        raise ValueError("Existen archivos WAV faltantes.")

    df["duracion"] = df["end"] - df["start"]

    # Particiones originales
    train = df[df["fold"].isin(range(1, 9))].copy()
    val = df[df["fold"] == 9].copy()
    test = df[df["fold"] == 10].copy()

    # Auditoría de fsID
    ids_comunes = set(train["fsID"]) & set(val["fsID"])

    print("fsID compartidos:", ids_comunes)

    cantidad_anterior = len(train)

    # Corrección del solapamiento
    train = train[
        ~train["fsID"].isin(ids_comunes)
    ].copy()

    print("Muestras excluidas:",
          cantidad_anterior - len(train))

    # Verificación de independencia por fsID
    ids_train = set(train["fsID"])
    ids_val = set(val["fsID"])
    ids_test = set(test["fsID"])

    assert not (ids_train & ids_val)
    assert not (ids_train & ids_test)
    assert not (ids_val & ids_test)

    # Exportar manifiestos de las particiones
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)

    particiones = {
        "train": train,
        "val": val,
        "test": test
    }

    for nombre, datos in particiones.items():

        datos.drop(columns=["ruta_audio"]).to_csv(
            salida / f"particion_{nombre}.csv",
            index=False
        )

        print(f"{nombre}: {len(datos)} muestras")

    print("Total:", len(train) + len(val) + len(test))
    print("Solapamientos de fsID: 0")

    return train, val, test


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="/content/UrbanSound8K"
    )

    parser.add_argument(
        "--output",
        default="data"
    )

    args = parser.parse_args()

    preparar_datos(args.dataset, args.output)

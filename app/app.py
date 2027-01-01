"""SIAAR — CP4 / g07. Interfaz Gradio de clasificación y RAG.
Adaptación del notebook experimental al punto de entrada del docente.
Ejecutar desde la raíz del repositorio:
    python app/app.py --weights /ruta/M1_mejor.pth --panns /ruta/PANNs
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import chromadb
import gradio as gr
import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

REPO = Path(__file__).resolve().parents[1]
MODELO_EMBEDDINGS = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODELO_LLM = "Qwen/Qwen2.5-1.5B-Instruct"


def inicializar(args):
    global device, modelo_embeddings, coleccion, cnn10, clasificador, CLASES
    global tokenizer_llm, modelo_llm, cliente_chroma

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA no disponible; use --device cpu.")
    print("Dispositivo:", device)

    # Verificación antes de cargar modelos pesados.
    pesos = args.weights.expanduser().resolve()
    panns = args.panns.expanduser().resolve()
    if not pesos.is_file():
        raise FileNotFoundError(f"No se encuentra el checkpoint original M1: {pesos}")
    if not (panns / "pytorch/models.py").is_file():
        raise FileNotFoundError(f"Clona el repositorio PANNs en {panns} o usa --panns.")
    corpus = REPO / "data/sample/documents.jsonl"
    particion = REPO / "data/particion_train.csv"
    for archivo in (corpus, particion):
        if not archivo.is_file():
            raise FileNotFoundError(f"Falta el archivo del proyecto: {archivo}")

    # Corpus CP4: cada documento es un fragmento.
    documentos = [json.loads(linea) for linea in corpus.read_text(encoding="utf-8").splitlines() if linea.strip()]
    if not documentos or any(not isinstance(d.get("id"), str) or not d["id"].strip() or
                             not isinstance(d.get("text"), str) or not d["text"].strip()
                             for d in documentos):
        raise ValueError("Corpus vacío o inválido.")
    ids_documentos = [d["id"] for d in documentos]
    textos_documentos = [d["text"] for d in documentos]
    if len(ids_documentos) != len(set(ids_documentos)):
        raise ValueError("IDs duplicados en corpus.")
    modelo_embeddings = SentenceTransformer(MODELO_EMBEDDINGS, device=device)
    embeddings = modelo_embeddings.encode(textos_documentos, convert_to_numpy=True, normalize_embeddings=True)
    if embeddings.shape != (len(documentos), 384):
        raise ValueError("Dimensión inesperada de embeddings.")
    huella = hashlib.sha256(corpus.read_bytes()).hexdigest()[:12]
    ruta_chroma = args.cache.expanduser().resolve() / huella
    cliente_chroma = chromadb.PersistentClient(path=str(ruta_chroma))
    coleccion = cliente_chroma.get_or_create_collection(
        name="siaar_documentos", embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}}
    )
    coleccion.upsert(ids=ids_documentos, documents=textos_documentos,
                     embeddings=embeddings.tolist())
    if set(coleccion.get(include=[])["ids"]) != set(ids_documentos):
        raise RuntimeError("La colección no coincide con el corpus.")

    # Restaurar CNN10 y el clasificador aprendido, sin entrenamiento.
    sys.path.insert(0, str(panns / "pytorch"))
    sys.path.insert(0, str(panns / "utils"))
    from models import Cnn10
    estado_m1 = torch.load(pesos, map_location="cpu", weights_only=True)
    if not isinstance(estado_m1, dict) or not {"cnn10", "clasificador"} <= estado_m1.keys():
        raise ValueError("Checkpoint M1 incompatible.")
    cnn10 = Cnn10(sample_rate=32000, window_size=1024, hop_size=320,
                  mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    clasificador = nn.Linear(512, 10)
    cnn10.load_state_dict(estado_m1["cnn10"], strict=True)
    clasificador.load_state_dict(estado_m1["clasificador"], strict=True)
    cnn10 = cnn10.to(device).eval()
    clasificador = clasificador.to(device).eval()
    for parametro in list(cnn10.parameters()) + list(clasificador.parameters()):
        parametro.requires_grad_(False)
    tabla_clases = pd.read_csv(particion)[["classID", "class"]].drop_duplicates().sort_values("classID")
    CLASES = dict(zip(tabla_clases["classID"], tabla_clases["class"]))
    if len(tabla_clases) != 10 or set(CLASES) != set(range(10)):
        raise ValueError("Las clases no coinciden con las 10 salidas de M1.")

    # Cargar el LLM de la evaluación experimental.
    tokenizer_llm = AutoTokenizer.from_pretrained(MODELO_LLM)
    modelo_llm = AutoModelForCausalLM.from_pretrained(
        MODELO_LLM,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()
    print("SIAAR inicializado: M1, RAG y LLM.")


def recuperar_documentos(consulta, k=3):
    if not isinstance(consulta, str) or not consulta.strip():
        raise ValueError("La consulta no puede estar vacía.")
    if not isinstance(k, int) or k < 1:
        raise ValueError("k debe ser un entero positivo.")
    if coleccion.count() == 0:
        raise RuntimeError("La colección vectorial está vacía.")
    embedding_consulta = modelo_embeddings.encode(consulta, convert_to_numpy=True, normalize_embeddings=True)
    return coleccion.query(
        query_embeddings=[embedding_consulta.tolist()],
        n_results=min(k, coleccion.count()),
        include=["documents", "metadatas", "distances"]
    )


def preprocesar_audio(ruta_audio):

    audio, _ = librosa.load(
        ruta_audio,
        sr=32000,
        mono=True
    )

    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("Audio vacío o inválido.")

    audio = librosa.util.fix_length(
        audio,
        size=128000
    )

    tensor = torch.tensor(
        audio,
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    return tensor


@torch.inference_mode()
def clasificar_audio(ruta_audio):

    x = preprocesar_audio(ruta_audio)

    embedding = cnn10(x, None)["embedding"]

    logits = clasificador(embedding)

    probabilidades = torch.softmax(logits, dim=1)

    valores, indices = torch.topk(
        probabilidades[0], k=3
    )

    resultados = [
        {
            "clase": CLASES[int(indice.item())],
            "puntuacion": float(valor.item())
        }
        for valor, indice in zip(valores, indices)
    ]

    return resultados


@torch.inference_mode()
def generar_respuesta(prompt):

    mensajes = [
        {
            "role": "system",
            "content": (
                "Eres el asistente del proyecto "
                "experimental SIAAR. Responde en "
                "español, de manera técnica y clara. "
                "No inventes información, métricas "
                "ni referencias. Reconoce la incertidumbre "
                "y la necesidad de verificación humana."
            )
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    texto = tokenizer_llm.apply_chat_template(
        mensajes,
        tokenize=False,
        add_generation_prompt=True
    )

    entradas = tokenizer_llm(
        texto,
        return_tensors="pt",
        add_special_tokens=False
    ).to(device)

    salida = modelo_llm.generate(
        **entradas,
        max_new_tokens=150 if device == "cpu" else 220,
        do_sample=False
    )

    nuevos_tokens = salida[
        0, entradas["input_ids"].shape[1]:
    ]

    return tokenizer_llm.decode(
        nuevos_tokens,
        skip_special_tokens=True
    ).strip()


def responder_siaar(
    pregunta,
    predicciones=None,
    usar_rag=True
):

    evidencia = "No se proporcionó clasificación acústica."

    if predicciones:
        evidencia = "\n".join(
            f"{p['clase']}: {p['puntuacion']:.2%}"
            for p in predicciones
        )

    fuentes = []
    contexto = "No se proporcionaron documentos."

    if usar_rag:

        consulta = pregunta

        if predicciones:
            clase = predicciones[0]["clase"]

            consulta += (
                f" Evento acústico: {clase}. "
                "Limitaciones y verificación humana."
            )

        recuperados = recuperar_documentos(
            consulta, k=3
        )

        fuentes = recuperados["ids"][0]

        contexto = "\n".join(
            f"[{id_doc}] {texto}"
            for id_doc, texto in zip(
                fuentes,
                recuperados["documents"][0]
            )
        )

    prompt = f"""
Analiza la siguiente información de SIAAR.

RESULTADOS DEL CLASIFICADOR:
{evidencia}

DOCUMENTOS DE REFERENCIA:
{contexto}

PREGUNTA:
{pregunta}

Responde en español, en un máximo de 100 palabras.
Distingue predicción acústica de un hecho confirmado.
Si existen documentos, cita sus identificadores.
No inventes datos ni referencias.
Si falta evidencia, indica esa limitación.
No ordenes acciones operativas automáticas.
Las puntuaciones del clasificador son valores Softmax,
no métricas de precisión ni probabilidades calibradas.
No describas una puntuación individual como precisión.
"""

    respuesta = generar_respuesta(prompt)

    return {
        "respuesta": respuesta,
        "fuentes": fuentes,
        "contexto": contexto
    }


def analizar_audio_siaar(
    ruta_audio,
    usar_rag=True
):

    predicciones = clasificar_audio(ruta_audio)

    pregunta = (
        "Interpreta la clasificación acústica, "
        "explica sus limitaciones y la necesidad "
        "de verificación humana."
    )

    reporte = responder_siaar(
        pregunta,
        predicciones=predicciones,
        usar_rag=usar_rag
    )

    return {
        "predicciones": predicciones,
        "reporte": reporte["respuesta"],
        "fuentes": reporte["fuentes"],
        "contexto": reporte["contexto"]
    }


def procesar_interfaz(audio, usar_rag):

    if audio is None:
        raise gr.Error("Seleccione un archivo de audio.")

    resultado = analizar_audio_siaar(
        audio,
        usar_rag=usar_rag
    )

    prediccion = resultado["predicciones"][0]

    tabla = [
        [p["clase"], round(p["puntuacion"] * 100, 2)]
        for p in resultado["predicciones"]
    ]

    fuentes = "\n".join(resultado["fuentes"])

    return (
        prediccion["clase"],
        f"{prediccion['puntuacion']:.2%}",
        tabla,
        resultado["reporte"],
        fuentes,
        resultado["contexto"]
    )

def chat(pregunta, usar_rag):
    """Conserva el modo de preguntas de la plantilla CP4."""
    if not isinstance(pregunta, str) or not pregunta.strip():
        raise gr.Error("Escribe una pregunta.")
    resultado = responder_siaar(pregunta, usar_rag=usar_rag)
    return resultado["respuesta"], "\n".join(resultado["fuentes"]), resultado["contexto"]


def construir_interfaz():
    with gr.Blocks(title="SIAAR - CP4") as demo:
        gr.Markdown("# SIAAR\nSistema Inteligente de Alertas Acústicas de Riesgo · Grupo g07")
        gr.Markdown("Clasificación acústica con M1, recuperación documental y generación con Qwen2.5.")
        with gr.Tab("Análisis acústico"):
            with gr.Row():
                with gr.Column():
                    audio = gr.Audio(sources=["upload"], type="filepath", label="Cargar audio WAV")
                    usar_rag = gr.Checkbox(value=True, label="Activar RAG")
                    boton = gr.Button("Analizar audio", variant="primary")
                with gr.Column():
                    clase = gr.Textbox(label="Clase predicha", interactive=False)
                    puntuacion = gr.Textbox(label="Puntuación Softmax", interactive=False)
                    tabla = gr.Dataframe(headers=["Clase", "Puntuación (%)"], interactive=False)
            reporte = gr.Textbox(label="Reporte generado por SIAAR", lines=7, interactive=False)
            fuentes = gr.Textbox(label="Documentos recuperados", interactive=False)
            contexto = gr.Textbox(label="Contexto documental", lines=5, interactive=False)
            boton.click(procesar_interfaz, inputs=[audio, usar_rag],
                        outputs=[clase, puntuacion, tabla, reporte, fuentes, contexto],
                        concurrency_id="siaar", concurrency_limit=1)
        with gr.Tab("Consulta documental"):
            pregunta = gr.Textbox(label="Pregunta sobre SIAAR", lines=2)
            rag_texto = gr.Checkbox(value=True, label="Activar RAG")
            consultar = gr.Button("Consultar", variant="primary")
            respuesta = gr.Textbox(label="Respuesta generada", lines=7, interactive=False)
            fuentes_texto = gr.Textbox(label="Documentos recuperados", interactive=False)
            contexto_texto = gr.Textbox(label="Contexto documental", lines=5, interactive=False)
            consultar.click(chat, inputs=[pregunta, rag_texto],
                            outputs=[respuesta, fuentes_texto, contexto_texto],
                            concurrency_id="siaar", concurrency_limit=1)
        gr.Markdown("**Advertencia:** prototipo experimental. Las puntuaciones Softmax no son "
                    "probabilidades calibradas ni métricas de precisión. No confirma incidentes "
                    "reales ni sustituye la verificación humana.")
    return demo


def main():
    parser = argparse.ArgumentParser(description="Aplicación integrada SIAAR CP4")
    parser.add_argument("--weights", type=Path, required=True, help="Ruta al checkpoint M1_mejor.pth de CP3")
    parser.add_argument("--panns", type=Path, required=True, help="Ruta al repositorio audioset_tagging_cnn")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "siaar" / "chroma")
    parser.add_argument("--share", action="store_true", help="Crear enlace público temporal de Gradio")
    args = parser.parse_args()
    inicializar(args)
    construir_interfaz().queue().launch(share=args.share)


if __name__ == "__main__":
    main()

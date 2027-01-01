# Aplicativo integrado SIAAR (CP4)
Grupo g07 — Especialización en Ciencia de Datos, UPeU.

Esta implementación adapta las funciones del notebook CP4 al punto de entrada
`app/app.py` de la plantilla del curso. Permite procesar un WAV o consultar la
documentación, con RAG activable. El prototipo no confirma incidentes ni
sustituye la verificación humana.

## Requisitos y ejecución
Desde la raíz del repositorio, en un entorno Python compatible con las dependencias:

```bash
python -m pip install -r app/requirements-cp4.txt
git clone https://github.com/qiuqiangkong/audioset_tagging_cnn.git PANNs
python app/app.py --weights /ruta/M1_mejor.pth --panns PANNs
```

Sustituir la ruta de pesos por la copia autorizada del checkpoint M1 de CP3
(respaldada en Google Drive, documentada en el repositorio). **No** subir los
pesos al GitHub. El script carga estrictamente ambos state_dict y no entrena.
En Windows, usar una ruta al archivo entre comillas si contiene espacios.
Se necesitan internet para descargar modelos y dependencias, suficiente
almacenamiento y memoria. CPU funciona como alternativa; GPU recomendada.
`--device cpu` fuerza CPU; `--device cuda` exige CUDA. `--share` habilita un
enlace público temporal, no recomendado para audios sensibles.
El corpus se lee desde `data/sample/documents.jsonl` y el mapa de clases desde
`data/particion_train.csv`. El índice se guarda fuera del repositorio.

## Evidencia y limitaciones
La prueba Gradio original se realizó en Colab con el notebook CP4, empleando
un WAV de test de sirena (98,69 % Softmax). La comparación textual de tres
preguntas con y sin RAG se ejecutó en CPU. Resultados: `eval/cp4/`.
La versión como script conserva las funciones principales y añade el acceso
de consulta textual de la plantilla; se comprobó su sintaxis, pero no se
reejecutó integralmente en un entorno independiente. Las revisiones exactas
de todos los modelos externos y dependencias no quedaron fijadas en el
experimento original. Las respuestas generadas pueden contener errores o
afirmaciones no respaldadas y deben revisarse.

# g07 – SIAAR: Sistema Inteligente de Alertas Acústicas de Riesgo

**Sistema inteligente de alerta temprana basado en aprendizaje profundo y generación aumentada por recuperación para la detección de eventos acústicos de riesgo urbano**

Especialización en Ciencia de Datos · Inteligencia Artificial · UPeU

| Campo | Descripción |
|---|---|
| Grupo | g07 |
| Integrantes | Jorge Ricardo Chambilla Araca (@JorgeAdrian2030) |
| Cliente | Centro municipal de monitoreo urbano de Tacna (escenario institucional representativo, sin convenio formal; propuesta propia). |
| Modalidad | Multimodal (audio y texto) |
| Estado | CP1 ✅ (integrado en main) · CP2 ✅ (evaluación experimental concluida; entrega y revisión pendientes) · Artículo ☐ · CP3 ☐ · CP4 ☐ · Final ☐ |

## 1. Problema y cliente (CP1)

La inseguridad ciudadana es un fenómeno complejo de solución multisectorial. Intervienen factores sociales, económicos, políticos, culturales, legales y tecnológicos, cuyas relaciones pueden analizarse desde la Teoría General de Sistemas (TGS). La tecnología constituye un componente complementario de la prevención, detección y atención de incidentes, no una solución integral al fenómeno.

En situaciones de emergencia, las comunicaciones convencionales pueden verse limitadas cuando las personas no pueden reportar oportunamente un incidente. Diferenciar posibles disparos de otros sonidos urbanos representa un desafío de reconocimiento acústico. Se propone explorar un mecanismo automatizado que facilite la detección y comunicación de eventos candidatos para su verificación humana. No se afirma que exista una deficiencia institucional medida en Tacna.

**Evidencia inicial (EV-001).** La propuesta se sustenta en el relato del autor y en su trayectoria de más de veinte años en diferentes áreas y especialidades de la Policía Nacional del Perú y áreas adscritas al MININTER, incluyendo actividades de criminalística, desarrollo de proyectos, observación, análisis y recopilación de información de hechos delictuosos. Esta experiencia motiva el proyecto, pero no constituye una medición de tiempos de respuesta ni una entrevista institucional. Se prevé consultar a representantes del público objetivo.

**Cliente y usuario:** centro municipal de monitoreo urbano de Tacna, como escenario representativo; el usuario directo es el operador que requiere información preliminar verificable y comprensible. Los beneficiarios indirectos son ciudadanos, comerciantes y familias; serenazgo y PNP son actores institucionales potenciales.

**Objetivo general:** desarrollar y evaluar un prototipo de clasificación de eventos acústicos urbanos con ajuste fino de un modelo preentrenado y generación de reportes contextualizados mediante RAG, como apoyo a la verificación humana de alertas.

**Objetivos específicos:** preparar datos sin fuga; adaptar el modelo; comparar línea base y ajuste fino; implementar y evaluar RAG; integrar y evaluar el prototipo funcional.

**Alcance:** clasificación de diez clases acústicas, comparación experimental, alertas preliminares, reportes con referencias, pruebas de seguridad y evaluación de uso. Se excluyen redes físicas de sensores, reconocimiento biométrico, seguimiento de personas, decisiones policiales automáticas y despliegue institucional. No se pretende demostrar reducción de criminalidad ni de tiempos de respuesta policial.

**PEAS del agente/aplicación**

| Desempeño | Entorno | Actuadores | Sensores |
|---|---|---|---|
| F1 macro, precisión y recall por clase, fidelidad documental, latencia y éxito de tareas | Grabaciones acústicas urbanas y escenario representativo de monitoreo | Clasificación, alertas digitales, reportes e interfaz gráfica | Archivos WAV y metadatos opcionales del evento |

**Documentación del CP1:** [Propuesta completa en PDF](docs/CP1_SIAAR.pdf) · [Referencias y recursos](docs/referencias.md).

## 2. Artículo científico base (CP1)

- **Referencia:** Kong, Q., Cao, Y., Iqbal, T., Wang, Y., Wang, W., & Plumbley, M. D. (2020). PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 28, 2880–2894. https://doi.org/10.1109/TASLP.2020.3030497
- **Idea central:** redes neuronales preentrenadas en AudioSet que transfieren representaciones acústicas a nuevas tareas de reconocimiento de audio.
- **Qué reproducimos o adaptamos:** CNN10 como extractor preentrenado, nuevo clasificador de diez clases y ajuste fino parcial sobre UrbanSound8K. Se propone integrar RAG como contribución tecnológica; la originalidad científica requiere revisar antecedentes.
- **Estado:** artículo base seleccionado en CP1; PR del CP1 integrado en main. Presentación y análisis crítico previstos para el 20/12/2026. No se dispone de confirmación separada de la validación del artículo.

### Modelo preentrenado y viabilidad técnica (CP1)

| Elemento | Selección preliminar |
|---|---|
| Modelo | PANNs CNN10; preentrenado en AudioSet (527 categorías multietiqueta) |
| Pesos | `Cnn10_mAP=0.380.pth` (25,2 MB según ficha preliminar); [Zenodo](https://zenodo.org/records/3960586) |
| Código | [Repositorio oficial](https://github.com/qiuqiangkong/audioset_tagging_cnn), MIT |
| Entrada | Audio mono a 32 kHz; FFT 1024 muestras, salto 320, 64 bandas Mel |
| Adaptación | Clasificador multiclase de diez categorías; último bloque convolucional y capa densa ajustables |
| Parámetros | 6 302 735 parámetros totales contabilizados en el CNN10 cargado (incluye el frontend y la salida original); 0 entrenables en el extractor congelado y 5 130 en el nuevo clasificador. Conteo de M1 pendiente |
| Entorno | Google Colab, Tesla T4 verificada, Python 3.13.18, PyTorch 2.14.1+cu130, TorchLibrosa, NumPy, Pandas, scikit-learn |
| Memoria | 2–6 GB estimados para CNN10; consumo máximo real aún no medido |
| Tiempo por partición | CP2 medido: extracción completa 1,92 min; entrenamiento del clasificador 6,33 s. Ajuste parcial de M1: estimación de CP1 de 30–120 min por fold, pendiente de prueba |
| Volumen | 8 732 audios originales; 8 653 utilizados en CP2 tras auditoría de fsID |
| Contingencia | Reducir lote, épocas y capas ajustables; guardar checkpoints; ejecutar LLM por separado o cuantizado |

En CP2 se verificó la GPU, se descargaron y cargaron los pesos y se ejecutó la inferencia y el entrenamiento del clasificador. La memoria máxima utilizada y la licencia específica de los pesos originales siguen pendientes de confirmación. El mAP 0,380 corresponde al preentrenamiento en AudioSet, no al desempeño de SIAAR.

## 3. Datos (CP2)

**Preparación y auditoría ejecutadas el 12/12/2026.**

UrbanSound8K (Salamon, Jacoby y Bello, 2014): 8 732 fragmentos WAV etiquetados de hasta cuatro segundos, diez clases y diez folds predefinidos, con metadatos CSV. Licencia declarada: CC BY-NC 3.0 (uso no comercial). [Fuente oficial](https://urbansounddataset.weebly.com/urbansound8k.html) · [Descarga Zenodo](https://zenodo.org/records/1203745).

### 3.1. Adquisición y análisis exploratorio

- Archivo `UrbanSound8K.tar.gz`: 6 023 741 708 bytes; descarga completa en 23 min 18 s.
- Metadatos: 8 732 filas y 8 columnas; cero valores nulos en las ocho columnas originales.
- Archivos WAV encontrados: 8 732; faltantes: 0.
- Se analizaron duración, distribución de clases y formas de onda; se comprobó la reproducción de una muestra real.
- No se redistribuyen los audios completos en GitHub. Se conservan sus etiquetas originales.

| Clase | Muestras originales |
|---|---:|
| air_conditioner | 1000 |
| car_horn | 429 |
| children_playing | 1000 |
| dog_bark | 1000 |
| drilling | 1000 |
| engine_idling | 1000 |
| gun_shot | 374 |
| jackhammer | 1000 |
| siren | 929 |
| street_music | 1000 |
| **Total** | **8732** |

La clase `gun_shot` representa el 4,28 % del conjunto original. El desbalance justifica la evaluación mediante F1 macro y métricas por clase.

### 3.2. Particiones y prevención de fuga de datos

Se eligió el protocolo de partición fija previsto como alternativa en CP1, por alcance y disponibilidad de tiempo: folds 1–8 para entrenamiento, 9 para validación y 10 para prueba. No equivale a una validación cruzada completa de diez folds.

La auditoría detectó un `fsID` compartido entre entrenamiento y validación (`180937`): 79 fragmentos `jackhammer` del fold 1 y 16 fragmentos `drilling` del fold 9. Se excluyeron solamente los 79 fragmentos de entrenamiento, sin modificar validación ni prueba. Los archivos originales permanecen intactos.

| Partición | Folds | Antes | Después | Porcentaje final |
|---|---|---:|---:|---:|
| Entrenamiento | 1–8 | 7079 | 7000 | 80,90 % |
| Validación | 9 | 816 | 816 | 9,43 % |
| Prueba | 10 | 837 | 837 | 9,67 % |
| **Total** | | **8732** | **8653** | **100 %** |

Después de la corrección, las tres intersecciones de `fsID` entre particiones fueron cero. Esto descarta ese tipo de solapamiento dentro del experimento, pero no demuestra ausencia de duplicados acústicos o de solapamiento con AudioSet. Las mismas particiones depuradas se conservarán para M1.

Manifiestos: [entrenamiento](data/particion_train.csv) · [validación](data/particion_val.csv) · [prueba](data/particion_test.csv).

### 3.3. Preprocesamiento acústico

- Conversión a mono y remuestreo a 32 000 Hz con librosa.
- Duración fija de 4 segundos (128 000 muestras float32), mediante relleno con ceros o recorte.
- Frontend de CNN10: ventana de 1024 muestras, salto de 320, 64 bandas Mel, rango de 50 a 14 000 Hz.
- Extracción de embeddings de 512 dimensiones en lotes de 32, con CNN10 en modo evaluación y sin gradientes.

Se procesaron las 8 653 muestras; matrices obtenidas: entrenamiento (7000, 512), validación (816, 512) y prueba (837, 512). Tiempo total de extracción y almacenamiento: 1,92 minutos. La representatividad de grabaciones urbanas de Tacna sigue pendiente de evaluación.

## 4. Línea base (CP2)

**M0 implementado, entrenado y evaluado.** Se empleó transferencia de aprendizaje con CNN10 congelado y un clasificador lineal nuevo de 512 entradas y 10 salidas. No se modificaron los pesos preentrenados.

```mermaid
flowchart LR
    A[Audio mono 32 kHz] --> B[128 000 muestras]
    B --> C[CNN10 congelado]
    C --> D[Embedding 512]
    D --> E[Clasificador lineal 512 a 10]
    E --> F[Clase candidata]
```

### 4.1. Configuración experimental y viabilidad

| Elemento | Configuración ejecutada |
|---|---|
| GPU | Tesla T4, CUDA disponible |
| Memoria GPU disponible según propiedades | 14,56 GiB de capacidad total |
| RAM total | 12,67 GiB |
| Disco libre inicial | 112,54 GiB |
| Pesos CNN10 | 25 237 595 bytes, descargados de Zenodo |
| Parámetros CNN10 congelados | 6 302 735 |
| Clasificador | Linear(512, 10), 5 130 parámetros entrenables |
| Semilla | 42 (NumPy y PyTorch) |
| Optimizador | AdamW, learning rate 0,001 |
| Pérdida | CrossEntropyLoss sin ponderación |
| Lote / épocas máximas | 32 / 15 |
| Early stopping | Paciencia 5; no se activó en las 15 épocas |
| Selección del checkpoint | Menor pérdida de validación, época 11 (0,4850) |
| Tiempo de entrenamiento del clasificador | 6,33 segundos |

El tiempo del clasificador no incluye la extracción de embeddings. Los tiempos corresponden a una ejecución en Colab, no a garantías de desempeño en otros equipos. No se midió el consumo máximo real de memoria.

### 4.2. Resultados sobre el conjunto de prueba

Se evaluó el checkpoint seleccionado mediante validación en las 837 muestras de prueba reservadas. El conjunto de prueba no se utilizó para actualizar pesos ni seleccionar el checkpoint.

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | Recall gun_shot |
|---|---:|---:|---:|---:|---:|
| M0: CNN10 congelado + clasificador nuevo | 0,8399 | 0,8763 | 0,8398 | 0,8503 | 0,9375 |

Clasificaciones correctas: 703 de 837; errores: 134.

| Clase | Precision | Recall | F1-score | Soporte |
|---|---:|---:|---:|---:|
| air_conditioner | 0,6466 | 0,7500 | 0,6944 | 100 |
| car_horn | 0,9630 | 0,7879 | 0,8667 | 33 |
| children_playing | 0,8198 | 0,9100 | 0,8626 | 100 |
| dog_bark | 0,6935 | 0,8600 | 0,7679 | 100 |
| drilling | 0,8652 | 0,7700 | 0,8148 | 100 |
| engine_idling | 0,8265 | 0,8710 | 0,8482 | 93 |
| gun_shot | 1,0000 | 0,9375 | 0,9677 | 32 |
| jackhammer | 1,0000 | 0,9896 | 0,9948 | 96 |
| siren | 1,0000 | 0,6024 | 0,7519 | 83 |
| street_music | 0,9485 | 0,9200 | 0,9340 | 100 |

### 4.3. Curvas de aprendizaje y análisis de errores

![Curvas de aprendizaje M0](resultados/curvas_M0.png)

El accuracy de entrenamiento llegó a 92,20 % en la época 15. El máximo accuracy de validación fue 83,58 % (épocas 9 y 10). Se seleccionó la época 11 por su menor pérdida de validación (0,4850), según el criterio definido. La divergencia entre las curvas indica posible sobreajuste.

![Matriz de confusión M0](resultados/matriz_M0.png)

- `gun_shot`: 30 de 32 muestras correctas, 2 falsos negativos clasificados como `dog_bark` y cero falsos positivos en esta prueba. F1: 96,77 %. No garantiza ausencia de falsas alertas en condiciones reales.
- `siren`: 50 de 83 reconocidas; 27 confundidas con `dog_bark`. Recall: 60,24 %.
- Otras confusiones relevantes: `drilling` con `air_conditioner` (16) y `engine_idling` con `air_conditioner` (12).

### 4.4. Evidencias y artefactos

- [Notebook de implementación](notebooks/SIAAR_CP2_Linea_Base.ipynb).
- [Métricas globales](resultados/metricas_M0.csv) · [Reporte por clase](resultados/reporte_clases_M0.csv).
- [Historial de entrenamiento](resultados/historial_M0.csv) · [Matriz numérica](resultados/matriz_M0.csv) · [Predicciones](resultados/predicciones_M0.csv).
- [Pesos del nuevo clasificador](resultados/M0_mejor.pth), distintos de los pesos originales de CNN10.

Los embeddings completos se respaldaron localmente y pueden regenerarse con el notebook. La integración de RAG y el ajuste fino de CNN10 aún no se han ejecutado.

### 4.5. Contribución de mejora - Sesiones 4 y 5

**Mejora propuesta:** ajuste fino parcial de CNN10 (M1).

La propuesta busca adaptar las representaciones acústicas
al dominio de UrbanSound8K y evaluar una posible mejora
respecto a la línea base M0.

| Métrica | M0 (evaluado) | M1 (pendiente) |
|---|---:|---|
| Accuracy | 0.8399 | Por evaluar |
| F1 macro | 0.8503 | Por evaluar |
| Recall gun_shot | 0.9375 | Por evaluar |
| Recall siren | 0.6024 | Por evaluar |

Se conservarán las mismas particiones depuradas y
las métricas de evaluación del CP2.

Documentación complementaria:

- [Registro de decisiones](docs/decisions.md)
- [Registro de experimentos](docs/experiments.md)

**Estado:** propuesta documentada. La implementación
y evaluación experimental de M1 están pendientes para CP3.

## 5. Mejora sobre la línea base (CP3)

**Estado de la mejora (CP3):** implementada,
entrenada y evaluada.

Se realizó el ajuste fino parcial del bloque
convolucional 4 de CNN10 y del clasificador
previamente entrenado en M0.

### 5.1. Configuración experimental ejecutada

| Configuración | M0 | M1 |
|---|---|---|
| Épocas ejecutadas | 15 | 1 |
| Batch size | 32 | 32 |
| Learning rate clasificador | 0,001 | 0,0001 |
| Learning rate CNN10 | Congelada | 0,00001 |
| Optimizador | AdamW | AdamW |
| Pérdida | CrossEntropyLoss | CrossEntropyLoss |
| Early stopping | Paciencia 5 | No aplicado |
| Semilla | 42 | 42 |
| GPU | Tesla T4 | Tesla T4 |
| Muestras de prueba | 837 | 837 |

### 5.2. Comparación con la línea base

| Métrica | M0 | M1 | Diferencia (pp) |
|---|---:|---:|---:|
| Accuracy | 83,99 % | 85,07 % | +1,08 |
| Precision macro | 87,63 % | 87,57 % | -0,06 |
| Recall macro | 83,98 % | 85,73 % | +1,75 |
| F1 macro | 85,03 % | 86,07 % | +1,04 |
| Recall gun_shot | 93,75 % | 96,88 % | +3,13 |
| F1 gun_shot | 96,77 % | 98,41 % | +1,64 |
| Recall siren | 60,24 % | 61,45 % | +1,21 |
| F1 siren | 75,19 % | 76,12 % | +0,93 |

![Comparación M0 vs. M1](eval/comparacion_M0_M1.png)

### 5.3. Conclusión experimental

El ajuste fino parcial registra una mejora
preliminar del F1 macro de 1,04 puntos porcentuales.

Los falsos negativos de disparos disminuyeron
de dos a uno sobre 32 muestras de prueba.

Se realizó una sola época de ajuste fino. Los
resultados son preliminares y requieren validación
adicional antes de una aplicación operativa.

### 5.4. Evidencias

- [Configuración experimental](eval/configs/m1_config.json)
- [Notebook CP3](notebooks/SIAAR_CP3_M1.ipynb)
- [Código fuente](src/train_m1.py)
- [Registro de experimentos](docs/experiments.md)
- [Matriz de confusión M1](eval/matriz_M1.png)
- [Pesos de M1 en Google Drive](https://drive.google.com/file/d/1uFE-vc1uvaKRb952O7YIYsK9VjGVmcxD/view?usp=sharing)

## 6. CP4 — Aplicación integrada M1 + RAG + LLM

### Objetivo

Implementar un prototipo funcional del Sistema Inteligente de Alertas Acústicas de Riesgo (SIAAR), integrando clasificación acústica, recuperación documental y
generación de reportes contextualizados.

### Arquitectura del sistema implementado

```mermaid
flowchart TD
    A[Audio WAV] --> B[Preprocesamiento]
    B --> C[Modelo M1 - PANNs CNN10]
    C --> D[Clasificación y puntuación Softmax]
    D --> F[Consulta RAG]
    G[Corpus documental - 12 documentos] --> H[Embeddings MiniLM]
    H --> I[ChromaDB]
    I --> F
    F --> J[LLM Qwen2.5-1.5B-Instruct]
    D --> J
    J --> K[Reporte contextualizado]
    D --> M[Interfaz Gradio]
    K --> M
    M --> L[Verificación humana]
```

### Componentes tecnológicos

| Componente | Tecnología |
|---|---|
| Clasificación acústica | PANNs CNN10 - M1 |
| Corpus documental | 12 documentos JSONL |
| Embeddings | MiniLM multilingüe |
| Base vectorial | ChromaDB |
| Recuperación | Top-K = 3 |
| Modelo generativo | Qwen2.5-1.5B-Instruct |
| Interfaz gráfica | Gradio |
| Entorno experimental | Google Colab GPU/CPU |

### Resultados experimentales

| Indicador | Resultado |
|---|---:|
| F1 macro M0 | 85.03 % |
| F1 macro M1 | 86.07 % |
| Mejora F1 macro | +1.04 pp |
| Hit@1 | 62.50 % |
| Hit@3 | 87.50 % |
| MRR@3 | 0.7292 |
| Tiempo promedio sin RAG (CPU) | 83.86 s |
| Tiempo promedio con RAG (CPU) | 116.79 s |

### Prueba funcional

Se verificó el funcionamiento del aplicativo Gradio mediante un audio real de UrbanSound8K.

- Clase real: siren.
- Clase predicha: siren.
- Puntuación Softmax: 98.69 %.
- Documentos recuperados: siaar_10, siaar_12 y siaar_01.

### Entregables CP4

- [Notebook integrado](notebooks/SIAAR_CP4_Aplicacion_Integrada.ipynb)
- [Código del aplicativo](app/app.py)
- [Instrucciones de ejecución](app/README.md)
- [Dependencias CP4](app/requirements-cp4.txt)
- [Corpus documental](data/sample/documents.jsonl)
- [Resultados experimentales](eval/cp4/)
- [Registro de experimentos](docs/experiments.md)
- [Registro de decisiones](docs/decisions.md)

### Reproducibilidad

El modelo M1 se recupera desde el checkpoint generado en CP3, sin repetir su entrenamiento.

El notebook contiene el procedimiento de integración.
Las instrucciones de ejecución independiente se encuentran en `app/README.md`.

### Conclusiones y limitaciones

La integración permitió implementar un prototipo funcional de clasificación acústica y generación de reportes contextualizados.

El RAG aportó información específica del proyecto a las respuestas del LLM, con un incremento del tiempo promedio de respuesta en CPU del 39.26 %.

Los resultados son preliminares. Se requiere ampliar el corpus, las consultas de evaluación y la validación con audios independientes, así como verificar la
ejecución integral del aplicativo fuera de Colab.

SIAAR no confirma incidentes reales. Sus predicciones requieren supervisión y verificación humana.

### Próximos pasos

- Ampliar la evaluación del recuperador y del LLM.
- Evaluar fidelidad, relevancia y afirmaciones no sustentadas.
- Evaluar la resistencia frente a la inyección de prompts.
- Realizar pruebas con usuarios representativos.
- Validar el sistema con audios independientes.

## 7. Resultados, riesgos y limitaciones (Final)

Los checkpoints CP2 y CP3 permitieron evaluar los modelos M0 y M1, respectivamente. En CP4 se implementó un prototipo integrado con M1, RAG, LLM y Gradio.

Los resultados son preliminares y se limitan a las particiones experimentales de UrbanSound8K, al corpus documental construido y a las consultas evaluadas.

No demuestran generalización a Tacna ni reducción de delitos o tiempos de respuesta operativa.
Se requiere validación adicional con audios independientes y condiciones reales.

Riesgos preliminares y controles: falsos positivos y negativos (análisis de errores y verificación humana); desbalance (evaluar ponderación de la pérdida con datos de entrenamiento); generalización limitada a ambientes locales; alucinaciones (referencias y abstención); inyección de prompts (separar documentos e instrucciones y realizar pruebas); privacidad (datos autorizados y minimización). No se automatizarán decisiones coercitivas ni se publicarán credenciales.

## 8. Cómo ejecutar

### Reproducción del CP2 en Google Colab

1. Abrir [el notebook CP2](notebooks/SIAAR_CP2_Linea_Base.ipynb) en Google Colab y activar GPU (preferentemente T4).
2. Ejecutar las celdas en orden: verificar entorno, descargar y extraer UrbanSound8K, cargar metadatos, auditar los fsID y excluir las 79 muestras indicadas. Comparar los tamaños con los manifiestos de `data/`.
3. Instalar TorchLibrosa mediante la celda del notebook, clonar el repositorio oficial PANNs y descargar los pesos CNN10 desde Zenodo. No reinstalar PyTorch si CUDA ya funciona.
4. Ejecutar preprocesamiento, extracción de embeddings, entrenamiento M0 y evaluación del checkpoint elegido. Los archivos se generan en `/content/resultados/`.
5. Descargar el respaldo ZIP y el notebook. El almacenamiento `/content/` es temporal; el dataset y los embeddings no se incluyen en GitHub.

Fuentes: [UrbanSound8K](https://zenodo.org/records/1203745) · [PANNs código](https://github.com/qiuqiangkong/audioset_tagging_cnn) · [pesos CNN10](https://zenodo.org/records/3960586). La reproducción se realizó en el entorno Colab descrito en la sección 4; falta fijar las versiones completas de dependencias y el commit exacto de PANNs para fortalecer la reproducibilidad.

### Ejecución de la aplicación integrada CP4

#### Opción 1. Google Colab

1. Abrir el [notebook CP4](notebooks/SIAAR_CP4_Aplicacion_Integrada.ipynb).
2. Montar Google Drive.
3. Recuperar el checkpoint M1 generado en CP3.
4. Ejecutar las celdas en orden.
5. Activar el lanzamiento de Gradio en la celda D4.

Se recomienda GPU, aunque el sistema admite CPU.
No es necesario repetir el entrenamiento de M1.

#### Opción 2. Entorno Python independiente

Consultar los siguientes recursos:

- [Instrucciones de instalación y ejecución](app/README.md).
- [Dependencias del aplicativo](app/requirements-cp4.txt).
- [Código fuente](app/app.py).

La ejecución integral en un entorno independiente requiere validación adicional.

## 9. Informe final (Final)

- Proyecto en Overleaf (enlace de lectura): pendiente.
- PDF final previsto: `docs/report/final-report.pdf`.

## 10. Créditos y licencias

| Recurso | Crédito / licencia |
|---|---|
| PANNs | Kong et al. (2020); código MIT; licencia específica de pesos pendiente de confirmación antes de redistribuir |
| UrbanSound8K | Salamon et al. (2014); CC BY-NC 3.0 |
| Qwen2.5-1.5B-Instruct | Qwen; Apache 2.0 según ficha preliminar |
| Embeddings MiniLM | Sentence Transformers; licencia por confirmar en la versión utilizada |
| FAISS y demás bibliotecas | Registrar versiones y licencias definitivas durante la implementación |
| Plantilla del curso | Repositorio proporcionado por el docente; conservar sus créditos y archivos de licencia |

Contribución actual del grupo: definición del problema, alcance, arquitectura propuesta, auditoría y preparación de datos, implementación reproducible en notebook y evaluación de M0. El ajuste fino y la integración generativa aún están pendientes. Los metadatos y artefactos derivados conservan la atribución y restricciones aplicables de UrbanSound8K; no se incluyen los WAV ni los pesos originales de PANNs. El uso de licencias de terceros no queda sustituido por la licencia del repositorio.

Referencias complementarias: Salamon, J., Jacoby, C., & Bello, J. P. (2014). A dataset and taxonomy for urban sound research. https://doi.org/10.1145/2647868.2655045; Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. https://arxiv.org/abs/2005.11401.

## 11. Bitácora de entregas

| Entrega | PR | Tag | Fecha |
|---|---|---|---|
| CP1 | [#1](https://github.com/ia-upg-upeu/g07/pull/1) (merged) | `cp1` (pendiente) | PR creado 06/12/2026; integración confirmada en captura del 12/12/2026 |
| CP2 | Pendiente de apertura | `cp2` (previsto) | Plazo original 11/12/2026; experimentación y versionamiento en rama 12/12/2026; exposición 13/12/2026 coordinada con el docente |
| CP3 | Pendiente | `cp3` (previsto) | 25/12/2026 (programada) |
| CP4 | Pendiente | `cp4` (previsto) | 01/01/2027 (programada) |
| Final | Pendiente | `final` (previsto) | 09/01/2027 (programada) |

Presentaciones programadas: CP1 06/12/2026; CP2 13/12/2026; artículo 20/12/2026; CP3 27/12/2026; CP4 03/01/2027; final 09/01/2027. El integrante registrado asumirá las actividades de datos, entrenamiento, evaluación, RAG, interfaz y documentación mientras no se modifique la composición del grupo.
\n
## CP3 - Ajuste fino parcial de CNN10 (M1)

**Estado:** ejecutado y evaluado.

### Configuración experimental

- Modelo inicial: PANNs CNN10 preentrenada y clasificador M0.
- Ajuste fino del bloque convolucional 4 y del clasificador.
- Bloques 1, 2 y 3 congelados.
- Estadísticas de BatchNorm y dropout en modo evaluación.
- AdamW: learning rate CNN10 = 0.00001.
- Learning rate del clasificador = 0.0001.
- Batch size = 32; semilla = 42; épocas = 1.
- GPU Tesla T4.
- Entrenamiento: 7000 muestras.
- Validación: 816 muestras.
- Prueba: 837 muestras.

### Comparación experimental M0 vs. M1

| Métrica | M0 | M1 | Diferencia (pp) |
|---|---:|---:|---:|
| Accuracy | 83.99% | 85.07% | +1.08 |
| Precision macro | 87.63% | 87.57% | -0.06 |
| Recall macro | 83.98% | 85.73% | +1.75 |
| F1 macro | 85.03% | 86.07% | +1.04 |
| Recall gun_shot | 93.75% | 96.88% | +3.13 |
| F1 gun_shot | 96.77% | 98.41% | +1.64 |
| Recall siren | 60.24% | 61.45% | +1.21 |
| F1 siren | 75.19% | 76.12% | +0.93 |

M1 clasificó correctamente 712 de 837 muestras,
frente a 703 de M0.

### Costo computacional

- Tiempo de entrenamiento M1: 90.12 segundos.
- Memoria GPU máxima asignada por PyTorch: 1.36 GiB.
- El tiempo de M0 (6.33 segundos) corresponde solo al
  entrenamiento del clasificador, sin extracción de embeddings.
  Por ello, los tiempos no son directamente equivalentes.

### Análisis de errores

- Disparos confundidos con ladridos: de 2 a 1.
- Sirenas confundidas con ladridos: de 27 a 24.
- Taladros confundidos con aire acondicionado: de 16 a 14.
- Motores confundidos con aire acondicionado: persisten 12 casos.
- M1 presenta cero falsos positivos de disparos en esta prueba.

### Limitaciones

Se realizó una sola época de ajuste fino. No se optimizó
exhaustivamente el número de épocas ni se midió la variabilidad
entre semillas. Las mejoras son preliminares y moderadas.

La cantidad de disparos en prueba es de 32 muestras.
Los resultados no garantizan ausencia de falsas alertas en
ambientes urbanos reales. El sistema requiere validación local
y supervisión humana.

La comparación de errores anterior es agregada por clase;
queda pendiente identificar las correcciones por muestra.

### Relación con PANNs

El artículo base fundamenta la transferencia de aprendizaje
mediante redes acústicas preentrenadas. SIAAR utiliza CNN10
y UrbanSound8K, mientras que los experimentos de transferencia
del artículo emplean CNN14 y otros conjuntos de datos.

Los resultados de ambos estudios no son directamente comparables.

### Evidencias y reproducibilidad

- Notebook: `notebooks/SIAAR_CP3_M1.ipynb`.
- Código fuente: `src/train_m1.py`.
- Configuración: `eval/configs/m1_config.json`.
- Resultados y gráficos: `eval/`.
- Los pesos de M1 pueden regenerarse mediante el notebook.
- No se versionan los pesos de M1 ni los datos WAV.

### Pesos del modelo M1

- Archivo: `M1_mejor.pth`.
- Formato: PyTorch.
- Ajuste fino parcial de CNN10: 1 época.
- Almacenamiento externo: Google Drive.
- [Descargar pesos del modelo M1](https://drive.google.com/file/d/1uFE-vc1uvaKRb952O7YIYsK9VjGVmcxD/view?usp=sharing)

Los pesos se almacenan fuera del repositorio GitHub.

### Próximos pasos

Ampliar el ajuste fino mediante validación, estudiar la
variabilidad, evaluar datos adicionales independientes y
desarrollar la integración con RAG para el CP4.


# Registro de decisiones

| Fecha | Decisión | Alternativas consideradas | Motivo |
|---|---|---|---|
| 2026-12-04 | Clasificación de eventos acústicos urbanos | Tutor multimodal, detección visual y reconocimiento de acciones | Relevancia social, disponibilidad de datos y viabilidad técnica |
| 2026-12-04 | Artículo científico PANNs | Audio Spectrogram Transformer (AST) | Disponibilidad de código y pesos preentrenados |
| 2026-12-04 | Modelo PANNs CNN10 | CNN14 y AST | Menor tamaño y requerimientos computacionales previstos |
| 2026-12-04 | Dataset UrbanSound8K | AudioSet y recopilación de datos propios | Datos etiquetados y particiones predefinidas |
| 2026-12-04 | Fine-tuning parcial | Entrenamiento desde cero y ajuste completo | Transferencia de aprendizaje y reducción del costo computacional |
| 2026-12-04 | Qwen2.5-1.5B-Instruct + RAG | LLM sin RAG y agentes | Generación contextualizada y respaldo documental |
| 2026-12-04 | Google Colab con GPU T4 | CPU local y servidor dedicado | Accesibilidad y reducción de costos |
| 2026-12-04 | Mantener los folds originales | Partición aleatoria | Reducir el riesgo de fuga de datos |
| 2026-12-04 | Interfaz Gradio | Streamlit y aplicación web personalizada | Facilidad de integración y demostración |
| 2026-12-04 | Verificación humana de alertas | Respuesta completamente automatizada | Reducir riesgos derivados de clasificaciones incorrectas |

**Nota:** Las decisiones corresponden a la planificación inicial del CP1. La viabilidad computacional, las licencias pendientes y el rendimiento de los modelos serán verificados durante las siguientes etapas. El artículo base y la estrategia de ajuste están sujetos a validación del docente.

## Decisiones técnicas y metodológicas del CP2

| Fecha | Decisión | Alternativas consideradas | Motivo |
|---|---|---|---|
| 2026-12-12 | Utilizar Google Colab con GPU Tesla T4 | CPU local, otras GPU | Disponibilidad comprobada de CUDA y 14,56 GiB de memoria GPU total. |
| 2026-12-12 | Utilizar UrbanSound8K completo como fuente original | Subconjunto reducido, otros datasets | Disponibilidad de 8732 audios etiquetados y diez clases acústicas. |
| 2026-12-12 | Utilizar una partición fija de los folds originales | Validación cruzada de diez folds, partición aleatoria | Reducir el costo experimental y mantener condiciones comparables entre M0 y M1. |
| 2026-12-12 | Auditar las particiones mediante fsID | Utilizar directamente los folds originales | Identificar posibles solapamientos de grabaciones entre particiones. |
| 2026-12-12 | Excluir 79 muestras del fsID 180937 del entrenamiento | Conservar todas las muestras, modificar validación | Eliminar el solapamiento identificado sin modificar validación ni prueba. |
| 2026-12-12 | Estandarizar los audios a mono, 32 kHz y 4 segundos | Duración variable, otras frecuencias | Compatibilidad con CNN10 y procesamiento uniforme por lotes. |
| 2026-12-12 | Congelar completamente CNN10 para M0 | Entrenamiento desde cero, fine-tuning inmediato | Establecer una línea base de transferencia de aprendizaje antes del CP3. |
| 2026-12-12 | Extraer y almacenar embeddings de 512 dimensiones | Ejecutar CNN10 durante cada época | Reducir el costo computacional del entrenamiento del clasificador. |
| 2026-12-12 | Entrenar un clasificador lineal de 512 entradas y 10 salidas | MLP, SVM, clasificadores más complejos | Establecer una referencia sencilla con 5130 parámetros entrenables. |
| 2026-12-12 | Utilizar AdamW y CrossEntropyLoss sin ponderación | SGD, pérdida ponderada | Mantener una línea base sencilla y documentar futuras alternativas de mejora. |
| 2026-12-12 | Seleccionar el checkpoint de la época 11 | Última época, máximo accuracy de validación | Menor pérdida de validación registrada: 0,4850. |
| 2026-12-12 | Priorizar F1 macro y métricas por clase | Utilizar únicamente accuracy | Considerar el desbalance de las diez clases acústicas. |
| 2026-12-12 | Conservar las mismas particiones depuradas para CP3 | Generar nuevas particiones | Garantizar condiciones comparables entre M0 y M1. |
| 2026-12-12 | Versionar código, manifiestos y resultados | Subir el dataset completo a GitHub | Facilitar la reproducibilidad sin redistribuir los archivos WAV originales. |

### Resultados que sustentan las decisiones

- Dataset depurado: 8653 muestras.
- Entrenamiento: 7000 muestras.
- Validación: 816 muestras.
- Prueba: 837 muestras.
- Solapamientos de fsID entre particiones: 0.
- Tiempo de extracción de embeddings: 1,92 minutos.
- Tiempo de entrenamiento del clasificador: 6,33 segundos.
- Accuracy de prueba: 83,99 %.
- F1-score macro: 85,03 %.
- F1-score de gun_shot: 96,77 %.
- Recall de siren: 60,24 %.

### Decisiones pendientes para el CP3

- Ejecutar el fine-tuning parcial de CNN10.
- Verificar el consumo máximo de memoria GPU.
- Evaluar alternativas para abordar el desbalance de clases.
- Investigar las confusiones acústicas observadas.
- Comparar M0 y M1 bajo las mismas condiciones experimentales.
- Seleccionar hiperparámetros sin utilizar el conjunto de prueba.

## Contribución de mejora experimental — Sesiones 4 y 5

**Fecha:** 2026-12-20

- **Modelo de referencia (M0):** CNN10 preentrenada con parámetros congelados y clasificador lineal de 10 categorías.
- **Mejora propuesta (M1):** ajuste fino parcial de CNN10.
- **Justificación:** adaptar las representaciones acústicas al dominio de UrbanSound8K, manteniendo un costo computacional moderado.
- **Alternativas consideradas:** entrenamiento desde cero y ajuste fino completo.
- **Protocolo:** conservar las mismas particiones depuradas y métricas del CP2. Seleccionar el modelo mediante validación, sin utilizar el conjunto de prueba para ajustar hiperparámetros.
- **Estado:** propuesta documentada; implementación, evaluación experimental y comparación con M0 pendientes de ejecución en el CP3.



## CP3 - Decisiones metodológicas ejecutadas

| Decisión | Justificación |
|---|---|
| Descongelar el bloque 4 | Adaptar las características acústicas al dominio objetivo. |
| Inicializar desde M0 | Aprovechar el clasificador previamente entrenado. |
| Conservar las particiones CP2 | Garantizar condiciones comparables. |
| Ejecutar una época | Obtener una primera evaluación con los recursos y plazo disponibles. |
| Congelar estadísticas BatchNorm | Mantener estables las estadísticas del modelo preentrenado. |
| Evaluar la prueba al finalizar | Evitar usarla para elegir hiperparámetros. |
| Priorizar F1 macro y métricas por clase | Considerar el desbalance de categorías. |
| No versionar pesos M1 | Reducir el tamaño del repositorio y facilitar su reproducción. |

La mejora observada es preliminar. Se mantiene la
verificación humana como requisito para alertas operativas.

## CP4 — Decisiones técnicas de integración

### 1. Reutilización del modelo M1

Se decidió recuperar los pesos entrenados en CP3,
evitando repetir el entrenamiento y preservando
la continuidad experimental del proyecto.

### 2. Recuperación documental RAG

Se seleccionó MiniLM multilingüe para representar
semánticamente el corpus documental.

Se utilizó ChromaDB con distancia coseno y Top-K = 3
para recuperar documentos relevantes para cada consulta.

### 3. Modelo generativo

Se seleccionó Qwen2.5-1.5B-Instruct por su tamaño
y capacidad para generar respuestas contextualizadas
en español con recursos computacionales limitados.

### 4. Interfaz de usuario

Se seleccionó Gradio para implementar una interfaz
de prueba que permita cargar audios, visualizar
predicciones y consultar reportes contextualizados.

### 5. Continuidad ante restricciones de GPU

Ante las interrupciones de Google Colab, se utilizó
CPU para completar la evaluación comparativa del LLM
con y sin RAG.

Se implementó respaldo progresivo de las respuestas
y métricas experimentales en Google Drive.

### 6. Supervisión humana y uso responsable

Las puntuaciones Softmax no representan métricas
de precisión ni probabilidades calibradas.

Las predicciones constituyen indicios acústicos
y no confirmaciones de incidentes reales.

El sistema requiere verificación humana y no ejecuta
automáticamente decisiones operativas.

### 7. Reproducibilidad

Se consolidó el notebook CP4 y se incorporó
el código del aplicativo, sus dependencias y las
instrucciones de ejecución al repositorio.

La adaptación independiente del aplicativo requiere
validación integral adicional.

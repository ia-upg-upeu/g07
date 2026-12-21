# Registro de experimentos

| ID | Fecha | Modelo | Datos | Configuración | Métricas | Conclusión |
|---|---|---|---|---|---|---|
| E01 | 2026-12-12 | M0 - CNN10 congelada | UrbanSound8K depurado | AdamW, 15 épocas, checkpoint época 11 | Accuracy=0.8399; F1 macro=0.8503 | Línea base evaluada |
| E02 | Por ejecutar | M1 - CNN10 | Mismas particiones de E01 | Fine-tuning parcial previsto | Pendientes | Experimento planificado para CP3 |

## CP2 - Experimento E01: Línea base M0

### 1. Identificación del experimento

| Campo | Descripción |
|---|---|
| Proyecto | SIAAR |
| Grupo | g07 |
| Experimento | E01 - Línea base M0 |
| Fecha | 12/12/2026 |
| Responsable | Jorge Ricardo Chambilla Araca |
| Modelo | PANNs CNN10 congelado + clasificador lineal |
| Dataset | UrbanSound8K |
| Semilla aleatoria | 42 |
| Estado | Ejecutado y evaluado |

### 2. Objetivo experimental

Establecer una línea base de clasificación acústica
mediante transferencia de aprendizaje, para comparar
posteriormente su rendimiento con el modelo ajustado
mediante fine-tuning parcial (M1).

### 3. Preparación de datos

| Indicador | Resultado |
|---|---:|
| Dataset original | 8732 |
| Muestras excluidas por solapamiento de fsID | 79 |
| Dataset depurado | 8653 |
| Entrenamiento | 7000 |
| Validación | 816 |
| Prueba | 837 |
| Solapamientos de fsID después de la corrección | 0 |
| Frecuencia de muestreo | 32000 Hz |
| Duración estandarizada | 4 segundos |
| Dimensión del embedding | 512 |

### 4. Configuración experimental

| Hiperparámetro | Valor |
|---|---|
| GPU | Tesla T4 |
| Python | 3.13.18 |
| PyTorch | 2.14.1+cu130 |
| Parámetros CNN10 congelados | 6302735 |
| Clasificador | Linear(512, 10) |
| Parámetros entrenables | 5130 |
| Optimizador | AdamW |
| Función de pérdida | CrossEntropyLoss sin ponderación |
| Learning rate | 0.001 |
| Batch size | 32 |
| Épocas máximas | 15 |
| Paciencia Early Stopping | 5 |
| Criterio de selección | Menor pérdida de validación |
| Mejor época | 11 |
| Menor pérdida de validación | 0.4850 |

### 5. Resultados experimentales

Evaluación realizada sobre 837 muestras de prueba.

| Métrica | Modelo M0 |
|---|---:|
| Accuracy | 0.8399 |
| Precision macro | 0.8763 |
| Recall macro | 0.8398 |
| F1-score macro | 0.8503 |
| Precision gun_shot | 1.0000 |
| Recall gun_shot | 0.9375 |
| F1-score gun_shot | 0.9677 |
| Recall siren | 0.6024 |
| Clasificaciones correctas | 703 |
| Clasificaciones incorrectas | 134 |

### 6. Viabilidad computacional

| Actividad | Tiempo medido |
|---|---:|
| Descarga del dataset | 23 min 18 s |
| Extracción de 8653 embeddings | 1.92 min |
| Entrenamiento del clasificador M0 | 6.33 s |

Los tiempos corresponden a la ejecución realizada
en Google Colab con GPU Tesla T4.

### 7. Curvas de aprendizaje

![Curvas de aprendizaje M0](../resultados/curvas_M0.png)

El accuracy de entrenamiento alcanzó 92.20 %.
El máximo accuracy de validación fue 83.58 %.
Se seleccionó el checkpoint de la época 11 por
presentar la menor pérdida de validación.

Se observaron indicios de sobreajuste hacia las
últimas épocas.

### 8. Matriz de confusión

![Matriz de confusión M0](../resultados/matriz_M0.png)

Hallazgos:

- gun_shot: 30 de 32 muestras reconocidas.
- gun_shot: 2 falsos negativos y 0 falsos positivos.
- siren: 50 de 83 muestras reconocidas.
- 27 muestras de siren fueron clasificadas como dog_bark.
- Estos resultados se limitan al conjunto de prueba
  y no garantizan el mismo desempeño en escenarios reales.

### 9. Evidencias y reproducibilidad

- [Notebook CP2](../notebooks/SIAAR_CP2_Linea_Base.ipynb)
- [Preparación de datos](../src/prepare_data.py)
- [Documentación del dataset](../data/README.md)
- [Métricas globales](../resultados/metricas_M0.csv)
- [Reporte por clase](../resultados/reporte_clases_M0.csv)
- [Historial de entrenamiento](../resultados/historial_M0.csv)
- [Predicciones](../resultados/predicciones_M0.csv)
- [Matriz numérica](../resultados/matriz_M0.csv)
- [Pesos del clasificador M0](../resultados/M0_mejor.pth)
- [Informe científico CP2](CP2_SIAAR.pdf)

### 10. Limitaciones y actividades pendientes

- Se utilizó una partición fija, no validación cruzada
  completa de diez folds.
- Existe desbalance de clases.
- Se observaron indicios de sobreajuste.
- La generalización a entornos urbanos de Tacna
  todavía no ha sido evaluada.
- Está pendiente medir el consumo máximo de memoria GPU.
- Está pendiente registrar las versiones exactas de
  algunas bibliotecas y el commit original de PANNs,
  debido a la posible finalización de la sesión de Colab.
- El script independiente de preparación de datos
  está pendiente de prueba de ejecución.

### 11. Plan experimental CP3

| Modelo | F1 macro | Recall gun_shot | Estado |
|---|---:|---:|---|
| M0 - Línea base | 0.8503 | 0.9375 | Evaluado |
| M1 - Fine-tuning parcial | Pendiente | Pendiente | Planificado |

Se propone ajustar el último bloque convolucional
y la capa densa de CNN10.

Se conservarán las mismas particiones depuradas.
La selección de hiperparámetros se realizará
utilizando entrenamiento y validación, sin optimizar
el modelo sobre los datos de prueba.

La mejora de M1 respecto a M0 deberá demostrarse
experimentalmente.

## Conclusiones de la línea base M0

- Accuracy global: 83.99 %.
- F1-score macro: 85.03 %.
- F1-score de gun_shot: 96.77 %.
- Recall de siren: 60.24 %.
- Se identifican oportunidades de mejora en la
  clasificación de eventos acústicos.

## Experimento E02 - Modelo M1 (planificado)

- Estrategia: fine-tuning parcial de CNN10.
- Referencia experimental: modelo M0.
- Datos: mismas particiones depuradas del CP2.
- Evaluación: accuracy, F1 macro y métricas por clase.
- Selección del modelo: mediante validación.
- Estado: pendiente de implementación y evaluación.

Los resultados de M1 se incorporarán después de su
ejecución experimental en el CP3.

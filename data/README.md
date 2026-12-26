# Datos – SIAAR (CP2)

Los datos completos no se versionan en GitHub.

## 1. Fuente y características del dataset

| Conjunto | Fuente / enlace | Licencia | Tamaño | Uso |
|---|---|---|---|---|
| UrbanSound8K | [Fuente oficial](https://urbansounddataset.weebly.com/urbansound8k.html) · [Zenodo](https://zenodo.org/records/1203745) | CC BY-NC 3.0 | 8732 audios, 10 clases, 6,02 GB comprimidos | Entrenamiento, validación y prueba |

Referencia: Salamon, J., Jacoby, C. y Bello, J. P. (2014).
A Dataset and Taxonomy for Urban Sound Research.
https://doi.org/10.1145/2647868.2655045

## 2. Instrucciones de descarga

Ejecutar en Google Colab:

```python
!wget -c "https://zenodo.org/records/1203745/files/UrbanSound8K.tar.gz" -O /content/UrbanSound8K.tar.gz

!tar -xzf /content/UrbanSound8K.tar.gz -C /content/
```

Los archivos se almacenarán en:

- `/content/UrbanSound8K/audio/`
- `/content/UrbanSound8K/metadata/UrbanSound8K.csv`

## 3. Auditoría y calidad de los datos

- Registros originales: 8732.
- Clases acústicas: 10.
- Folds originales: 10.
- Valores nulos en metadatos: 0.
- Archivos WAV faltantes: 0.
- Identificador compartido detectado: fsID 180937.
- Muestras excluidas del entrenamiento: 79.
- Solapamientos de fsID después de la corrección: 0.
- Dataset depurado: 8653 muestras.

## 4. Particiones definitivas

| Partición | Folds | Muestras | Porcentaje |
|---|---|---:|---:|
| Entrenamiento | 1–8, depurados | 7000 | 80,90 % |
| Validación | 9 | 816 | 9,43 % |
| Prueba | 10 | 837 | 9,67 % |
| **Total** | | **8653** | **100 %** |

Archivos de particiones versionados:

- [particion_train.csv](particion_train.csv)
- [particion_val.csv](particion_val.csv)
- [particion_test.csv](particion_test.csv)

Se utiliza una partición fija, no una validación cruzada
completa de diez folds.

## 5. Preprocesamiento acústico

- Conversión a audio mono.
- Remuestreo a 32000 Hz.
- Duración estandarizada: 4 segundos.
- Dimensión de entrada: 128000 muestras.
- Tipo de dato: float32.
- Relleno con ceros o recorte.
- Extracción de 512 características mediante CNN10.

## 6. Reproducibilidad

El procedimiento experimental se encuentra en:

[Notebook CP2 – Línea base M0](../notebooks/SIAAR_CP2_Linea_Base.ipynb)

Las mismas particiones depuradas se utilizarán durante
el CP3 para comparar M0 y M1.

No se redistribuyen los archivos WAV originales.
Se conserva la atribución y las restricciones de
licencia del dataset.

La carpeta `data/sample/` queda reservada para
ejemplos pequeños autorizados de prueba y demostración.

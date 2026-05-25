# Predicción de Abandono (CHURN) en Gimnasios

Proyecto de Aprendizaje Automático Supervisado para predecir el riesgo de abandono de socios en gimnasios utilizando Machine Learning.

## Integrantes

- Rueda Segundo Fabiola
- Santos Alejandre José Antonio

---

## Descripción

El sistema genera un dataset sintético de 100,000 socios y utiliza algoritmos de aprendizaje automático para entrenar modelos capaces de identificar posibles clientes con riesgo de abandono.

Se comparan distintos modelos de clasificación:

- Regresión Logística
- Árbol de Decisión
- Random Forest
- Gradient Boosting
- SVM

El modelo seleccionado es Random Forest debido a su robustez, desempeño y capacidad para trabajar con múltiples variables.

---

## Variables utilizadas

El sistema utiliza diferentes variables relacionadas con el comportamiento de los socios del gimnasio, entre ellas:

- Edad
- Sexo
- Tipo de membresía
- Antigüedad en meses
- Duración del contrato
- Referido por amigo
- Costo de membresía
- Método de pago
- Renovación automática
- Frecuencia de asistencia semanal
- Días desde la última visita
- Clases grupales asistidas
- Uso de entrenador personal
- Pagos atrasados
- Meses en mora
- Quejas registradas
- Nivel de satisfacción

La variable objetivo es:

- `abandono_churn`

Donde:

- `0` = El socio continúa activo
- `1` = El socio abandona el gimnasio

---

## Tecnologías utilizadas

- Python
- Scikit-Learn
- Pandas
- NumPy
- Tkinter
- Pickle

---

## Requisitos

Para ejecutar el proyecto se requiere tener instalado:

- Python 3.10 o superior
- pip

---

## Instalación

Primero se deben instalar las librerías necesarias.

Abrir una terminal o CMD dentro de la carpeta del proyecto y ejecutar:

```bash
pip install -r requirements.txt
```

---

## Modelo entrenado

El proyecto incluye el modelo previamente entrenado en un archivo comprimido `.rar`.

El archivo comprimido contiene el modelo:

```txt
datasetProyecto_model.pkl
```

Este archivo se entrega comprimido debido a que el modelo entrenado puede ser pesado.

---

## Importante antes de ejecutar

Para evitar volver a entrenar el modelo desde cero, se debe descomprimir el archivo `.rar` antes de ejecutar el sistema.

Después de descomprimirlo, el archivo:

```txt
datasetProyecto_model.pkl
```

debe quedar en la misma carpeta donde se encuentra el archivo principal:

```txt
gymChurn.py
```

La estructura recomendada del proyecto es:

```txt
Prediccion_de_Abandono_CHURN/
│
├── gymChurn.py
├── README.md
├── requirements.txt
├── datasetProyecto_model.rar
└── datasetProyecto_model.pkl
```

Si el archivo `datasetProyecto_model.pkl` existe en la carpeta principal, el sistema podrá usar el modelo previamente entrenado para realizar predicciones.

Si el archivo `datasetProyecto_model.pkl` no existe, será necesario entrenar nuevamente el modelo desde la interfaz del sistema.

---

## Ejecutar proyecto

Para ejecutar el sistema, abrir CMD o terminal dentro de la carpeta del proyecto y ejecutar:

```bash
python gymChurn.py
```

---

## Funcionamiento del sistema

El sistema realiza las siguientes tareas:

1. Genera un dataset sintético de 100,000 socios.
2. Preprocesa los datos.
3. Codifica variables categóricas.
4. Divide los datos en entrenamiento y prueba.
5. Compara diferentes algoritmos de Machine Learning.
6. Evalúa el desempeño de los modelos.
7. Selecciona el modelo Random Forest.
8. Ajusta hiperparámetros mediante GridSearchCV.
9. Guarda el modelo entrenado en formato `.pkl`.
10. Permite realizar predicciones mediante una interfaz gráfica.

---

## Métricas utilizadas

El desempeño del modelo se evalúa con las siguientes métricas:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Matriz de confusión

---

## Archivos generados

Durante la ejecución del proyecto se pueden generar los siguientes archivos:

```txt
datasetProyecto.csv
datasetProyecto_model.pkl
```

El archivo `datasetProyecto.csv` contiene el dataset generado.

El archivo `datasetProyecto_model.pkl` contiene el modelo entrenado.

---

## Uso recomendado

### Caso 1: Usar modelo ya entrenado

1. Descargar o clonar el repositorio.
2. Instalar dependencias con:

```bash
pip install -r requirements.txt
```

3. Descomprimir el archivo `.rar`.
4. Verificar que `datasetProyecto_model.pkl` esté en la misma carpeta que `gymChurn.py`.
5. Ejecutar:

```bash
python gymChurn.py
```

6. Ir a la pestaña de predicción y capturar los datos del socio.

---

### Caso 2: Entrenar nuevamente el modelo

1. Ejecutar el sistema:

```bash
python gymChurn.py
```

2. Ir a la pestaña de entrenamiento.
3. Presionar el botón para iniciar el entrenamiento.
4. Esperar a que termine el proceso.
5. Ir a la pestaña de predicción.
6. Capturar los datos del socio.
7. Obtener el resultado de riesgo de abandono.

---

## Nota importante

El entrenamiento puede tardar varios minutos dependiendo de las características del equipo, ya que se generan 100,000 registros y se comparan varios modelos de Machine Learning.

Por esta razón, se incluye el modelo previamente entrenado en un archivo `.rar`, para que pueda ser descomprimido y utilizado directamente sin necesidad de volver a entrenar.

---

## Objetivo del proyecto

Desarrollar un sistema predictivo capaz de identificar clientes con riesgo de abandono en gimnasios mediante técnicas de aprendizaje automático supervisado, con el propósito de apoyar la toma de decisiones y mejorar la retención de socios.
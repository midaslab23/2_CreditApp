# 🏦 Credit Risk ML App

Aplicación de evaluación crediticia construida con **Python**, **Scikit-learn** y **Streamlit**.  
Predice la probabilidad de incumplimiento (*default*) de un cliente y estima el crédito asignado mediante modelos de Machine Learning.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://2creditapp-y7uivp4bt5mktndtn9fbed.streamlit.app/)

---

## 📌 Módulos

| Módulo | Descripción |
|--------|-------------|
| 👤 **Evaluación de cliente** | Ingresa los datos de un solicitante y obtén predicción de riesgo y crédito asignado |
| 📊 **Análisis exploratorio** | Distribuciones, correlaciones, boxplots y análisis por clase |
| 🤖 **Análisis de modelos** | Curvas ROC, matrices de confusión, curvas de aprendizaje e importancia de variables |

---

## 🧠 Modelos implementados

**Clasificación (Default: Sí / No)**
- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

**Regresión (Crédito Asignado)**
- Ridge Regression
- Random Forest Regressor
- Gradient Boosting Regressor

Todos los modelos son optimizados con **GridSearchCV** y validación cruzada estratificada.

---

## 🗂️ Estructura del proyecto

```
2_APPCREDITRISK/
│
├── appcred.py              # App principal de Streamlit
├── train_model.py          # Entrenamiento de modelos + generación de artefactos
├── sql.py                  # Importación del CSV a MySQL
├── requirements.txt        # Dependencias del proyecto
│
├── artifacts/              # Modelos entrenados y datos pre-computados
│   ├── clf_*.joblib        # Pipelines de clasificación
│   ├── reg_*.joblib        # Pipelines de regresión
│   ├── analysis_data.joblib
│   ├── data_snapshot.parquet
│   └── model_metadata.json
│
└── .gitignore
```

---

## 🚀 Cómo ejecutar localmente

**1. Clonar el repositorio**
```bash
git clone https://github.com/midaslab23/2_CreditApp
cd midaslab23/2:CreditApp
```

**2. Crear entorno e instalar dependencias**
```bash
conda create -n appcredit python=3.11
conda activate appcredit
pip install -r requirements.txt
```

**3. Iniciar MySQL y cargar los datos**
```bash
# Asegúrate de tener MySQL corriendo
net start MySQL80

# Importar CSV a MySQL (solo la primera vez)
python sql.py
```

**4. Entrenar los modelos**
```bash
python train_model.py
```

**5. Lanzar la aplicación**
```bash
streamlit run appcred.py
```

---

## 🏗️ Arquitectura

```
MySQL (datos) → train_model.py → artifacts/ (.joblib + .parquet)
                                        ↓
                              streamlit run appcred.py
                              (no requiere MySQL en producción)
```

Los modelos se entrenan una sola vez y se guardan como artefactos.  
Streamlit Cloud carga los artefactos directamente desde el repositorio — no requiere base de datos activa.

Para actualizar con nuevos datos: añade registros en MySQL → corre `train_model.py` → push a GitHub → la app se actualiza automáticamente.

---

## 📦 Variables del modelo

| Variable | Descripción |
|----------|-------------|
| Age | Edad del cliente |
| Education | Nivel educativo (Bas / Med / SupInc / SupCom / Posg) |
| Employ | Años de empleo |
| Address | Años en dirección actual |
| Income | Ingreso anual |
| Leverage | Apalancamiento (deuda / ingreso) |
| Creddebt | Deuda de crédito |
| OthDebt | Otras deudas |
| MonthlyLoad | Carga mensual |
| OthDebtRatio | Ratio otras deudas / ingreso |

---

## 👤 Autor

**Diego Eduardo Enríquez Hernández**  
Economics · ML/Data Science · Finance  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/diegoeduardoenriquezhernandez/)

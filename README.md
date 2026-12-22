# Temis · Riesgo de crédito

¿Qué tan probable es que un cliente deje de pagar? Temis estima la probabilidad de incumplimiento (*default*) y un monto de crédito a partir de 10 variables del solicitante.

**[Abrir la app](https://2temis-credit-risk-f7mvutnacpw8ekewcjcade.streamlit.app/)**

## Resultados

Datos: 1,489 clientes, de los cuales 36.2% cayó en incumplimiento. Se entrenó con 1,191 y se probó con 298.

| Modelo de incumplimiento | AUC | Exactitud | Incumplidos que detecta |
|---|---|---|---|
| **Regresión logística** | **0.844** | 73.5% | 75.0% |
| Gradient Boosting | 0.815 | 74.5% | 58.3% |
| Random Forest | 0.814 | 74.5% | 65.7% |

La regresión logística, el modelo más simple, tuvo el mejor AUC y detectó más incumplidos. A cambio, de cada 10 clientes que marca como riesgosos, cerca de 4 sí pagaron.

Fuente: `artifacts/analysis_data.joblib`, entrenamiento del 7 de marzo de 2026.

## Limitaciones

- **El origen de los datos (`bankloan_data.csv`) no está documentado.** Sirven para mostrar el método, no para decidir créditos reales.
- **El R² de 0.99 en el monto de crédito no es mérito del modelo.** En 57% de los clientes, el monto coincide exactamente con una fórmula de ingreso, edad, educación y deudas que está en `train_model.py`.
- No se revisó si el modelo trata distinto a algunos grupos, por ejemplo por edad.

---

## 📌 Páginas

| Página | Descripción |
|--------|-------------|
| **Evaluar** | Captura los datos de un solicitante y obtén su riesgo de incumplimiento y un monto de crédito, con el modelo que elijas |
| **Cartera** | Explora los clientes con los que se entrenaron los modelos |
| **Modelos** | Compara qué tan bien aciertan los modelos y en qué variables se fijan |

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
2_temis-credit-risk/
│
├── appcred.py              # App principal de Streamlit
├── train_model.py          # Entrenamiento de modelos + generación de artefactos
├── sql.py                  # Importación del CSV a MySQL
├── requirements.txt        # Dependencias, con versiones fijas
├── .env.example            # Plantilla para tus datos de MySQL
│
├── ui/                     # Componentes de diseño y gráficas
├── assets/                 # Estilos, animación e iconos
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
git clone https://github.com/midaslab23/2_temis-credit-risk
cd 2_temis-credit-risk
```

**2. Crear entorno e instalar dependencias**
```bash
conda create -n appcredit python=3.11
conda activate appcredit
pip install -r requirements.txt
```

**3. Iniciar MySQL y cargar los datos**

Solo hace falta para volver a entrenar. Copia `.env.example` como `.env` y pon ahí tu usuario y contraseña de MySQL.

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

# GlucPred XGBoost Model v2

Modelo de predicción de episodios de glucosa para el sistema GlucPred.  
Entrenado exclusivamente con **datos reales** de CGM (monitoreo continuo de glucosa).  
**Target:** F1-macro entre 90–95% con validación por paciente.

## Diferencias vs v1

| Aspecto | v1 | v2 |
|---------|----|----|
| Datos | 70% sintéticos | 100% reales |
| Split | Aleatorio | Por paciente (sin data leakage) |
| Scripts | 8+ archivos de entrenamiento | 1 pipeline unificado |
| Features | ~52 (en un solo archivo largo) | ~52 modulares y documentadas |
| Evaluación | Solo F1 global | F1 por clase + por dataset |
| Entorno | Sin venv | `.venv` con versiones fijas |

## Datasets reales usados

| Dataset | Fuente | Pacientes | Datos disponibles |
|---------|--------|-----------|------------------|
| **CGMacros v1.0.0** | PhysioNet | ~30 | CGM (Libre + Dexcom) + HR + calorías + macronutrientes |
| **BIG IDEAs Lab v1.1.2** | PhysioNet | 16 | CGM (Dexcom) + HR |
| **UCI Diabetes** | UCI ML Repo | 70 | Glucosa fingerstick + insulina (log de eventos) |

## Estructura del proyecto

```
Glucpred-XGBoost-Model-V2/
├── src/
│   ├── data_loader.py    # Parsers por dataset → formato unificado
│   ├── preprocessor.py   # Normalización, resampleo 1-min, splits por paciente
│   ├── features.py       # ~52 features de CGM + wearable
│   ├── trainer.py        # Pipeline de entrenamiento XGBoost
│   ├── evaluator.py      # Métricas F1/precision/recall por clase y dataset
│   └── predictor.py      # Interfaz de inferencia (compatible con backend v1)
├── data/
│   ├── raw/              # Datasets descargados (no incluidos en git)
│   │   ├── cgmacros/     # PhysioNet CGMacros
│   │   ├── bigideas/     # BIG IDEAs Lab
│   │   └── uci/          # UCI Diabetes
│   └── processed/        # CSVs procesados (no incluidos en git)
├── models/               # Modelos entrenados (.joblib, no incluidos en git)
├── notebooks/            # EDA y evaluación
├── scripts/
│   └── prepare_data.py   # Pipeline completo: load → preprocess → features → save
├── requirements.txt
└── .gitignore
```

## Instalación

```bash
# Clonar repo
git clone https://github.com/GlucPred/Glucpred-XGBoost-Model-V2.git
cd Glucpred-XGBoost-Model-V2

# Crear entorno virtual
python -m venv .venv

# Activar (Windows)
.venv\Scripts\activate

# Activar (Linux/Mac)
source .venv/bin/activate

# Instalar dependencias con versiones fijas
pip install -r requirements.txt
```

## Flujo de trabajo

### 1. Preparar datos

```bash
python scripts/prepare_data.py \
  --cgmacros-dir data/raw/cgmacros \
  --bigideas-dir data/raw/bigideas \
  --uci-dir data/raw/uci \
  --output-dir data/processed
```

### 2. Entrenar modelo

```bash
python -m src.trainer \
  --processed-dir data/processed \
  --output-dir models \
  --horizon 10
```

### 3. Evaluar en test set

```python
from src.predictor import EpisodePredictor

predictor = EpisodePredictor("models/episode_predictor.joblib")
results = predictor.predict(df)  # DataFrame con columnas [time, glucose, ...]
```

## Compatibilidad con el backend (analysis-service)

La interfaz `EpisodePredictor` es **idéntica a v1**. Para actualizar el backend:

1. Copiar `models/episode_predictor.joblib` al `analysis-service`
2. No se requieren cambios en el código del backend

```python
# Mismo código que usa el analysis-service actualmente
predictor = EpisodePredictor("models/episode_predictor.joblib")
label, probs = predictor.predict_single(
    glucose=95,
    heart_rate=72,
    calories=5,
    steps=50,
)
```

## Clases objetivo

| Clase | Label | Condición |
|-------|-------|-----------|
| 0 | Normal / Sin episodio | Glucosa futura en 70–180 mg/dL |
| 1 | Futura hipoglucemia | Glucosa futura < 70 mg/dL |
| 2 | Futura hiperglucemia | Glucosa futura > 180 mg/dL |

**Horizonte de predicción:** 10 minutos adelante  
**Solo se predicen transiciones:** el modelo solo clasifica filas donde la glucosa actual está en rango normal (70–180).

## Thresholds médicos

```python
HYPO_THRESHOLD = 70.0    # mg/dL
HYPER_THRESHOLD = 180.0  # mg/dL
CAUTION_LOW = 80.0       # Zona de precaución baja
CAUTION_HIGH = 160.0     # Zona de precaución alta
```

## Métricas objetivo

| Métrica | Objetivo |
|---------|---------|
| F1-macro | **90–95%** |
| Recall Hipoglucemia | ≥ 85% |
| Recall Hiperglucemia | ≥ 85% |

Si F1 < 90%: reentrenar ajustando hiperparámetros en `src/trainer.py` (`DEFAULT_PARAMS`).

## Dependencias principales

```
xgboost==2.1.4
scikit-learn==1.5.2
pandas==2.2.3
numpy==1.26.4
imbalanced-learn==0.12.4
joblib==1.4.2
```

Ver `requirements.txt` para versiones completas de todas las dependencias.

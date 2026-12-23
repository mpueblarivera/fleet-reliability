# FleetReliability

**Sistema de Mantenimiento Predictivo y Monitoreo Basado en Condición (CBM) para Maquinaria Industrial y Minera**  
*Creado originalmente como proyecto Mid-Term de Machine Learning Zoomcamp (entrega congelada en el tag [`v1.0-zoomcamp-submission`](../../releases/tag/v1.0-zoomcamp-submission)).* · [English version](README.md)

> [!NOTE]
> **Alcance de portafolio:** Al nacer como un proyecto corto sobre un solo dataset, prioriza rigor estadístico (CV sin leakage, calibración de probabilidades), física aplicada, optimización estocástica de costos con Monte Carlo y un despliegue liviano en Render en lugar de un stack MLOps pesado.

[![CI Pipeline](https://github.com/mpueblarivera/fleet-reliability/actions/workflows/ci.yml/badge.svg)](https://github.com/mpueblarivera/fleet-reliability/actions/workflows/ci.yml)
[![Render Live Service](https://img.shields.io/badge/Render-Live%20Service-46E3B7?style=flat-square&logo=render&logoColor=white)](https://fleetreliability-ai.onrender.com/)
[![Docker](https://img.shields.io/badge/Docker-python%3A3.11--slim-2496ED?style=flat-square&logo=docker&logoColor=white)](Dockerfile)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fleetreliability-ai.onrender.com/docs)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?style=flat-square&logo=astral&logoColor=white)](uv.lock)

### Inicio rápido

```bash
# Opción 1: Verificar el servicio en vivo en Render (sin instalar nada)
curl -s https://fleetreliability-ai.onrender.com/health | jq .

# Opción 2: Ejecutar localmente con Docker
docker compose up --build -d
open http://localhost:9696/      # Interfaz Web interactiva (EN / ES, Light / Dark)
open http://localhost:9696/docs  # Documentación OpenAPI (Swagger)

# Opción 3: Entorno local con uv
uv sync --all-groups
uv run pytest tests/ -v
uv run uvicorn src.predict:app --host 0.0.0.0 --port 9696 --reload
```

---

## 1. Problema de negocio

Las detenciones no planificadas en equipos críticos de minería e industria (bombas de molino SAG, chancadores, sistemas de acarreo) superan los **$10,000 USD/hora** en cuellos de botella. Un clasificador binario con umbral fijo `0.5` genera falsas alarmas y detenciones innecesarias muy costosas.

**FleetReliability** conecta la predicción estadística de fallas con la gestión de activos (RCM/CBM) en tres capas:
- **Ingeniería de variables físicas:** potencia mecánica ($P_{\text{mech}}$), gradiente térmico ($\Delta T$), índice de sobrecarga (*strain index*) y razón de estrés térmico (`heat_stress_ratio`).
- **Optimización estocástica de costos (Monte Carlo):** reemplaza umbrales arbitrarios simulando tiempos de reparación ($\text{MTTR} \sim \text{LogNormal}$), criticidad del activo ($L, M, H$) y costo de inspección preventiva ($C_{\text{FP}} \sim \text{Normal}$), minimizando $J(\theta_1, \theta_2) = \mathbb{E}[\text{Cost}] + 0.15 \cdot \text{VaR}_{90}$.
- **Política operativa de tres niveles vía FastAPI:**
  1. `NORMAL` ($p < 0.01$): operación continua estándar.
  2. `INSPECTION_REQUIRED` ($0.01 \le p < 0.76$): orden de inspección CBM no destructiva en el próximo cambio de turno.
  3. `CRITICAL_INTERVENTION` ($p \ge 0.76$): reducción inmediata de carga y detención planificada.

---

## 2. Resultados principales

Dataset: **UCI AI4I 2020** ($N = 10{,}000$, tasa de falla `3.39%`, split estratificado sin leakage `8,000 train_dev / 2,000 test_holdout`).

### Benchmark en `train_dev` (5-Fold Stratified CV)

| Modelo | CV PR-AUC (mean $\pm$ std) | OOF PR-AUC | OOF $F_2$ (@`0.50`) | OOF ROC-AUC | OOF Brier |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`RandomForestClassifier` (Campeón)** | **0.9073 $\pm$ 0.0207** | **0.9066** | **0.8442** | 0.9774 | **0.0064** |
| `LGBMClassifier` | 0.8898 $\pm$ 0.0271 | 0.8860 | 0.8029 | 0.9799 | 0.0086 |
| `XGBClassifier` | 0.8876 $\pm$ 0.0250 | 0.8875 | 0.7772 | **0.9806** | 0.0224 |
| `LogisticRegression` (Baseline) | 0.5039 $\pm$ 0.0287 | 0.4994 | 0.2979 | 0.9173 | 0.0228 |

Tras calibración isotónica (`cv=5`), el `Brier Score` baja a **`0.00619`** y `PR-AUC` sube a **`0.90833`**. En `train_dev`, los umbrales óptimos conjuntos son **`θ₁* = 0.01`** (borde inferior de la grilla de búsqueda por la asimetría de costos) y **`θ₂* = 0.76`**.

### Evaluación final única en `test_holdout` ($N = 2{,}000$, 68 fallas)

| Métrica | Valor |
| :--- | ---: |
| **PR-AUC** | **0.9047** (`0.90472`) |
| **ROC-AUC** | **0.9815** (`0.98154`) |
| **Brier Score (calibrado)** | **0.00638** |
| **Ahorro vs. umbral fijo `0.50`** | **38.21%** (`$205,883.49` vs `$333,211.18`) |
| **Ahorro vs. reactivo** | **85.23%** (`$205,883.49` vs `$1,394,166.18`) |

Detalle completo de ecuaciones, EDA, importancia de variables (MDI vs. PFI), simulación Monte Carlo y ejemplos `curl` en [`README.md`](README.md).

---

## 3. Endpoints públicos en Render

| Endpoint | Método | Descripción | URL |
| :--- | :---: | :--- | :--- |
| **Interfaz Web** | `GET` | Consola interactiva de inferencia (EN/ES, Light/Dark) | https://fleetreliability-ai.onrender.com/ |
| **Swagger UI** | `GET` | Documentación OpenAPI interactiva | https://fleetreliability-ai.onrender.com/docs |
| **ReDoc** | `GET` | Referencia alternativa de la API | https://fleetreliability-ai.onrender.com/redoc |
| **Healthcheck** | `GET` | Estado, versión del modelo y umbrales (`alias`: `/api/status`) | https://fleetreliability-ai.onrender.com/health |
| **Inferencia** | `POST` | Scoring de telemetría y acción CBM recomendada | https://fleetreliability-ai.onrender.com/predict |

> [!NOTE]
> El tier gratuito de Render suspende la instancia tras ~15 min de inactividad. La primera petición puede tardar ~40–55 s (*cold start*); en caliente responde en `0.23–0.75 s`.

---

## 4. Estructura del proyecto

```text
fleet-reliability/
├── .github/workflows/   # CI automatizada con astral-sh/setup-uv
├── data/                # Dataset UCI AI4I 2020 y splits estratificados
├── docs/                # PLAN.md y guías del curso
├── models/              # Artefacto calibrado (best_model.bin)
├── notebooks/           # EDA y tuning
├── reports/figures/     # Gráficos analíticos y evidencia cloud
├── scripts/             # Suite E2E (test_e2e_cloud.sh)
├── src/                 # features, train, montecarlo, predict, fleet_simulator
├── static/              # UI editorial bilingüe (index.html, styles.css, app.js)
├── tests/               # Suite pytest (unitarios, integración y golden dataset)
├── Dockerfile           # Imagen single-stage python:3.11-slim + uv
├── docker-compose.yml   # Orquestación local
├── pyproject.toml       # Dependencias PEP 621 / PEP 735
└── uv.lock              # Lockfile determinista de uv
```

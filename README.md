# Professional ML Lab - Academic Repository

[![Machine Learning Lab CI](https://github.com/yuvaraj-dudukuru/ML_lab/actions/workflows/ci.yml/badge.svg)](https://github.com/yuvaraj-dudukuru/ML_lab/actions/workflows/ci.yml)

This repository contains a professional refactor of the **JNTU Hyderabad Machine Learning Lab (R22)** coursework. It is designed to demonstrate clean code practices, modularity, and automated evaluation in Machine Learning.

## 🎯 Project Purpose

The goal is to provide a robust framework for learning ML algorithms, moving from basic statistical measures to complex performance analysis, while maintaining production-standard documentation and reproducibility.

## 🏗️ Repository Structure

- `src/`: Core package containing all experiments and utilities.
  - `utils/`: Shared logic for logging, professional plotting, and data ingestion.
  - `exp_01` to `exp_10`: Modular packages for each syllabus experiment.
- `tests/`: Comprehensive test suite for algorithm verification.
- `output/`: Automatically generated plots and reports.
- `data/`: Sample datasets for reproducibility.

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Virtual Environment (recommended)

### Setup

1. **Clone and Enter**:

   ```bash
   git clone https://github.com/yuvaraj-dudukuru/ML_lab.git
   cd ML_lab
   ```

2. **Create Environment**:

   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\\Scripts\\activate
   ```

3. **Install Dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

### Running Experiments

Each experiment can be run independently using its entry point:

```bash
python -m src.exp_01_stats.main
python -m src.exp_05_multiple_regression.main
```

## 📊 Summary of Experiments

| ID | Title | Core Technique | Key Evaluation |
| :--- | :--- | :--- | :--- |
| **01** | Statistical Measures | Numpy/SciPy | Mean, Median, Mode, Variance |
| **04** | Simple Regression | OLS (from scratch) | MSE, R2-Score |
| **06** | Decision Tree | GridSearchCV Tuning | Accuracy, Confusion Matrix |
| **07** | KNN | Elbow Method Analysis | Error Rate vs K |
| **08** | Logistic Regression | Binary Classification | ROC Curve, Decision Boundary |
| **10** | Performance Analysis | Multi-model Comparison | Precision, Recall, F1-Score |

## 🛠️ Testing

Run the automated test suite to verify implementation correctness:

```bash
pytest tests/
```

## 📈 How to Extend

To add a new experiment:

1. Create a new package under `src/exp_XX_name/`.
2. Define logic in `core.py` and execution flow in `main.py`.
3. Utilize `src.utils` for consistent logging and plotting.
4. Add corresponding tests in `tests/`.

---
*Created by Yuvaraj for Machine Learning Engineering Excellence.*

# GRU-Based Real-Time Web Threat Detection

A deep learning model using **Gated Recurrent Units (GRUs)** to detect malicious web requests in real-time. The model treats request payloads as character-level sequences and learns to identify patterns indicative of SQL Injection (SQLi), Cross-Site Scripting (XSS), Command Injection, Path Traversal, and other web attacks.

Trained on **695,030 samples** aggregated from five public datasets with comprehensive regularization to prevent overfitting.

## 🎯 Key Results

| Metric | Score |
|--------|-------|
| **Test Accuracy** | **97.86%** |
| Precision (Benign) | 98% |
| Precision (Malicious) | 98% |
| Recall (Benign) | 99% |
| Recall (Malicious) | 96% |
| F1 (macro avg) | 98% |
| Train/Val Loss Gap | 0.006 (no overfitting) |

## ✨ Features

- **Character-Level GRU Network**: Learns sequential patterns directly from raw payloads without manual feature engineering
- **Large-Scale Training**: 695K samples from 5 diverse datasets (XSS, SQLi, CSIC 2010, malicious URLs, master web attacks)
- **High Performance**: 97.86% accuracy on a held-out test set with balanced precision/recall
- **Overfitting Prevention**: L2 regularization, dropout, learning rate scheduling, early stopping, and proper train/val/test split
- **Apple Silicon Optimized**: Configured for Metal GPU acceleration on M-series chips
- **Interactive Testing**: CLI tool with single, batch, demo, and interactive prediction modes
- **Full Metrics Suite**: Confusion matrices, ROC curve, Precision-Recall curve, training curves, and per-class metrics

## 🧠 Model Architecture

Sequential Keras model for binary classification (benign vs. malicious):

```
Input (char sequences, max_len=200)
  → Embedding(294, 100)
  → SpatialDropout1D(0.3)
  → GRU(64, dropout=0.3, L2 regularization)
  → Dense(32, ReLU, L2 regularization)
  → Dropout(0.4)
  → Dense(1, Sigmoid)
```

**Key Design Choices:**
1. **Character-Level Tokenization**: Captures character patterns in attack payloads (e.g., `<script>`, `' OR 1=1`)
2. **SpatialDropout1D (30%)**: Drops entire embedding dimensions to prevent co-adaptation
3. **L2 Regularization (1e-4)**: Applied to GRU kernel, recurrent kernel, and Dense layer
4. **ReduceLROnPlateau**: Halves learning rate after 2 epochs of stagnation
5. **EarlyStopping (patience=5)**: Restores best weights to prevent overfitting

## 📊 Dataset

Combined from five public sources, cleaned and deduplicated:

| Dataset | Description |
|---------|-------------|
| XSS_dataset.csv | Cross-site scripting payloads |
| SQL_Injection_Dataset.csv | SQL injection queries |
| master_web_attack_dataset.csv | General web attack payloads |
| csic_2010.csv | HTTP requests (anomalous/normal) |
| malicious_urls.csv | Malicious and benign URLs |

**After cleaning:**

| Stat | Value |
|------|-------|
| Total Samples | 695,030 |
| Benign (0) | 463,288 (66.7%) |
| Malicious (1) | 231,742 (33.3%) |
| Train / Val / Test Split | 60% / 20% / 20% |

## 📁 Project Structure

```
.
├── train_model.py          # Training pipeline (data loading, model, training)
├── test_model.py           # CLI tool to test the trained model
├── show_metrics.py         # Generate all evaluation visualizations
├── gru_model.h5            # Final trained model
├── gru_model_best.h5       # Best model checkpoint (lowest val_loss)
├── tokenizer.pickle        # Fitted character-level tokenizer
├── training_history.json   # Per-epoch training metrics
├── test_results.npz        # Test set predictions (for show_metrics.py)
├── metrics/                # Generated evaluation plots
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── precision_recall_curve.png
│   └── class_metrics.png
├── requirements.txt        # Python dependencies
├── csic_2010.csv           # Dataset
├── SQL_Injection_Dataset.csv
├── XSS_dataset.csv
├── malicious_urls.csv
├── master_web_attack_dataset.csv
└── README.md
```

## 🛠️ Setup and Installation

1. **Clone the Repository**
   ```bash
   git clone <your-repository-url>
   cd <your-repository-folder>
   ```

2. **Create a Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download Datasets**
   Place all CSV dataset files in the project root directory.

## ▶️ Usage

### Train the Model

```bash
python train_model.py
```

This will:
- Load and combine all 5 datasets
- Split into 60/20/20 train/val/test sets
- Train the GRU model with regularization and callbacks
- Save `gru_model.h5`, `tokenizer.pickle`, `training_history.json`, and `test_results.npz`

### Visualize Metrics

```bash
python show_metrics.py
```

Generates confusion matrix, ROC curve, Precision-Recall curve, training curves, and per-class metrics bar chart. All saved in the `metrics/` folder.

### Test the Model

```bash
# Interactive mode — type payloads one at a time
python test_model.py

# Single prediction
python test_model.py --input "<script>alert('XSS')</script>"

# Batch predictions from a file (one payload per line)
python test_model.py --file payloads.txt

# Demo with built-in sample payloads
python test_model.py --demo
```

## 📈 Results

### Confusion Matrix (Held-Out Test Set — 139,006 samples)

| | Predicted Benign | Predicted Malicious |
|---|---|---|
| **Actual Benign** | 91,721 (TN) | 937 (FP) |
| **Actual Malicious** | 2,033 (FN) | 44,315 (TP) |

### Training Progress

The model trained for 30 epochs with learning rate reductions at epochs 6, 16, and 26:

| Epoch | Train Acc | Val Acc | Train Loss | Val Loss | LR |
|-------|-----------|---------|------------|----------|-----|
| 1 | 67.0% | 67.1% | 0.641 | 0.637 | 1e-3 |
| 10 | 94.1% | 95.9% | 0.191 | 0.146 | 5e-4 |
| 20 | 97.5% | 97.6% | 0.091 | 0.084 | 2.5e-4 |
| 30 | 97.7% | 97.9% | 0.084 | 0.078 | 1.25e-4 |

## 🔬 Overfitting Analysis

| Check | Result |
|-------|--------|
| Train/Val Loss Gap (final) | 0.006 — negligible |
| Train/Val Accuracy Gap | 0.14% — negligible |
| Val loss trend | Monotonically decreasing across 30 epochs |
| Regularization applied | SpatialDropout (30%), Dense Dropout (40%), L2 (1e-4) |
| Data leakage | None — tokenizer fit on training set only |
| Evaluation set | Held-out test set, never seen during training or validation |
| **Verdict** | **No overfitting** |

## 💡 Future Work

- **Expand Dataset**: Add command injection and path traversal-specific samples
- **Model Comparison**: Benchmark against LSTMs, Transformers, and 1D-CNNs
- **Hyperparameter Tuning**: Use KerasTuner or Optuna for systematic search
- **Deployment**: REST API with Flask/FastAPI for real-time inference
- **Multi-Class Classification**: Distinguish between attack types (XSS, SQLi, etc.)

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for details.

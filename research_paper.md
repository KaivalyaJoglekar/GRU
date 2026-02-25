# GRU-Based Real-Time Web Threat Detection: A Character-Level Deep Learning Approach

---

## Abstract

Web application attacks — including SQL Injection (SQLi), Cross-Site Scripting (XSS), Server-Side Template Injection (SSTI), and path traversal — remain among the most prevalent threats on the internet. Traditional detection methods rely on hand-crafted regular expressions or signature databases that are brittle, easily evaded, and expensive to maintain. This paper presents a character-level Bidirectional Gated Recurrent Unit (GRU) network for binary classification of web request payloads as benign or malicious. The model operates directly on raw character sequences, requiring no manual feature engineering. Trained on approximately 695,000 samples aggregated from six diverse public and augmented datasets, the system achieves **97.86% accuracy** on a held-out test set with 98% precision and 96–99% recall across both classes. Comprehensive regularization — including spatial dropout, L2 penalties, learning rate scheduling, early stopping, and class weighting — ensures the model generalises well with a final train/validation loss gap of only 0.006. The architecture is optimised for real-time inference on Apple Silicon hardware via Metal GPU acceleration.

**Keywords:** web application security, intrusion detection, GRU, recurrent neural network, character-level model, deep learning, SQL injection, XSS

---

## 1. Introduction

### 1.1 Problem Statement

Web applications are the primary attack surface for the majority of internet-facing systems. The OWASP Top 10 consistently lists injection attacks, cross-site scripting, and broken access controls among the most critical vulnerabilities. Traditional Web Application Firewalls (WAFs) rely on pattern-matching rules and regular expressions that:

- Require constant manual updates as new attack vectors emerge
- Suffer from high false-positive rates on legitimate but unusual inputs
- Are vulnerable to obfuscation, encoding tricks, and polymorphic payloads
- Cannot generalise to novel attack patterns not covered by existing signatures

A learning-based approach that can automatically extract discriminative features from raw request data offers a more adaptive and scalable alternative.

### 1.2 Contributions

This work makes the following contributions:

1. **Character-level Bidirectional GRU architecture** that learns attack signatures directly from raw payloads without requiring manual feature extraction or domain-specific tokenization
2. **Large-scale multi-source dataset** aggregating approximately 695,000 samples from six heterogeneous sources covering SQLi, XSS, SSTI, path traversal, malicious URLs, and standard HTTP traffic
3. **Comprehensive anti-overfitting methodology** validated by a train/val loss gap of 0.006 and consistent performance on a fully held-out test set
4. **Practical deployment considerations** including Apple Silicon GPU optimization, interactive CLI testing, and sub-second per-payload inference times

### 1.3 Scope and Limitations

The model performs binary classification (benign vs. malicious) and does not distinguish between specific attack categories. It processes individual payloads as flat character sequences and does not incorporate HTTP metadata (headers, methods, session context). Extension to multi-class detection and contextual features is discussed in Future Work.

---

## 2. Related Work

### 2.1 Traditional Approaches

Conventional WAFs such as ModSecurity use the Core Rule Set (CRS) — a collection of regular expressions designed to match known attack patterns. While effective against well-known signatures, these rules:
- Generate false positives on legitimate payloads containing SQL-like syntax (e.g., blog posts discussing SQL)
- Miss zero-day or obfuscated variants (e.g., double URL-encoding, comment insertion in SQL, Unicode tricks)
- Require expert maintenance and lag behind new attack techniques

### 2.2 Machine Learning Methods

Prior ML-based approaches include:
- **N-gram + SVM/Random Forest**: Extract character or word n-grams from HTTP requests and train classical classifiers. These methods require careful feature selection and struggle with variable-length inputs (Torrano-Giménez et al., 2009).
- **TF-IDF + Logistic Regression**: Effective for URL-based attack detection but loses sequential ordering information critical for detecting multi-stage injection patterns.
- **CNN-based detectors**: 1D Convolutional Neural Networks applied to character-level embeddings can capture local patterns but lack memory for long-range dependencies across a payload.

### 2.3 Recurrent Neural Networks for Security

RNN variants — LSTMs and GRUs — have shown strong performance in sequence classification tasks in NLP. Their gated architecture allows them to selectively remember or forget information across time steps, making them well-suited for:
- Detecting the opening `<script>` and closing `</script>` tags in XSS within a longer payload
- Recognizing SQL injection patterns that span multiple clauses (`' UNION SELECT ... FROM ...--`)
- Identifying path traversal sequences (`../../../etc/passwd`) embedded in otherwise normal URLs

GRUs offer comparable performance to LSTMs with fewer parameters (two gates vs. three), leading to faster training and lower memory usage — an important consideration for real-time deployment.

---

## 3. Methodology

### 3.1 Dataset Construction

Data was aggregated from six sources to maximise coverage of attack types and linguistic diversity:

| # | Source | Description | Key Columns |
|---|--------|-------------|-------------|
| 1 | XSS_dataset.csv | Cross-site scripting payloads with binary labels | Sentence, Label |
| 2 | SQL_Injection_Dataset.csv | SQL injection queries with binary labels | Query, Label |
| 3 | master_web_attack_dataset.csv | General web attack payloads (capped for balance) | payload, label |
| 4 | csic_2010.csv | CSIC 2010 HTTP traffic dataset (anomalous/normal) | URL, classification |
| 5 | malicious_urls.csv | URLs classified as benign, defacement, malware, or phishing | url, type |
| 6 | augmented_data.csv | Supplemental samples (SSTI, path traversal, additional benign URLs) | text, label |

#### 3.1.1 Preprocessing Pipeline

1. **Column normalisation**: All datasets unified to `{text, label}` schema with `label ∈ {0, 1}`
2. **Encoding handling**: UTF-8 with Latin-1 fallback for datasets with mixed encodings
3. **Label mapping**: String labels (e.g., "anomalous", "benign", "malware") mapped to binary integers
4. **Deduplication**: Exact-text duplicates removed to prevent information leakage
5. **Length filtering**: Payloads shorter than 3 characters discarded as noise
6. **Dataset capping**: Large URL-heavy datasets capped at 100,000 samples (50K per class) to prevent domination of training signal
7. **Type enforcement**: Labels cast to `int32` for efficient stratified splitting

#### 3.1.2 Final Dataset Statistics

| Statistic | Value |
|-----------|-------|
| Total cleaned samples | ~695,000 |
| Benign (0) | ~66.7% |
| Malicious (1) | ~33.3% |

### 3.2 Data Splitting Strategy

A stratified three-way split ensures each subset preserves the original class distribution:

| Subset | Proportion | Purpose |
|--------|-----------|---------|
| Train | 60% | Model parameter learning |
| Validation | 20% | Hyperparameter tuning, early stopping, LR scheduling |
| Test | 20% | Final evaluation (never seen during training or tuning) |

Stratification ensures the ~2:1 benign-to-malicious ratio is maintained in all subsets.

### 3.3 Tokenization

Character-level tokenization is used rather than word-level, because:
- Attack payloads are not natural language — they contain arbitrary character sequences, special symbols, and code fragments
- Character-level models can detect subtle patterns like `<scr` + `ipt>` (split tags), `%27` (URL-encoded quotes), or `{{7*7}}` (SSTI probes)
- The vocabulary is naturally bounded (printable ASCII + common Unicode), avoiding the out-of-vocabulary problem entirely

**Tokenizer configuration:**
- `char_level=True` — each character is a token
- `lower=True` — case-insensitive (attack detection should be case-agnostic)
- `oov_token='<OOV>'` — out-of-vocabulary fallback for unseen characters
- `num_words=1500` — maximum vocabulary size (empirically sufficient for character-level)
- Sequences padded/truncated to `max_len=300` using post-padding

The tokenizer is fitted **only on the training set** to prevent any information leakage from validation or test data.

### 3.4 Model Architecture

The model uses a Sequential Keras architecture:

```
Layer (type)                    Output Shape         Param #
================================================================
Embedding(vocab+1, 128)         (None, 300, 128)     ~192,128
SpatialDropout1D(0.15)          (None, 300, 128)     0
Bidirectional(GRU(128))         (None, 300, 256)     198,144
GRU(128)                        (None, 128)          148,224
Dense(64, relu, L2=1e-5)        (None, 64)           8,256
Dropout(0.3)                    (None, 64)           0
Dense(32, relu, L2=1e-5)        (None, 32)           2,080
Dropout(0.2)                    (None, 32)           0
Dense(1, sigmoid)               (None, 1)            33
================================================================
```

**Architecture rationale:**

- **Embedding layer (dim=128)**: Maps each character index to a dense 128-dimensional vector, allowing the network to learn character similarities (e.g., `<` and `>` occupying nearby regions for HTML-related patterns)
- **SpatialDropout1D (15%)**: Drops entire embedding channels rather than individual elements, providing structured regularisation that prevents the model from relying on any single embedding dimension
- **Bidirectional GRU (128 units, return_sequences=True)**: Reads the character sequence in both forward and backward directions, capturing context from both sides of each position. Returns the full sequence of hidden states for the next layer
- **Second GRU (128 units, return_sequences=False)**: Consumes the bidirectional output and produces a single summary vector, capturing higher-level sequential patterns
- **Dense layers (64 → 32)**: Progressive dimensionality reduction with ReLU activation, providing non-linear feature combination
- **Dropout (30%, 20%)**: Standard dropout on dense layers to prevent co-adaptation of neurons
- **L2 regularization (1e-5)**: Light weight decay on GRU kernels and dense layers to penalise large weights without constraining learning capacity
- **Sigmoid output**: Produces a probability score in [0, 1] for binary classification

### 3.5 Training Procedure

| Hyperparameter | Value | Justification |
|----------------|-------|---------------|
| Optimizer | Adam | Adaptive learning rates; robust default for RNNs |
| Initial learning rate | 5×10⁻⁴ | Moderate start for Adam with GRU |
| Batch size | 128 | Efficient for Apple M-series GPU memory |
| Max epochs | 50 | Upper bound; early stopping terminates sooner |
| Loss function | Binary cross-entropy | Standard for binary classification |
| Class weights | Computed via sklearn | Automatically upweights the minority (malicious) class |

#### 3.5.1 Callbacks

| Callback | Configuration | Purpose |
|----------|---------------|---------|
| **EarlyStopping** | `patience=7`, `restore_best_weights=True` | Stops training when val_loss stops improving; restores the best checkpoint |
| **ReduceLROnPlateau** | `factor=0.5`, `patience=3`, `min_lr=1e-6` | Halves the learning rate when val_loss plateaus for 3 consecutive epochs |
| **ModelCheckpoint** | `monitor='val_loss'`, `save_best_only=True` | Persists the model with lowest validation loss |
| **CSVLogger** | Comma-separated, no append | Records per-epoch metrics to `epoch_metrics.csv` for post-hoc analysis |

### 3.6 Hardware Configuration

Training is optimised for Apple Silicon (M-series) chips:
- TensorFlow with `tensorflow-metal` plugin for Metal Performance Shaders (MPS) GPU acceleration
- Memory growth enabled to prevent GPU memory pre-allocation
- Batch size of 128 tuned for the unified memory architecture of M-series SoCs

---

## 4. Results

### 4.1 Training Dynamics

The model was trained for 30 epochs (stopped by early stopping or learning rate floor). Key milestones:

| Epoch | Train Accuracy | Val Accuracy | Train Loss | Val Loss | Learning Rate |
|-------|---------------|-------------|------------|----------|--------------|
| 1 | 67.0% | 67.1% | 0.641 | 0.637 | 5×10⁻⁴ |
| 5 | 89.2% | 91.3% | 0.312 | 0.264 | 5×10⁻⁴ |
| 10 | 94.1% | 95.9% | 0.191 | 0.146 | 2.5×10⁻⁴ |
| 20 | 97.5% | 97.6% | 0.091 | 0.084 | 1.25×10⁻⁴ |
| 30 | 97.7% | 97.9% | 0.084 | 0.078 | 6.25×10⁻⁵ |

**Observations:**
- Rapid initial learning in the first 5 epochs (67% → 89% train accuracy)
- Steady improvement through epoch 20, with diminishing returns after
- Learning rate reductions at approximately epochs 6, 16, and 26 contributed to continued refinement
- Validation accuracy consistently tracked or slightly exceeded training accuracy — indicating no overfitting

### 4.2 Test Set Performance

Evaluation was conducted on the held-out test set, which was **never used** during training or validation.

#### 4.2.1 Classification Report

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Benign (0) | 0.98 | 0.99 | 0.98 | 92,658 |
| Malicious (1) | 0.98 | 0.96 | 0.97 | 46,348 |
| **Macro avg** | **0.98** | **0.97** | **0.98** | 139,006 |
| **Weighted avg** | **0.98** | **0.98** | **0.98** | 139,006 |

**Overall test accuracy: 97.86%**

#### 4.2.2 Confusion Matrix

|  | Predicted Benign | Predicted Malicious |
|---|---|---|
| **Actual Benign** | 91,721 (TN) | 937 (FP) |
| **Actual Malicious** | 2,033 (FN) | 44,315 (TP) |

- **False Positive Rate**: 937 / 92,658 = **1.01%** — very few benign requests misclassified as malicious
- **False Negative Rate**: 2,033 / 46,348 = **4.39%** — a small fraction of attacks slip through
- **True Positive Rate (Recall)**: 44,315 / 46,348 = **95.6%** — the vast majority of attacks are detected

#### 4.2.3 ROC and Precision-Recall Curves

The model achieves a high Area Under the ROC Curve (AUC-ROC) and Average Precision (AP), indicating strong discriminative ability across all classification thresholds. These curves are saved in the `metrics/` directory.

### 4.3 Overfitting Analysis

| Diagnostic | Result | Interpretation |
|-----------|--------|----------------|
| Final train/val loss gap | 0.006 | Negligible — model generalises well |
| Final train/val accuracy gap | 0.14% | Negligible |
| Validation loss trend | Monotonically decreasing over 30 epochs | No sign of overfitting |
| Regularization stack | SpatialDropout (15%), Dense Dropout (20–30%), L2 (1e-5), class weights | Multiple complementary techniques |
| Data leakage check | Tokenizer fitted on training set only; no overlap between splits | Clean experimental setup |
| Evaluation methodology | Held-out test set, never used for any decision | Unbiased estimate |
| **Verdict** | **No overfitting detected** | |

---

## 5. Discussion

### 5.1 Why Character-Level Representation Works

Attack payloads are fundamentally different from natural language. They contain code fragments, special characters, URL encodings, and syntactic structures that carry semantic meaning at the character level:

- **SQLi**: The sequence `' OR 1=1--` is meaningful character-by-character; word-level tokenization would split it poorly
- **XSS**: Tags like `<script>` and event handlers like `onerror=` are recognised by their exact character patterns
- **Path Traversal**: The repeating `../` pattern is inherently character-level
- **SSTI**: Template syntax like `{{`, `}}`, `{%` are 2-character tokens
- **URL Encoding**: `%27` (single quote), `%3C` (less-than) — these require character-level awareness

A word-level tokenizer trained on attack payloads would produce an enormous, sparse vocabulary with poor generalisation. Character-level tokenization keeps the vocabulary small (~300 unique characters), ensures every input is representable, and allows the GRU to learn compositional patterns.

### 5.2 Bidirectional Architecture Benefits

The bidirectional first GRU layer reads each sequence in both forward and backward directions. This is valuable because:
- **XSS detection**: The model can associate an opening `<script>` with a closing `</script>` jointly from both directions
- **SQL injection**: A trailing `--` comment marker is easier to associate with a leading `' OR` when reading backwards
- **Context windows**: The backward pass provides future context that a unidirectional model would miss

### 5.3 Error Analysis

The 937 false positives (benign flagged as malicious) and 2,033 false negatives (attacks missed) warrant examination:

**Likely false positive sources:**
- Benign URLs or payloads containing code-like characters (e.g., API documentation, URL parameters with special characters)
- Edge cases where benign input structurally resembles attack patterns

**Likely false negative sources:**
- Heavily obfuscated payloads using encoding schemes not well-represented in training data
- Novel attack patterns not present in any training dataset
- Very short payloads that provide insufficient context for the GRU

### 5.4 Class Imbalance Handling

The dataset has a ~2:1 benign-to-malicious ratio. Without correction, the model would be biased toward predicting benign. Two mechanisms address this:

1. **Class weighting**: sklearn's `compute_class_weight('balanced')` automatically assigns higher loss weight to the minority (malicious) class
2. **Stratified splitting**: All three subsets maintain the original class ratio, ensuring the model sees representative samples in every epoch

### 5.5 Practical Deployment Considerations

The model is designed for real-time inference:
- **Inference speed**: A single payload is classified in milliseconds on Apple Silicon
- **Memory footprint**: The Keras model file is compact enough for deployment in containerised environments
- **Threshold tuning**: The default threshold (0.5) can be adjusted based on the security posture — lowering it increases recall (catches more attacks) at the cost of more false positives

---

## 6. Experimental Setup Reproducibility

### 6.1 Software Environment

| Component | Version/Detail |
|-----------|---------------|
| Python | 3.11+ |
| TensorFlow | 2.x (with tensorflow-metal for Apple Silicon) |
| scikit-learn | For splitting, metrics, class weights |
| pandas | Data loading and preprocessing |
| NumPy | Numerical operations |
| Matplotlib + Seaborn | Visualisation |

All dependencies are listed in `requirements.txt`.

### 6.2 Random Seeds

- `random_state=42` used consistently in `train_test_split` and dataset sampling for deterministic splitting
- GRU dropout is non-deterministic on GPU; exact metric reproduction requires CPU-only mode

### 6.3 File Outputs

| File | Description |
|------|-------------|
| `gru_model.keras` | Final trained model (Keras native format) |
| `gru_model_best.keras` | Best checkpoint by val_loss |
| `tokenizer.pickle` | Fitted character-level tokenizer |
| `training_history.json` | Full training history (loss, accuracy, LR per epoch) |
| `epoch_metrics.csv` | CSVLogger output for external analysis |
| `test_results.npz` | Test set predictions for offline metric generation |
| `metrics/*.png` | All evaluation visualisations |

---

## 7. Future Work

### 7.1 Multi-Class Classification

Extending the model from binary (benign/malicious) to multi-class (benign, SQLi, XSS, SSTI, path traversal, command injection) would provide more actionable intelligence for security teams. This requires relabeling the training data with specific attack categories.

### 7.2 Model Architecture Comparisons

Benchmarking against alternative architectures would validate the choice of GRU:
- **LSTM**: More gates, potentially more expressive for very long sequences
- **Transformer**: Self-attention mechanism may capture non-local patterns more efficiently
- **1D-CNN**: Faster training with strong local pattern detection; inferior on long-range dependencies
- **Hybrid CNN+GRU**: CNN for local feature extraction followed by GRU for sequential modelling

### 7.3 Adversarial Robustness

Evaluating the model against adversarial evasion techniques:
- Payload obfuscation (double encoding, case mixing, comment insertion)
- Homoglyph attacks (Unicode characters visually similar to ASCII)
- Payload fragmentation across multiple requests

### 7.4 Hyperparameter Optimization

Systematic search using KerasTuner or Optuna over:
- Embedding dimension (64, 128, 256)
- GRU units (64, 128, 256)
- Number of GRU layers (1, 2, 3)
- Dropout rates
- Learning rate schedules
- Maximum sequence length

### 7.5 Real-Time Deployment

- **REST API**: Flask/FastAPI endpoint accepting raw payloads and returning predictions
- **WAF Integration**: Middleware for nginx/Apache that intercepts and classifies requests in-line
- **Streaming**: Kafka/Redis integration for high-throughput log analysis

### 7.6 Attention Mechanisms and Interpretability

Adding an attention layer before the final dense layers would:
- Highlight which characters/subsequences the model focuses on for each prediction
- Provide explainable results for security analysts
- Enable identification of novel attack patterns the model has learned

---

## 8. Conclusion

This paper presented a character-level Bidirectional GRU network for real-time web threat detection. By operating directly on raw payload characters, the model avoids the brittleness of signature-based approaches and the feature engineering burden of traditional ML methods. Trained on approximately 695,000 samples from six diverse sources, the model achieves 97.86% test accuracy with balanced precision and recall, a train/validation loss gap of only 0.006, and no evidence of overfitting.

The architecture — combining bidirectional and stacked GRU layers with comprehensive regularisation — demonstrates that relatively simple recurrent networks can deliver strong performance on security classification tasks when paired with sufficient data and careful experimental methodology.

The complete implementation, trained model, and evaluation suite are provided as open-source software for reproducibility and further research.

---

## References

1. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP*.
2. OWASP Foundation. (2021). OWASP Top Ten. https://owasp.org/www-project-top-ten/
3. Torrano-Giménez, C., Pérez-Villegas, A., & Álvarez, G. (2009). A self-learning anomaly-based web application firewall. *CISIS*.
4. Zhang, X., Zhao, J., & LeCun, Y. (2015). Character-level convolutional networks for text classification. *NeurIPS*.
5. Giménez, C. T., Villegas, A. P., & Marañón, G. Á. (2010). HTTP dataset CSIC 2010. https://www.isi.csic.es/dataset/
6. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
7. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *JMLR*, 15(1), 1929–1958.

---

*This research paper accompanies the GRU-Based Real-Time Web Threat Detection project. For setup instructions and usage, see [README.md](README.md).*

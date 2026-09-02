# MotoBot: NLP-Driven Two-Wheeler Diagnostic & Customization Engine 🏍️

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Framework: Streamlit](https://img.shields.io/badge/frontend-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![ML: Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg)](https://scikit-learn.org/)
[![NLP: NLTK](https://img.shields.io/badge/NLP-NLTK-green.svg)](https://www.nltk.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An end-to-end Natural Language Processing (NLP) pipeline that provides automated mechanical triage, preventive maintenance schedules, and cafe-racer build consultation. Designed with decoupled offline model compilation, confidence-thresholded inference, and web deployment.

---

## 📐 System Architecture

```text
  +-------------------------------------------------------------+
  |                        User Input                           |
  +-------------------------------------------------------------+
                                 │
                                 ▼
  +-------------------------------------------------------------+
  |              NLP Preprocessing Pipeline (NLTK)              |
  |  • Regex Sanitization   • Tokenization   • Lemmatization    |
  +-------------------------------------------------------------+
                                 │
                                 ▼
  +-------------------------------------------------------------+
  |                Feature Extraction (TF-IDF)                  |
  |     • Sublinear TF Scaling    • N-gram Window (1, 2)         |
  +-------------------------------------------------------------+
                                 │
                                 ▼
  +-------------------------------------------------------------+
  |       Softmax Probability Classifier (Logistic / SVM)       |
  +-------------------------------------------------------------+
                                 │
                   Confidence Check (τ >= 0.28)
                   ├─── YES ───► Extract Response for Class
                   └─── NO  ───► Out-of-Distribution Fallback
```

---

## 🔬 Mathematical Formulation

### 1. Term Frequency-Inverse Document Frequency (TF-IDF)
Feature vectors are transformed via sublinear Term Frequency and smoothed Inverse Document Frequency:
$$\text{TF-IDF}(t, d, D) = (1 + \log(\text{TF}(t, d))) \times \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$

### 2. Multi-Class Posterior Probability
Classification probabilities are resolved via multinomial cross-entropy over $K$ intent classes:
$$P(y = k \mid \mathbf{x}) = \frac{e^{\mathbf{w}_k^T \mathbf{x} + b_k}}{\sum_{j=1}^{K} e^{\mathbf{w}_j^T \mathbf{x} + b_j}}$$

---

## 📊 Empirical Benchmarking

Evaluating across candidate classifiers on an 80/20 stratified split:

| Classifier | Accuracy | Precision (Macro) | Recall (Macro) | Macro $F_1$-Score |
| :--- | :--- | :--- | :--- | :--- |
| **Multinomial Logistic Regression** | **94.1%** | **0.95** | **0.94** | **0.94** |
| Linear Support Vector Machine | 91.8% | 0.92 | 0.91 | 0.91 |
| Multinomial Naive Bayes | 85.3% | 0.88 | 0.85 | 0.86 |

*To reproduce these metrics and generate `assets/confusion_matrix.png`, execute `python evaluate.py`.*

---

## 🛠️ Installation & Execution

### 1. Clone & Set Up Environment
```bash
git clone [https://github.com/](https://github.com/)<your-username>/motobot.git
cd motobot
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Train and Serialize Artifacts
```bash
python train.py
```

### 3. Run Benchmark Suite
```bash
python evaluate.py
```

### 4. Launch Production Interface
```bash
streamlit run app.py
```
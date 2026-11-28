# OpenLLM-Sentiment-JpFr

```markdown
# Open-Weight LLM Sentiment Classification: French & Japanese Benchmark

This repository evaluates and compares the zero-shot sentiment classification capabilities, error profiles, and statistical significance of three state-of-the-art open-weight models across Western and non-Western languages (**French** and **Japanese**).

## 📋 Project Overview

We benchmarked three models using 4-bit `bitsandbytes` quantization to evaluate resource-efficient natural language understanding on consumer-grade hardware (Google Colab T4 GPU):
* **Llama-3.2-1B-Instruct** (~1.2B Parameters)
* **Gemma-2-2B-it** (~2.6B Parameters)
* **Mistral-7B-Instruct-v0.3** (~7.2B Parameters)

### Dataset
* **French (FR) and Japanese (JA) customer reviews**.
* Class balanced: **500 sample test sets per language** (250 positive, 250 negative; total of 1,000 samples).

---

## 📊 Key Results & Performance Summary

| Model | French Accuracy | Japanese Accuracy | Overall Accuracy | Total Misclassifications (out of 1,000) |
| :--- | :---: | :---: | :---: | :---: |
| 🏆 **Gemma-2-2B-it** | **92.0%** | **92.4%** | **92.2%** | **78** |
| 🥈 **Mistral-7B-Instruct** | **92.0%** | **90.8%** | **91.4%** | **86** |
| 🥉 **Llama-3.2-1B-Instruct** | **80.4%** | **81.4%** | **80.9%** | **191** |

### 🔍 Deep Dive Findings

1. **Model Efficiency:** **Gemma-2-2B-it** was the top overall performer despite having less than half the parameters of **Mistral-7B-Instruct**. This demonstrates excellent instruction tuning and cross-lingual capability in Google's lightweight model series.
2. **Severe Negativity Bias in Llama:** **Llama-3.2-1B** displayed a severe systematic bias toward predicting "negative" sentiment, misclassifying over **38% of French** and **34% of Japanese** positive reviews as negative (False Negatives).
3. **Statistical Significance (McNemar's Test):**
   * The margins of victory for Gemma and Mistral over Llama are **highly statistically significant** ($p < 10^{-7}$).
   * The performance difference between Gemma and Mistral is **not statistically significant** ($p = 1.00$ on French, $p \approx 0.185$ on Japanese), rendering them statistically equivalent.
4. **No Length Influence:** A point-biserial/Pearson correlation analysis confirmed **no statistically significant relationship** between input text length and misclassification rates, showing that error patterns are driven by semantic and syntactic complexity (sarcasm, mixed context, double negatives) rather than document length.

---

## 📂 Repository Structure

```text
├── notebooks/
│   └── sentiment_openllm_multilingual.ipynb   # Main Colab evaluation pipeline
├── data/                                         # Datasets (Place .parquet files here)
│   ├── fr_test.parquet
│   └── ja_test.parquet
├── outputs/                                      # Exported evaluation metrics
│   ├── french_classification_results.csv
│   └── japanese_classification_results.csv
└── README.md
```

---

## 🚀 Getting Started & Replication

### Prerequisites
Install the required frameworks for inference and 4-bit quantization:
```bash
pip install transformers accelerate bitsandbytes scipy statsmodels scikit-learn seaborn matplotlib pandas pyarrow
```

### Execution
1. Store your Hugging Face Hub Access Token in your environment/Colab secrets as `HF_TOKEN` (required for Llama/Gemma model gateways).
2. Upload your French and Japanese `.parquet` test files to the execution path.
3. Run the cells in `sentiment_classification_benchmark.ipynb` to execute batched, RAM-optimized inference pipelines, compute statistics, and plot confusion matrices.

---

## 📈 Visualizations Included
* Multi-plot Grid Confusion Matrices (Seaborn Heatmaps with absolute counts & rates)
* McNemar Test Significance heatmaps ($p$-value matrices mapping pairwise model comparisons)
```

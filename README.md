
```markdown
# Open-Weight LLM Sentiment Classification: French & Japanese Benchmark

This repository evaluates and compares the zero-shot sentiment classification capabilities, error profiles, and statistical significance of three state-of-the-art open-weight models across Western and non-Western languages (French and Japanese).

## Project Overview

We benchmarked three models to evaluate sentiment analysis polarity biases:
* Llama-3.2-1B-Instruct (~1.2B Parameters)
* Gemma-2-2B-it (~2.6B Parameters)
* Mistral-7B-Instruct-v0.3 (~7.2B Parameters)

### Dataset
* French and Japanese product reviews.
* Balanced set of 500 reviews per language with 250 positive, 250 negative.

---

## Key Results & Performance Summary

* Gemma-2-2B-it : Achieved the highest accuracy overall at 92.2% (92.0% in French, 92.4% in Japanese) and 78/1000 misclassifications
* Mistral-7B-Instruct-v0.3 : Finished closely behind with 91.4% overall average accuracy (92.0% in French, 90.8% in Japanese) and 86/1000 misclassifications
* Llama-3.2-1B-Instruct : Lagged with an overall average accuracy of 80.9% (80.4% in French, 81.4% in Japanese) and 191/1000 misclassifications

### Deep Dive Findings

1. Model Efficiency: Gemma-2-2B-it was the top overall performer despite having less than half the parameters of Mistral-7B-Instruct. This demonstrates excellent instruction tuning and cross-lingual capability in Google's lightweight model series.
2. Severe Negativity Bias in Llama: Llama-3.2-1B displayed a severe systematic bias toward predicting "negative" sentiment, misclassifying over 38% of French and 34% of Japanese positive reviews as negative (False Negatives).
3. Statistical Significance (McNemar's Test):
   * The margins for Gemma and Mistral over Llama are highly statistically significant ($p < 10^{-7}$).
   * The performance difference between Gemma and Mistral is not statistically significant ($p = 1.00$ on French, $p \approx 0.185$ on Japanese), making them statistically equivalent.
4. No Length Influence: A point-biserial/Pearson correlation analysis confirmed no statistically significant relationship between input text length and misclassification rates, showing that error patterns are driven by semantic and syntactic complexity (sarcasm, mixed context, double negatives) rather than document length.

---

## Repository Structure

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

## Getting Started & Replication

### Prerequisites
Install the required frameworks for inference and 4-bit quantization:
```bash
pip install transformers accelerate bitsandbytes scipy statsmodels scikit-learn seaborn matplotlib pandas pyarrow
```

### Execution
1. Store your Hugging Face Hub Access Token in your environment/Colab secrets as `HF_TOKEN` (required for Llama/Gemma model gateways).
2. Upload your French and Japanese `.parquet` test files to the execution path.
3. Run the cells in `sentiment_openllm_multilingual.ipynb` to execute batched inference pipelines, compute statistics, and plot confusion matrices.

---

## Visualizations Included
* Multi-plot Grid Confusion Matrices (Seaborn Heatmaps)
* McNemar Test Significance heatmaps ($p$-value matrices mapping pairwise model comparisons)
```

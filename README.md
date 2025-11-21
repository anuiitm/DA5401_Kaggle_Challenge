# DA5401 Data Challenge: AI Metric Fitness Prediction

This repository contains the solution for the **DA5401 End-Semester Data Challenge**. The goal was to predict the "fitness score" (0-10) of a Prompt-Response pair against an AI Evaluation Metric.

## Repository Contents

### Core Files
* **`notebook.ipynb`**: The main Jupyter Notebook containing the complete pipeline (EDA, Modeling, Inference).
* **`best_model.pth`**: Saved weights for the winning PyTorch ResNet model.
* **`metric_name_embeddings.npy`**: Pre-computed embedding vectors for the metric definitions.
* **`metric_names.json`**: JSON list mapping metric names to their indices.

### Datasets (Inputs)
* **`train_data.json`**: The original training dataset (Multilingual).
* **`test_data.json`**: The test dataset for prediction.

### Cached Data (Generated)
* **`train_translated.csv` / `test_translated.csv`**: English translations of the Indic language prompts.
* **`train_emb_temp.npy` / `test_emb_temp.npy`**: Pre-computed Gemma-300m embeddings for the text data (cached for speed).

### Outputs
* **`CSVs and Plots/`**: Folder containing all generated submission files and EDA visualizations.


* **Challenge:** Extreme class imbalance (90% of data = Score 10) and a "Compressed Manifold" where the difference between a Score 0 and Score 10 was only 0.025 cosine similarity.
* **Solution:**
    1.  **Translation:** Google Translate API for Indic languages.
    2.  **Geometry:** Cosine, Euclidean, and Manhattan features.
    3.  **Mixup:** Continuous Manifold Mixup to generate synthetic scores (e.g., 3.5, 7.2).
    4.  **Scaling:** Percentile Linear Scaling to map model outputs to the full 0-10 range.
* **Best Result:** 2.384-MLP with discrete mixup augmentation

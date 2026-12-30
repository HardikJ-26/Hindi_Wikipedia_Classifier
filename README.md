# Hindi Wikipedia Subject Classifier

An end-to-end **9-class Hindi Wikipedia subject classification** pipeline

This project covers live MediaWiki API scraping, leak-free preprocessing, feature engineering, classical machine learning benchmarking, a pure-NumPy Deep Neural Network (`ScratchDNN`) with custom optimizers and regularization, and cloud deployment via Streamlit.

## Live Demo

* **Interactive Web App:** [Hindi Wikipedia Subject Classifier](https://hindiwikipediaclassifier-r9uuci7qxr9rb7tbapzfc2.streamlit.app/)

### App Features

* **Real-Time Model Switcher:** Toggle live between **LinearSVC (Calibrated, TF-IDF 10k)** and **ScratchDNN (SVD 300, Pure NumPy)**.

* **Confidence Thresholding:** Adjustable sidebar slider that flags ambiguous predictions (*"Uncertain / Needs Review"*) when max probability falls below the threshold.

* **Latency & Probabilities:** Displays single-document inference latency (in milliseconds) alongside a 9-class probability bar chart.

* **Human-in-the-Loop Feedback:** Users can validate or correct predictions and export `feedback_log.csv` for error auditing.

## Dataset & Data Collection Pipeline

All data was scraped directly from the live Hindi Wikipedia MediaWiki API using `DataCollection.py` (rate-limited, resumable, and cached):

* **Corpus Size:** 29,154 cleaned Hindi Wikipedia articles across **9 subjects** (*Economics, Geography, History, Literature, Mathematics, Music, Natural Science, Politics & Law, Sports*).

* **Quality & Anti-Leakage Gates:**

  * Breadth-first category traversal across 4 progressive depth tiers (single unambiguous label per page).

  * Stub, list, template, and biography exclusion via regex filtering.

  * Unicode NFC normalization, ≥70% Devanagari script ratio, and ≥35% unique-token ratio.

  * Global sentence-level deduplication and 4-gram Jaccard near-duplicate removal (threshold `0.70`).

* **Stratified Splits (70 / 15 / 15):** 20,407 Train | 4,373 Validation | 4,374 Test (all vectorizers, SVD, and scalers fitted strictly on the training split).

## Experimental Results (Test Set — 4,374 Articles)

| Model | Features | Accuracy | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Inference Time (s) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **SVM (LinearSVC)** | `tfidf_10k` | **0.7666** | **0.7628** | **0.7640** | 0.9525 | 0.0207 | 
| **ScratchDNN (Best, ReLU/He)** | `svd_300` (std) | 0.7615 | 0.7601 | 0.7595 | **0.9589** | 0.0289 | 
| SVM (Calibrated) | `tfidf_10k` | 0.7627 | 0.7585 | 0.7583 | 0.9565 | 0.0709 | 
| KNN | `svd_300` | 0.7659 | 0.7583 | 0.7648 | 0.9464 | 2.5986 | 
| Logistic Regression | `tfidf_10k` | 0.7599 | 0.7579 | 0.7584 | 0.9585 | 0.0371 | 
| DNN – Momentum | `svd_300` (std) | 0.7540 | 0.7523 | 0.7541 | 0.9549 | 0.0197 | 
| DNN – RMSProp | `svd_300` (std) | 0.7515 | 0.7513 | 0.7517 | 0.9568 | 0.0195 | 
| DNN – Adam | `svd_300` (std) | 0.7540 | 0.7511 | 0.7526 | 0.9576 | 0.0196 | 
| Random Forest | `svd_300` | 0.7334 | 0.7193 | 0.7278 | 0.9510 | 0.3352 | 
| DNN – Mini-Batch GD | `svd_300` (std) | 0.7275 | 0.7193 | 0.7244 | 0.9425 | 0.0346 | 
| Naive Bayes | `tfidf_10k` | 0.7133 | 0.7049 | 0.7131 | 0.9336 | 0.0207 | 
| Decision Tree | `svd_300` | 0.6132 | 0.5729 | 0.6009 | 0.8780 | 0.0024 | 

### Key Takeaways

* **Sparse vs. Dense:** Sparse `tfidf_10k` linear models (`LinearSVC`) slightly edged out dense `svd_300` neural models because TruncatedSVD retains \~34.2% variance and compresses fine-grained Hindi n-grams.

* **ScratchDNN Implementation:** Built purely in NumPy with configurable hidden layers, 4 activations (`relu`, `leaky_relu`, `tanh`, `sigmoid`), 3 initializers (`he`, `xavier`, `random`), 6 optimizers (`bgd`, `sgd`, `mbgd`, `momentum`, `rmsprop`, `adam`), L1/L2 penalties, inverted dropout, and early stopping.

* **Per-Class Performance:** Highest separation in **Sports** (0.9433 F1) and **Music** (0.9091 F1); primary confusion occurs between **History** and **Geography** due to shared geopolitical vocabulary.

## Repository Structure

```
Hindi_Wikipedia_Classifier/
├── DataCollection.py                       # Resumable Hindi Wikipedia API scraper & deduplicator
├── EDA&Preprocessing.ipynb                 # Corpus audit, splits, BoW, TF-IDF, Chi2, TruncatedSVD
├── ML_ModelsTesting.ipynb                  # Classical ML tuning, feature ablation, ROC curves
├── DNN_Scratch.ipynb                       # Pure-NumPy ScratchDNN implementation & evaluation
├── OptimizationAlgos.ipynb                 # 6 from-scratch optimizers benchmarked from shared seed
├── HyperparamterTuning_Regularization.ipynb# Random search tuning & L1/L2/Dropout/Early-Stop ablation
├── PerformanceEval_Deployment.ipynb        # Master leaderboard, error analysis & deployment bundle
└── final_streamlit/                        # Production Streamlit deployment bundle
    ├── app.py                              # Interactive Streamlit UI with model toggle & feedback
    ├── requirements.txt                    # Python dependencies
    ├── model.joblib                        # Calibrated LinearSVC model
    ├── tfidf_vectorizer.joblib             # Fitted 10k TF-IDF vectorizer
    ├── truncated_svd.joblib                # Fitted 300-component TruncatedSVD
    ├── svd_norm_stats.npz                  # Training-set SVD mean & std
    ├── best_scratch_dnn_weights.npz        # Best ScratchDNN NumPy weights
    ├── labels.json                         # Class ID-to-subject mapping
    └── manifest.json                       # Model metadata & default threshold

```

## Running Locally

1. **Clone the repository:**

   ```
   git clone https://github.com/HardikJ-26/Hindi_Wikipedia_Classifier.git
   cd Hindi_Wikipedia_Classifier/final_streamlit
   
   ```

2. **Install dependencies:**

   ```
   pip install -r requirements.txt
   
   ```

3. **Launch the Streamlit app:**

   ```
   streamlit run app.py
   
   ```

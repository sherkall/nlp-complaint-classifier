# NLP Customer Complaint Classifier

A complete NLP pipeline for classifying consumer financial complaints into 6 categories using classical ML, LSTM, and DistilBERT models.

**Academic City University — AI3227 Natural Language Processing**

---

## Problem Statement

Consumer financial complaints submitted to the CFPB are classified into 6 product categories:
- Credit card or prepaid card
- Credit reporting
- Credit reporting, credit repair services, or other personal consumer reports
- Debt collection
- Mortgage
- Student loan

---

## Dataset

- **Source:** Consumer Finance Complaints (Kaggle — selener/consumer-complaint-database)
- **Size:** 306,852 complaints after filtering to top 6 categories
- **Split:** 80/20 stratified train/test

---

## Project Structure

    nlp-complaint-classifier/
    data/
        raw/                  # Original Kaggle download (gitignored)
        processed/            # Cleaned CSVs, train/test splits
    models/                   # Saved model files
    notebooks/
        section_a_preprocessing.ipynb
        section_b_representations.ipynb
        section_c_classical_models.ipynb
        section_d_lstm.ipynb
        section_e_transformers.ipynb
        section_f_evaluation.ipynb
    results/
        figures/              # All saved charts
        model_comparison.csv
        lr_detailed_metrics.csv
        technical_report.md
    requirements.txt
    README.md

---

## Quickstart

### 1. Clone the repo
    git clone https://github.com/sherkall/nlp-complaint-classifier.git
    cd nlp-complaint-classifier

### 2. Create environment
    conda create -n nlp-complaints python=3.12 -y
    conda activate nlp-complaints
    pip install -r requirements.txt

### 3. Download dataset
    # Requires Kaggle API key at ~/.kaggle/kaggle.json
    kaggle datasets download -d selener/consumer-complaint-database -p data/raw/
    unzip data/raw/consumer-complaint-database.zip -d data/raw/

### 4. Run notebooks in order
    section_a -> section_b -> section_c -> section_d -> section_e -> section_f

---

## Results Summary

| Model                   | Accuracy | Macro F1 | Training Samples |
|-------------------------|----------|----------|------------------|
| Complement Naive Bayes  | 0.72     | 0.71     | 245,474          |
| Logistic Regression     | 0.85     | 0.84     | 245,474          |
| Bidirectional LSTM      | 0.83     | 0.81     | 245,474          |
| DistilBERT (fine-tuned) | 0.79     | 0.79     | 18,000 (subset)  |

**Best model:** Logistic Regression with TF-IDF on full training set
**Best neural model:** Bidirectional LSTM

---

## Key Findings

- Credit reporting vs Credit reporting/credit repair services is the hardest boundary across all models
- DistilBERT achieves 0.79 F1 trained on only 7 percent of the data available to classical models
- Class weighting improves minority class recall but introduces macro F1 trade-offs
- Attention visualization confirms the model attends to meaningful tokens: complaint, disputed, charge

---

## Requirements

See requirements.txt. Key dependencies:
- Python 3.12
- PyTorch 2.11
- Transformers 5.7
- scikit-learn 1.8
- gensim, nltk, pandas, numpy, matplotlib, seaborn

# 📰 End-to-End Fake News Detection Pipeline

An advanced, production-ready Natural Language Processing (NLP) pipeline that classifies news articles as **REAL** or **FAKE**. This project benchmarks classical machine learning models against a Deep Learning architecture, utilizing advanced text engineering and unsupervised topic modeling.

---

## 📊 Performance Summary
* **Best Model:** Passive-Aggressive Classifier & Linear SVM
* **Top Metric:** **97.3% Weighted F1-Score**
* **Text Optimization:** spaCy POS filtering achieved an **8.3% reduction** in token density for leaner processing.

---

## 🛠️ System Architecture & Workflow

### 1. Exploratory Data Analysis (EDA)
* Analyzed class distribution across 72,134 rows to ensure data balance.
* Computed word and character counts across categories, mapping linguistic discrepancies using `WordCloud` visualizations.

### 2. Advanced Text Engineering
* **NLTK Pipeline:** Lowercasing, URL/regex stripping, custom domain-specific stopword removal, and WordNet Lemmatization.
* **spaCy POS Tagging:** Implemented an open-class token filter (keeping only NOUN, PROPN, VERB, ADJ) to strip out noise.
* **Named Entity Recognition (NER):** Extracted top entities (e.g., Trump, Clinton, Obama) across a 500-document sample to understand contextual markers.

### 3. Topic Modeling & Unsupervised Embeddings
* **LDA (Gensim):** Extracted 5 distinct latent topics to identify thematic splits in reporting styles.
* **Word2Vec (Skip-gram):** Trained custom Word2Vec text embeddings (100-dimension vectors) to capture unique semantic relationships within the corpus vocabulary.

### 4. Classical ML Benchmarking (5-Fold Stratified CV)
Evaluated and cross-validated 5 distinct TF-IDF vectorization pipelines:
* **Passive-Aggressive Classifier:** **97.35% F1-Score** (Best Performance)
* **Linear SVM:** 97.34% F1-Score
* **Logistic Regression:** 95.94% F1-Score
* **Random Forest:** 95.17% F1-Score
* **Multinomial Naive Bayes:** 88.36% F1-Score

### 5. Deep Learning Classifier
* Developed a sequential **Keras Embedding Neural Network** (`Embedding` -> `GlobalAveragePooling1D` -> `Dense` with `Dropout`).
* Achieved **93.93% Test Accuracy** and a **0.9822 ROC-AUC score**.

### 6. Real-Time Inference Engine
* Serialized the top-performing model utilizing `joblib`.
* Created a lightweight production script capable of processing raw text strings dynamically and returning probability maps.

---

## 📁 Repository Structure
```text
fake-news-detection/
├── figures/                    # Auto-generated EDA and evaluation plots
├── Fake_news_detection.ipynb   # Complete, clean end-to-end pipeline notebook
├── .gitignore                  # Exclusion file tracking configurations
├── requirements.txt            # Reproducible environment dependencies
└── README.md                   # Project documentation
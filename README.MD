# AG News Topic Classification (Traditional ML vs. Deep Learning)

An end-to-end Natural Language Processing (NLP) project classifying news articles from the **AG News** dataset into four categories (**World**, **Sports**, **Business**, and **Sci/Tech**), comparing traditional feature-based machine learning against a neural network sequence model.

## Project Structure
* `ag_news_classification.ipynb` — Main Jupyter notebook containing dataset loading, preprocessing experiments, TF-IDF + ML baselines, PyTorch 1D-CNN model, and evaluation.
* `requirements.txt` — Exact Python dependencies for reproducing the environment.

## Models & Methodology
1. **Text Preprocessing Comparison:**
   * *Light Cleaning:* HTML entity decoding (`&#39;`, `&amp;`) and whitespace normalization.
   * *Heavy Cleaning:* Lowercasing, punctuation/digit stripping, English stopword removal, and WordNet lemmatization.
2. **Traditional ML Baselines (`scikit-learn`):**
   * Multinomial Naïve Bayes (TF-IDF unigrams + bigrams)
   * Logistic Regression (TF-IDF unigrams + bigrams)
3. **Neural Network (`PyTorch`):**
   * 1D Convolutional Neural Network (`TextCNN`) with learned word embeddings and parallel n-gram filters (window sizes 3, 4, and 5).

## Setup & Reproduction
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
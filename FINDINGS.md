# Findings: Traditional Machine Learning vs Neural Networks for AG News Classification

## 1. Project Objective

This project was a practical learning exercise to explore how traditional machine learning and neural networks approach Natural Language Processing (NLP).

I used the AG News dataset to classify news articles into four categories:

- World
- Sports
- Business
- Sci/Tech

The main goal was to compare model performance, understand different text representation techniques, and learn how to interpret evaluation results.

Rather than simply training models, I wanted to understand why certain approaches performed better than others.

---

## 2. Experimental Setup

**Dataset:** AG News

**Training samples:** 20,000 articles

**Testing samples:** 7,600 articles

**Models implemented:**

1. Logistic Regression
2. Multinomial Naive Bayes
3. TextCNN (PyTorch)

### Text Preprocessing

Two preprocessing approaches were implemented:

**Light Cleaning**
- Removed HTML artifacts.
- Removed unnecessary whitespace.
- Preserved most of the original text structure.

**Heavy Cleaning**
- Converted text to lowercase.
- Removed punctuation and numbers.
- Removed stopwords.
- Applied lemmatization.

### Feature Representation

**Traditional Machine Learning:**
- TF-IDF vectorization
- Unigrams and bigrams
- Heavy text cleaning

**Neural Network:**
- Light text cleaning
- Tokenization
- Vocabulary building
- Word embeddings
- 1D Convolutional Neural Network

### CNN Configuration

- Maximum vocabulary size: 15,000
- Maximum sequence length: 80 tokens
- Batch size: 64
- Embedding dimension: 100
- Number of filters: 64
- Training epochs: 5
- Optimizer: Adam
- Loss function: CrossEntropyLoss

---

## 3. Model Performance Comparison

The models were evaluated using accuracy, macro precision,
macro recall, and macro F1-score.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|-------|----------|-----------------|--------------|----------|
| Logistic Regression | 89.76% | 89.72% | 89.76% | 89.73% |
| Naive Bayes | 89.37% | 89.31% | 89.37% | 89.32% |
| TextCNN | 86.45% | 86.44% | 86.45% | 86.39% |

### Key Observation

Logistic Regression achieved the highest overall performance,
followed closely by Naive Bayes.

TextCNN achieved the lowest performance among the three models.

Logistic Regression outperformed TextCNN by 3.31 percentage points
in accuracy.

This demonstrates that a more complex neural network does not
necessarily outperform simpler traditional machine learning models.

However, these results apply to the specific experimental setup
used in this project.

---

## 4. Confusion Matrix Analysis

Confusion matrices were used to examine how each model performed
across the four news categories.

### 4.1 Sports Was the Easiest Category

All three models performed particularly well in classifying
Sports articles.

Correctly classified Sports articles:

| Model | Correct Predictions |
|-------|---------------------|
| Logistic Regression | 1,847 |
| Naive Bayes | 1,855 |
| TextCNN | 1,807 |

Naive Bayes achieved the highest Sports recall.

This suggests that Sports articles contain distinctive vocabulary
that makes them easier to identify.

Examples include:

- Football
- Tournament
- Championship
- League
- Player

### 4.2 Business and Sci/Tech Were Frequently Confused

One of the most noticeable challenges was distinguishing
Business articles from Sci/Tech articles.

Business articles incorrectly classified as Sci/Tech:

| Model | Incorrect Predictions |
|-------|-----------------------|
| Logistic Regression | 182 |
| Naive Bayes | 204 |
| TextCNN | 169 |

Sci/Tech articles incorrectly classified as Business:

| Model | Incorrect Predictions |
|-------|-----------------------|
| Logistic Regression | 138 |
| Naive Bayes | 144 |
| TextCNN | 235 |

TextCNN struggled particularly with Sci/Tech articles,
frequently predicting them as Business.

A possible explanation is that Business and Sci/Tech articles
share vocabulary related to companies, technology, innovation,
products, and financial markets.

Further examination of misclassified articles would be needed
to confirm this explanation.

### 4.3 TextCNN Struggled Most With Sci/Tech

Correct Sci/Tech predictions:

- Logistic Regression: 1,669
- Naive Bayes: 1,655
- TextCNN: 1,505

TextCNN achieved approximately 79.21% recall for Sci/Tech,
compared with 87.84% for Logistic Regression.

This indicates that Sci/Tech classification was one of the
main weaknesses of the CNN model.

### 4.4 The Best Overall Model Was Not Best in Every Category

Although Logistic Regression achieved the highest overall accuracy,
Naive Bayes performed slightly better in identifying World and
Sports articles.

Logistic Regression performed better in Business and Sci/Tech.

This demonstrates why evaluating individual categories is
important instead of relying only on overall accuracy.

---

## 5. Key Lessons Learned

### 5.1 Model Complexity Does Not Guarantee Better Performance

Before conducting this experiment, I wanted to understand
whether a neural network would perform better than traditional
machine learning models.

However, the results showed that Logistic Regression and
Naive Bayes outperformed TextCNN.

This helped me understand that model performance depends on
the dataset, feature representation, training configuration,
and the nature of the classification task.

A simpler model can sometimes be more effective than a
more complex one.

### 5.2 Text Representation Matters

Traditional machine learning models used TF-IDF features.

TF-IDF represents text using numerical weights based on
word frequency and how distinctive words are across documents.

TextCNN used word embeddings and convolutional filters to
learn patterns from neighboring words.

Both approaches successfully classified news articles,
but TF-IDF combined with traditional machine learning
performed better in this experiment.

### 5.3 Preprocessing Involves Trade-offs

The project introduced two preprocessing methods:
light cleaning and heavy cleaning.

Heavy cleaning reduces text variation by removing
stopwords, punctuation, and other elements.

Light cleaning preserves more of the original sentence
structure and contextual information.

However, because different preprocessing methods were
used for traditional ML and TextCNN, this experiment
does not isolate the effect of preprocessing alone.

A separate experiment using the same model with both
cleaning approaches would provide stronger evidence.

### 5.4 Accuracy Alone Is Not Enough

Initially, model performance was compared using
accuracy, precision, recall, and F1-score.

However, confusion matrices provided additional insights.

They revealed that:

- Sports was relatively easy to classify.
- Business and Sci/Tech were frequently confused.
- TextCNN struggled particularly with Sci/Tech articles.
- Different models performed better on different categories.

This demonstrated the importance of examining model errors
rather than relying only on overall performance scores.

### 5.5 Data Preparation Is Important

This project helped me understand the importance of:

- Stratified sampling
- Text cleaning
- Tokenization
- Vocabulary building
- Numerical encoding
- Padding
- Preventing data leakage
- Reproducibility using random seeds

I also learned why vocabulary construction and TF-IDF fitting
should use training data rather than test data.

---

## 6. Challenges and Limitations

### 6.1 Limited CNN Training

The CNN was trained for five epochs.

Additional training might improve its performance,
although more epochs could also lead to overfitting.

A validation set would help determine the appropriate
number of training epochs.

### 6.2 Limited Training Dataset

Only 20,000 training articles were selected from
the original AG News training dataset.

Using more training data could potentially improve
model performance, particularly for the neural network.

### 6.3 Embeddings Learned From Scratch

The CNN used an embedding layer whose representations
were learned during training.

Pretrained embeddings could be investigated as a
possible improvement.

### 6.4 Different Preprocessing Approaches

Traditional ML models used heavy cleaning,
while TextCNN used light cleaning.

Therefore, the comparison evaluates complete pipelines
rather than isolating differences between model architectures.

### 6.5 No Separate Validation Set

The experiment used training and testing datasets.

A separate validation set would make it easier to tune
hyperparameters and select models without repeatedly
using the test set.

---

## 7. Possible Future Improvements

Based on the findings, I would consider the following
improvements in future experiments:

1. Compare light and heavy preprocessing using the same model.

2. Introduce a validation dataset for hyperparameter tuning.

3. Experiment with additional CNN training epochs.

4. Compare randomly initialized embeddings with pretrained embeddings.

5. Experiment with other neural architectures such as LSTM.

6. Investigate individual misclassified articles.

7. Use more training data.

8. Compare model training time and computational requirements.

9. Explore transformer-based models such as BERT.

10. Investigate methods for improving Business and Sci/Tech classification.

---

## 8. Final Conclusion

This project compared traditional machine learning and neural
network approaches for AG News topic classification.

Three models were implemented:

- Logistic Regression
- Multinomial Naive Bayes
- TextCNN

Logistic Regression achieved the highest accuracy of 89.76%,
followed by Naive Bayes at 89.37%.

TextCNN achieved an accuracy of 86.45%.

The confusion matrix analysis showed that Sports articles
were classified particularly well by all three models,
while Business and Sci/Tech were more difficult to distinguish.

The experiment demonstrated that traditional machine learning
models using TF-IDF can perform competitively against more
complex neural network approaches.

My biggest takeaway from this project is that building
a successful machine learning solution involves more than
choosing a complex algorithm.

Understanding the dataset, preparing the text correctly,
selecting suitable features, evaluating performance,
and analyzing model errors are equally important.

This project strengthened my practical understanding
of NLP and helped me appreciate the importance of
experimentation when developing machine learning models.

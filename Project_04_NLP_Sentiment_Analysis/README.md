# Project 04 — NLP Sentiment Analysis

## 1. Project Overview

This project focuses on developing a **Natural Language Processing (NLP) text classification system** to automatically identify sentiment expressed in movie reviews.

Using supervised machine learning techniques, the system analyzes textual reviews and classifies them into two sentiment categories:

- **Positive**
- **Negative**

The project explores the complete NLP workflow, including exploratory data analysis, text preprocessing, feature extraction, model development, performance evaluation, and prediction on new textual data.

Two feature extraction approaches, TF-IDF and CountVectorizer, are investigated in combination with Multinomial Naive Bayes and Logistic Regression classifiers.

## 2. Problem Statement

Online platforms contain large volumes of textual reviews expressing users' opinions, experiences, and preferences. Extracting meaningful information from these reviews manually can be time-consuming and difficult, particularly when dealing with large datasets.

The problem addressed in this project is the automatic identification of sentiment polarity in textual reviews.

The objective is to develop a machine learning system that can process unstructured review text, transform it into numerical representations, and predict whether a review expresses a positive or negative opinion.

This problem is approached as a **binary supervised text classification task**.

## 3. Project Objectives

The main objectives of this project are:

1. Load, inspect, and understand a large-scale movie review dataset.
2. Perform exploratory data analysis to investigate the dataset's characteristics and sentiment distribution.
3. Develop a text preprocessing pipeline using regular expressions and NLTK.
4. Apply tokenization, stopword handling, contraction expansion, POS tagging, and lemmatization.
5. Transform textual data into numerical features using TF-IDF and CountVectorizer.
6. Implement and train Multinomial Naive Bayes and Logistic Regression classifiers.
7. Evaluate and compare model performance using appropriate classification metrics.
8. Investigate classification errors and analyze model limitations.
9. Develop a reusable `predict_sentiment()` function for classifying custom text input.
10. Save the trained model and feature extraction components for future use.

## 4. Dataset

**Dataset:** [IMDb Large Movie Review Dataset](https://huggingface.co/datasets/stanfordnlp/imdb)

**Source:** Stanford AI Lab — IMDb Large Movie Review Dataset, accessed through Hugging Face Datasets.

The dataset contains 50,000 labeled movie reviews divided into training and testing subsets.

| Dataset | Number of Reviews |
|---|---:|
| Training set | 25,000 |
| Test set | 25,000 |
| Total labeled reviews | 50,000 |

Each review contains textual content and a binary sentiment label:

- `0`: Negative sentiment
- `1`: Positive sentiment

Both training and test datasets contain 12,500 negative and 12,500 positive reviews, providing a balanced class distribution.

The dataset also includes additional unlabeled reviews, which are not used in the current supervised classification experiments.

## 5. Methodology

The project follows a structured NLP and machine learning workflow.

### Stage 1 — Project Setup

Prepare the project directory structure, Python environment, dependencies, and required libraries.

### Stage 2 — Data Collection and Inspection

Load the IMDb dataset and examine:

- Dataset dimensions and structure
- Column names and data types
- Missing and duplicate records
- Sentiment label distribution
- General characteristics of the review text

### Stage 3 — Exploratory Data Analysis (EDA)

Investigate the dataset to understand its characteristics and identify patterns in the textual data.

This stage includes:

- Sentiment distribution visualization
- Review length analysis
- Word frequency analysis
- Comparison of frequently occurring words in positive and negative reviews
- Inspection of representative reviews

### Stage 4 — Text Preprocessing

Develop a preprocessing pipeline to clean and normalize the textual data.

The implemented operations include:

- HTML tag removal
- Lowercase conversion
- Expansion of common negative contractions
- Punctuation replacement
- Stopword removal while preserving important negations
- POS tagging
- POS-aware lemmatization using WordNet

The preprocessing pipeline is designed to preserve sentiment-related information, particularly negation words such as *not*, *no*, *nor*, and *never*.

### Stage 5 — Feature Extraction

Convert textual reviews into numerical representations suitable for machine learning.

Two feature extraction techniques are investigated:

**1. TF-IDF (Term Frequency–Inverse Document Frequency)**

TF-IDF assigns numerical weights to words based on their frequency within individual documents and their distribution across the document collection.

Initial configuration:

`TfidfVectorizer(max_features=5000)`

**2. CountVectorizer**

CountVectorizer represents each document using the occurrence frequencies of words in the vocabulary.

Initial configuration:

`CountVectorizer(max_features=5000)`

For both approaches, the vectorizers are fitted using training data only. The learned vocabulary and feature transformations are subsequently applied to the test data to prevent data leakage.

### Stage 6 — Model Development

Two supervised machine learning algorithms are implemented:

**1. Multinomial Naive Bayes**

A probabilistic classification algorithm based on Bayes' theorem. It is commonly used for text classification and is particularly suited to non-negative word-count features.

**2. Logistic Regression**

A linear classification algorithm that estimates the probability of a sample belonging to a particular class.

Both classifiers are evaluated using the two feature extraction approaches to investigate how feature representation influences classification performance.

### Stage 7 — Model Evaluation

Evaluate the trained models using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification reports
- Confusion matrices

The evaluation results are compared to identify differences in model performance and classification behavior.

### Stage 8 — Custom Sentiment Prediction

Develop a reusable `predict_sentiment()` function that accepts new movie review text, applies the same preprocessing and feature extraction operations used during training, and returns a predicted sentiment.

### Stage 9 — Model Persistence

Save the fitted feature extraction component and trained classification model using Joblib.

The saved artifacts will allow the model to be loaded and used for future predictions without repeating the training process.

## 6. Project Structure

```text
Project_04_NLP_Sentiment_Analysis/
│
├── notebooks/
│   └── 01_NLP_Sentiment_Analysis.ipynb
│
├── src/
│   ├── __init__.py
│   └── preprocessing.py
│
├── models/
│   └── .gitkeep
│
└── README.md
```

### Directory and File Descriptions

| Component | Purpose |
|---|---|
| `notebooks/` | Contains the main Jupyter Notebook for data exploration, preprocessing, feature extraction, model development, and evaluation. |
| `01_NLP_Sentiment_Analysis.ipynb` | Implements and documents the complete experimental workflow. |
| `src/` | Contains reusable Python source code. |
| `src/preprocessing.py` | Stores reusable text preprocessing functions, including cleaning, contraction expansion, stopword handling, POS tagging, and lemmatization. |
| `src/__init__.py` | Initializes the `src` directory as a Python package. |
| `models/` | Stores trained classification models and fitted feature extraction components. |
| `README.md` | Documents the project, methodology, experimental findings, and execution instructions. |

The main repository-level `requirements.txt` is used for the shared Python environment.

## 7. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| NLTK | Natural language processing utilities |
| Regular Expressions (`re`) | Text cleaning and pattern matching |
| Scikit-learn | Feature extraction, machine learning, and evaluation |
| Hugging Face Datasets | Dataset loading and management |
| Joblib | Model serialization and persistence |
| Jupyter Notebook | Interactive development and documentation |

## 8. Experimental Results

Four model configurations were evaluated using the 25,000 labeled reviews in the IMDb test dataset.

The experiments investigated the performance of two classification algorithms under two different feature representation approaches.

### 8.1. Model Performance Comparison

| Classification Algorithm | Feature Representation | Accuracy | Precision | Recall | F1-score |
|---|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | TF-IDF | 47.10% | 48.09% | 72.83% | 57.93% |
| Logistic Regression | TF-IDF | 48.06% | 48.95% | 90.13% | 63.44% |
| Multinomial Naive Bayes | CountVectorizer | 83.22% | 85.44% | 80.07% | 82.67% |
| Logistic Regression | CountVectorizer | **84.52%** | 85.29% | **83.43%** | **84.35%** |

### 8.2. Preliminary Findings

The initial experiments reveal several observations:

1. Both classification algorithms achieved substantially higher performance with CountVectorizer features than with TF-IDF features.
2. Logistic Regression with CountVectorizer achieved the highest accuracy (84.52%) and F1-score (84.35%) among the four configurations.
3. The count-based models demonstrated a more balanced relationship between precision and recall.
4. The unexpectedly low performance of the TF-IDF-based models indicates that further investigation of feature extraction, preprocessing, and experimental implementation is necessary.

### 8.3. Preliminary Conclusion

Based on the current experiments, Logistic Regression with CountVectorizer is the leading model configuration.

However, this is a preliminary finding rather than a final model selection. Further investigation, validation, and testing on new reviews are required before establishing the final model.

## 9. Results Analysis and Limitations

Although the count-based models achieved promising initial results, several aspects require further investigation:

- Investigating the unexpectedly low performance of the TF-IDF-based models.
- Examining the influence of preprocessing decisions on sentiment classification.
- Analyzing false-positive and false-negative predictions.
- Evaluating the effect of feature selection and vocabulary size.
- Exploring model hyperparameters and their influence on performance.
- Ensuring consistent preprocessing between training and new review predictions.

These investigations will help establish a more reliable and reproducible classification pipeline.

## 10. Environment Setup

Run the following commands from the root directory of the main repository.

Install the dependencies recorded in the main requirements file:

```bash
python -m pip install -r requirements.txt
```

Download the required NLTK resources:

```python
import nltk

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("averaged_perceptron_tagger_eng")
```

The NLTK resources must be available in the environment where the project is executed.

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
Project_04_NLP_Sentiment_Analysis/notebooks/01_NLP_Sentiment_Analysis.ipynb
```

## 11. Running the Project

The main experimental workflow is implemented in the Jupyter Notebook.

The notebook guides the reader through:

1. Dataset loading and inspection.
2. Exploratory data analysis.
3. Text preprocessing.
4. Feature extraction using TF-IDF and CountVectorizer.
5. Model training.
6. Model evaluation and comparison.
7. Custom sentiment prediction.
8. Model saving and loading.

The dataset is loaded through the Hugging Face `datasets` library.

## 12. Reproducibility and Data Leakage Prevention

Several practices are followed to ensure reliable model evaluation:

- Training and test datasets are kept separate.
- Feature extraction models are fitted using training data only.
- The learned vocabulary and feature weights are reused when transforming test data.
- All classification models are evaluated on the same test dataset.
- Preprocessing operations are applied consistently.
- Model artifacts are saved to allow future predictions without retraining.

These practices help maintain consistency and reduce the risk of data leakage during model evaluation.

## 13. Future Improvements

Potential extensions and improvements include:

- Investigating and resolving the poor TF-IDF classification performance.
- Performing hyperparameter tuning.
- Applying cross-validation for more robust model evaluation.
- Exploring alternative feature selection techniques.
- Implementing more advanced NLP methods.
- Testing the classifier on additional review datasets.
- Exploring neural network approaches for sentiment classification.

## 14. Project Status

**Status: In Progress**

The initial data exploration, text preprocessing, feature extraction, and four model-training experiments have been completed.

The remaining work includes investigating the TF-IDF results, finalizing model selection, implementing custom sentiment prediction, saving trained model artifacts, and completing project documentation.

## 15. Author

**Fatemeh Khawari**

M.Sc. in Applied Mathematics
Sharif University of Technology

---

**Project 04 — Datheon Internship Portfolio**

Natural Language Processing | Supervised Learning | Text Classification

# Grammatical Transformation Classification with Explainability


This project implements a **sentence-pair classification** task using the lightweight **DistilBERT** model, built for classifying pairs of sentences based on their transformation. It leverages **Streamlit** to provide an interactive UI for data upload, model training, evaluation, and **LIME** (Local Interpretable Model-agnostic Explanations) for explainability. The system can predict and explain transformations in textual data.

## Key Features
- **Data Upload**: Users can upload a CSV file containing three columns:
  - **Original Sentence**
  - **Transformed Sentence**
  - **Label** (indicating the transformation class)
  
- **Model Training**: Train a **DistilBERT** model for sentence-pair classification, with customizable hyperparameters such as batch size, learning rate, and epochs.

- **Model Evaluation**: After training, evaluate the model on the test set with metrics like:
  - **Accuracy**
  - **Precision**
  - **Recall**
  - **F1 Score**
  - **Confusion Matrix**
  
- **LIME Explanation**: Use **LIME** to provide local interpretability for individual predictions, highlighting which words had the most influence on the model’s decision.

## Project Overview

This project involves several key components:
1. **Text Classification**: Using DistilBERT to classify pairs of sentences.
2. **Model Evaluation**: Metrics like accuracy and F1 score are used to evaluate the model.
3. **LIME**: An interpretable framework to explain the model’s predictions by highlighting important tokens in the sentence pairs.

### How It Works
1. **Data Preprocessing**: The dataset is split into training, validation, and test sets using **Stratified Split** to ensure class distribution remains consistent across all splits.
2. **Model Training**: We use the **DistilBERT** model from HuggingFace’s transformers library, fine-tuning it for the sentence-pair classification task.
3. **Evaluation**: The model is evaluated on the test set using **accuracy** and other metrics. A **confusion matrix** is visualized to better understand model performance.
4. **LIME Explanation**: For each prediction, LIME provides a breakdown of the key features (words) that influenced the decision.

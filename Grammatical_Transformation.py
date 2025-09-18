import os
import sys
import asyncio
import streamlit as st
import pandas as pd
import numpy as np
import torch

# DistilBERT For Text Classification

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    set_seed,
)
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Evaluation Metrics

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

# For dosiplaying Confusion Matrix

import matplotlib.pyplot as plt
import seaborn as sns

# For Explainability

from lime.lime_text import LimeTextExplainer


# For Windows Event loop Error

if sys.platform.startswith("win") and sys.version_info >= (3, 8):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Seeds for reproducibility

def seed_everything(seed=42):
    set_seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(42)

# Load CSV and check required columns: Original Sentence, Transformed Sentence, Label
        
@st.cache_data
def load_csv(path_or_buffer):
    df = pd.read_csv(path_or_buffer)
    required = ["Original Sentence", "Transformed Sentence", "Label"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not in dataset. Found {list(df.columns)}")
    return df[required].dropna().reset_index(drop=True)

# Stratified 60:20:20 Train/Validation/Test Split

def stratified_split(df, label_col="Label", seed=42):
    train_df, temp_df = train_test_split(
        df, test_size=0.4, stratify=df[label_col], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df[label_col], random_state=seed
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)

# Evaluation Metrics : Accuracy, Precision, Recall, and F1

def compute_metrics_fn(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

# Evaluation Metrics : Confusion Matrix

def plot_confusion_matrix(y_true, y_pred, labels, title="Confusion matrix"):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    st.pyplot(fig)

# Adding Model Prediction to a Probability Function for LIME

def make_predict_proba_fn(tokenizer, model, device, max_length=128):
    model.eval()
    def predict_proba(texts):
        
        s1, s2 = [], []
        for t in texts:
            if "|||" in t:
                o, tr = t.split("|||", 1)
                s1.append(o.strip())
                s2.append(tr.strip())
            else:
                s1.append(t)
                s2.append("")
        enc = tokenizer(
            s1, s2,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt"
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            outputs = model(**enc)
            probs = torch.nn.functional.softmax(outputs.logits, dim=1).cpu().numpy()
        return probs
    return predict_proba

# LIME Explanation : Green = Positive Prediction Red = Negative Prediction

def highlight_with_lime(text, expl, class_idx, num_features=10):
    word_weights = dict(expl.as_list(label=class_idx))
    tokens = text.split()
    html_parts = []
    for tok in tokens:
        w = 0.0
        for k, v in word_weights.items():
            if k.lower() in tok.lower():
                w = v
                break
        color = "transparent"
        if w > 0:
            intensity = min(1.0, abs(w) / 2.5)
            color = f"rgba(0, 180, 0, {intensity})"
        elif w < 0:
            intensity = min(1.0, abs(w) / 2.5)
            color = f"rgba(255, 0, 0, {intensity})"
        html_parts.append(f"<span style='background:{color};padding:2px;margin:1px;border-radius:3px'>{tok}</span>")
    return " ".join(html_parts)


# Streamlit UI

st.set_page_config(page_title="Grammatical Transformation Classifier", layout="wide")
st.title("Sentence Grammatical Transformation Classification")

with st.expander("Instructions", expanded=True):
    st.markdown("""
    - Provide a CSV with **3 columns**:  
      **Original Sentence**, **Transformed Sentence**, and **Label**.  
    - The model is trained as a **sentence-pair classifier** (Original + Transformed).  
    - Metrics: Accuracy, Precision, Recall, F1, Confusion Matrix.  
    - Explainability: LIME highlights important words.  
    """)

# Upload dataset

uploaded_file = st.file_uploader("Upload dataset CSV", type=["csv"])
df = None
if uploaded_file:
    try:
        df = load_csv(uploaded_file)
        st.success(f"Loaded dataset with {len(df)} rows.")
        st.dataframe(df.head())
    except Exception as e:
        st.error(f"Error: {e}")

# Sidebar: Training Hyperparameters

st.sidebar.header("Training Settings")
model_name = st.sidebar.text_input("DistilBERT model", value="distilbert-base-uncased")
max_length = st.sidebar.slider("Max token length", 32, 256, 128)
batch_size = st.sidebar.selectbox("Batch size", [8, 16, 32], 1)
epochs = st.sidebar.slider("Epochs", 1, 5, 2)
learning_rate = st.sidebar.number_input("Learning rate", value=5e-5, format="%.6f")
seed = st.sidebar.number_input("Seed", value=42)

# Training And Evaluation Buttons

do_train = st.sidebar.button("Train")
do_eval = st.sidebar.button("Evaluate on Test")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
st.sidebar.write("Device:", device)

# Session state for Running Streamlit on Loop

if "model" not in st.session_state:
    st.session_state.model = None
    st.session_state.tokenizer = None
    st.session_state.label_encoder = None
    st.session_state.trainer = None
    st.session_state.splits = None

# Prerocessing(Labeling) and Training Data

if do_train and df is not None:
    seed_everything(seed)
    train_df, val_df, test_df = stratified_split(df)
    le = LabelEncoder()
    le.fit(df["Label"])
    st.session_state.label_encoder = le

    for d in [train_df, val_df, test_df]:
        d["label_idx"] = le.transform(d["Label"])

    num_labels = len(le.classes_)
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
    model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    model.to(device)
    st.session_state.model = model
    st.session_state.tokenizer = tokenizer
    st.session_state.splits = (train_df, val_df, test_df)

    # HuggingFace Datasets
    
    hf_train = Dataset.from_pandas(train_df[["Original Sentence","Transformed Sentence","label_idx"]].rename(
        columns={"Original Sentence":"text1","Transformed Sentence":"text2","label_idx":"label"}))
    hf_val = Dataset.from_pandas(val_df[["Original Sentence","Transformed Sentence","label_idx"]].rename(
        columns={"Original Sentence":"text1","Transformed Sentence":"text2","label_idx":"label"}))
    hf_test = Dataset.from_pandas(test_df[["Original Sentence","Transformed Sentence","label_idx"]].rename(
        columns={"Original Sentence":"text1","Transformed Sentence":"text2","label_idx":"label"}))
    dataset_dict = DatasetDict({"train":hf_train,"validation":hf_val,"test":hf_test})

    def tokenize_fn(batch):
        return tokenizer(
            batch["text1"],
            batch["text2"],
            truncation=True,
            padding="max_length",
            max_length=max_length
        )

    dataset_tokenized = dataset_dict.map(tokenize_fn, batched=True)
    dataset_tokenized = dataset_tokenized.remove_columns(["text1","text2"]).with_format("torch")

    args = TrainingArguments(
        output_dir="./results",
        evaluation_strategy="epoch",   
        save_strategy="epoch",         
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        logging_steps=10,
        save_total_limit=1,
        seed=seed,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset_tokenized["train"],
        eval_dataset=dataset_tokenized["validation"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics_fn,
    )
    st.session_state.trainer = trainer

    with st.spinner("Training model"):
        trainer.train()
    st.success("Training complete")

# Evaluation

if do_eval and st.session_state.model is not None:
    model = st.session_state.model
    tokenizer = st.session_state.tokenizer
    le = st.session_state.label_encoder
    _, _, test_df = st.session_state.splits

    texts1 = test_df["Original Sentence"].tolist()
    texts2 = test_df["Transformed Sentence"].tolist()
    true = test_df["label_idx"].tolist()
    preds, probs = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts1), batch_size):
            enc = tokenizer(
                texts1[i:i+batch_size],
                texts2[i:i+batch_size],
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt"
            )
            enc = {k:v.to(device) for k,v in enc.items()}
            out = model(**enc)
            prob = torch.nn.functional.softmax(out.logits, dim=1).cpu().numpy()
            pred = np.argmax(prob, axis=1)
            probs.extend(prob.tolist())
            preds.extend(pred.tolist())

    acc = accuracy_score(true, preds)
    report = classification_report(true, preds, target_names=le.classes_, zero_division=0)
    st.subheader("Evaluation Results")
    st.write(f"Accuracy: {acc:.4f}")
    st.text(report)
    plot_confusion_matrix(true, preds, labels=list(le.classes_))

# LIME Explainability

st.header("Explainability")
if st.session_state.model is not None:
    orig = st.text_area("Original Sentence", "")
    trans = st.text_area("Transformed Sentence", "")
    if st.button("Predict & Explain"):
        if orig.strip() and trans.strip():
            tokenizer = st.session_state.tokenizer
            model = st.session_state.model
            le = st.session_state.label_encoder
            enc = tokenizer(
                [orig.strip()],
                [trans.strip()],
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt"
            )
            enc = {k:v.to(device) for k,v in enc.items()}
            with torch.no_grad():
                out = model(**enc, output_attentions=True)
                probs = torch.nn.functional.softmax(out.logits, dim=1).cpu().numpy()[0]
                pred_idx = np.argmax(probs)
                pred_label = le.inverse_transform([pred_idx])[0]
            st.markdown(f"**Prediction:** `{pred_label}`  \n**Confidence:** {probs[pred_idx]:.4f}")

            # LIME
            with st.spinner("LIME Explanation"):
                text_pair = orig + " ||| " + trans
                predict_fn = make_predict_proba_fn(tokenizer, model, device, max_length)
                explainer = LimeTextExplainer(class_names=list(le.classes_))
                exp = explainer.explain_instance(text_pair, predict_fn, num_features=10, labels=[pred_idx])
                html = highlight_with_lime(text_pair, exp, class_idx=pred_idx)
                st.markdown("**LIME Highlighted Tokens:**", unsafe_allow_html=False)
                st.markdown(html, unsafe_allow_html=True)

st.markdown("<center>---<center>", unsafe_allow_html=True)
st.markdown("<center>Dishant Vaidya</center>", unsafe_allow_html=True)
st.markdown("<center>vaidya.dishant@gmail.com</center>", unsafe_allow_html=True)
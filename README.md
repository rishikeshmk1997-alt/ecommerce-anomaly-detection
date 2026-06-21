# E-Commerce Transaction Anomaly Detection System

A machine learning-based anomaly detection system designed to identify suspicious or fraudulent e-commerce transactions by analyzing transaction patterns and flagging unusual behavior in real time. The project combines traditional anomaly detection with deep learning techniques and provides an interactive interface for testing predictions.

---

## Project Overview

Fraudulent and abnormal transactions are a major challenge in e-commerce platforms. This project focuses on detecting anomalies in transaction data using machine learning and deep learning models. It was built to explore how data-driven systems can be used to improve fraud monitoring and highlight suspicious transaction behavior efficiently.

The system uses transaction-level data, applies preprocessing and feature scaling, trains anomaly detection models, and serves predictions through a Streamlit-based interface.

---

## Objectives

- Detect anomalous or potentially fraudulent e-commerce transactions
- Compare different anomaly detection approaches for transaction monitoring
- Build an end-to-end ML workflow from preprocessing to deployment
- Provide an interactive interface for testing and visualizing predictions

---

## Dataset

This project is based on the **Kaggle Credit Card Fraud Detection dataset**, which contains transaction records labeled as normal or fraudulent. The dataset is highly imbalanced, making it suitable for anomaly detection tasks.

### Dataset Characteristics
- Contains over **284,000 transactions**
- Includes anonymized numerical features
- Contains **Time** and **Amount** features
- Includes a **Class** label indicating normal or fraudulent transactions

> **Note:** The dataset is not included in this repository due to file size limitations.

---

## Tech Stack

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **TensorFlow / Keras**
- **Streamlit**
- **FastAPI**

---

## Project Workflow

### 1. Data Preprocessing
- Loaded and cleaned transaction data
- Performed feature scaling for important fields such as **Time** and **Amount**
- Prepared the dataset for anomaly detection model training
- Handled the imbalanced nature of fraud data appropriately for experimentation

### 2. Model Development
The project explores multiple anomaly detection approaches:

- **Isolation Forest**  
  Used as a classical unsupervised anomaly detection model to identify unusual transaction patterns.

- **LSTM Autoencoder**  
  Used as a deep learning-based approach to learn normal transaction behavior and detect anomalies based on reconstruction error.

### 3. Backend and Frontend Integration
- **FastAPI** was used for model/backend integration
- **Streamlit** was used to build an interactive frontend for testing predictions and displaying outputs

---

## Key Features

- End-to-end anomaly detection pipeline
- Preprocessing and feature engineering for transaction data
- Multiple anomaly detection models for experimentation
- Saved trained model support
- Interactive prediction/testing interface using Streamlit
- Real-world fraud detection use case

---

## Repository Structure

```bash
ecommerce-anomaly-detection/
│── app/                  # Application/backend related code
│── saved_models/         # Trained model files
│── streamlit_app.py      # Streamlit frontend application
│── requirements.txt      # Project dependencies
│── README.md             # Project documentation
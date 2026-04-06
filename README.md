# Azure Machine Learning: Adult Income Classification Pipeline

This repository contains the end-to-end Machine Learning pipeline for classifying adult income, developed in the **Azure AI Studio** environment
## 📋 Project Overview
The project implements a full ML lifecycle, from data ingestion to a managed online endpoint for real-time predictions.

### 🛠 Infrastructure & Setup
* **Workspace**: `myweek_adult`
* **Resource Group**: `deakinuni`.
* **Compute Cluster**: `week04-compute` using `Standard_DS3_v2` instances.
* **Region**: `australiasoutheast`.

## ⚙️ Pipeline Components

### 1. Data Preparation (`data_prep.py`)
* **Function**: Cleans data, performs one-hot encoding, and splits the dataset.
* **Split Ratio**: 75% Training / 25% Testing.
* **Inputs**: `adult.csv` registered as `Adult_data` (Version 1).

### 2. Model Training (`train.py`)
* **Algorithm**: `RandomForestClassifier`.
* **Optimization**: `GridSearchCV` for hyperparameter tuning
* **Tracking**: Integrated with **MLFlow** for logging metrics and registering the model

### 3. Environment
* **Name**: `aml-scikit-learn`
* **Base Image**: `mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest`
* **Key Packages**: `scikit-learn=0.24.2`, `pandas>=1.1,<1.2`, `mlflow=2.4.1`, and `azureml-mlflow

## 🚀 Deployment & Testing
* **Online Endpoint**: `adult-endpoint-week04`
* **Deployment Name**: `adult-deployment`
* **Traffic Allocation**: 100% of live traffic is routed to the `adult-deployment`
* **Test Results**: The endpoint was successfully invoked using `sample-request.json`, returning predictions `[0, 0, 0]` for the tested samples.

---
*Created by ODL User 1641167 on April 7, 2025*[cite: 200, 202].

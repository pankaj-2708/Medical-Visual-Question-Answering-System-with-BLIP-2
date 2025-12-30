# Medical Visual Question Answering System with BLIP-2

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

An end-to-end **Vision Question Answering (VQA)** system built by fine-tuning **BLIP-2** on the **VQA 2019 dataset**, deployed using a scalable backend and interactive frontend.

This project demonstrates **model fine-tuning, API serving, cloud storage integration, containerization, and MLOps practices**.

---

## Features

- Fine-tuned **BLIP-2** for Visual Question Answering
- Trained on **VQA 2019 dataset**
- Hugging Face Transformers for training & inference
- **FastAPI** backend for model serving
- **Streamlit** frontend for user interaction
- Image storage using **AWS S3**
- Separate **Docker containers** for frontend and backend
- **DVC pipeline** for dataset and experiment versioning
- Modular, production-ready project structure

---

## Tech Stack

### Machine Learning
- BLIP-2 (Bootstrapped Language Image Pretraining)
- Hugging Face Transformers & Datasets
- PyTorch

### Backend
- FastAPI
- AWS S3
- Uvicorn

### Frontend
- Streamlit

### MLOps & Deployment
- Docker
- DVC (Data Version Control)
- Git & GitHub

---
##  Project Structure
``` bash
├── README.md
├── docs
├── models
├── notebooks
    └── preprocessing.ipynb
    └── blip-2.ipynb
├── params.yaml
├── Webapp
    ├── Frontend
    │   ├── requirements.txt
    │   ├── Dockerfile
    │   └── main.py
    └── Backend
    │   ├── requirements.txt
    │   ├── Dockerfile
    │   └── main.py
├── requirements.txt
├── src
    ├── requirements.txt
    ├── 0_preprocess.py
    └── 1_model.py
├── dvc.yaml
└── .gitignore

```
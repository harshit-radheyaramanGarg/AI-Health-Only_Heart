# 🏥 AI Health Platform  
### Explainable Multi-Disease Prediction System

Developed by **Harshit**

---

## 📌 Project Overview

AI Health Platform is an intelligent healthcare assistant designed to support early disease detection using **Machine Learning, Deep Learning, and Explainable AI**.

This platform focuses on two critical healthcare problems:

- ❤️ **Heart Disease Risk Prediction**
- 🧠 **Brain Tumor Detection from MRI Scans**

Unlike traditional black-box models, this system provides **interpretable predictions**, confidence scores, and personalized health recommendations.

---

# 🚀 Features

## ❤️ Heart Disease Prediction

The heart disease module predicts a patient's **10-year cardiovascular risk** using clinical parameters.

### Input Features:

- Age
- Sex
- Current Smoker
- Cigarettes Per Day
- Blood Pressure Medication
- Stroke History
- Hypertension
- Diabetes
- Total Cholesterol
- Systolic BP
- Diastolic BP
- BMI
- Heart Rate
- Glucose

### Model Used:

- Random Forest Classifier
- Trained on **Framingham Heart Study Dataset**

### Outputs:

- Disease Risk Prediction
- Confidence Score
- Feature Importance
- Personalized Health Recommendations
- Diet Suggestions

---

## 🧠 Brain Tumor Detection

The brain tumor module classifies MRI scans into 4 categories:

- Glioma
- Meningioma
- Pituitary Tumor
- No Tumor

### Model Used:

- MobileNetV2 (Transfer Learning)

### Outputs:

- Tumor Classification
- Confidence Score
- MRI-based Recommendations

---

# 🧠 Explainable AI

This platform integrates Explainable AI techniques using:

- SHAP (SHapley Additive Explanations)

This helps understand:

- Which features contributed most to prediction
- Why the model made a specific decision

---

# 🛠️ Tech Stack

## Frontend

- HTML
- CSS
- JavaScript

## Backend

- Flask

## Machine Learning

- Scikit-learn
- Random Forest

## Deep Learning

- TensorFlow / TensorFlow Lite
- MobileNetV2

## Explainability

- SHAP

---

# 📂 Project Structure

```bash
AI-Health-Platform/
│
├── app.py
├── requirements.txt
├── README.md
│
├── templates/
│   ├── index.html
│   ├── heart.html
│   ├── brain.html
│
├── static/
│   ├── style.css
│   ├── script.js
│
├── diseaseheart_modelv1.pkl
├── brain_tumor_model.tflite

---


# Live Demo: 


Link - https://ai-health-only-heart.vercel.app/
# 🩺 COVID-19 Detection Using Chest X-Ray Images

## 📌 About the Project

This project is a deep learning-based application developed to classify chest X-ray images into three categories: **COVID-19, MERS, and SARS**.

The main idea behind this project is to explore how deep learning and computer vision can be used to analyze medical images and identify patterns associated with different respiratory diseases.

I built this project using a **Convolutional Neural Network (CNN)** with TensorFlow and Keras. To make the project more user-friendly, I also developed a web application using Flask where users can upload a chest X-ray image and receive a prediction from the trained model.

> ⚠️ This project is created for educational purposes only and should not be used as a replacement for professional medical diagnosis.

---

## ✨ What This Project Can Do

- Upload a chest X-ray image through a web interface
- Analyze the image using a trained deep learning model
- Classify the image as:
  - COVID-19
  - MERS
  - SARS
- Display the predicted class
- Show the model's confidence score
- Display the uploaded X-ray image along with the prediction

---

## 🧠 How It Works

The complete workflow of the project is:

```text
Chest X-Ray Image
        ↓
Image Preprocessing
        ↓
Resize to 224 × 224
        ↓
CNN Model
        ↓
Prediction
        ↓
COVID-19 / MERS / SARS

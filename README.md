# Student Depression & Lifestyle Analysis 🧠

A data science project exploring the relationships between academic pressure, lifestyle habits, and mental health. Developed by **Louey Barbirou**.

## 📊 Project Overview
This project analyzes a dataset of 100,000 students to uncover insights into how factors like **Sleep Duration**, **GPA**, **Study Hours**, and **Physical Activity** correlate with depression. It includes an interactive dashboard and a predictive machine learning model.

## 🚀 Key Features
- **Interactive Dashboard**: A personalized dashboard (`student_depression_report.html`) built with Plotly.js and Tailwind CSS.
- **Machine Learning**: A Logistic Regression model predicting depression status.
- **Simulator**: A real-time prediction tool integrated into the dashboard.
- **Automated Reporting**: A Python script to regenerate the analysis with new data.

## 🛠️ Tech Stack
- **Language**: Python 3.x
- **Core Libraries**: Pandas, Scikit-learn, Plotly.
- **Frontend**: HTML5, Tailwind CSS.

## 📁 Project Structure
- `student_depression_report.html`: The interactive report.
- `generate_report.py`: Script to generate the report.
- `train_model.py`: Script to train the predictive model.
- `predict_depression.py`: CLI-based prediction tool.
- `app.py`: Interactive Streamlit dashboard (`streamlit run app.py`).
- `student_depression_analysis.ipynb`: Data exploration notebook.

## 📦 Dataset
The dataset (`student_lifestyle_100k.csv`) is **not committed** (see `.gitignore`).
Download it from Kaggle and place it at the project root before training or running
the apps. The training/prediction scripts and the Streamlit app all read this file.

## 📈 How to Use
1. **Install deps**: `pip install -r requirements.txt`
2. **Train**: Run `python train_model.py` (produces `depression_model.joblib`, `encoders.joblib`, `feature_names.joblib`).
3. **Predict (CLI)**: Run `python predict_depression.py` for a CLI demo.
4. **Dashboard**: Run `streamlit run app.py` for the interactive dashboard.
5. **View Report**: Open `student_depression_report.html` in any browser.

---
*Developed by Louey Barbirou (LB)*

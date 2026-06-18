import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Set page config
st.set_page_config(
    page_title="Student Depression Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { background-color: #ffffff; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
    h1, h2, h3 { color: #1e3d59; font-family: 'Inter', sans-serif; }
    </style>
    """, unsafe_allow_html=True)

st.title("🧠 Student Depression & Lifestyle Analytics")

# Load Data
@st.cache_data
def load_data():
    file_path = 'student_lifestyle_100k.csv'
    # Using parameters from user's code
    df = pd.read_csv(file_path, encoding='ascii')
    return df

try:
    df = load_data()
    
    # Sidebar
    st.sidebar.header("📊 Dataset Overview")
    st.sidebar.write(f"**Total Records:** {df.shape[0]:,}")
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Avg Age", f"{df['Age'].mean():.1f}")
    with col2: st.metric("Depression Rate", f"{(df['Depression'].sum()/len(df))*100:.1f}%")
    gpa_col = 'GPA' if 'GPA' in df.columns else 'CGPA'
    with col3: st.metric("Avg GPA", f"{df[gpa_col].mean():.2f}")
    with col4: st.metric("Avg Sleep", f"{df['Sleep_Duration'].mean():.1f} hrs")

    st.divider()

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Demographics", "Lifestyle", "Patterns", "Predictive Model 🤖"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.pie(df, names='Gender', title='Gender Distribution'), use_container_width=True)
        with c2:
            st.plotly_chart(px.histogram(df, x='Age', title='Age Distribution'), use_container_width=True)
        dept_counts = df['Department'].value_counts().reset_index()
        dept_counts.columns = ['Department', 'Count']
        st.plotly_chart(px.bar(dept_counts, x='Department', y='Count', title='By Department'), use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.scatter(df.sample(min(2000, len(df))), x='Sleep_Duration', y=gpa_col, color='Depression', title='Sleep vs Academic Performance'), use_container_width=True)
        with c2:
            st.plotly_chart(px.box(df, x='Depression', y='Study_Hours', title='Study Hours vs Depression'), use_container_width=True)

    with tab3:
        corr = df.select_dtypes(include=[np.number]).corr()
        st.plotly_chart(px.imshow(corr, text_auto=True, title="Feature Correlation Heatmap", color_continuous_scale='RdBu_r'), use_container_width=True)

    with tab4:
        st.header("Predictive Analysis (Logistic Regression)")
        st.write("Based on your code, we've implemented a Logistic Regression model to predict Depression status.")
        
        # Simple Modeling logic
        if st.button("Train & Evaluate Model"):
            with st.spinner("Training model..."):
                # Prepare data
                model_df = df.copy().dropna()
                le = LabelEncoder()
                for col in model_df.select_dtypes(include=['object']).columns:
                    model_df[col] = le.fit_transform(model_df[col])
                
                X = model_df.drop(['Depression', 'Student_ID'] if 'Student_ID' in model_df.columns else ['Depression'], axis=1)
                y = model_df['Depression']
                
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                
                model = LogisticRegression(max_iter=1000)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                acc = accuracy_score(y_test, y_pred)
                
                st.success(f"Model trained! Accuracy: **{acc:.2%}**")
                st.text("Classification Report:")
                st.code(classification_report(y_test, y_pred))
                
                # Feature Importance
                importance = pd.DataFrame({'Feature': X.columns, 'Importance': abs(model.coef_[0])}).sort_values(by='Importance', ascending=False)
                st.plotly_chart(px.bar(importance, x='Importance', y='Feature', orientation='h', title='Feature Importance (Impact on Depression)'), use_container_width=True)

    st.caption("Developed for Student Depression Analysis Project | Data source: Kaggle")

except Exception as e:
    st.error(f"Error: {e}")

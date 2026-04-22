import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import hstack, csr_matrix

# Load Models
model = joblib.load('saved_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')
label_encoder = joblib.load('label_encoder.pkl')
accuracy = joblib.load('accuracy.pkl')
f1 = joblib.load('f1.pkl')
conf_matrix = joblib.load('confusion_matrix.pkl')
class_report = joblib.load('classification_report.pkl')

# Title
st.title('Career Path Recommendation System')
st.write('Predict the best career based on student profile')

# User Inputs
education = st.selectbox(
    'Education Level',
    ['Matric', 'Intermediate', 'Bachelor\'s', 'Master\'s']
)

specialization = st.text_input('Specialization')
skills = st.text_area('Skills (comma separated)')
certifications = st.text_input('Certifications')

cgpa = st.slider('CGPA / Percentage', 0, 100, 70)

# Predict Button
if st.button('Predict Career'):

    combined_text = (
        education + ' ' +
        specialization + ' ' +
        skills + ' ' +
        certifications
    )

    text_vector = vectorizer.transform([combined_text])
    numeric_vector = csr_matrix([[cgpa]])

    final_input = hstack([text_vector, numeric_vector])

    prediction = model.predict(final_input)
    predicted_career = label_encoder.inverse_transform(prediction)

    st.success(f'Recommended Career: {predicted_career[0]}')

    st.subheader('Model Performance')
    st.write(f'Accuracy: {accuracy:.2f}')
    st.write(f'F1 Score: {f1:.2f}')

    st.subheader('Classification Report')
    st.text(class_report)

    st.subheader('Confusion Matrix')

    fig, ax = plt.subplots(figsize=(10,8))
    sns.heatmap(conf_matrix, cmap='Blues', ax=ax)
    st.pyplot(fig)

    st.subheader('Performance Graph')

    fig2, ax2 = plt.subplots()

    metrics = ['Accuracy', 'F1 Score']
    values = [accuracy, f1]

    ax2.bar(metrics, values)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel('Score')

    st.pyplot(fig2)
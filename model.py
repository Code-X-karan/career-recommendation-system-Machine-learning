import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.sparse import hstack

# Load Dataset
file_path = 'dataset.xlsx'
df = pd.read_excel(file_path)

# Fill Missing Values
df['Certifications'] = df['Certifications'].fillna('None')

# Combine text columns
text_data = (
    df['Education Level'].astype(str) + ' ' +
    df['Specialization'].astype(str) + ' ' +
    df['Skills'].astype(str) + ' ' +
    df['Certifications'].astype(str)
)

# Target Column
X_text = text_data
X_numeric = df[['CGPA/Percentage']]
y = df['Recommended Career']

# Encode Target
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=3000)
X_text_vectorized = vectorizer.fit_transform(X_text)

# Combine Features
from scipy.sparse import csr_matrix
X_numeric_sparse = csr_matrix(X_numeric.values)
X_final = hstack([X_text_vectorized, X_numeric_sparse])

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X_final,
    y_encoded,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    random_state=42
)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)

# Save Files
joblib.dump(model, 'saved_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
joblib.dump(label_encoder, 'label_encoder.pkl')

# Save Metrics
joblib.dump(accuracy, 'accuracy.pkl')
joblib.dump(f1, 'f1.pkl')
joblib.dump(conf_matrix, 'confusion_matrix.pkl')
joblib.dump(class_report, 'classification_report.pkl')

print('Model Training Completed')
print('Accuracy:', accuracy)
print('F1 Score:', f1)
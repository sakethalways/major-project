import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load second dataset
data2 = pd.read_csv('teen_e_safety_dataset.csv')

# Prepare features and target
X2 = data2[['Login_Attempts', 'Education_Content_Usage', 'Website_Visits']].copy()
le_device = LabelEncoder()
le_geo = LabelEncoder()
X2['Device_Type'] = le_device.fit_transform(data2['Device_Type'])
X2['Geolocation'] = le_geo.fit_transform(data2['Geolocation'])

y2_social_media = data2['Social_Media_Usage']

# Handle missing values
X2 = X2.apply(pd.to_numeric, errors='coerce', downcast='integer')
X2 = X2.fillna(X2.median())

# Drop zero variance columns if any
variances = X2.var()
invalid_variance_cols = variances[(variances == 0) | (variances.isna())].index
if not invalid_variance_cols.empty:
    X2 = X2.drop(columns=invalid_variance_cols)

# Split data
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2_social_media, test_size=0.2, random_state=42)

# Load scaler and model
scaler2 = joblib.load('scaler2.joblib')
social_media_model = joblib.load('social_media_model.joblib')

# Scale test data
X2_test_scaled = scaler2.transform(X2_test)

# Predict
y2_pred = social_media_model.predict(X2_test_scaled)

# Generate confusion matrix and classification report
print("Confusion Matrix for Social Media Usage (Second Dataset):")
cm_social_media = confusion_matrix(y2_test, y2_pred)
print(cm_social_media)

print("\nClassification Report for Social Media Usage (Second Dataset):")
print(classification_report(y2_test, y2_pred))

# Plot confusion matrix for social media usage
plt.figure(figsize=(8,6))
sns.heatmap(cm_social_media, annot=True, fmt='d', cmap='Purples')
plt.title('Confusion Matrix - Social Media Usage (Second Dataset)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix_social_media.png')
plt.close()

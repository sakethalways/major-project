import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load third dataset
data3 = pd.read_csv('Global_Cybersecurity_Threats_2015-2024.csv')

# Prepare features and target
X3 = data3[['Country', 'Year', 'Attack Type', 'Target Industry']].copy()
y3_attack_source = data3['Attack Source']

# Encode categorical features
le_country = LabelEncoder()
le_attack_type = LabelEncoder()
le_industry = LabelEncoder()

X3['Country'] = le_country.fit_transform(X3['Country'])
X3['Attack Type'] = le_attack_type.fit_transform(X3['Attack Type'])
X3['Target Industry'] = le_industry.fit_transform(X3['Target Industry'])

# Encode target variable
le_attack_source = LabelEncoder()
y3_encoded = le_attack_source.fit_transform(y3_attack_source)

# Split data
X3_train, X3_test, y3_train, y3_test = train_test_split(
    X3, y3_encoded, test_size=0.2, random_state=42)

# Load scaler and model
scaler3 = joblib.load('scaler3.joblib')
attack_source_model = joblib.load('attack_source_model.joblib')

# Scale test data
X3_test_scaled = scaler3.transform(X3_test)

# Predict
y3_pred = attack_source_model.predict(X3_test_scaled)

# Generate confusion matrix and classification report
print("Confusion Matrix for Attack Source (Third Dataset):")
cm_attack_source = confusion_matrix(y3_test, y3_pred)
print(cm_attack_source)

print("\nClassification Report for Attack Source (Third Dataset):")
print(classification_report(y3_test, y3_pred, target_names=le_attack_source.classes_))

# Plot confusion matrix for attack source
plt.figure(figsize=(8,6))
sns.heatmap(cm_attack_source, annot=True, fmt='d', cmap='Oranges')
plt.title('Confusion Matrix - Attack Source (Third Dataset)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix_attack_source.png')
plt.close()

# Load scaler and model
scaler3 = joblib.load('scaler3.joblib')
attack_source_model = joblib.load('attack_source_model.joblib')

# Scale test data
X3_test_scaled = scaler3.transform(X3_test)

# Predict
y3_pred = attack_source_model.predict(X3_test_scaled)

# Generate confusion matrix and classification report
print("Confusion Matrix for Attack Source (Third Dataset):")
print(confusion_matrix(y3_test, y3_pred))

print("\nClassification Report for Attack Source (Third Dataset):")
print(classification_report(y3_test, y3_pred, target_names=le_attack_source.classes_))

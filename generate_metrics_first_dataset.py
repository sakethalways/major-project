import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load first dataset
data1 = pd.read_csv('test.csv')

# Prepare features and targets
X1 = data1[['Age', 'Daily_Usage_Time (minutes)', 'Messages_Sent_Per_Day']].copy()
le_gender = LabelEncoder()
X1['Gender'] = le_gender.fit_transform(data1['Gender'].str.lower())

y1_emotion = data1['Dominant_Emotion']
y1_platform = data1['Platform']

# Drop rows with missing values
X1 = X1.apply(pd.to_numeric, errors='coerce')
X1 = X1.dropna()

# Align targets with X1 after dropping NaNs
y1_emotion = y1_emotion[X1.index]
y1_platform = y1_platform[X1.index]

# Split data
X1_train, X1_test, y1_emotion_train, y1_emotion_test, y1_platform_train, y1_platform_test = train_test_split(
    X1, y1_emotion, y1_platform, test_size=0.2, random_state=42)

# Load scaler and models
scaler1 = joblib.load('scaler1.joblib')
emotion_model = joblib.load('emotion_model.joblib')
platform_model = joblib.load('platform_model.joblib')

# Scale test data
X1_test_scaled = scaler1.transform(X1_test)

# Predict for emotion
y1_emotion_pred = emotion_model.predict(X1_test_scaled)

# Predict for platform
y1_platform_pred = platform_model.predict(X1_test_scaled)

# Generate confusion matrix and classification report for emotion
print("Confusion Matrix for Dominant Emotion (First Dataset):")
cm_emotion = confusion_matrix(y1_emotion_test, y1_emotion_pred)
print(cm_emotion)

print("\nClassification Report for Dominant Emotion (First Dataset):")
print(classification_report(y1_emotion_test, y1_emotion_pred))

# Plot confusion matrix for emotion
plt.figure(figsize=(8,6))
emotion_labels = sorted(y1_emotion_test.unique())
sns.heatmap(cm_emotion, annot=True, fmt='d', cmap='Blues', 
            xticklabels=emotion_labels, yticklabels=emotion_labels,
            annot_kws={"size": 14, "color": "black"})
plt.title('Confusion Matrix - Dominant Emotion (First Dataset)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix_emotion.png')
plt.close()

# Generate confusion matrix and classification report for platform
print("Confusion Matrix for Platform (First Dataset):")
cm_platform = confusion_matrix(y1_platform_test, y1_platform_pred)
print(cm_platform)

print("\nClassification Report for Platform (First Dataset):")
print(classification_report(y1_platform_test, y1_platform_pred))

# Plot confusion matrix for platform
plt.figure(figsize=(8,6))
platform_labels = sorted(y1_platform_test.unique())
sns.heatmap(cm_platform, annot=True, fmt='d', cmap='Greens', 
            xticklabels=platform_labels, yticklabels=platform_labels,
            annot_kws={"size": 14, "color": "black"})
plt.title('Confusion Matrix - Platform (First Dataset)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix_platform.png')
plt.close()

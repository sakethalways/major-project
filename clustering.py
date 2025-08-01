from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder

def perform_clustering(data, dataset_type='first'):
    if dataset_type == 'first':
        X = data[['Age', 'Daily_Usage_Time (minutes)', 'Messages_Sent_Per_Day']]
        data['Gender'] = data['Gender'].map({'Male': 0, 'Female': 1})
        X['Gender'] = data['Gender']
    else:  # Second dataset
        X = data[['Login_Attempts', 'Education_Content_Usage', 'Website_Visits']].copy()
        le_device = LabelEncoder()
        le_geo = LabelEncoder()
        X['Device_Type'] = le_device.fit_transform(data['Device_Type'])
        X['Geolocation'] = le_geo.fit_transform(data['Geolocation'])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=3, random_state=42)
    data['Cluster'] = kmeans.fit_predict(X_scaled)
    return data, kmeans, scaler
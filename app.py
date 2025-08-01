from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import plotly.graph_objs as go
import plotly.io as pio
from clustering import perform_clustering
from risk_score import calculate_risk_score, generate_suggestions
import joblib
import os
import google.generativeai as genai
import requests 
from flask import session

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', os.urandom(24))


GEMINI_API_KEY = "AIzaSyDL8x-DrPVjKzzG35w9Ngdmvm2wPrm7XCQ"

def convert_to_serializable(obj):
    """Convert numpy/pandas types to native Python types."""
    if isinstance(obj, (np.int_, np.intc, np.intp, np.int8, np.int16, np.int32, 
                       np.int64, np.uint8, np.uint16, np.uint32, np.uint64)):
        return int(obj)
    elif isinstance(obj, (np.float16, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    elif isinstance(obj, (pd.Series, pd.DataFrame)):
        return obj.to_dict()
    elif isinstance(obj, (np.bool_)):
        return bool(obj)
    elif isinstance(obj, (pd.Timestamp)):
        return obj.isoformat()
    return obj

# Load all datasets
def load_data():
    try:
        data1 = pd.read_csv('test.csv')  # First dataset
        data2 = pd.read_csv('teen_e_safety_dataset.csv')  # Second dataset
        data3 = pd.read_csv('Global_Cybersecurity_Threats_2015-2024.csv')  # Third dataset
        print("First dataset shape:", data1.shape)
        print("Second dataset shape:", data2.shape)
        print("Third dataset shape:", data3.shape)
        return data1, data2, data3
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None, None

data1, data2, data3 = load_data()

# Process first dataset (as before)
if data1 is not None:
    X1 = data1[['Age', 'Daily_Usage_Time (minutes)', 'Messages_Sent_Per_Day']].copy()
    y1_emotion = data1['Dominant_Emotion']
    y1_platform = data1['Platform']

    le_gender1 = LabelEncoder()
    gender_encoded1 = le_gender1.fit_transform(data1['Gender'].str.lower())
    X1['Gender'] = gender_encoded1

    X1 = X1.apply(pd.to_numeric, errors='coerce')
    print("First dataset X1 shape before dropna:", X1.shape)
    X1 = X1.dropna()
    print("First dataset X1 shape after dropna:", X1.shape)

    if X1.empty:
        print("First dataset is empty after preprocessing. Cannot proceed with training.")
    else:
        y1_emotion = y1_emotion[X1.index]
        y1_platform = y1_platform[X1.index]
        data1 = data1.loc[X1.index]

        X1_train, X1_test, y1_emotion_train, y1_emotion_test, y1_platform_train, y1_platform_test = train_test_split(
            X1, y1_emotion, y1_platform, test_size=0.2, random_state=42)

        scaler1 = StandardScaler()
        X1_train_scaled = scaler1.fit_transform(X1_train)
        X1_test_scaled = scaler1.transform(X1_test)

        emotion_model = RandomForestClassifier(n_estimators=100, random_state=42)
        emotion_model.fit(X1_train_scaled, y1_emotion_train)

        platform_model = RandomForestClassifier(n_estimators=100, random_state=42)
        platform_model.fit(X1_train_scaled, y1_platform_train)

        kmeans1 = KMeans(n_clusters=3, random_state=42)
        data1['Cluster'] = kmeans1.fit_predict(scaler1.transform(X1))

        joblib.dump(emotion_model, 'emotion_model.joblib')
        joblib.dump(platform_model, 'platform_model.joblib')
        joblib.dump(scaler1, 'scaler1.joblib')
        joblib.dump(kmeans1, 'kmeans1_model.joblib')
        joblib.dump(le_gender1, 'label_encoder_gender1.joblib')

else:
    print("Failed to load first dataset. Models not trained.")

# Process second dataset
if data2 is not None:
    X2 = data2[['Login_Attempts', 'Education_Content_Usage', 'Website_Visits']].copy()
    le_device = LabelEncoder()
    le_geo = LabelEncoder()
    X2['Device_Type'] = le_device.fit_transform(data2['Device_Type'])
    X2['Geolocation'] = le_geo.fit_transform(data2['Geolocation'])

    y2_social_media = data2['Social_Media_Usage']
    y2_password = data2['Password_Strength']
    y2_hours = data2['Hours_Online']
    y2_ad_clicks = data2['Ad_Clicks']
    y2_e_safety = data2['E_Safety_Awareness_Score']
    y2_cybersecurity = data2['Cybersecurity_Behavior_Category']

    print("Education_Content_Usage unique values:", data2['Education_Content_Usage'].unique())
    print("Education_Content_Usage dtype:", data2['Education_Content_Usage'].dtype)

    X2 = X2.apply(pd.to_numeric, errors='coerce', downcast='integer')
    print("Second dataset X2 shape before dropna:", X2.shape)
    X2 = X2.fillna(X2.median())
    print("Second dataset X2 shape after filling NaNs:", X2.shape)

    variances = X2.var()
    print("Variances of features in X2:\n", variances)
    invalid_variance_cols = variances[(variances == 0) | (variances.isna())].index
    if not invalid_variance_cols.empty:
        print(f"Features with zero or NaN variance: {invalid_variance_cols}")
        X2 = X2.drop(columns=invalid_variance_cols)
        print(f"X2 shape after dropping invalid variance columns: {X2.shape}")

    if X2.empty:
        print("Second dataset is empty after preprocessing. Cannot proceed with training.")
    else:
        y2_social_media = y2_social_media[X2.index]
        y2_password = y2_password[X2.index]
        y2_hours = y2_hours[X2.index]
        y2_ad_clicks = y2_ad_clicks[X2.index]
        y2_e_safety = y2_e_safety[X2.index]
        y2_cybersecurity = y2_cybersecurity[X2.index]
        data2 = data2.loc[X2.index]

        X2_train, X2_test, y2_social_media_train, y2_social_media_test, y2_password_train, y2_password_test, \
        y2_hours_train, y2_hours_test, y2_ad_clicks_train, y2_ad_clicks_test, y2_e_safety_train, y2_e_safety_test, \
        y2_cybersecurity_train, y2_cybersecurity_test = train_test_split(
            X2, y2_social_media, y2_password, y2_hours, y2_ad_clicks, y2_e_safety, y2_cybersecurity, test_size=0.2, random_state=42)

        scaler2 = StandardScaler()
        X2_train_scaled = scaler2.fit_transform(X2_train)
        X2_test_scaled = scaler2.transform(X2_test)

        social_media_model = RandomForestClassifier(n_estimators=100, random_state=42)
        social_media_model.fit(X2_train_scaled, y2_social_media_train)

        password_model = RandomForestClassifier(n_estimators=100, random_state=42)
        password_model.fit(X2_train_scaled, y2_password_train)

        hours_model = RandomForestClassifier(n_estimators=100, random_state=42)
        hours_model.fit(X2_train_scaled, y2_hours_train)

        ad_clicks_model = RandomForestClassifier(n_estimators=100, random_state=42)
        ad_clicks_model.fit(X2_train_scaled, y2_ad_clicks_train)

        e_safety_model = RandomForestClassifier(n_estimators=100, random_state=42)
        e_safety_model.fit(X2_train_scaled, y2_e_safety_train)

        cybersecurity_model = RandomForestClassifier(n_estimators=100, random_state=42)
        cybersecurity_model.fit(X2_train_scaled, y2_cybersecurity_train)

        kmeans2 = KMeans(n_clusters=3, random_state=42)
        data2['Cluster'] = kmeans2.fit_predict(scaler2.transform(X2))

        joblib.dump(social_media_model, 'social_media_model.joblib')
        joblib.dump(password_model, 'password_model.joblib')
        joblib.dump(hours_model, 'hours_model.joblib')
        joblib.dump(ad_clicks_model, 'ad_clicks_model.joblib')
        joblib.dump(e_safety_model, 'e_safety_model.joblib')
        joblib.dump(cybersecurity_model, 'cybersecurity_model.joblib')
        joblib.dump(scaler2, 'scaler2.joblib')
        joblib.dump(kmeans2, 'kmeans2_model.joblib')
        joblib.dump(le_device, 'label_encoder_device.joblib')
        joblib.dump(le_geo, 'label_encoder_geo.joblib')

else:
    print("Failed to load second dataset. Models not trained.")

# Process third dataset (Global_Cybersecurity_Threats_2015-2024)
if data3 is not None:
    # Features and targets
    X3 = data3[['Country', 'Year', 'Attack Type', 'Target Industry']].copy()
    y3_attack_source = data3['Attack Source']
    y3_vulnerability = data3['Security Vulnerability Type']
    y3_defense = data3['Defense Mechanism Used']
    y3_resolution_time = data3['Incident Resolution Time (in Hours)']
    y3_affected_users = data3['Number of Affected Users']

    # Encode categorical features
    le_country = LabelEncoder()
    le_attack_type = LabelEncoder()
    le_industry = LabelEncoder()
    X3['Country'] = le_country.fit_transform(X3['Country'])
    X3['Attack Type'] = le_attack_type.fit_transform(X3['Attack Type'])
    X3['Target Industry'] = le_industry.fit_transform(X3['Target Industry'])

    # Encode target categorical variables
    le_attack_source = LabelEncoder()
    le_vulnerability = LabelEncoder()
    le_defense = LabelEncoder()
    y3_attack_source_encoded = le_attack_source.fit_transform(y3_attack_source)
    y3_vulnerability_encoded = le_vulnerability.fit_transform(y3_vulnerability)
    y3_defense_encoded = le_defense.fit_transform(y3_defense)

    # Split data
    X3_train, X3_test, y3_attack_source_train, y3_attack_source_test, y3_vulnerability_train, y3_vulnerability_test, \
    y3_defense_train, y3_defense_test, y3_resolution_time_train, y3_resolution_time_test, y3_affected_users_train, y3_affected_users_test = train_test_split(
        X3, y3_attack_source_encoded, y3_vulnerability_encoded, y3_defense_encoded, y3_resolution_time, y3_affected_users, test_size=0.2, random_state=42)

    # Scale features
    scaler3 = StandardScaler()
    X3_train_scaled = scaler3.fit_transform(X3_train)
    X3_test_scaled = scaler3.transform(X3_test)

    # Train models
    attack_source_model = RandomForestClassifier(n_estimators=100, random_state=42)
    attack_source_model.fit(X3_train_scaled, y3_attack_source_train)

    vulnerability_model = RandomForestClassifier(n_estimators=100, random_state=42)
    vulnerability_model.fit(X3_train_scaled, y3_vulnerability_train)

    defense_model = RandomForestClassifier(n_estimators=100, random_state=42)
    defense_model.fit(X3_train_scaled, y3_defense_train)

    resolution_time_model = RandomForestRegressor(n_estimators=100, random_state=42)
    resolution_time_model.fit(X3_train_scaled, y3_resolution_time_train)

    affected_users_model = RandomForestRegressor(n_estimators=100, random_state=42)
    affected_users_model.fit(X3_train_scaled, y3_affected_users_train)

    # Save models and encoders
    joblib.dump(attack_source_model, 'attack_source_model.joblib')
    joblib.dump(vulnerability_model, 'vulnerability_model.joblib')
    joblib.dump(defense_model, 'defense_model.joblib')
    joblib.dump(resolution_time_model, 'resolution_time_model.joblib')
    joblib.dump(affected_users_model, 'affected_users_model.joblib')
    joblib.dump(scaler3, 'scaler3.joblib')
    joblib.dump(le_country, 'label_encoder_country.joblib')
    joblib.dump(le_attack_type, 'label_encoder_attack_type.joblib')
    joblib.dump(le_industry, 'label_encoder_industry.joblib')
    joblib.dump(le_attack_source, 'label_encoder_attack_source.joblib')
    joblib.dump(le_vulnerability, 'label_encoder_vulnerability.joblib')
    joblib.dump(le_defense, 'label_encoder_defense.joblib')

else:
    print("Failed to load third dataset. Models not trained.")

@app.route('/', methods=['GET', 'POST'])
def index():
    # Clear session data on new GET request to start fresh for new user
    if request.method == 'GET':
        session.pop('user_data', None)
        session.pop('chat_history', None)

    if request.method == 'POST':
        # Clear chat history for new form submission to avoid mixing old chat data
        session.pop('chat_history', None)

        # First dataset inputs
        name = request.form['name']
        gender = request.form['gender'].lower()
        age = int(request.form['age'])
        messages_sent = int(request.form['messages_sent'])
        usage_time = int(request.form['usage_time'])

        # Second dataset inputs
        device_type = request.form['device_type']
        login_attempts = int(request.form['login_attempts'])
        education_usage = int(request.form['education_usage'])
        geolocation = request.form['geolocation']
        website_visits = int(request.form['website_visits'])

        # Load models for first dataset
        usage_time = request.form.get('usage_time', 0)  # Default to 0 if not provided
        messages_sent = request.form.get('messages_sent', 0)  # Default to 0 if not provided

        emotion_model = joblib.load('emotion_model.joblib')
        platform_model = joblib.load('platform_model.joblib')
        scaler1 = joblib.load('scaler1.joblib')
        kmeans1 = joblib.load('kmeans1_model.joblib')
        le_gender1 = joblib.load('label_encoder_gender1.joblib')

        # Load models for second dataset
        social_media_model = joblib.load('social_media_model.joblib')
        password_model = joblib.load('password_model.joblib')
        hours_model = joblib.load('hours_model.joblib')
        ad_clicks_model = joblib.load('ad_clicks_model.joblib')
        e_safety_model = joblib.load('e_safety_model.joblib')
        cybersecurity_model = joblib.load('cybersecurity_model.joblib')
        scaler2 = joblib.load('scaler2.joblib')
        kmeans2 = joblib.load('kmeans2_model.joblib')
        le_device = joblib.load('label_encoder_device.joblib')
        le_geo = joblib.load('label_encoder_geo.joblib')

        # Predict for first dataset
        usage_time = int(usage_time)  # Ensure usage_time is an integer
        messages_sent = int(messages_sent)  # Ensure messages_sent is an integer

        input_data1 = pd.DataFrame([[age, usage_time, messages_sent, le_gender1.transform([gender])[0]]],
                                   columns=['Age', 'Daily_Usage_Time (minutes)', 'Messages_Sent_Per_Day', 'Gender'])
        input_data1_scaled = scaler1.transform(input_data1)

        predicted_emotion = emotion_model.predict(input_data1_scaled)[0]
        predicted_platform = platform_model.predict(input_data1_scaled)[0]

        cluster1 = kmeans1.predict(input_data1_scaled)[0]
        risk_level, color, _ = calculate_risk_score(cluster1)
        risk_score = np.random.randint(cluster1 * 33, (cluster1 + 1) * 33)

        suggestions = generate_suggestions(risk_level)

        similar_users = data1[data1['Cluster'] == cluster1]
        common_apps = similar_users['Platform'].value_counts().nlargest(3).index.tolist()

        # Visualization for first dataset
        fig1 = go.Figure()
        fig1.add_trace(go.Histogram(
            x=data1['Daily_Usage_Time (minutes)'],
            name='All Users',
            marker_color='#1f77b4',
            opacity=0.7
        ))
        if fig1.data and fig1.data[0].y is not None:
            y_max1 = fig1.data[0].y.max()
        else:
            y_max1 = 0

        fig1.add_trace(go.Scatter(
            x=[usage_time, usage_time],
            y=[0, y_max1 + 45],
            mode='lines+markers',
            name='Your Usage',
            line=dict(color='#ff0000', dash='dash', width=3),
            marker=dict(size=10, symbol='diamond')
        ))

        fig1.add_annotation(
            x=usage_time,
            y=y_max1 + 45,
            text="Your Usage",
            showarrow=True,
            arrowhead=2,
            ax=20,
            ay=-30,
            font=dict(size=12, color='#ff0000')
        )

        fig1.update_layout(
            title='Distribution of Daily Usage Time',
            xaxis_title='Daily Usage Time (minutes)',
            yaxis_title='Frequency',
            template='plotly_white',
            font=dict(size=14),
            margin=dict(l=50, r=50, t=80, b=50),
            showlegend=True,
            legend=dict(x=0.8, y=1.1, orientation='h')
        )
        plot_data1 = pio.to_html(fig1, full_html=False)

        # Predict for second dataset
        input_data2 = pd.DataFrame([[login_attempts, education_usage, website_visits,
                                    le_device.transform([device_type])[0], le_geo.transform([geolocation])[0]]],
                                   columns=['Login_Attempts', 'Education_Content_Usage', 'Website_Visits',
                                            'Device_Type', 'Geolocation'])
        input_data2 = input_data2[X2.columns]
        input_data2_scaled = scaler2.transform(input_data2)

        predicted_social_media = social_media_model.predict(input_data2_scaled)[0]
        predicted_password = password_model.predict(input_data2_scaled)[0]
        predicted_hours = hours_model.predict(input_data2_scaled)[0]
        predicted_ad_clicks = ad_clicks_model.predict(input_data2_scaled)[0]
        predicted_e_safety = e_safety_model.predict(input_data2_scaled)[0]
        predicted_cybersecurity = cybersecurity_model.predict(input_data2_scaled)[0]

        cluster2 = kmeans2.predict(input_data2_scaled)[0]

        # Visualization for second dataset (Hours Online)
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=data2['Hours_Online'],
            name='All Users',
            marker_color='#636efa',
            opacity=0.6
        ))
        if fig2.data and fig2.data[0].y is not None:
            y_max2 = fig2.data[0].y.max()
        else:
            y_max2 = 0

        fig2.add_trace(go.Scatter(
            x=[predicted_hours, predicted_hours],
            y=[0, y_max2 + 45],
            mode='lines+markers',
            name='Your Hours Online',
            line=dict(color='#ff4d4d', dash='dash', width=3),
            marker=dict(size=12, symbol='diamond', color='#ff4d4d')
        ))

        fig2.add_annotation(
            x=predicted_hours,
            y=y_max2 + 45,
            text="Your Hours",
            showarrow=True,
            arrowhead=2,
            ax=20,
            ay=-30,
            font=dict(size=12, color='#ff4d4d')
        )

        fig2.update_layout(
            title='Distribution of Hours Online (E-Safety Analysis)',
            xaxis_title='Hours Online',
            yaxis_title='Frequency',
            template='plotly_white',
            font=dict(size=14),
            margin=dict(l=50, r=50, t=80, b=50),
            showlegend=True,
            legend=dict(x=0.8, y=1.1, orientation='h'),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        plot_data2 = pio.to_html(fig2, full_html=False)

        user_data = {
            'name': name,
            'gender': gender,
            'age': convert_to_serializable(age),
            'messages_sent': convert_to_serializable(messages_sent),
            'usage_time': convert_to_serializable(usage_time),
            'device_type': device_type,
            'login_attempts': convert_to_serializable(login_attempts),
            'education_usage': convert_to_serializable(education_usage),
            'geolocation': geolocation,
            'website_visits': convert_to_serializable(website_visits),
            'predicted_emotion': convert_to_serializable(predicted_emotion),
            'predicted_platform': convert_to_serializable(predicted_platform),
            'predicted_social_media': convert_to_serializable(predicted_social_media),
            'predicted_password': convert_to_serializable(predicted_password),
            'predicted_hours': convert_to_serializable(predicted_hours),
            'predicted_ad_clicks': convert_to_serializable(predicted_ad_clicks),
            'predicted_e_safety': convert_to_serializable(predicted_e_safety),
            'predicted_cybersecurity': convert_to_serializable(predicted_cybersecurity),
            'cluster1': convert_to_serializable(cluster1),
            'cluster2': convert_to_serializable(cluster2),
            'risk_level': risk_level,
            'risk_score': convert_to_serializable(risk_score),
            'suggestions': suggestions,
            'common_apps': [convert_to_serializable(app) for app in common_apps]
        }

        session['user_data'] = user_data

        return render_template('result.html',
                           name=name,
                           risk_score=user_data['risk_score'],
                           risk_level=risk_level,
                           color=color,
                           emotion=user_data['predicted_emotion'],
                           platform=user_data['predicted_platform'],
                           suggestions=suggestions,
                           plot_data1=plot_data1,
                           common_apps=user_data['common_apps'],
                           social_media=user_data['predicted_social_media'],
                           password=user_data['predicted_password'],
                           hours_online=user_data['predicted_hours'],
                           ad_clicks=user_data['predicted_ad_clicks'],
                           e_safety=user_data['predicted_e_safety'],
                           cybersecurity=user_data['predicted_cybersecurity'],
                           plot_data2=plot_data2,
                           usage_time=user_data['usage_time'],
                           messages_sent=user_data['messages_sent'])

        

        return render_template('result.html', name=name, risk_score=risk_score, risk_level=risk_level,
                               color=color, emotion=predicted_emotion, platform=predicted_platform,
                               suggestions=suggestions, plot_data1=plot_data1, common_apps=common_apps,
                               social_media=predicted_social_media, password=predicted_password,
                               hours_online=predicted_hours, ad_clicks=predicted_ad_clicks,
                               e_safety=predicted_e_safety, cybersecurity=predicted_cybersecurity,
                               plot_data2=plot_data2, usage_time=usage_time, messages_sent=messages_sent)

    # Options for third dataset dropdowns
    countries = sorted(data3['Country'].unique()) if data3 is not None else []
    years = sorted(data3['Year'].unique()) if data3 is not None else []
    industries = sorted(data3['Target Industry'].unique()) if data3 is not None else []
    attack_types = sorted(data3['Attack Type'].unique()) if data3 is not None else []

    return render_template('index.html', countries=countries, years=years, industries=industries, attack_types=attack_types)

@app.route('/predict_cyber_threat', methods=['POST'])
def predict_cyber_threat():
    # Get user inputs
    country = request.form['country']
    year = int(request.form['year'])
    industry = request.form['industry']
    attack_type = request.form['attack_type']

    # Load models and encoders
    attack_source_model = joblib.load('attack_source_model.joblib')
    vulnerability_model = joblib.load('vulnerability_model.joblib')
    defense_model = joblib.load('defense_model.joblib')
    resolution_time_model = joblib.load('resolution_time_model.joblib')
    affected_users_model = joblib.load('affected_users_model.joblib')
    scaler3 = joblib.load('scaler3.joblib')
    le_country = joblib.load('label_encoder_country.joblib')
    le_attack_type = joblib.load('label_encoder_attack_type.joblib')
    le_industry = joblib.load('label_encoder_industry.joblib')
    le_attack_source = joblib.load('label_encoder_attack_source.joblib')
    le_vulnerability = joblib.load('label_encoder_vulnerability.joblib')
    le_defense = joblib.load('label_encoder_defense.joblib')

    # Prepare input data
    input_data3 = pd.DataFrame([[country, year, attack_type, industry]],
                               columns=['Country', 'Year', 'Attack Type', 'Target Industry'])
    input_data3['Country'] = le_country.transform([country])[0]
    input_data3['Attack Type'] = le_attack_type.transform([attack_type])[0]
    input_data3['Target Industry'] = le_industry.transform([industry])[0]
    input_data3_scaled = scaler3.transform(input_data3)

    # Make predictions
    predicted_attack_source = le_attack_source.inverse_transform(
        attack_source_model.predict(input_data3_scaled))[0]
    predicted_vulnerability = le_vulnerability.inverse_transform(
        vulnerability_model.predict(input_data3_scaled))[0]
    predicted_defense = le_defense.inverse_transform(
        defense_model.predict(input_data3_scaled))[0]
    predicted_resolution_time = int(resolution_time_model.predict(input_data3_scaled)[0])
    predicted_affected_users = int(affected_users_model.predict(input_data3_scaled)[0])

    return render_template('cyber_threat_result.html',
                           attack_source=predicted_attack_source,
                           vulnerability=predicted_vulnerability,
                           defense=predicted_defense,
                           resolution_time=predicted_resolution_time,
                           affected_users=predicted_affected_users)

@app.route('/ask_ai', methods=['POST'])
def ask_ai():
    try:
        data = request.json
        user_message = data.get('message')
        
        # Initialize chat history in session if not exists
        if 'chat_history' not in session:
            session['chat_history'] = []
        
        # Add user message to history
        session['chat_history'].append({'role': 'user', 'content': user_message})

        user_data = session.get('user_data')
        if not user_data:
            # If user_data is missing or empty, prompt user to complete analysis first
            ai_response = ("I understand you're asking for your details. However, I currently don't have enough information about you. "
                           "Please complete the digital footprint analysis form first so I can provide a more comprehensive response.")
            session['chat_history'].append({'role': 'assistant', 'content': ai_response})
            return jsonify({'response': ai_response})

        # Generate prompt with context
        context = f"""
        - Name: {user_data.get('name', 'Unknown')}
        - Risk Score: {user_data.get('risk_score', 0)} ({user_data.get('risk_level', 'Unknown')})
        - Predicted Emotion: {user_data.get('predicted_emotion', 'Unknown')}
        - Predicted Platform: {user_data.get('predicted_platform', 'Unknown')}
        - Social Media Usage: {user_data.get('predicted_social_media', 'Unknown')}
        - Password Strength: {user_data.get('predicted_password', 'Unknown')}
        - Hours Online: {user_data.get('predicted_hours', 0)}
        - Ad Clicks: {user_data.get('predicted_ad_clicks', 0)}
        - E-Safety Awareness Score: {user_data.get('predicted_e_safety', 0)}
        - Cybersecurity Behavior: {user_data.get('predicted_cybersecurity', 'Unknown')}
        """
        
        prompt = f"""
        You are GritMind-AI, a digital footprint analysis assistant. 
        Context about the user: {context}
        
        Current conversation:
        {"".join([f"{msg['role']}: {msg['content']}\n" for msg in session['chat_history'][-5:]])}
        
        User's latest message: {user_message}
        """
        
        # Call Gemini API with requests
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}"
        headers = {'Content-Type': 'application/json'}
        payload = {
            'contents': [{
                'parts': [{
                    'text': prompt
                }]
            }]
        }
        
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()  # Raise an exception for HTTP errors
        response_data = response.json()
        
        if 'candidates' in response_data and response_data['candidates']:
            ai_response = response_data['candidates'][0]['content']['parts'][0]['text']
            session['chat_history'].append({'role': 'assistant', 'content': ai_response})
            return jsonify({'response': ai_response})
        else:
            raise Exception("No valid response from API: " + str(response_data))
            
    except requests.RequestException as e:
        print(f"HTTP Error in ask_ai: {str(e)} - Response: {e.response.text if e.response else 'No response'}")
        return jsonify({'error': f"API request failed: {str(e)}"}), 500
    except Exception as e:
        print(f"Error in ask_ai: {str(e)}")
        return jsonify({'error': str(e)}), 500
if __name__ == '__main__':
    app.run(debug=True)
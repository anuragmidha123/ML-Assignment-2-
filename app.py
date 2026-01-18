import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Page configuration
st.set_page_config(page_title="Heart Disease Prediction", layout="wide")

st.title("🏥 Heart Disease Prediction App")
st.markdown("---")

# Load the dataset to get feature ranges and info
@st.cache_data
def load_data():
    return pd.read_csv("data/heart.csv")

@st.cache_resource
def load_models():
    models_dict = {}
    model_files = {
        "LogisticRegression": "models/LogisticRegression.pkl",
        "DecisionTreeClassifier": "models/DecisionTreeClassifier.pkl",
        "KNeighborsClassifier": "models/KNeighborsClassifier.pkl",
        "GaussianNB": "models/GaussianNB.pkl",
        "RandomForestClassifier": "models/RandomForestClassifier.pkl",
        "XGBClassifier": "models/XGBClassifier.pkl",
    }
    
    for model_name, model_path in model_files.items():
        if os.path.exists(model_path):
            with open(model_path, "rb") as f:
                models_dict[model_name] = pickle.load(f)
    
    return models_dict

# Load data and models
data = load_data()
models = load_models()

# Feature names (excluding target)
features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

# Get feature ranges from data
feature_ranges = {}
for feature in features:
    feature_ranges[feature] = {
        'min': int(data[feature].min()),
        'max': int(data[feature].max()),
        'mean': float(data[feature].mean())
    }

# Create two columns: one for inputs, one for results
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Enter Patient Data")
    
    # Model selection
    st.markdown("**Select Model for Prediction:**")
    selected_model = st.selectbox(
        "Choose a model",
        list(models.keys()),
        help="Select the machine learning model to use for prediction"
    )
    
    st.markdown("---")
    
    # Input fields
    user_input = {}
    
    # Age
    user_input['age'] = st.slider(
        "Age (years)",
        min_value=feature_ranges['age']['min'],
        max_value=feature_ranges['age']['max'],
        value=int(feature_ranges['age']['mean']),
        step=1
    )
    
    # Sex (0 = Female, 1 = Male)
    user_input['sex'] = st.radio(
        "Sex",
        options=[0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male",
        horizontal=True
    )
    
    # Chest Pain Type (cp)
    user_input['cp'] = st.selectbox(
        "Chest Pain Type",
        options=[0, 1, 2, 3],
        format_func=lambda x: {
            0: "0 - Typical Angina",
            1: "1 - Atypical Angina",
            2: "2 - Non-anginal Pain",
            3: "3 - Asymptomatic"
        }[x]
    )
    
    # Resting Blood Pressure
    user_input['trestbps'] = st.slider(
        "Resting Blood Pressure (mmHg)",
        min_value=feature_ranges['trestbps']['min'],
        max_value=feature_ranges['trestbps']['max'],
        value=int(feature_ranges['trestbps']['mean']),
        step=1
    )
    
    # Cholesterol
    user_input['chol'] = st.slider(
        "Serum Cholesterol (mg/dl)",
        min_value=feature_ranges['chol']['min'],
        max_value=feature_ranges['chol']['max'],
        value=int(feature_ranges['chol']['mean']),
        step=1
    )
    
    # Fasting Blood Sugar (fbs)
    user_input['fbs'] = st.radio(
        "Fasting Blood Sugar > 120 mg/dl?",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes",
        horizontal=True
    )
    
    # Resting Electrocardiographic (restecg)
    user_input['restecg'] = st.selectbox(
        "Resting Electrocardiographic Results",
        options=[0, 1, 2],
        format_func=lambda x: {
            0: "0 - Normal",
            1: "1 - ST-T Abnormality",
            2: "2 - LV Hypertrophy"
        }[x]
    )
    
    # Max Heart Rate (thalach)
    user_input['thalach'] = st.slider(
        "Max Heart Rate Achieved (bpm)",
        min_value=feature_ranges['thalach']['min'],
        max_value=feature_ranges['thalach']['max'],
        value=int(feature_ranges['thalach']['mean']),
        step=1
    )
    
    # Exercise Induced Angina (exang)
    user_input['exang'] = st.radio(
        "Exercise Induced Angina?",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes",
        horizontal=True
    )
    
    # ST Depression (oldpeak)
    user_input['oldpeak'] = st.slider(
        "ST Depression Induced by Exercise (oldpeak)",
        min_value=float(feature_ranges['oldpeak']['min']),
        max_value=float(feature_ranges['oldpeak']['max']),
        value=float(feature_ranges['oldpeak']['mean']),
        step=0.1
    )
    
    # Slope of ST Segment (slope)
    user_input['slope'] = st.selectbox(
        "Slope of ST Segment",
        options=[0, 1, 2],
        format_func=lambda x: {
            0: "0 - Upsloping",
            1: "1 - Flat",
            2: "2 - Downsloping"
        }[x]
    )
    
    # Number of Major Vessels (ca)
    user_input['ca'] = st.slider(
        "Number of Major Vessels (0-4)",
        min_value=feature_ranges['ca']['min'],
        max_value=feature_ranges['ca']['max'],
        value=0,
        step=1
    )
    
    # Thalassemia (thal)
    user_input['thal'] = st.selectbox(
        "Thalassemia Type",
        options=[0, 1, 2, 3],
        format_func=lambda x: {
            0: "0 - Normal",
            1: "1 - Fixed Defect",
            2: "2 - Reversible Defect",
            3: "3 - Severe"
        }[x]
    )


    st.subheader("🔮 Prediction Results")
    
    # Create input DataFrame with proper feature names
    input_data = pd.DataFrame(
        [[user_input[feature] for feature in features]],
        columns=features
    )
    
    # Make prediction
    if st.button("🎯 Make Prediction", use_container_width=True, type="primary"):
        try:
            model = models[selected_model]
            prediction = model.predict(input_data)[0]
            
            # Create prediction result display
            st.markdown("---")
            st.markdown("### Prediction Result")
            
            if prediction == 0:
                st.success("**No Heart Disease**")
                st.info("The model predicts that the patient is unlikely to have heart disease.")
                risk_color = "green"
                risk_text = "Low Risk"
            else:
                st.error("**Heart Disease Detected**")
                st.warning("The model predicts that the patient may have heart disease. Please consult a healthcare professional.")
                risk_color = "red"
                risk_text = "High Risk"
            
            st.markdown("---")
            
            # Display model info
            col_info1, col_info2 = st.columns(2)
            with col_info1:
                st.metric(label="Selected Model", value=selected_model)
            with col_info2:
                st.metric(label="Risk Level", value=risk_text)
            
            st.markdown("---")
            
            # Display input summary
            st.markdown("### Patient Data Summary")
            summary_df = pd.DataFrame({
                "Feature": features,
                "Value": [user_input[feature] for feature in features]
            })
            st.table(summary_df)
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
    else:
        st.info("👆 Click the 'Make Prediction' button to get started!")
        
        # Display model information
        st.markdown("---")
        st.markdown("### Available Models")
        for model_name in models.keys():
            st.write(f"• {model_name}")


# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
    <small>💡 This app uses machine learning models trained on heart disease data. 
    Always consult with healthcare professionals for medical advice.</small>
    </div>
    """,
    unsafe_allow_html=True
)

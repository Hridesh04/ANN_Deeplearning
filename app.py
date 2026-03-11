# this is my app.py file from this i will do predection in Streamlit app.py file
# import all the libraries
import Prediction
import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler

### Load the trained model
model = tf.keras.models.load_model('model.h5')

### Load the encoders and scaler
with open('onehot_encoder_geo.pkl', 'rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('label_encoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

## Streamlit app
st.title("Customer Churn Prediction")

# Create input fields for user to enter data
geography = st.selectbox("Geography", options=onehot_encoder_geo.categories_[0])
gender = st.selectbox('Gender', label_encoder_gender.classes_)
age = st.slider('age', 18, 92)
credit_score = st.number_input('Credit Score')
tenure = st.slider('Tenure', 0, 10)
balance = st.number_input('Balance')
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', options=[0, 1])
is_active_member = st.selectbox('Is Active Member', options=[0, 1])
estimated_salary = st.number_input('Estimated Salary')

#Prepare the input data for prediction as Dictionary
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender' : [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
    })

# One-hot encode the 'Geography' feature
geo_encoded = onehot_encoder_geo.transform([[geography]])
geo_encoded_df = pd.DataFrame(geo_encoded, columns=onehot_encoder_geo.get_feature_names_out(['Geography']))

# Combine one-hot encoded features with the input data
input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

# Feature scaling
input_data_scaled = scaler.transform(input_data)

# prediction Churn
prediction = model.predict(input_data_scaled)
prediction_proba = prediction[0][0]

if prediction_proba > 0.5:
    st.error(f"The customer is likely to churn with a probability of {prediction_proba:.4f}.")
else:
    st.success(f"The customer is unlikely to churn with a probability of {prediction_proba:.4f}.")
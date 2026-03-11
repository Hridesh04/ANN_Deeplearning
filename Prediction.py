import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import pickle
import pandas as pd

### Load the trained model
model = load_model('model.h5')

### Load the encoders and scaler
with open('onehot_encoder_geo.pkl', 'rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('label_encoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)


## Example input data for prediction
input_data = {
    'CreditScore': 600,
    'Geography': 'France',
    'Gender' : 'Male',
    'Age': 40,
    'Tenure': 3,
    'Balance': 60000,
    'NumOfProducts': 2,
    'HasCrCard': 1,
    'IsActiveMember': 1,
    'EstimatedSalary': 50000
}

# One-hot encode the 'Geography' feature
geo_encoded = onehot_encoder_geo.transform([[input_data['Geography']]])
geo_encoded_df = pd.DataFrame(geo_encoded, columns=onehot_encoder_geo.get_feature_names_out(['Geography']))

# Convert input_data to DataFrame
input_data = pd.DataFrame([input_data])

# Encode categorical features
input_data['Gender'] = label_encoder_gender.transform(input_data['Gender'])

# Drop Geography and concatenate one-hot encoded features
input_data = input_data.drop('Geography', axis=1)
input_data = pd.concat([input_data, geo_encoded_df], axis=1)

# Feature scaling
input_scaled = scaler.transform(input_data)
print(input_scaled)

## Make prediction
prediction = model.predict(input_scaled)
print(f"Predicted probability of churn: {prediction[0][0]:.4f}")

if prediction[0][0] > 0.5:
    print("The customer is likely to churn.")
else:
    print("The customer is unlikely to churn.")
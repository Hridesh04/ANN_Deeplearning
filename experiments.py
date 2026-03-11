import tensorboard
import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle

#load the csv file
data = pd.read_csv(r"C:\Users\HRSHUKL\source\repos\DL_for_NLP\ANN_Deeplearning\Churn_Modelling.csv")

print(data.head())  # View first 5 rows
print(data.info())  # View column info and data types
print(data.shape)   # View dimensions (rows, columns)

#preprocessing the data
# Drop irrelevant columns
data = data.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)
print(data.info())

# Encode categorical variables
label_encoder_gender = LabelEncoder()
data['Gender'] = label_encoder_gender.fit_transform(data['Gender'])
print(data)

# onehot encoding for Geography
from sklearn.preprocessing import OneHotEncoder
onehot_encoder_geo = OneHotEncoder(sparse_output=False)
geo_encoded = onehot_encoder_geo.fit_transform(data[['Geography']])
print(geo_encoded)

onehot_encoder_geo.get_feature_names_out(['Geography'])
print(onehot_encoder_geo.get_feature_names_out(['Geography']))

geo_encoded_df=pd.DataFrame(geo_encoded, columns=onehot_encoder_geo.get_feature_names_out(['Geography']))
print(geo_encoded_df)

# combine the one-hot encoded columns with the original dataframe
data = pd.concat([data, geo_encoded_df], axis=1)
data = data.drop('Geography', axis=1)  # Add this line

#save the encoders and sscaler for future use
with open('label_encoder_gender.pkl','wb') as file:
    pickle.dump(label_encoder_gender,file)

with open('onehot_encoder_geo.pkl','wb') as file:
    pickle.dump(onehot_encoder_geo,file)
    
#Divided the data into independent and dependent variables
X = data.drop('Exited', axis=1)
y = data['Exited']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(X_test_scaled)
print(X_train_scaled)
print("Data preprocessing completed successfully!")

# Save the scaler for future use
with open('scaler.pkl', 'wb') as file:
    pickle.dump(scaler, file)



## ANN implementation
# for ANN implementation we have to use 
#1. Sequential model from keras
#2. Dense layer from keras to create the hidden layers of the ANN
# Activation function for the hidden layers can be relu and for the output layer can be sigmoid as it is a binary classification problem
#3. compile the model by specifying the optimizer, loss function and metrics and 
#4. fit the model on the training data and evaluate it on the test data
#5. make predictions using the trained model and evaluate the performance using metrics like accuracy, precision, recall, f1-score, confusion matrix etc.
#6. save the trained model for future use. in tensorboard we can visualize the training process and the performance of the model using various metrics and visualizations like loss curves, accuracy curves, confusion matrix etc.

from keras.models import Sequential
from keras.layers import Dense # to create the Hidden layers of the ANN
from keras.callbacks import EarlyStopping, TensorBoard
import datetime

## build our ANN model
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),  # First hidden layer with 16 neurons
    Dense(32, activation='relu'),  # Second hidden layer with 8 neurons
    Dense(1, activation='sigmoid')  # Output layer for binary classification    
    
    ]
    
    )

print(model.summary())

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
# Set up TensorBoard callback
log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
#below code means -> use this tensorboard(tensorboard help to visualize) 
tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
# Set up early stopping and Train the model
early_stopping_callback = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
history = model.fit(X_train_scaled, y_train, validation_split=0.2, epochs=100, batch_size=32, callbacks=[early_stopping_callback, tensorboard_callback])

# Now save this file in .h5 format
model.save('model.h5')

## Load the pickle file





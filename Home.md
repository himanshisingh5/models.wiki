# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the wine quality dataset (you can download this dataset from various sources)
# For example, you can use the UCI Machine Learning Repository (https://archive.ics.uci.edu/ml/datasets/wine+quality)
# Here, we assume you have the dataset in a file named 'winequality.csv'
data = pd.read_csv('winequality.csv')

# Assuming 'quality' is the target variable, and other columns are features
# You may need to preprocess the data, e.g., handle missing values or encode categorical variables
# For simplicity, we won't perform extensive data preprocessing here

# Split the data into training and testing sets
X = data.drop('quality', axis=1)  # Features
y = data['quality']  # Target variable

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train a linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R-squared:", r2)

# Visualize the results (optional)
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Quality")
plt.ylabel("Predicted Quality")
plt.title("Actual vs. Predicted Quality")
plt.show()


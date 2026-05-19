import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# STEP 1: DATA GENERATION / LOADING


# Creating a dummy dataset for demonstration
np.random.seed(42)
n_samples = 500

# Synthetic features
sq_ft = np.random.normal(2000, 500, n_samples).astype(int)
bedrooms = np.random.randint(1, 6, n_samples)
age = np.random.randint(0, 50, n_samples)

# Target variable (Price) with some random noise added
price = (sq_ft * 150) + (bedrooms * 10000) - (age * 500) + np.random.normal(0, 15000, n_samples)

# Combine into a pandas DataFrame
df = pd.DataFrame({
    'SquareFeet': sq_ft,
    'Bedrooms': bedrooms,
    'Age': age,
    'Price': price
})

print("--- First 5 Rows of Data ---")
print(df.head())
print("\n" + "="*40 + "\n")


# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)

# Check correlation to see how features relate to Price
print("--- Feature Correlation with Price ---")
print(df.corr()['Price'])
print("\n" + "="*40 + "\n")


# STEP 3: DATA SPLITTING

# Separate features (X) and target (y)
X = df[['SquareFeet', 'Bedrooms', 'Age']]
y = df['Price']

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")
print("\n" + "="*40 + "\n")


# STEP 4: MODEL TRAINING

# Initialize and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Print the trained model's coefficients
print("--- Model Coefficients ---")
print(f"Intercept (Base Price): ${model.intercept_:.2f}")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature} Coefficient: {coef:.2f}")
print("\n" + "="*40 + "\n")


# STEP 5: MODEL EVALUATION

# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("--- Model Performance Metrics ---")
print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
print(f"R-squared (R²) Score: {r2:.4f} (approx. {r2*100:.1f}% variance explained)")
print("\n" + "="*40 + "\n")


# STEP 6: VISUALIZATION

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', lw=2)
plt.xlabel('Actual Prices ($)')
plt.ylabel('Predicted Prices ($)')
plt.title('Actual vs Predicted House Prices')
plt.grid(True)
plt.show()


# STEP 7: MAKING A NEW PREDICTION

# Example: Predict the price of a house with 2200 sq ft, 3 bedrooms, and 10 years old
new_house = [[2200, 3, 10]]
predicted_price = model.predict(new_house)
print(f"Predicted price for a 2200 sqft, 3-bed, 10-year-old house: ${predicted_price[0]:,.2f}")
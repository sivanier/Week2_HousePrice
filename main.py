import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("housing.csv")

# Show first 5 rows
print("FIRST 5 ROWS")
print(df.head())

# Dataset info
print("\nDATASET INFO")
print(df.info())

# Select feature and target
X = df[['area']]
y = df['price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
score = r2_score(y_test, predictions)

print("\nR2 Score:", score)

# Plot graph
plt.scatter(y_test, predictions)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted House Prices")

# Save graph
plt.savefig("house_price_prediction.png")

print("\nGraph saved successfully!")
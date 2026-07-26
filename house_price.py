import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load the dataset
df = pd.read_csv("house_data.csv")

print("Dataset:")
print(df)

# Features (Area and Bedrooms)
X = df[["Area", "Bedrooms"]]

# Target (Price)
y = df["Price"]

# Create and train the model
model = LinearRegression()
model.fit(X, y)
accuracy = model.score(X, y)
print(f"\nModel Accuracy: {accuracy:.2f}")
# Get user input
area = float(input("\nEnter Area (sq ft): "))
bedrooms = int(input("Enter Number of Bedrooms: "))

# Predict price
new_house = [[area, bedrooms]]
predicted_price = model.predict(new_house)

print("\nPredicted House Price:")
print(f"₹{predicted_price[0]:,.2f}")
prediction = pd.DataFrame({
    "Area": [area],
    "Bedrooms": [bedrooms],
    "Predicted Price": [predicted_price[0]]
})

prediction.to_csv("prediction.csv", index=False)
print("\nPrediction saved as prediction.csv")

# Plot Area vs Price
plt.figure(figsize=(6, 4))
plt.scatter(df["Area"], df["Price"])
plt.title("House Price vs Area")
plt.xlabel("Area (sq ft)")
plt.ylabel("Price")
plt.savefig("area_vs_price.png")
plt.show()
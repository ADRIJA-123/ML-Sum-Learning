from sklearn.linear_model import LinearRegression
import numpy as np
X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 8],
    [10, 20]
])
y = np.array([3, 5, 7, 9, 11, 13, 15, 30])
model = LinearRegression()
model.fit(X, y)
print("Model has learned from the examples!")
print()
test_data = np.array([
    [8, 11],
    [12, 15]
])
predictions = model.predict(test_data)
print("Testing unseen numbers:")
print("8 and 11 ->", round(predictions[0]))
print("12 and 15 ->", round(predictions[1]))
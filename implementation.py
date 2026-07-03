#AI Bootcamp Day 1
#Understanding Linear Regression 

import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt 

from sklearn.linear_model import LinearRegression

#Creating Dataset 

hours = np.array([2,4,6,8,10,12]).reshape(-1,1)
scores = np.array([42,50,58,65,73,81])

print("Hours Studied: ")
print(hours)

print("\nExam Scores:")
print(scores)

#Visualizing the data 

plt.scatter(hours, scores)
plt.title("Hours Studied vs Exam Score")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.savefig("scatter_plot.png", dpi = 300, bbox_inches = "tight")
plt.show()

#Creating the model
model = LinearRegression()

#Training Model 
model.fit(hours,scores)

#Viewing the equation
print("Slope(Weight)",model.coef_[0])
print("Intercept (Bias): ", model.intercept_)

#Predicting
prediction = model.predict([[7]])
print("Predicted Score:", prediction[0])

new_hours = [[2],[6],[12],[20]]
predictions = model.predict(new_hours)
print(predictions)

predicted_scores = model.predict(hours)

#Evaluating The Model
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

mae = mean_absolute_error(scores,predicted_scores)
mse = mean_squared_error(scores,predicted_scores)
r2 = r2_score(scores,predicted_scores)

print("Mean Absolute Error: ", mae)
print("Mean Squared Error:", mse)
print("R Squared Score:", r2)

#Drawing Regression Line
plt.scatter(hours, scores)
plt.title("Linear Regression")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.savefig("regression_line.png", dpi = 300, bbox_inches = "tight")
plt.show()

#Residuals
residuals = scores - predicted_scores
print(residuals)

#Saving Predictions
results = pd.DataFrame({
    "Hours": hours.flatten(),
    "Actual Score": scores,
    "Predicted Score": predicted_scores,
    "Residual": residuals
})
print(results)

results.to_csv("predictions.csv", index = False)



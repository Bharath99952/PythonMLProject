Match Score Prediction using Multiple Linear Regression

This project demonstrates how to build a Multiple Linear Regression (MLR) model using Python and scikit-learn to predict a match score based on multiple features.

🚀 Project Overview

The goal of this project is to predict a Match Score using the following input features:

Common Interest

Response Time

Age

A Linear Regression model is trained on sample data, coefficients are analyzed, a prediction is made for new input values, and the relationships are visualized using scatter plots.

🧠 Model Used

Multiple Linear Regression

Formula used:

y = C1*x1 + C2*x2 + C3*x3 + b


Where:

y = Match Score

x1 = Common Interest

x2 = Response Time

x3 = Age

C1, C2, C3 = Learned coefficients

b = Intercept

🛠️ Technologies & Libraries

Python 🐍

NumPy

Matplotlib

scikit-learn

📁 Dataset

The dataset is manually created for learning purposes.

Feature	Description
Common Interest	Shared interests score
Response Time	Communication response score
Age	Age factor
Match Score	Target variable
🔍 Model Training
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(x, y)


The model learns:

Coefficients for each feature

An intercept value

🔮 Prediction Example
new_score = [[10, 10, 9]]
Predicted_score = model.predict(new_score)


Output:

The Predicted Score of the following inputs [[10, 10, 9]] is: XX.X

📈 Visualization

The project includes visualizations showing:

Common Interest vs Match Score

Response Time vs Match Score

Age vs Match Score

Each graph helps understand how individual features relate to the target variable.

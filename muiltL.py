import numpy as np
import matplotlib.pylab as plt
from sklearn.linear_model import  LinearRegression

# Create the Data
common_intrest=[2,4,6,8,3,5,7,9,4,3]
response_time=[3,4,5,6,4,9,7,5,8,7]
age=  [4,5,7,8,9,4,3,6,8,5]

#the one i need to predict
match_score=[40,50,65,70,60,80,93,84,60,55]

#create a model

#model= LinearRegression()
x= np.array([common_intrest, response_time, age]).T
y= np.array(match_score)

# multiple linear regression y = mx + b 

print(f"our data:")
print(x)
#print(f"\n {x.shape}")

model= LinearRegression()
model.fit(x, y)

print("\n -----Print What model has learned ---------")
print(f"Coeffecient: {model.coef_.round(2)}")
print(f"\n Model Intercepter: {model.intercept_}")

print(f"\n C1 coefficient of common_intrest: {model.coef_[0]:.2f} ")
print(f"\n C2 coefficient of response_time: {model.coef_[1]:.2f} ")
print(f"\n C3 coefficient of age: {model.coef_[2]:.2f} ")

# y= C1x1 + C2x2 + C3x3 + B(intercept)

new_score= [[10,10,9]]
Predicted_score= model.predict(new_score)

print(f"The Predicted Score of the following inputs {new_score} are : {Predicted_score[0]:.1f}")

#Visulization

fig, axis = plt.subplots(1,3, figsize=(10,4))
features= [common_intrest, response_time, age]
names= ['Common Intrest', 'Response Time', 'Age']
color= ['#166534', "#810B27", '#1F2933']

for i, (features, names, color) in enumerate(zip(features, names, color)):
    axis[i].scatter(features, match_score, color= color )
    axis[i].set_xlabel(names, fontsize=11)
    axis[i].set_ylabel("Match score", fontsize=11)
    axis[i].set_title(f"{names} VS Match Score", fontsize=12)
    axis[i].grid(True, alpha= 0.3)

plt.suptitle('Match comp or MLR Model' ,fontweight= 'bold')
plt.tight_layout()
plt.show()










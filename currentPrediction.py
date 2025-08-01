import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def linear_weight(X_b, y):
    theta = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
    return theta

def prediction(x_new, X_b, y):
    theta = linear_weight(X_b, y)
    return x_new@theta


data = pd.read_csv("stend1.csv", delimiter=';', decimal=',')
print(data)

#extract the data from the file into arrays
colA = np.array(data.Voltage)
colB = np.array(data.Current)

#reshape into 2D vector
x = colA.reshape(-1,1)
y = colB.reshape(-1,1)


m = x.shape[0] # size of features
ones = np.ones((m,1),dtype=int) # bias column

X_b = np.hstack((ones, x))

x_new = np.array([1,200])

pred = prediction(x_new, X_b, y)
print(pred)

all_pred = prediction(X_b, X_b, y) #predict all training data
plt.scatter(x,y,color='black',label='data')

plt.plot(x,all_pred,color='red',label='prediction') # regression line

plt.xlabel('Voltage')
plt.ylabel('Current')
plt.title('Linear Regression: Voltage vs Current')
plt.legend()
plt.grid(True)
plt.show()








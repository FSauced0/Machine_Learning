import numpy as np
import matplotlib.pyplot as plt


x_train = np.array([1.0, 2.0])
y_train = np.array([ 300.0 , 500.0])
print(f"x_train = {x_train}")
print(f"y_train - {y_train}")



weight= 100
bias= 100

i=0
def compute_model_output(x, w,b ):
    global m
    global f_wb
    m= len(x_train)  #or can use m= x_train.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w *x[i] + b
    return f_wb

def cost_function( y, f_wb):
    J_wb = 0
    for i in range(m):
        J_wb += (f_wb[i]-y[i])**2
        
    J_wb = 0.5*(1/m)*J_wb
    return J_wb

tmp_fwb = compute_model_output(x_train,weight,bias)
cost_sum = cost_function(y_train, f_wb)
print(f"Cost Function: {cost_sum}")
plt.plot(x_train, tmp_fwb, c='b', label= 'Our Prediction')
plt.scatter(x_train, y_train, marker='x', c='r', label= 'Actual Values')

plt.title("Housing Prices")
plt.ylabel("Price (in 1000 of Dollars)")
plt.xlabel("Size (1000 sqft)")
plt.legend()
plt.show()

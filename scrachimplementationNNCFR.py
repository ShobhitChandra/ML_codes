import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import logging

import pandas as pd

def load_coffee_roasting_dataset(verbose=True):
    """
    Loads 'temperature' and 'time' columns from 'coffee_analysis.csv'.

    Parameters:
    -----------
    verbose : bool
        If True, prints summary info about the dataset.

    Returns:
    --------
    df : pandas.DataFrame
        DataFrame with only 'temperature' and 'time' columns.
    """
    filepath = 'coffee_analysis.csv'

    try:
        # Read only temperature and time columns
        df = pd.read_csv(filepath, usecols=['roast_temperature', 'roast_time'])

        # Drop rows with missing values
        df.dropna(inplace=True)

        if verbose:
            print("✅ Dataset loaded successfully.")
            print(f"Shape: {df.shape}")
            print(df.head())

        return df

    except ValueError:
        print("❌ The required columns 'temperature' and 'time' were not found in the file.")
    except FileNotFoundError:
        print(f"❌ File not found: {filepath}")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")

X, Y = load_coffee_roasting_dataset()
print(X.shape, Y.shape)

print(f"Temperature Max, Min pre normalization: {np.max(X[:,0]):0.2f}, {np.min(X[:,0]):0.2f}")
print(f"Duration    Max, Min pre normalization: {np.max(X[:,1]):0.2f}, {np.min(X[:,1]):0.2f}")
norm_l = tf.keras.layers.Normalization(axis=-1)
norm_l.adapt(X)  # learns mean, variance
Xn = norm_l(X)
print(f"Temperature Max, Min post normalization: {np.max(Xn[:,0]):0.2f}, {np.min(Xn[:,0]):0.2f}")
print(f"Duration    Max, Min post normalization: {np.max(Xn[:,1]):0.2f}, {np.min(Xn[:,1]):0.2f}")

# Define the activation function
import numpy as np

def sigmoid(z):
    """
    Compute the sigmoid of z.

    Parameters:
    -----------
    z : A scalar or numpy array of any size.

    Returns:
    --------
    sigmoid_z : sigmoid of z
    """
    sigmoid_z = 1 / (1 + np.exp(-z))
    return sigmoid_z

g = sigmoid

def my_dense(a_in, W, b):
    """
    Computes dense layer
    Args:
      a_in (ndarray (n, )) : Data, 1 example 
      W    (ndarray (n,j)) : Weight matrix, n features per unit, j units
      b    (ndarray (j, )) : bias vector, j units  
    Returns
      a_out (ndarray (j,))  : j units|
    """
    units = W.shape[1]
    a_out = np.zeros(units)
    for j in range(units):               
        w = W[:,j]                                    
        z = np.dot(w, a_in) + b[j]         
        a_out[j] = g(z)               
    return(a_out)

def my_sequential(x, W1, b1, W2, b2):
    a1 = my_dense(x,  W1, b1)
    a2 = my_dense(a1, W2, b2)
    return(a2)

# prevoiusly computed weights and biases
W1_tmp = np.array( [[-8.93,  0.29, 12.9 ], [-0.1,  -7.32, 10.81]] )
b1_tmp = np.array( [-9.82, -9.28,  0.96] )
W2_tmp = np.array( [[-31.18], [-27.59], [-32.56]] )
b2_tmp = np.array( [15.41] )

def my_predict(X, W1, b1, W2, b2):
    m = X.shape[0]
    p = np.zeros((m,1))
    for i in range(m):
        p[i,0] = my_sequential(X[i], W1, b1, W2, b2)
    return(p)

X_tst = np.array([
    [200,13.9],  # postive example
    [200,17]])   # negative example
X_tstn = norm_l(X_tst)  # remember to normalize
predictions = my_predict(X_tstn, W1_tmp, b1_tmp, W2_tmp, b2_tmp)

yhat = np.zeros_like(predictions)
for i in range(len(predictions)):
    if predictions[i] >= 0.5:
        yhat[i] = 1
    else:
        yhat[i] = 0
print(f"decisions = \n{yhat}")
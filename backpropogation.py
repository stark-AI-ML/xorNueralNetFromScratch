from activation import relu, sigmoid


# def relu_derivative(z):
#     if z > 0:
#         return 1
#     return 0


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)


def mse_derivative(actual, predicted):
    return predicted - actual



def activation_derveative(zVal):
    # will take output val and calculate change wrt sigmoid
    return sigmoid(zVal) * (1 - sigmoid(zVal))






def backward(
    inputs,
    expected,
    z1,
    a1,
    z2,
    a2,
    hidden_weights,
    hidden_bias,
    output_weights,
    output_bias,
    learning_rate
):

    
# OUTPUT LAYER
  
 
    # dL/dz2
    dL_dz2 = (
        dL_da2 *
        sigmoid_derivative(z2[0][0])
    )

    
    # OUTPUT WEIGHTS
  

    # z2 = a1[0] * w5 + a1[1] * w6 + b3

    dW2 = [
        [a1[0][0] * dL_dz2],
        [a1[0][1] * dL_dz2]
    ]

    db2 = dL_dz2

   
    # PROPAGATE INTO HIDDEN LAYER
    

    dL_da1 = [
        dL_dz2 * output_weights[0][0],
        dL_dz2 * output_weights[1][0]
    ]

    # Pass through sigmoid

    dL_dz1 = [
        dL_da1[0] * sigmoid_derivative(z1[0][0]),
        dL_da1[1] * sigmoid_derivative(z1[0][1])
    ]

    
    # HIDDEN WEIGHTS

    dW1 = [
        [
            inputs[0] * dL_dz1[0],
            inputs[1] * dL_dz1[0]
        ],
        [
            inputs[0] * dL_dz1[1],
            inputs[1] * dL_dz1[1]
        ]
    ]

    db1 = [
        dL_dz1[0],
        dL_dz1[1]
    ]

# optimizing weights for the output layer : 

#  for weight 

    # Output weights
    #  L(mse) -> a2 -> z2 -> w5 

    #  dL/dw5 =   dL/da2 * da2/dz2 * dz2/dw5 

    # dL/da2
    dL_da2 = mse_derivative(expected,a2[0][0])
    da2_dz2 = activation_derveative(z2[0][0])
    dz2_dw5 = a1[0][0]
    

    dw5_dL = dL_da2 * da2_dz2 * dz2_dw5

    output_weights[0][0] = output_weights[0][0] - (learning_rate*dw5_dL)

    output_weights[0][0] -= learning_rate * dW2[0][0]


    # dL/dw6 = da2/dz2 * dz2/dw6 * dw6/dL
    output_weights[1][0] -= learning_rate * dW2[1][0]

    # Output bias

    output_bias[0][0] -= learning_rate * db2



    # Hidden weights

    hidden_weights[0][0] -= learning_rate * dW1[0][0]
    hidden_weights[0][1] -= learning_rate * dW1[0][1]

    hidden_weights[1][0] -= learning_rate * dW1[1][0]
    hidden_weights[1][1] -= learning_rate * dW1[1][1]

    # Hidden biases

    hidden_bias[0][0] -= learning_rate * db1[0]
    hidden_bias[1][0] -= learning_rate * db1[1]

 


    return hidden_weights, output_weights, hidden_bias, output_bias
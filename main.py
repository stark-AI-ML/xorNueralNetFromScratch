from activation import relu, sigmoid

from forward import forward_layer



# XOR DATASET


X = [
    [0,0],
    [0,1],
    [1,0],
    [1,1]
]

Y = [
    0,
    1,
    1,
    0
]



# NETWORK ARCHITECTURE


INPUT_NEURONS = 2
HIDDEN_NEURONS = 2
OUTPUT_NEURONS = 1



# INITIALIZE PARAMETERS


# hidden_weights, hidden_bias = initialize_weights(
#     INPUT_NEURONS,
#     HIDDEN_NEURONS
# )

# output_weights, output_bias = initialize_weights(
#     HIDDEN_NEURONS,
#     OUTPUT_NEURONS
# )


import random

# Hidden layer (2 inputs -> 2 hidden neurons)

#  here we are creating the random weight for first layer with w1, w2, w3, w4 and bias b1, b2

#  and for second and final layer : w5 w6  and b3 



hidden_weights = [
    [random.uniform(-1, 1), random.uniform(-1, 1)],
    [random.uniform(-1, 1), random.uniform(-1, 1)]
]

hidden_bias = [
    [random.uniform(-1, 1)],
    [random.uniform(-1, 1)]
]

# Output layer (2 hidden neurons -> 1 output neuron)
output_weights = [
    [random.uniform(-1, 1)],
    [random.uniform(-1, 1)]
]

output_bias = [
    [random.uniform(-1, 1)]
]


def mse_loss(actual, predicted):
    return 0.5 * (actual - predicted) ** 2


# FORWARD PASS


# def transformInput(inputs):

#     arr = [
#         [inputs[0]], 
#         [inputs[1]], 
#     ]

#     print("input : ",  arr, "\n" , 
#           "dimension of transformed input : ",  len(arr))
#     return arr


total_loss = 0
for inputs, expected in zip(X, Y):

    z1_matrix, activation1_matrix = forward_layer(
        [inputs],
        hidden_weights,
        hidden_bias,
        relu
    )

    z2_matrix, activation2_matrix = forward_layer(
        activation1_matrix,
        output_weights,
        output_bias,
        sigmoid
    )

    loss = mse_loss(expected, activation2_matrix[0][0])
    total_loss += loss
    print("--------------------------------")
    print("Input      :", inputs)
    print("Expected   :", expected)
    print("z2_matrix, final output without activation ", z2_matrix)
    print("Prediction :", activation2_matrix)
    print("loss :", loss)

print("total_loss :  " , total_loss)
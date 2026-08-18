from activation import relu, sigmoid

from forward import forward_layer

from backpropogation import backward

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


print("============= Weight and biases =================")
print("hidden weight & bias")
print(hidden_weights, "\n", hidden_bias)
print("output weight and bias")
print(output_weights, "\n", output_bias)
print("==================================================")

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

learning_rate = 0.1


total_loss = 0


# taking random input say (0 , 1)
for inputs, expected in zip(X, Y):

    # FORWARD PASS

    z1_matrix, activation1_matrix = forward_layer(
        [inputs],
        hidden_weights,
        hidden_bias,
        sigmoid
    )

    z2_matrix, activation2_matrix = forward_layer(
        activation1_matrix,
        output_weights,
        output_bias,
        sigmoid
    )

    prediction = activation2_matrix[0][0]

    # LOSS
    

    loss = mse_loss(
        expected,
        prediction
    )

    # total_loss += loss
    # BACKPROPAGATION
    

    hidden_weights, output_weights, hidden_bias, output_bias =   backward(
        inputs,
        expected,
        z1_matrix,
        activation1_matrix,
        z2_matrix,
        activation2_matrix,
        hidden_weights,
        hidden_bias,
        output_weights,
        output_bias,
        learning_rate
    )



      

# well this is the perfect weight for out xor.........

# Result shape: 1x2
# [[-2.8898877811082087, -3.039253237286227]]
# [[-2.8898877811082087, -3.039253237286227]]
# Result shape: 1x1
# [[-2.7273419818345346]]
# [[-2.7273419818345346]]
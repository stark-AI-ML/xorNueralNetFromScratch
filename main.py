from activations import relu, sigmoid
from forward import initialize_weights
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
    random.uniform(-1, 1),
    random.uniform(-1, 1)
]

# Output layer (2 hidden neurons -> 1 output neuron)
output_weights = [
    [random.uniform(-1, 1)],
    [random.uniform(-1, 1)]
]

output_bias = [
    random.uniform(-1, 1)
]


# FORWARD PASS


for inputs, expected in zip(X, Y):

    hidden_output = forward_layer(
        inputs,
        hidden_weights,
        hidden_bias,
        relu
    )

    prediction = forward_layer(
        hidden_output,
        output_weights,
        output_bias,
        sigmoid
    )

    print("--------------------------------")
    print("Input      :", inputs)
    print("Expected   :", expected)
    print("Prediction :", prediction)
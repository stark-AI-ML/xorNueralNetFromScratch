from activation import sigmoid


def neuron(x1, x2, w1, w2, bias):
    """
    Calculate the weighted sum for one neuron:

        z = w1*x1 + w2*x2 + bias
    """
    z = w1 * x1 + w2 * x2 + bias
    return z


def check_dim(mat):
    print(f"Shape: {len(mat)} x {len(mat[0])}")


def matrix_multiply(A, B):
    """
    Matrix multiplication:

        A: M x N
        B: N x P
        result: M x P
    """

    if len(A[0]) != len(B):
        raise ValueError(
            "Invalid dimensions: columns of A "
            "must equal rows of B."
        )

    M = len(A)       # rows of A
    N = len(A[0])    # columns of A / rows of B
    P = len(B[0])    # columns of B

    result = [[0 for _ in range(P)] for _ in range(M)]

    for i in range(M):
        for j in range(P):
            for k in range(N):
                result[i][j] += A[i][k] * B[k][j]

    return result


def add_bias(Z, bias):
  

    if len(bias) != 1:
        raise ValueError("Bias should have exactly one row.")

    if len(Z[0]) != len(bias[0]):
        raise ValueError(
            "Number of bias values must equal "
            "number of neurons."
        )

    result = []



    for i in range(len(Z)):
        row = []

        for j in range(len(Z[0])):
            row.append(Z[i][j] + bias[0][j])

        result.append(row)

    return result




def apply_activation(A, fx):
    """
    Apply activation function to every value.
    """

    result = []

    for row in A:
        result.append([
            fx(value)
            for value in row
        ])

    return result


def mult_and_bias(X, W, bias):
    """
    Calculate:

        Z = X @ W + bias
    """

    Z = matrix_multiply(X, W)
    Z = add_bias(Z, bias)

    return Z


def forward_layer(X, W, bias, fx):
    """
    Forward pass through one neural-network layer.

        Z = X @ W + bias
        A = activation(Z)

    Returns:
        Z, A
    """

    Z = mult_and_bias(X, W, bias)
    A = apply_activation(Z, fx)

    return Z, A


# Test ------------------------------

# One input sample with two input features
X = [
    [0, 0]
]

# 2 inputs -> 2 neurons
W = [
    [1, 2],
    [3, 4]
]

# One bias for each neuron
bias = [
    [5, 10]
]

Z, A = forward_layer(X, W, bias, sigmoid)

print("Z =", Z)
print("A =", A)

def nueron(x1, x2, w1, w2, bias): 
    """ calculating : 
     
        z = w1*x1 + w2*x2 + bias 
    """

    z = w1*x1 + w2*x2 + bias

    return z;


def check_dim(mat):
    print(len(mat))      # Number of rows
    print(len(mat[0]))   # Number of columns

def multAndBias(A, B, bias):
    if len(A[0]) != len(B):
        raise ValueError("Invalid dimensions! Columns of A must equal rows of B.")

   
    M = len(A)       
    N = len(A[0])    
    P = len(B[0])    

   
    result = [[0 for _ in range(P)] for _ in range(M)]

   
    for i in range(M):          
        for j in range(P):      
            for k in range(N):  
                result[i][j] += A[i][k] * B[k][j]
               
            result[i][j] = result[i][j] + bias[i][0]
            # result[i][j] = fx(result[i][j])  // well we need z = w1x1 + w2x2 + bias later i.e each o/p [[matval]]
            #  for dL/dz 

    print(f"Result shape: {len(result)}x{len(result[0])}")
    print(result)
    return result

def applyActivation(A, fx):
    M = len(A)
    N = len(A[0])

    activated = []

    for i in range(M):
        row = []
        for j in range(N):
            row.append(fx(A[i][j]))
        activated.append(row)

    return activated






def forward_layer(nuerons_val, hidden_weights, bias, fx):

    # rows = len(nuerons_val)
    # columns = len(hidden_weights[0])

    #  nuerons shape : [1,2] , weight shape : [2,2] || [2,1]

    z_matrix = multAndBias(nuerons_val, hidden_weights, bias)
    
    activation_matrix = applyActivation(z_matrix,fx)
    print(z_matrix)

    return z_matrix, activation_matrix



#  testing my matrices and bias addtion nothing else usecase of this


# from activation import relu



# matA = [
#     [0], 
#     [0]
# ]

# matB = [
#     [1, 2], 
#     [3, 4]
# ]

# bias = [
#     [5], 
#     [10]
# ]

# data = forward_layer(matB, matA, bias, relu)

# print("data : ",  data); 

    
            

    
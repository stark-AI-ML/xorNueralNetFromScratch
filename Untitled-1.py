



def mult(A, B, bias):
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
               
            result[i][j] = result[i][j] +  bias[j][0]

    print(f"Result shape: {len(result)}x{len(result[0])}")
    print(result)

matA = [
    [1, 2], 
    [1, 2]
]

matB = [
    [1, 2], 
    [1, 2], 
]

bias = [
    [5], 
    [8]
]

mult(matA, matB, bias)
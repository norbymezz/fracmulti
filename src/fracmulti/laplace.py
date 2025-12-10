import numpy as np

def stehfest_coeff(N):
    V = np.zeros(N+1)
    for k in range(1, N+1):
        summ = 0.0
        for j in range(int((k+1)/2), min(k, N//2)+1):
            num = j**(N//2) * np.math.factorial(2*j)
            den = (np.math.factorial(N//2-j)
                   * np.math.factorial(j)
                   * np.math.factorial(j-1)
                   * np.math.factorial(k-j)
                   * np.math.factorial(2*j-k))
            summ += num/den
        V[k] = summ * ((-1)**(k+N//2))
    return V

def invert_stehfest_vec(func_hat, t, N=14):
    V = stehfest_coeff(N)
    ln2 = np.log(2.0)
    res = np.zeros_like(t, float)
    for idx, ti in enumerate(t):
        acc = 0.0
        for k in range(1, N+1):
            s = k * ln2 / ti
            acc += V[k] * func_hat(s)
        res[idx] = ln2/ti * acc
    return res

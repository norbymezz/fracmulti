import numpy as np

def lambda_block(mu, ct, k, s):
    return np.sqrt(mu * ct * s / k)

def R_self(mu, ct, k_I, k_O, h, L_I, L_O, s):
    lam_I = lambda_block(mu, ct, k_I, s)
    lam_O = lambda_block(mu, ct, k_O, s)
    coth_I = np.cosh(lam_I * L_I) / np.sinh(lam_I * L_I)
    coth_O = np.cosh(lam_O * L_O) / np.sinh(lam_O * L_O)
    term_I = (mu / (k_I * h)) * (1 / lam_I) * coth_I
    term_O = (mu / (k_O * h)) * (1 / lam_O) * coth_O
    return term_I + term_O

def R_cross(mu, ct, k_O, h, distance, s):
    lam_O = lambda_block(mu, ct, k_O, s)
    return (mu / (k_O * h)) * (1 / lam_O) * np.exp(-lam_O * distance)

def R_matrix(params, s):
    mu  = params["mu"]; ct  = params["ct"]; p_ini = params["p_ini"]
    h   = params["h"]; k_I = params["k_I"]; k_O = params["k_O"]
    L_I = params["L_I"]; L_O = params["L_O"]; D_list = params["D_list"]
    n = len(D_list)
    R = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                R[i,j] = R_self(mu, ct, k_I[i], k_O[i], h[i], L_I[i], L_O[i], s)
            else:
                Dij = abs(D_list[i] - D_list[j])
                R[i,j] = R_cross(mu, ct, k_O[i], h[i], Dij, s)
    return R

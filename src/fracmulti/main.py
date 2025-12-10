import numpy as np
from .physics import R_matrix

def p_hat_vec(s, q_vec, params):
    R = R_matrix(params, s)
    return R @ q_vec + params["p_ini"]/s

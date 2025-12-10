import streamlit as st
import numpy as np
from fracmulti.main import p_hat_vec
from fracmulti.laplace import invert_stehfest_vec

st.title("SPE-215031 Multiwell Analytical Model — Ozkan Pure Implementation")

mu = 0.02; ct = 1e-5; p_ini = 5000
h=[200,200]; k_I=[200e-6,200e-6]; k_O=[5e-6,5e-6]
L_I=[150,150]; L_O=[300,300]; D_list=[0,400]

params=dict(mu=mu, ct=ct, p_ini=p_ini, h=h, k_I=k_I, k_O=k_O,
            L_I=L_I, L_O=L_O, D_list=D_list)

q_vec = np.array([1.0, 0.0])

t_days = np.logspace(-3,3,200)
t_sec = t_days * 86400

def f_hat(s):
    return p_hat_vec(s, q_vec, params)

p_t = np.array([invert_stehfest_vec(lambda ss: f_hat(ss)[0], np.array([ti]))[0]
                for ti in t_sec])

st.loglog(t_days, p_t)
st.write("Curva pD(tD).")

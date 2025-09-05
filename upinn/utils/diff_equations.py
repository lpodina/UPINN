import numpy as np


def lotka(u, t, a, b, g, d):
    """Gradient for vanilla Lotka Volterra ODE."""
    x, y = u
    return [
        a * x - b * x * y,
        g * x * y - d * y
    ]

def logistic_growth(u, t, r, K, A, B):
    """Gradient for logistic growth equation (sample 2 from Diba's notes)"""
    N = u[0]
    return [
        r * N * (1 - N/K)# + A * N**2 / (B**2 + N**2)
    ]

def bead(u,t,b,g,r,w,m):
    '''Gradient for rotating bead on hoop (?) (sample 1 from Diba's notes)'''
    y1,y2 = u
    return [
        y2,
        (-b/(m*r))*y2 - (g/r)*np.sin(y1) + w**2*np.sin(y1)*np.cos(y1)
    ]


def bead_simpler(u,t,b,g,r,w,m):
    '''Gradient for rotating bead on hoop (?) (sample 1 from Diba's notes)'''
    y1,y2 = u
    return [
        y2,
        (-b/(m*r))*y2 - (g/r) + w**2*np.cos(y1)
    ]

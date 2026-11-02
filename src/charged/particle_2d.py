"""3.1 2D charged particle, eq. (4)."""

import numpy as np

from charged.common import System


def B_2d(x):
    raise NotImplementedError


def A_2d(x):
    raise NotImplementedError


def dA_2d(x):
    raise NotImplementedError


def U_2d(x):
    raise NotImplementedError


def gradU_2d(x):
    raise NotImplementedError


particle_2d = System(
    name="2D particle",
    B=B_2d, A=A_2d, dA=dA_2d, U=U_2d, gradU=gradU_2d,
    x0=np.array([0.0, 1.0, 0.1]),
    v0=np.array([0.09, 0.05, 0.20]),
)

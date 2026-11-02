"""3.2 Tokamak magnetic field, eq. (5), with U = 0."""

import numpy as np

from charged.common import System


def B_tok(x):
    raise NotImplementedError


def A_tok(x):
    raise NotImplementedError


def dA_tok(x):
    raise NotImplementedError


tokamak = System(
    name="Tokamak",
    B=B_tok, A=A_tok, dA=dA_tok,
    U=lambda x: 0.0,
    gradU=lambda x: np.zeros(3),
    x0=np.array([1.2, 0.0, 0.0]),
    v0=np.array([0.0, 4.816e-4, -2.059e-3]),
)

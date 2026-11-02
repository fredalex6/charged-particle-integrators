# %% [markdown]
# ### Boris method
#
# <!-- Kort forklaring: staggered grid, forventet orden 2, energioppførsel -->

# %%
import numpy as np

from charged.reference import reference_solution


def boris(system, h, N):
    """Boris method, eq. (6)-(9).

    v(-1/2) from a half step backward with reference_solution.
    Return velocities at integer steps: v(n) = (v(n+1/2) + v(n-1/2)) / 2.
    """
    raise NotImplementedError

# %% [markdown]
# ### Fourth-order symmetric multistep method
#
# <!-- Kort forklaring: eq. (10), bruker A og A' i stedet for B, Teorem 3.1 i [2] -->

# %%
import numpy as np

from charged.reference import reference_solution


def multistep(system, h, N, a=(-0.7, 0.1, 0.9)):
    """Fourth-order symmetric multistep method, eq. (10).

    Starting values x(0), ..., x(7) from reference_solution.
    v from the five-point central difference (not available at the last two steps).
    """
    raise NotImplementedError

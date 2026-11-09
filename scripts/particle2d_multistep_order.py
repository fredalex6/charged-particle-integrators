import numpy as np
import matplotlib.pyplot as plt
from time import perf_counter

from charged.preddy.particle_2d import Particle2D
from charged.preddy.multistep import symmetric_multistep_method
from scripts.make_reference import load_reference


T = 10**5; h_start = 0.1

particle_2d = Particle2D()
t_ref, x_ref, _ = load_reference("particle2d", T, h_start)

fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(17, 6))

N_reduced = 20_000
h = np.array([h_start / 2**i for i in range(3)])
errors = np.zeros(len(h))
perf_times = np.zeros(len(h))

# run the JIT-compiled method so the functions are compiled before use
# this is to avoid getting unaccurate performance estimations
symmetric_multistep_method(particle_2d, h_start, 10)

for i in range(3):
    start_time = perf_counter()

    h_i = h[i]
    N = round(T / h_i)
    x, v = symmetric_multistep_method(particle_2d, h_i, N)

    error = np.linalg.norm(x[::2**i] - x_ref, axis=1)
    end_time = perf_counter()

    time_taken = end_time - start_time # in seconds
    errors[i] = error[:N_reduced].max()
    perf_times[i] = time_taken

    print(f"h = {h_i:g}, time taken: {time_taken:.2f} s")

ax1.loglog(h, errors, label="symmetric multistep")
ax2.loglog(errors, perf_times)

for p in [2, 4]:
    ax1.loglog(h, errors[-1] * (h/h[-1])**p, "--", label=rf"$h^{p}$")

ax1.set_title(r"Particle 2D, error for symmetric multistep for $h_i = h_0 2^{-i} \quad i \in \{0, 1, 2\}$")
ax1.set_xlabel(r"$h$")
ax1.set_ylabel(r"$\max_n \|x_{(n)} - x_{\text{ref}}(t_n)\|_2$")
ax1.legend()

ax2.set_title(r"Particle 2D, symmetric multistep, work-precision diagram for $h_i = h_0 2^{-i} \quad i \in \{0, 1, 2\}$")
ax2.set_xlabel(r"error max, $e_i$")
ax2.set_ylabel(r"time used, $\tau_i$")

plt.tight_layout()
plt.show()


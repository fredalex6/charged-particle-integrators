import matplotlib.pyplot as plt
import numpy as np
from time import perf_counter

from scripts.make_reference import load_reference
from src.systems.particle_2d import Particle2D
from src.systems.tokamak import Tokamak

from src.integrators.boris import solve_boris
from src.integrators.multistep import symmetric_multistep_method

from pathlib import Path

T = 100000; h_start = 0.1

#system = Particle2D(); configuration = '2d'
system = Tokamak(); configuration = 'Tokamak'

if configuration == '2d':
    t_ref, x_ref, _ = load_reference("particle2d", T, h_start)
else:
    t_ref, x_ref, _ = load_reference("tokamak", T, h_start)


h = np.array([h_start / 2**i for i in range(3)])
errors_sm = np.zeros(len(h))
perf_times_sm = np.zeros(len(h))

# run the JIT-compiled method so the functions are compiled before use
# this is to avoid getting unaccurate performance estimations
symmetric_multistep_method(system, h_start, 10)

print('Symmetric multistep:')
for i, h_i in enumerate(h):
    N = round(T / h_i)
    
    start_time = perf_counter()    
    x, _ = symmetric_multistep_method(system, h_i, N)
    perf_times_sm[i] = perf_counter() - start_time

    errors_sm[i] = np.linalg.norm(x[-1] - x_ref[-1])

    print(f"h = {h_i:g}, time taken: {perf_times_sm[i]:.2f} s")

errors_bor = np.zeros(len(h))
perf_times_bor = np.zeros(len(h))

solve_boris(system, h_start, 10)

print('Boris:')
for i, h_i in enumerate(h):
    N = round(T / h_i)
    
    start_time = perf_counter()    
    _, x, _ = solve_boris(system, h_i, N)
    perf_times_sm[i] = perf_counter() - start_time

    errors_sm[i] = np.linalg.norm(x[-1] - x_ref[-1])

    print(f"h = {h_i:g}, time taken: {perf_times_sm[i]:.2f} s")

fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=2, figsize=(17, 6))
fig.suptitle(f'{configuration} - order and efficiency')

ax1[0].loglog(h, errors_bor, 'o-', color = 'blue')
ax1[0].loglog(h, errors_bor[-1]  * (h / h[-1])**2, '--', label = r'$h^2$')
ax1[0].set(title = 'Boris - convergence', xlabel = 'Step sizes', ylabel = 'Position error')
ax1[0].legend()

ax1[1].loglog(errors_bor, perf_times_bor, 'o-', color = 'blue')
ax1[1].set(title = 'Boris - work-precision', xlabel = 'Position error', ylabel = 'Runtime (s)')

ax2[0].loglog(h, errors_sm, 'o-', color = 'orange')
ax2[0].loglog(h, errors_sm[-1] * (h / h[-1])**4, '--', label = r'$h^2$')
ax2[0].set(title = 'Multistep - convergence', xlabel = 'Step sizes', ylabel = 'Position error')
ax2[0].legend()

ax2[1].loglog(errors_sm, perf_times_sm, 'o-', color = 'orange')
ax2[1].set(title = 'Multistep - work-precision', xlabel = 'Position error', ylabel = 'Runtime (s)')

plt.tight_layout()

#chatgpt
figure_dir = Path("results/figures")
figure_dir.mkdir(parents=True, exist_ok=True)
model_name = type(system).__name__.lower()
fig.savefig(figure_dir / f"compare_order_and_efficiency_{model_name}.png", dpi=300)
#chatgpt
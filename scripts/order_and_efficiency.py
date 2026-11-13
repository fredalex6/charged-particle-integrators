import matplotlib.pyplot as plt
import numpy as np
from time import perf_counter

from src.reference import reference_solution
from src.systems.particle_2d import Particle2D
from src.systems.tokamak import Tokamak

from src.integrators.boris import solve_boris
from src.integrators.multistep import symmetric_multistep_method
from src.integrators.rk4 import solve_rk4

from pathlib import Path

def order_and_efficiency(configuration: str, T, h_start):
    if configuration == 'tokamak':
        system = Tokamak()
    elif configuration == 'particle2d':
        system = Particle2D()
    else:
        raise ValueError('System must be either "particle2d" or "tokamak"')

    x_ref, _ = reference_solution(system, np.array([T]))
        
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

        print(f"    h = {h_i:g}, time taken: {perf_times_sm[i]:.4f} s")

    errors_bor = np.zeros(len(h))
    perf_times_bor = np.zeros(len(h))

    solve_boris(system, h_start, 10)

    print('Boris:')
    for i, h_i in enumerate(h):
        start_time = perf_counter()    
        _, x, _ = solve_boris(system, h_i, T)
        perf_times_bor[i] = perf_counter() - start_time

        errors_bor[i] = np.linalg.norm(x[-1] - x_ref[-1])

        print(f"    h = {h_i:g}, time taken: {perf_times_bor[i]:.4f} s")

    errors_rk4 = np.zeros(len(h))
    perf_times_rk4 = np.zeros(len(h))

    solve_rk4(system, h_start, 10)

    print('RK4:')
    for i, h_i in enumerate(h):
        start_time = perf_counter()
        _, x, _ = solve_rk4(system, h_i, T)
        perf_times_rk4[i] = perf_counter() - start_time

        errors_rk4[i] = np.linalg.norm(x[-1] - x_ref[-1])

        print(f"    h = {h_i:g}, time taken: {perf_times_rk4[i]:.4f} s")

    fig, (ax1, ax2, ax3) = plt.subplots(nrows=3, ncols=2, figsize=(17, 9), sharex = 'col', sharey = 'col')
    fig.suptitle(f"{configuration} - order and efficiency (T = {T:g})")

    ax1[0].loglog(h, errors_bor, 'o-', color = 'blue')
    for p in [2, 4]:
        ax1[0].loglog(h, errors_bor[-1] * (h / h[-1])**p, '--', label = rf'$h^{p}$')
        
    ax1[0].set(title = 'Boris - convergence', xlabel = 'Step sizes', ylabel = 'Position error')
    ax1[0].legend()

    ax1[1].loglog(errors_bor, perf_times_bor, 'o-', color = 'blue')
    ax1[1].set(title = 'Boris - work-precision', xlabel = 'Position error', ylabel = 'Runtime (s)')

    ax2[0].loglog(h, errors_sm, 'o-', color = 'orange')
    for p in [2, 4]:
        ax2[0].loglog(h, errors_sm[-1] * (h / h[-1])**p, '--', label = rf'$h^{p}$')
    ax2[0].set(title = 'Multistep - convergence', xlabel = 'Step sizes', ylabel = 'Position error')
    ax2[0].legend()

    ax2[1].loglog(errors_sm, perf_times_sm, 'o-', color = 'orange')
    ax2[1].set(title = 'Multistep - work-precision', xlabel = 'Position error', ylabel = 'Runtime (s)')

    ax3[0].loglog(h, errors_rk4, 'o-', color = 'green')
    for p in [2, 4]:
        ax3[0].loglog(h, errors_rk4[-1] * (h / h[-1])**p, '--', label = rf'$h^{p}$')
    ax3[0].set(title = 'RK4 - convergence', xlabel = 'Step sizes', ylabel = 'Position error')
    ax3[0].legend()

    ax3[1].loglog(errors_rk4, perf_times_rk4, 'o-', color = 'green')
    ax3[1].set(title = 'RK4 - work-precision', xlabel = 'Position error', ylabel = 'Runtime (s)')

    orders_bor = np.log2(errors_bor[:-1] / errors_bor[1:])
    orders_sm = np.log2(errors_sm[:-1] / errors_sm[1:])
    orders_rk4 = np.log2(errors_rk4[:-1] / errors_rk4[1:])

    print("\nObserved convergence orders")
    for i in range(len(h) - 1):
        print(f"h = {h[i]:g} -> {h[i + 1]:g}")
        print(f"    Boris:     {orders_bor[i]:.2f} (expected 2)")
        print(f"    Multistep: {orders_sm[i]:.2f} (expected 4)")
        print(f"    RK4:       {orders_rk4[i]:.2f} (expected 4)")
    
    plt.tight_layout()

    model_folder = "2d" if configuration == "particle2d" else "3d"
    figure_dir = Path("results") / "figures" / "order_and_efficiency" / model_folder
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / f"{configuration}_order_and_efficiency.png", dpi=300)
    plt.show()
        

if __name__ == "__main__":
    order_and_efficiency("particle2d", T=1000, h_start=0.1)
    order_and_efficiency("tokamak", T=1000, h_start=0.1)

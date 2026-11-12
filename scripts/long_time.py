import matplotlib.pyplot as plt
import numpy as np

from scripts.make_reference import load_reference
from src.systems.particle_2d import Particle2D
from src.systems.tokamak import Tokamak

from src.integrators.boris import solve_boris
from src.integrators.multistep import symmetric_multistep_method
from src.integrators.rk4 import solve_rk4

from pathlib import Path

def long_time(configuration: str, T: float, h: float):
    N = round(T / h)
    t_eval = h * np.arange(N + 1)
    
    if configuration == 'tokamak':
        system = Tokamak()
    elif configuration == 'particle2d':
        system = Particle2D()
    else:
        raise ValueError('System must be either "particle2d" or "tokamak" ')
    
    model = type(system).__name__
    _, x_ref, _ = load_reference(configuration, T, h)

    x_symmetric_multistep, v_symmetric_multistep = symmetric_multistep_method(system, h, N)
    _, x_boris, v_boris = solve_boris(system, h, T)
    _, x_rk4, v_rk4 = solve_rk4(system, h, T)

    x1_sm, x2_sm, x3_sm = x_symmetric_multistep.T
    x1_bor, x2_bor, x3_bor = x_boris.T
    x1_rk4, x2_rk4, x3_rk4 = x_rk4.T

    R_sm = np.sqrt(x1_sm**2 + x2_sm**2)
    R_bor = np.sqrt(x1_bor**2 + x2_bor**2)
    R_rk4 = np.sqrt(x1_rk4**2 + x2_rk4**2)

    model_folder = "2d" if configuration == "particle2d" else "tokamak"
    figure_dir = Path("results") / "figures" / "long_time" / model_folder
    figure_dir.mkdir(parents=True, exist_ok=True)

    # x1 vs. x2
    fig_xy, ax1 = plt.subplots(1, 3, sharex=True, sharey=True, layout="constrained")

    ax1[0].plot(x1_sm, x2_sm, color="orange")
    ax1[1].plot(x1_bor, x2_bor, color="blue")
    ax1[2].plot(x1_rk4, x2_rk4, color="green")
    ax1[0].set(title="Multistep", xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
    ax1[1].set(title="Boris", xlabel="$x_1$", aspect="equal")
    ax1[2].set(title="RK4", xlabel="$x_1$", aspect="equal")
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig_xy.suptitle(f"{model} — $x_1$ vs. $x_2$")
    fig_xy.savefig(figure_dir / f"{configuration}_trajectory.png", dpi=300)

    # Position error
    error_sm = np.linalg.norm(x_symmetric_multistep - x_ref, axis=1)
    error_bor = np.linalg.norm(x_boris - x_ref, axis=1)
    error_rk4 = np.linalg.norm(x_rk4 - x_ref, axis=1)

    fig_error, ax_error = plt.subplots(layout="constrained")
    ax_error.semilogy(t_eval, error_sm, color="orange", label="Multistep")
    ax_error.semilogy(t_eval, error_bor, color="blue", label="Boris")
    ax_error.semilogy(t_eval, error_rk4, color="green", label="RK4")
    ax_error.set(xlabel="$t_n$", ylabel="Position error")
    ax_error.legend()
    fig_error.suptitle(f"{model} — Position error over time")
    fig_error.savefig(figure_dir / f"{configuration}_position_error.png", dpi=300)

    # Energy change
    E_sm = system.energy(x_symmetric_multistep, v_symmetric_multistep)
    E_bor = system.energy(x_boris, v_boris)
    E_rk4 = system.energy(x_rk4, v_rk4)
    E_start = system.energy(system.x_init, system.v_init)

    e_sm = abs(E_sm - E_start)
    e_bor = abs(E_bor - E_start)
    e_rk4 = abs(E_rk4 - E_start)

    fig_energy, ax2 = plt.subplots(3, 1, sharex=True, sharey=True, layout="constrained")
    ax2[0].semilogy(t_eval[2:-2], e_sm[2:-2], color="orange")
    ax2[1].semilogy(t_eval[2:-2], e_bor[2:-2], color="blue")
    ax2[2].semilogy(t_eval[2:-2], e_rk4[2:-2], color="green")
    ax2[0].set(title="Multistep", ylabel="$|E_n - E_0|$")
    ax2[1].set(title="Boris", ylabel="$|E_n - E_0|$")
    ax2[2].set(title="RK4", xlabel="$t_n$", ylabel="$|E_n - E_0|$")
    fig_energy.suptitle(f"{model} — Energy change over time")
    fig_energy.savefig(figure_dir / f"{configuration}_energy_change.png", dpi=300)

    # R vs. x3 for Tokamak
    if configuration == "tokamak":
        fig_rz, ax_rz = plt.subplots(layout="constrained")
        ax_rz.plot(R_sm, x3_sm, color="orange", label="Multistep")
        ax_rz.plot(R_bor, x3_bor, color="blue", label="Boris")
        ax_rz.plot(R_rk4, x3_rk4, color="green", label="RK4")
        ax_rz.set(xlabel=r"$R = \sqrt{x_1^2 + x_2^2}$", ylabel="$x_3$")
        ax_rz.legend()
        fig_rz.suptitle("Tokamak — $R$ vs. $x_3$")
        fig_rz.savefig(figure_dir / "tokamak_orbit.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    long_time("particle2d", T=100_000, h=0.1)
    long_time("tokamak", T=100_000, h=0.1)

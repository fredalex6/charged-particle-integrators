"""Code for generating and saving reference data files, created with Claude."""

from pathlib import Path
import numpy as np

from src.systems.tokamak import Tokamak
from src.systems.particle_2d import Particle2D
from src.reference import reference_solution


problems = {"tokamak": Tokamak, "particle2d": Particle2D}


def reference_file(name: str, T: int, h: float, folder="results"):
    return Path(folder) / f"ref_{name}_T{T:g}_h{h:g}.npz"


def make_reference(name: str, T: int, h: float, folder="results", overwrite=False):
    file = reference_file(name, T, h, folder)
    if file.exists() and not overwrite:
        print(f"{file} already exists")
        return file

    problem = problems[name]()
    N = round(T / h)
    t_eval = h * np.arange(N + 1)

    x_ref, v_ref = reference_solution(problem, t_eval, rtol=1e-12, atol=1e-12)

    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file, t=t_eval, x=x_ref, v=v_ref, T=T, h=h)
    print(f"Saved {file}")
    return file


def load_reference(name, T, h, folder="results"):
    with np.load(reference_file(name, T, h, folder)) as data:
        return data["t"], data["x"], data["v"]


if __name__ == "__main__":
    make_reference("tokamak", T=10**5, h=0.1)
    make_reference("particle2d", T=10**5, h=0.1)
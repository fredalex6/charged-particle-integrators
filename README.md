# Charged Particle Integrators

This project simulates the motion of a charged particle in static electromagnetic fields using three numerical methods: the Boris method, classical Runge–Kutta 4 and a fourth-order symmetric multistep method.

The methods are tested on a 2D charged particle and on a tokamak magnetic field, and compared on long-time trajectories, global error, energy conservation, convergence order and efficiency.

The report is a Jupyter notebook, `report.ipynb`, assembled from the text in `report/` and the code in `src/` and `experiments/`.

## Run

Install the dependencies:

```bash
uv sync
```

Run the individual experiments with:

```bash
uv run python experiments/abc.py
```

Build the report and check that it runs from top to bottom:

```bash
uv run python build_notebook.py
uv run jupyter execute report.ipynb --inplace
```

The order of the notebook is defined by `PARTS` in `build_notebook.py`.

## Structure

```
src/charged/
  common.py        System class, energy and method signature
  particle_2d.py   2D charged particle (Section 3.1)
  tokamak.py       tokamak magnetic field (Section 3.2)
  reference.py     solve_ivp reference solution and starting values
  boris.py         Boris method (Section 4.1)
  rk4.py           Runge–Kutta 4 (Section 4.2)
  multistep.py     symmetric multistep method (Section 4.3)
  person1/         personal drafts, removed at the end
  person2/
  person3/
experiments/       one script per task (A, B, C)
report/            report text not tied to a single code file
```

## Authors

- Frederik Alexander Ådlandsvik
- Kristoffer Eide
- Samuel Vasshus

TMA4215 – Numerical Mathematics, Autumn 2026
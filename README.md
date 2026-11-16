# Charged Particle Integrators

Simulation of a charged particle in static electromagnetic fields using three numerical methods: the Boris method, classical Runge–Kutta 4 and a fourth-order symmetric multistep method. The methods are tested on a 2D charged particle and on a tokamak magnetic field, and compared on long-time behaviour, global error, energy conservation, convergence order and efficiency.

The report is the Jupyter notebook [`report.ipynb`](report.ipynb) in the project root.

## Setup

The project uses [uv](https://docs.astral.sh/uv/). Install the dependencies from the project root:

```bash
uv sync
```

## Running

All commands are run from the project root, and the scripts are run as modules (`-m`) so that the imports from `src` and `scripts` resolve.

1. Generate the reference solutions (required by `long_time` and the report). This solves up to $T = 10^5$ with `solve_ivp` at tolerance $10^{-12}$, so it takes a while. The files are saved to `results/`:

   ```bash
   uv run python -m scripts.make_reference
   ```

2. Run the experiments. Figures are saved to `results/figures/`:

   ```bash
   uv run python -m scripts.long_time
   uv run python -m scripts.order_and_efficiency
   ```

3. Open `report.ipynb` in VS Code or Jupyter with the `.venv` kernel and run it from top to bottom.

## Structure

```
src/systems/       2D particle and tokamak fields
src/integrators/   Boris, RK4 and symmetric multistep
src/reference.py   reference solution with solve_ivp
scripts/           reference data and experiments used in the report
```

## Authors

- Frederik Alexander Ådlandsvik
- Kristoffer Eide
- Samuel Vasshus

TMA4215 – Numerical Mathematics, Autumn 2026

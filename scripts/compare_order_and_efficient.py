import matplotlib.pyplot as plt
import numpy as np

from scripts.make_reference import load_reference, problems
from src.integrators.boris import solve_boris
from src.integrators.multistep import symmetric_multistep_method



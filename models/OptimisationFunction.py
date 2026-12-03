from nubo.test_functions import TestFunction
from torch import Tensor
import torch
from DOFModel import MassSpringDamper, MassSpringDamperSystem

WALL_CONNECT_SPRING = 100 #N/m
WALL_FORCE = 1 #N
WALL_CONNECT_DAMPER = 1 #Ns/m
WALL_MASS = 1 # kg

class SpringMaximisation(TestFunction):
    def __init__(self, n_dof: int = 3):
        self.n_dof = n_dof
        self.n_free_dof = n_dof - 1
        nf = self.n_free_dof
        d = 2 * nf

        # bounds: shape (2, d) -> row 0 lower, row 1 upper where it limits the search
        # k c tensor limits
        lower = torch.tensor( [1.]*nf + [0.01]*nf)
        upper = torch.tensor( [100000.]*nf + [10]*nf)
        self.bounds = torch.stack([lower, upper])

        # super().__init__(dims=d, bounds=bounds,minimise=False) # settings from parent TestFunction in NUBO class

    def eval(self, x: Tensor) -> Tensor:
        x = torch.atleast_2d(x) # 2d bactch of designs where dim 1 is a config, dim 2 is parameters
        n = self.n_dof
        nf = n-1
        results = torch.zeros(x.shape[0], dtype=x.dtype)

        for i, row in enumerate(x):
            k, c = row[:nf], row[nf:]

            model = MassSpringDamper(
                DOF = n,
                masses = [WALL_MASS] * n,
                springs = [WALL_CONNECT_SPRING] + k.tolist(),
                dampers = [WALL_CONNECT_DAMPER] + c.tolist(),
                forces = [WALL_FORCE] + [0] * nf
            )
            system = MassSpringDamperSystem(model)
            system.calculate_SS_system(display=False)
            final_mass_KE = system.KE[-1]
            results[i] = final_mass_KE 
        return results
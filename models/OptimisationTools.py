import torch
from nubo.models import GaussianProcess, fit_gp
from nubo.acquisition import UpperConfidenceBound
from nubo.optimisation import single
from nubo.utils import gen_inputs
from gpytorch.likelihoods import GaussianLikelihood
from OptimisationFunction import SpringMaximisation
import matplotlib.pyplot as plt
import math

n_dof = 3
func = SpringMaximisation(n_dof=n_dof)   
dims = 2 * func.n_free_dof   # k,c                                      
bounds = func.bounds

iters = 50

x_train = gen_inputs(num_points=dims*5, num_dims=dims, bounds=bounds)
y_train = func(x_train)

for iter in range(iters):
    likelihood = GaussianLikelihood()
    gp = GaussianProcess(x_train, y_train, likelihood=likelihood)
    fit_gp(x_train, y_train, gp=gp, likelihood=likelihood, lr=0.1, steps=200)

    acq = UpperConfidenceBound(gp=gp, beta=1.96**2)
    x_new, _ = single(func=acq, method="L-BFGS-B", bounds=bounds, num_starts=5)

    y_new = func(x_new)

    x_train = torch.vstack((x_train, x_new))
    y_train = torch.hstack((y_train, y_new))

    if y_new > torch.max(y_train[:-1]):
        print(f"New best at evaluation {len(y_train)}: \t "
              f"Inputs: {x_new.numpy().reshape(dims).round(4)}, \t "
              f"Outputs: {y_new.numpy().round(4)}")

best = torch.argmax(y_train)
print("Best design:", x_train[best], "KE:", y_train[best])
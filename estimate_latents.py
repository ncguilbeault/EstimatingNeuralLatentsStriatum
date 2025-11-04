import numpy as np
import plotly.express as px

import ssm.inference
import ssm.learning
import ssm.neural_latents.utils
import ssm.neural_latents.plotting

import os
import torch
from scipy import signal

import argparse

def gaussian_kernel(size, sigma):
    """Returns a 1D Gaussian kernel."""
    x = torch.linspace(-size // 2, size // 2, size)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    return kernel

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="./data/StriatalNeuropixelRecordings/", help="Path to data folder containing spike counts and position data")
    parser.add_argument("--num_neurons", type=int, default=564, help="Number of neurons")
    parser.add_argument("--num_latents", type=int, default=10, help="Number of latent dimensions")
    parser.add_argument("--plot", action="store_true", help="Whether to plot the results")
    args = parser.parse_args()

    data_path = args.data_path
    num_neurons = args.num_neurons
    num_latents = args.num_latents
    do_plot = args.plot

    # Load spike counts and position data
    spike_counts = np.fromfile(os.path.join(data_path, "spike_counts.bin"), dtype=np.float64).reshape((-1, num_neurons))
    position = np.fromfile(os.path.join(data_path, "position.bin"), dtype=np.float64).reshape((-1, 2))

    kernel_size = 5
    sigma = 1

    smooth_spike_counts = torch.tensor(spike_counts).T.unsqueeze(0)
    smooth_spike_counts = torch.nn.functional.pad(smooth_spike_counts, (kernel_size // 2, kernel_size // 2), mode='reflect')
    kernel = gaussian_kernel(kernel_size, sigma).view(1, 1, kernel_size).to(torch.float64)
    kernelExpanded = kernel.expand(smooth_spike_counts.shape[1], 1, kernel_size)
    smooth_spike_counts = torch.nn.functional.conv1d(
        input=smooth_spike_counts,
        weight=kernelExpanded,
        padding=0,
        groups=smooth_spike_counts.shape[1],
    ).numpy().squeeze().T
    smooth_spike_counts = np.sqrt(smooth_spike_counts + 0.5)

    if do_plot:
        fig = px.line(x=position.T[0, 10000:10100], y=position.T[1, 10000:10100])
        fig.show()

    if do_plot:
        fig = px.imshow(x = np.arange(1000), y = np.arange(564), img = spike_counts[:1000, :].T, height=400, width=800, aspect="auto", labels={"x": "Time Bin", "y": "Neuron"})
        fig.show()

    if do_plot:
        fig = px.imshow(x = np.arange(1000), y = np.arange(564), img = smooth_spike_counts[:1000, :].T, height=400, width=800, aspect="auto", labels={"x": "Time Bin", "y": "Neuron"})
        fig.show()

    # estimation initial conditions
    sigma_B = 0.1
    sigma_Z = 0.1
    sigma_Q = 0.1
    sigma_R = 0.1
    sigma_m0 = 0.1
    sigma_V0 = 0.1

    # estimation parameters
    max_iter = 5
    tol = 0.1
    vars_to_estimate = {"B": True, "Q": True, "Z": True, "R": True,
                        "m0": True, "V0": True, }
    
    np.random.seed(0)

    B0 = np.diag(np.random.normal(loc=0, scale=sigma_B, size=num_latents))
    Z0 = np.random.normal(loc=0, scale=sigma_Z, size=(num_neurons, num_latents))
    Q0 = np.diag(np.abs(np.random.normal(loc=0, scale=sigma_Q, size=num_latents)))
    R0 = np.diag(np.abs(np.random.normal(loc=0, scale=sigma_R, size=num_neurons)))
    m0_0 = np.random.normal(loc=0, scale=sigma_m0, size=num_latents)
    V0_0 = np.diag(np.abs(np.random.normal(loc=0, scale=sigma_V0, size=num_latents)))

    optim_res = ssm.learning.em_SS_LDS(
        y=smooth_spike_counts[:10000].T, B0=B0, Q0=Q0, Z0=Z0, R0=R0,
        m0_0=m0_0, V0_0=V0_0, max_iter=max_iter, tol=tol,
        vars_to_estimate=vars_to_estimate,
    )
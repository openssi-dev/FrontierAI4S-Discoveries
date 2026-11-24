"""Bounded local-orientation F8 increment, shared by training and serving."""
import torch


def eighth_increment(state, values, scale=.01):
    # Clone these views before the caller writes state[4] in place.
    concentration = state[0].real.clone().clamp_min(1e-8)
    f2 = state[1].clone()
    alignment = (f2.abs() / concentration).clamp(0, 1)
    direction = torch.complex(values[0].tanh(), values[1].tanh())
    phase = torch.exp(4j * torch.angle(f2))
    return scale * concentration * alignment.pow(4) * phase * direction

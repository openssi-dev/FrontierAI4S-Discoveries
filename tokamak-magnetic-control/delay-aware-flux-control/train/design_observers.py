"""Fit the three published observer designs on supplied plant linearisations."""

import argparse
from pathlib import Path

import numpy as np

from lqd import design
from vlin import Plant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('linearisations', nargs=3, type=Path)
    args = parser.parse_args()
    arrays = {}
    for delay, (path, noise, disturbance) in enumerate(zip(
        args.linearisations, (300.0, 100.0, 300.0), (100.0, 30.0, 30.0)
    )):
        plant = Plant(str(path), truth=True, model=str(args.model))
        fitted = design(plant, delay, 1e8, noise, 1500.0, disturbance)
        arrays.update({f'{key}{delay}': fitted[key] for key in 'ABCKL'})
    np.savez(args.output, **arrays)


if __name__ == '__main__':
    main()

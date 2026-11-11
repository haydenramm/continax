"""
Command line tools for the project. These include making the argument parser (which has so many arguments that it didn't really make sense to do it elsewhere),
and the loading of the configuration from the JSON file, which I hope to deprecate at some point in the future.
"""

import argparse
import json
import os


def generate_argparser() -> argparse.ArgumentParser:
    """Creates argument parser object for the experimental run.

    @returns parser: Custom instance of the argument parser class.
    """

    parser = argparse.ArgumentParser(
        description="Main function for running the continual learning pipeline."
    )

    parser.add_argument("--data", "-d", default="./data", type=str)
    parser.add_argument("--downsample", default=None, type=int)
    parser.add_argument("--rseed", default=42, type=int)

    parser.add_argument("--batchsize", "-b", default=256, type=int)

    parser.add_argument(
        "--ewc", action="store_true", help="Run EWC for selected datasets."
    )
    parser.add_argument(
        "--ewc-lamda", default=None, type=int, help="Hyperparameter for EWC."
    )

    parser.add_argument(
        "--vcl", action="store_true", help="Run VCL for selected datasets."
    )
    parser.add_argument(
        "--coresetfraction",
        default=None,
        type=float,
        help="Fraction of dataset given to the coreset.",
    )
    parser.add_argument(
        "--coresetnumber",
        default=None,
        type=float,
        help="Size of coreset in absolute terms.",
    )

    parser.add_argument(
        "--vogn", action="store_true", help="Run VOGN for selected datasets."
    )

    parser.add_argument(
        "--gem", action="store_true", help="Run GEM for selected datasets."
    )

    parser.add_argument(
        "--smnist",
        action="store_true",
        help="Run CL task for Split MNIST datasets.",
    )
    parser.add_argument(
        "--pmnist",
        action="store_true",
        help="Run CL task for Permuted MNIST datasets.",
    )
    parser.add_argument(
        "--ptasks",
        default=None,
        type=int,
        help="Number of permutated MNIST tasks we want.",
    )

    return parser


def load_configuration(
    config_path: str | os.PathLike = "./config/configuration.json",
) -> dict:
    """Loads hyperparameter configuration from JSON file.

    @param config_path: Path to .JSON configuration file.
    @returns d: Configuration information as a dictionary.
    """
    with open(config_path, "r") as f:
        d = json.load(f)
    return d

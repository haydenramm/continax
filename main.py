"""
Main function for running the continual learning task for selected algorithms.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from turn_and_face_the_strange.algorithms import *
from turn_and_face_the_strange.models.net import MLP
from turn_and_face_the_strange.utils.cl_tools import (
    generate_argparser,
    load_configuration,
)
from turn_and_face_the_strange.utils.data_pipeline import get_dataloader_dict

torch.use_deterministic_algorithms(True)

ALGORITHM_DICT: dict[str, Algorithm] = {
    "EWC": EWC,
    "VOGN": VOGN,
    "VCL": VCL,
    "GEM": GEM,
}


def seed_everything(seed: int):
    # Make everything reproducible
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def run_algorithm(
    dataloader_dict: list[DataLoader], device, d: dict, algorithm_key: str, **kwargs
) -> None:
    """Runs EWC training regimen for split + permuted MNIST.

    @param dataloader_dict: Dictionary of dataloader objects for the continual learning tasks
    @param device:          Device onto which we cast data.
    @param d:               Dictionary of configuration information.
    """

    # Initialize MLP model

    my_model = MLP()
    my_model.to(device=device)

    algorithm: Algorithm = ALGORITHM_DICT[algorithm_key]

    algorithm = algorithm(model=my_model, dataloader_dict=dataloader_dict, **kwargs)
    algorithm.run_continual_learning_loop(
        epochs_per_task=d["EPOCHS_PER_TASK"], device=device
    )


def select_and_run_algorithms(args, dataloader_dict, d, device):

    if args.ewc:
        print("Running EWC ...")
        lamda = args.ewc_lamda
        if lamda is None:
            raise ValueError("Error: no value of lamda specified for EWC.")
        run_algorithm(
            dataloader_dict=dataloader_dict,
            device=device,
            d=d,
            algorithm_key="EWC",
            lamda=lamda,
        )

    if args.vcl:
        print("Running VCL ...")
        run_algorithm(
            dataloader_dict=dataloader_dict,
            device=device,
            d=d,
            algorithm_key="VCL",
            coreset_number=args.coresetnumber,
            coreset_fraction=args.coresetfraction,
        )

    if args.vogn:
        print("Running VOGN ...")
        run_algorithm(
            dataloader_dict=dataloader_dict, device=device, d=d, algorithm_key="VOGN"
        )

    if args.gem:
        print("Running GEM ...")
        run_algorithm(
            dataloader_dict=dataloader_dict, device=device, d=d, algorithm_key="GEM"
        )


# --------------------- #
def main():

    parser = generate_argparser()
    args = parser.parse_args()
    d = load_configuration()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    seed_everything(seed=args.rseed)

    if args.pmnist:
        key = "pmnist"
        dataloader_dict = get_dataloader_dict(
            key,
            batch_size=args.batchsize,
            ptasks=args.ptasks,
            seed=args.rseed,
            downsample_size=args.downsample,
        )
        select_and_run_algorithms(args, dataloader_dict, d, device)

    if args.smnist:
        key = "smnist"
        dataloader_dict = get_dataloader_dict(
            key,
            batch_size=args.batchsize,
            indices=d["INDICES"],
            downsample_size=args.downsample,
        )
        select_and_run_algorithms(args, dataloader_dict, d, device)


if __name__ == "__main__":
    main()

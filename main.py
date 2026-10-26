import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from turn_and_face_the_strange.algorithms.ewc import EWC
from turn_and_face_the_strange.models.net import MLP
from turn_and_face_the_strange.utils.cl_tools import (
    generate_argparser,
    load_configuration,
)
from turn_and_face_the_strange.utils.data_pipeline import (
    get_permuted_mnist_dataset,
    get_split_mnist_dataset,
    get_vanilla_mnist_dataset,
)


def run_ewc(
    vanilla_mnist_dataset: Dataset,
    run_permuted_mnist: bool,
    run_split_mnist: bool,
    d: dict,
):
    """Runs EWC training regimen for split + permuted MNIST.

    @param vanilla_mnist_dataset: Raw MNIST training set without splitting / permutations.
    @param run_permuted_mnist: If true, we will run the permuted MNIST regime.
    @param run_split_mnist: If true, we will run the split MNIST regime.
    @param d: Dictionary of configuration information.
    """

    # Initialize MLP model
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    my_model = MLP(layer_sizes=d["LAYER_SIZES"], activation_key="relu")
    my_model.to(device=device)

    if run_split_mnist:
        mnist_split_dataloaders = [
            DataLoader(
                get_split_mnist_dataset(
                    mnist_dataset=vanilla_mnist_dataset, indices=idxs
                )
            )
            for idxs in d["INDICES"]
        ]
        ewc_split_MNIST = EWC(
            model=my_model, dataloaders=mnist_split_dataloaders, lamda=d["LAMDA"]
        )
        ewc_split_MNIST.run_continual_learning_loop(
            epochs_per_task=d["EPOCHS_PER_TASK"]
        )

    if run_permuted_mnist:
        min_seed = 41
        max_seed = 47
        permutation_seeds = np.arange(min_seed, max_seed, step=1)
        mnist_permuted_dataloaders = [
            DataLoader(get_permuted_mnist_dataset(seed=ps)) for ps in permutation_seeds
        ]

        ewc_permuted_MNIST = EWC(model=my_model, dataloaders=mnist_permuted_dataloaders)
        ewc_permuted_MNIST.run_continual_learning_loop(
            epochs_per_task=d["EPOCHS_PER_TASK"], device=device
        )


def run_vogn(d):
    raise NotImplementedError


def run_vcl(d):
    raise NotImplementedError


def main():

    parser = generate_argparser()
    args = parser.parse_args()
    data_path = args.d

    # Make everything reproducible
    torch.manual_seed(args.rseed)
    np.random.seed(args.rseed)

    vanilla_mnist = get_vanilla_mnist_dataset(data_path=data_path)
    d = load_configuration()

    if args.ewc:
        print("Running EWC ...")
        run_ewc(
            vanilla_mnist=vanilla_mnist,
            permute_mnist=args.permutedmnist,
            split_mnist=args.splitmnist,
            d=d,
        )

    if args.vcl:
        print("Running VCL ...")
        run_vcl(d=d)

    if args.vogn:
        print("Running VOGN ...")
        run_vogn(d=d)


if __name__ == "__main__":
    main()

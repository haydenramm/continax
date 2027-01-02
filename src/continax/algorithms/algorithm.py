import os
from abc import ABC, abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import optax
from torch.utils.data import DataLoader

from continax.benchmarks.timing import timer


class Algorithm(ABC):
    """Algorithm abstract base class. All continual learning algorithms are children of this class, and accept
    a dictionary of dataloader objects, a model, and an optimizer at initialization.

    Attributes:
        algorithm_name (str):   String identifier for current algorithm.
        model (eqx.Module):     Jax PyTree representing the model to be trained by the algorithm.
        dataloader_dict (dict): Dictionary of dataloaders, keyed by an integer index denoting each task.
        opt (callable):         Instance of an optax optimizer function used to update the model parameters.
        stats (dict):           Dictionary of loss and accuracy statistics for each task at each epoch.
    """

    model: eqx.Module
    algorithm_name: str

    def __init__(
        self,
        model: eqx.Module,
        dataloader_dict: dict[DataLoader],
        optimizer: callable,
        *,
        model_state: tuple | None = None,
    ) -> None:
        """Initialization function for the Algorithm base class.

        Args:
            model (eqx.Module):     A deep learning model pytree to be optimized across multiple tasks.
            dataloader_dict (dict): A dictionary of dataloaders, with integer keys indexing the task number, and value objects
                                    being instances of the dataloader class.
            optimizer (callable):   Optimizer object from the optax library, e.g. optax.adam.
            model_state (tuple):    State object for maintaining track of the internal state of a model. Relevant if the
                                    model contains stateful layers.
        """
        super().__init__()
        self.model = model
        self.model_state = model_state
        self.dataloader_dict = dataloader_dict
        self.opt = optimizer

        # Dictionary used to store accuracy and loss for each task.
        self.stats = {
            k: {"accs": [], "losses": []} for k in range(len(dataloader_dict))
        }

    @staticmethod
    @eqx.filter_jit
    def evaluate_step(model, model_state, imgs):
        logits, _ = jax.vmap(model, in_axes=(0, None), axis_name="batch")(
            imgs, model_state
        )
        return logits

    def validate_single_task(self, loader: DataLoader) -> tuple[float, float]:
        """Performs validation on a single task's dataloader object. Used to check performance on a certain task
        when training on another one.

        Args:
            loader (DataLoader): Dataloader object for the task on which we perform validation. This can be a previously
                                 observed task, or a future task on which we haven't yet trained.

        Returns:
            acc (float):  Task accuracy as a fraction between 0.0 and 1.0 on the previous task.
            loss (float): Gross mean batch loss loss on the previous task as a float.
        """
        acc = 0.0
        loss = 0.0

        # Iterate over batches in dataloader.s
        for imgs, labels in loader:
            y = self.one_hot(labels)
            logits = self.evaluate_step(self.model, self.model_state, imgs)

            acc += jax.jit(jnp.mean)(jnp.argmax(logits, 1) == jnp.argmax(y, 1))

            loss += jax.jit(jnp.mean)(optax.softmax_cross_entropy(logits, y))

        # Take mean of accuracy and loss across batches.
        acc = acc / len(loader)
        loss = loss / len(loader)
        return (acc, loss)

    def validate_tasks(self, excluded_idx: int | None = None) -> None:
        """Loop for performing validation on all tasks except the current task. This includes both
        future and previous tasks.

        Args:
            excluded_idx (int): Index of the current task, which we will exclude from the validation loop.
        """

        # Loop through all other tasks.
        for j in range(len(self.dataloader_dict)):
            if j != excluded_idx:
                acc_j, loss_j = self.validate_single_task(
                    loader=self.dataloader_dict[j]
                )

                # Append loss and accuracy at current epoch to stats attribute.
                self.stats[j]["accs"].append(acc_j)
                self.stats[j]["losses"].append(loss_j)

    def one_hot(self, labels: jax.Array):
        """Method for encoding target labels as one-hot vectors.

        Args:
            labels (jax.Array): Target (ground-truth) labels that are not one-hot encoded.

        Returns:
            out (jax.Array): Ground truth labels as one-hot encoded vectors.
        """
        return jax.nn.one_hot(labels, self.model.cfg.layer_sizes[-1])

    @staticmethod
    @eqx.filter_jit
    def ce_loss(
        model: eqx.Module,
        X: jax.Array,
        y: jax.Array,
        model_state: tuple | None = None,
    ) -> tuple[float, tuple[float, tuple]]:
        """Cross-entropy loss function.

        Args:
            model (eqx.Module):  Model on which we are performing optimization.
            X (jax.Array):       Samples from the training set.
            y (jax.Array):       One-hot encoded ground truth labels for the samples from the dataset.
            model_state (tuple): Internal model state object for stateful layers in Equinox.

        Returns:
            loss (float):       Loss on the samples.
            acc (float):        Classification accuracy across the samples.
            new_model_state (tuple):
        """
        logits, new_model_state = jax.vmap(
            model, in_axes=(0, None), out_axes=(0, None), axis_name="batch"
        )(X, model_state)
        acc = jnp.mean(jnp.argmax(logits, 1) == jnp.argmax(y, 1))
        return jnp.mean(optax.softmax_cross_entropy(logits, y)), (acc, new_model_state)

    @abstractmethod
    def train_single_task(self, idx: int, loader: DataLoader, epochs: int) -> None:
        """Performs validation on a single task's dataloader object. Used to check performance on a certain task
        when training on another one.

        Args:
            idx (int):
            loader (DataLoader):   Dataloader object for the task on which we perform validation. This can be a previously
                                   observed task, or a future task on which we haven't yet trained.
            epochs (int):          Number of epochs (complete passes through all batches in the dataset) performed for optimization
                                   on a single task.
        """

    def visualize_performance(
        self, dset_name: str, save_path: str | os.PathLike | None = None
    ) -> None:
        """Method for visualizing the performance of the algorithm on each task for each epoch after
        optimization has concluded.

        Args:
            dset_name (str): Name of the dataset, to be displayed.
            save_path (str | os.PathLike | None): Path at which we will save the image (if a path is supplied).
        """

        np.random.seed(0)

        def get_color():
            return np.random.uniform(size=(3,))

        # Define font sizes
        FONT_SIZE = 16
        TITLE_FONT_SIZE = 18

        plt.rcParams["font.sans-serif"] = ["Times"]
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.size"] = FONT_SIZE
        plt.rcParams["axes.titlesize"] = TITLE_FONT_SIZE
        plt.rcParams["axes.labelsize"] = FONT_SIZE
        plt.rcParams["xtick.labelsize"] = FONT_SIZE
        plt.rcParams["ytick.labelsize"] = FONT_SIZE

        fig, axs = plt.subplots(figsize=(16, 9), ncols=1, nrows=1)
        title = f"Accuracy for Each Task in {dset_name} for {self.algorithm_name}"
        fig.suptitle(title)

        # Plot losses and accuracies across tasks
        xs = jnp.arange(sum(self.epochs))
        for i in range(len(self.stats)):
            color = get_color()
            accs = jnp.array(self.stats[i]["accs"])
            with mpl.rc_context({"lines.linewidth": 4}):
                axs.plot(xs, accs, label=f"Task {i} acc.", color=color)
            axs.fill_between(
                xs, y1=jnp.zeros_like(accs), y2=accs, alpha=0.3, color=color
            )

        # Plot task boundaries as vertical dashed lines
        axs.vlines(
            x=0,
            ymin=0,
            ymax=1,
            linestyles="--",
            color="r",
        )
        for j in range(len(self.epochs) - 1):
            offset = sum(self.epochs[:j])
            axs.vlines(
                x=offset + self.epochs[j], ymin=0, ymax=1, linestyles="--", color="r"
            )
        offset = sum(self.epochs[: len(self.epochs) - 1])
        axs.vlines(
            x=offset + self.epochs[len(self.epochs) - 1],
            ymin=0,
            ymax=1,
            linestyles="--",
            color="r",
            label="Task boundaries",
        )

        axs.spines["right"].set_visible(False)
        axs.spines["left"].set_visible(False)
        axs.spines["top"].set_visible(False)
        axs.legend()
        axs.set_xlabel("Epoch Number")
        axs.set_xticks(xs)
        axs.set_ylabel("Accuracy")
        axs.grid(color="w")
        axs.set_facecolor((0.0, 0.0, 0.0, 0.1))
        fig.tight_layout()

        if save_path is not None:
            plt.savefig(fname=save_path, dpi=300)

        plt.show()

    def save_model(self, path: str | os.PathLike) -> None:
        """Method for saving the leaves of the model as a binary.

        Args:
            path (str | os.Pathlike): Path at which we want to save the model. This is the
                                      full path (including the model name) for the binary file.
        """
        eqx.tree_serialise_leaves(path_or_file=path, pytree=self.model)

    @timer
    def run_continual_learning_loop(self, epochs: int | list) -> eqx.Module:
        """Public method for running optimization of model across all tasks.

        Args:
            epochs (int):       Either an integer specifying the number of epochs for training on each
                                task, or a list, with one entry per task, where each entry tells us how long
                                to train on each task.

        Returns:
            model (eqx.Module): The model PyTree, after optimization across all tasks has been performed.
        """

        no_tasks = len(self.dataloader_dict)
        if isinstance(epochs, int):
            epochs = [epochs for i in range(no_tasks)]
        if isinstance(epochs, list) and len(epochs) != len(self.dataloader_dict):
            raise ValueError(
                "If passing epoch numbers as list, list have same number of entries as tasks in the dataloader."
            )

        self.validate_tasks()
        for i, loader in self.dataloader_dict.items():
            print(f"task {i}")
            current_accs, current_losses = self.train_single_task(i, loader, epochs[i])
            self.stats[i]["accs"] += current_accs
            self.stats[i]["losses"] += current_losses

        self.epochs = epochs

    def get_model(self):
        return self.model

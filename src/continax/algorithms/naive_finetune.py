import equinox as eqx
import jax
import jax.numpy as jnp
from torch.utils.data import DataLoader

from continax.algorithms import Algorithm


class NaiveFinetune(Algorithm):
    """Naive finetuning algorithm, wherein subsequent tasks are learned via optimization without any form of mitigation. This,
    along with the Joint algorithm implementation, is meant to serve as a baseline for algorithms to be compared against.

    Attributes:
        algorithm_name (str):   String identifier for current algorithm.
        model (eqx.Module):     Jax PyTree representing the model to be trained by the algorithm.
        dataloader_dict (dict): Dictionary of dataloaders, keyed by an integer index denoting each task.
        opt (callable):         Instance of an optax optimizer function used to update the model parameters.
        stats (dict):           Dictionary of loss and accuracy statistics for each task at each epoch.
    """

    algorithm_name: str = "NaiveFinetune"

    def __init__(
        self,
        model: eqx.Module,
        dataloader_dict: dict,
        optimizer: callable,
        *,
        model_state: tuple | None = None,
    ) -> None:
        """Initialization function for the Naive Finetune algorithm. Identical to the initialization
        function for the Algorithm base class.

        Args:
            model (eqx.Module):     A deep learning model pytree to be optimized across multiple tasks.
            dataloader_dict (dict): A dictionary of dataloaders, with integer keys indexing the task number, and value objects
                                    being instances of the dataloader class.
            optimizer (callable):   Optimizer object from the optax library, e.g. optax.adam.
        """
        super().__init__(model, dataloader_dict, optimizer, model_state=model_state)

    def train_single_task(
        self, idx: int, loader: DataLoader, epochs: int
    ) -> tuple[list, list]:
        """Performs validation on a single task's dataloader object. Used to check performance on a certain task
        when training on another one.

        Args:
            idx (int):
            loader (DataLoader):   Dataloader object for the task on which we perform validation. This can be a previously
                                   observed task, or a future task on which we haven't yet trained.
            epochs (int):          Number of epochs (complete passes through all batches in the dataset) performed for optimization
                                   on a single task.

        Returns:
            current_accs (list):   Task accuracies at each epoch as a fraction between 0.0 and 1.0 on the previous task.
            current_losses (list): Gross mean batch loss at each epoch on the current task.
        """

        @eqx.filter_jit
        def step_ce(
            model: eqx.Module,
            opt_state: tuple,
            model_state: tuple,
            imgs: jax.Array,
            labels: jax.Array,
        ) -> tuple[eqx.Module, tuple, float, float]:
            """Optimization step for CE loss.

            Args:
                model (eqx.Module):         PyTree of model to be optimized.
                opt_state (tuple):          Tuple / named tuple state object which tracsk the internal state of the optimizmation processs
                model_state (tuple):
                imgs (jax.Array):           Arrays from the batch of training data used for the optimization step.
                labels (jax.Array):         Ground truth labels for data in the batch.

            Returns:
                updated_model (eqx.Module): Updated model PyTree after a single optimization step.
                opt_state (tuple):              Updated named tuple tracking the internal state of the optimizer.
                model_state (tuple):
                batch_loss (float):         Gross loss across the batch as a floating point value.
                acc (float):                Accuracy as a fraction between 0.0 and 1.0.
            """
            (batch_loss, (acc, model_state)), g = eqx.filter_value_and_grad(
                self.ce_loss, has_aux=True
            )(model, imgs, labels, model_state)
            updates, opt_state = self.opt.update(g, opt_state)
            return (
                eqx.apply_updates(model, updates),
                opt_state,
                model_state,
                batch_loss,
                acc,
            )

        current_accs = []
        current_losses = []

        opt_state = self.opt.init(eqx.filter(self.model, eqx.is_array))
        for epoch in range(1, epochs + 1):
            loss = 0.0
            epoch_acc = 0.0

            for imgs, labels in loader:
                labels = self.one_hot(labels)

                self.model, opt_state, self.model_state, batch_loss, acc = step_ce(
                    self.model, opt_state, self.model_state, imgs, labels
                )

                loss += jnp.mean(batch_loss)
                epoch_acc += acc

            self.validate_other_tasks(idx)

            epoch_acc = epoch_acc / len(loader)
            loss = loss / len(loader)
            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch} -- loss: {loss:.4f}, acc: {epoch_acc:.4f}")

            current_accs.append(epoch_acc)
            current_losses.append(loss)

        return current_accs, current_losses

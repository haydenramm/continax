import equinox as eqx
import jax
import jax.numpy as jnp
from torch.utils.data import DataLoader

from continax.algorithms import Algorithm


class EWC(Algorithm):
    """Implementation of the Elastic Weight Consolidation (EWC) algorithm as per Kirkpatrick et al. (2017).

    Attributes:
        algorithm_name (str):   String identifier for current algorithm.
        model (eqx.Module):     Jax PyTree representing the model to be trained by the algorithm.
        dataloader_dict (dict): Dictionary of dataloaders, keyed by an integer index denoting each task.
        opt (callable):         Instance of an optax optimizer function used to update the model parameters.
        stats (dict):           Dictionary of loss and accuracy statistics for each task at each epoch.
        old_models (list):      List of previous model pytrees, kept in order to calculate the EWC penalty.
        lam (float):            Hyperparameter which scales the EWC penalty.
    """

    algorithm_name: str = "EWC"

    def __init__(
        self,
        model: eqx.Module,
        dataloader_dict: dict,
        optimizer: callable,
        *,
        lam: float,
        model_state: tuple | None = None,
    ) -> None:
        """Initialization function for the EWC algorithm class.

        Args:
            model (eqx.Module):     Jax PyTree representing the model to be trained by the algorithm.
            dataloader_dict (dict): Dictionary of dataloaders, keyed by an integer index denoting each task.
            optimizer (callable):   Instance of an optax optimizer function used to update the model parameters.
            lam (float):            Hyperparameter which scales the EWC penalty.
        """
        super().__init__(model, dataloader_dict, optimizer, model_state=model_state)
        self.lam = lam
        self.old_models = []

    @staticmethod
    @eqx.filter_jit
    def ewc_penalty(
        model: eqx.Module, old_model: eqx.Module, fisher_diag: eqx.Module, lam: float
    ) -> float:
        """Calculates a single EWC term by calculating the squared L2 norm of the different between two model vectors.

        Args:
            model (eqx.Module):       Model PyTree for the current iteration of the model which we are optimizing.
            old_model (eqx.Module):   Model PyTree for the model at a previous training stage (i.e. after the conclusion)
                                      of training on a previous task.
            fisher_diag (eqx.Module): Diagonal approximation to the Fisher Information Matrix.
            lam (float):              Hyperparameter which scales the EWC penalty.

        Returns:
            penalty (float):          EWC penalty of the loss function for the two models.
        """

        model_params, _ = eqx.partition(model, eqx.is_array)
        old_model_params, _ = eqx.partition(old_model, eqx.is_array)
        penalty = jax.tree.map(
            lambda f, t, ot: jnp.sum(f * (t - ot) ** 2),
            fisher_diag,
            model_params,
            old_model_params,
        )
        return 0.5 * lam * sum(jax.tree.leaves(penalty))

    def train_single_task(self, idx: int, loader: DataLoader, epochs: int) -> None:
        """Performs optimization over a single task, using the (training) dataloader from that task.

        Args:
            idx (int):           Integer index used as a key (identifier) for the current task.
            loader (DataLoader): DataLoader object containing training examples for the current task.
            epochs (int):        Number of epochs for which we will perfom optimization on the task.
        """

        @staticmethod
        @eqx.filter_jit
        def calculate_fisher_diag(
            model: eqx.Module, model_state: tuple, X: jax.Array, y: jax.Array
        ) -> eqx.Module:
            """Computes the diagonal approximation to the Fisher Information Matrix. Note that this is NOT
            the quote-unquote 'empirical Fisher' sometimes seen in literature (here, the ground truth labels
            are used).

            Args:
                model (eqx.Module):       Model PyTree of the model for whom we are computing the diagonal
                                          approximation to the Fisher Information Matrix.
                model_state (tuple):
                X (jax.Array):            Training samples used to calculated the diagnonal FIM.
                y (jax.Array):            One-hot encoded ground truth labels for the selected
                                          training examples.

            Returns:
                fisher_diag (eqx.Module): Diagonal approximation to FIM, using squared gradients.
            """
            g, (_, model_state) = eqx.filter_grad(self.ce_loss, has_aux=True)(
                model, X, y, model_state
            )
            fisher_diag = jax.tree.map(lambda g: g * g, g)
            return fisher_diag, model_state

        @eqx.filter_jit
        def step_without_ewc(
            model: eqx.Module,
            opt_state: tuple,
            model_state: tuple,
            imgs: jax.Array,
            labels: jax.Array,
        ) -> tuple[eqx.Module, tuple, float, float]:
            """Optimization step without EWC calculation (i.e. for gradient descent on the first task).

            Args:
                model (eqx.Module): Model PyTree of the model which we are optimizing in this
                                    gradient descent step.
                opt_state (tuple):  Tuple (named tuple) internal state object for Optax optimizers.
                model_state (tuple):
                imgs (jax.Array):   Training examples used to compute gradient descent step.
                labels (jax.Array): Ground truth training labels for selected examples.

            Returns
                model (eqx.Module): Model PyTree immediately after optimization step.
                state (tuple):      Tuple (named tuple) internal state object for Optax optimizers.
                ce_loss (float):    Cross-entropy loss for the batch, as a single floating point value.
                acc (float):        Classification accuracy across the batch as a fraction between 0 and 1.
            """
            ((ce_loss, (acc, model_state)), ce_g) = eqx.filter_value_and_grad(
                self.ce_loss, has_aux=True
            )(model, imgs, labels, model_state)
            updates, opt_state = self.opt.update(ce_g, opt_state)

            return (
                eqx.apply_updates(model, updates),
                opt_state,
                model_state,
                ce_loss,
                acc,
            )

        @eqx.filter_jit
        def step_with_ewc(
            model: eqx.Module,
            old_models: list,
            opt_state: tuple,
            model_state: tuple,
            imgs: jax.Array,
            labels: jax.Array,
            lam: float,
        ) -> tuple[eqx.Module, tuple, float, float]:
            """Optimization step with EWC calculation (i.e. for gradient descent on tasks other than the first).

            Args:
                model (eqx.Module): Model PyTree of the model which we are optimizing in this
                                    gradient descent step.
                opt_state (tuple):      Tuple (named tuple) internal state object for Optax optimizers.
                model_state (tuple):
                imgs (jax.Array):   Training examples used to compute gradient descent step.
                labels (jax.Array): Ground truth training labels for selected examples.

            Returns
                model (eqx.Module): Model PyTree immediately after optimization step.
                state (tuple):      Tuple (named tuple) internal state object for Optax optimizers.
                ce_loss (float):    Cross-entropy loss for the batch, as a single floating point value.
                acc (float):        Classification accuracy across the batch as a fraction between 0 and 1.
            """

            # First calculate ce loss and ce gradients
            ((ce_loss, (acc, model_state)), ce_g) = eqx.filter_value_and_grad(
                self.ce_loss, has_aux=True
            )(model, imgs, labels, model_state)

            ewc_g = jax.tree.map(lambda p: 0, eqx.partition(model, eqx.is_array))[0]
            ewc_losses = []
            for om in old_models:
                fisher_diag, model_state = calculate_fisher_diag(
                    om, model_state, imgs, labels
                )
                ewc_loss, ewc_gi = eqx.filter_value_and_grad(self.ewc_penalty)(
                    model, om, fisher_diag, lam
                )
                ewc_losses.append(ewc_loss)
                ewc_g = jax.tree.map(lambda cg, g: cg + g, ewc_g, ewc_gi)

            # Aggregate losses and gradients, backpropagate.
            total_loss = sum(ewc_losses) + ce_loss
            total_g = jax.tree.map(lambda cg, eg: cg + eg, ce_g, ewc_g)
            updates, opt_state = self.opt.update(total_g, opt_state)
            return (
                eqx.apply_updates(model, updates),
                opt_state,
                model_state,
                total_loss,
                acc,
            )

        current_accs = []
        current_losses = []

        opt_state = self.opt.init(eqx.filter(self.model, eqx.is_array))
        for epoch in range(1, epochs + 1):
            loss = 0.0
            epoch_acc = 0.0

            # TRAIN ON CURRENT TASK
            for imgs, labels in loader:
                y = self.one_hot(labels)

                if len(self.old_models) == 0:
                    self.model, opt_state, self.model_state, batch_loss, acc = (
                        step_without_ewc(
                            self.model, opt_state, self.model_state, imgs, y
                        )
                    )
                else:
                    self.model, opt_state, self.model_state, batch_loss, acc = (
                        step_with_ewc(
                            self.model,
                            self.old_models,
                            opt_state,
                            self.model_state,
                            imgs,
                            y,
                            lam=self.lam,
                        )
                    )

                loss += batch_loss
                epoch_acc += acc

            self.validate_other_tasks(idx)

            epoch_acc = epoch_acc / len(loader)
            loss = loss / len(loader)
            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch} --- loss: {loss:.4f}, acc: {epoch_acc:.4f}")

            current_accs.append(epoch_acc)
            current_losses.append(loss)

        self.old_models.append(self.model)

        return current_accs, current_losses

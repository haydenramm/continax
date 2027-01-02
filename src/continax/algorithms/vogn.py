import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import lax

from continax.algorithms import VariationalAlgorithm
from continax.benchmarks.timing import timer


class VOGNCfg(eqx.Module):
    """Configuration class for storing hyperparameter settings for the VOGN algorithm.

    Attributes:
        alpha (float): Learning rate (step size) for gradient descent step. This is analogous to the
                       role of the learning rate in vanilla deep learning algorithms (e.g. SDG).
        beta1 (float): Momentum parameter for updates to the non-bias-corrected mean parameter during
                       gradient descent.
        beta2 (float): Momentum parameter for updates to the variance parameters during gradient descent.
        mc_sample_no (int): Number of stochastic samples taken of the gradients (and hence squared gradients) during
                            gradient descent steps.
        gamma (float): "External damping factor" hyperparameter. Effectively serves to reduce the size of the steps during
                        gradient descent.
        tau_init (float): "Tempering parameter" implemented by the original authors, which is warmed up from 0 to 1 during
                          gradient descent. This is justified empirically by the authors when trying to recover behaviour
                          of the ADAM algorithm.
        tau_final (float):
        delta (float):
        alpha_schedule (list):
        N (int):
    """

    alpha: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    mc_sample_no: int = 5
    gamma: float = 1e-3
    tau_init: float = 0.1
    tau_final: float = 1
    delta: float = 0.5
    alpha_schedule: list[int] | None = None
    N: int = 60000


class VOGN(VariationalAlgorithm):
    """Implementation of the Variational Online Gauss Newton (VOGN) algorithm, as described in Osawa et al. (2019) and Khan et al. (2018).

    **IMPORTANT**: VOGN is a gradient descent algorithm. Any optax optimizer instance passed to the VOGN algorithm class will not be used
    during gradient descent.

    Attributes:
        algorithm_name (str):   String identifier for current algorithm.
        model (eqx.Module):     Jax PyTree representing the model to be trained by the algorithm.
        dataloader_dict (dict): Dictionary of dataloaders, keyed by an integer index denoting each task.
        opt (callable):         Instance of an optax optimizer function used to update the model parameters.
        stats (dict):           Dictionary of loss and accuracy statistics for each task at each epoch.
        mus (eqx.Module):       Mean-field-Gaussian estimates for the mean of each parameter's univarate Gaussian.
        sigmas (eqx.Module):    Mean-field-Gaussian estimates for the standard deviation of each parameter's univarate Gaussian.
    """

    algorithm_name: str = "VOGN"

    def __init__(
        self,
        model: eqx.Module,
        dataloader_dict: dict,
        optimizer: callable,
        *,
        vogn_cfg: dict | VOGNCfg | None = None,
        model_state: tuple | None = None,
    ):

        super().__init__(model, dataloader_dict, optimizer, model_state=model_state)

        if vogn_cfg is None:
            self.cfg = VOGNCfg()
        else:
            self.cfg = vogn_cfg

        if self.cfg is None:
            raise TypeError("CFG is none")

        self.mus = jax.tree.map(
            lambda p: jnp.zeros_like(p), eqx.filter(self.model, eqx.is_array)
        )
        self.ss = jax.tree.map(
            lambda p: jnp.zeros_like(p), eqx.filter(self.model, eqx.is_array)
        )
        self.ms = jax.tree.map(
            lambda p: jnp.zeros_like(p), eqx.filter(self.model, eqx.is_array)
        )

        self.alpha = self.cfg.alpha
        self.tau = self.cfg.tau_init

    @staticmethod
    @eqx.filter_jit
    def get_gradients(
        mus_and_sigmas: tuple,
        model_pytree: eqx.Module,
        mc_sample_no: int,
        ce_loss: callable,
        model_state,
        X: jax.Array,
        y: jax.Array,
        key: jax.Array,
    ):

        (mus, sigmas) = mus_and_sigmas

        cumulative = (
            jax.tree.map(lambda p: jnp.zeros_like(p), mus),
            jax.tree.map(lambda p: jnp.zeros_like(p), mus),
            model_state,
        )

        def sample_gradients(cumulative, key):
            model_state = cumulative[2]
            sampled_model_parameters = jax.tree.map(
                lambda m, s: m + jr.normal(key=key, shape=s.shape) * s**0.5,
                mus,
                sigmas,
            )
            model_params, model_static = eqx.partition(model_pytree, eqx.is_array)
            model_params = jax.tree.map(
                lambda sp, p: sp, sampled_model_parameters, model_params
            )
            sampled_model = eqx.combine(model_params, model_static)
            ((loss, model_state), gradient) = eqx.filter_value_and_grad(
                ce_loss, has_aux=True
            )(sampled_model, X, y, model_state)

            avg_gradient = jax.tree.map(
                lambda cg, g: cg + g / mc_sample_no, cumulative[0], gradient
            )
            avg_squared_gradient = jax.tree.map(
                lambda sg, g: sg + g**2 / mc_sample_no, cumulative[1], gradient
            )

            return (avg_gradient, avg_squared_gradient, model_state), loss

        keys = jr.split(jr.key(key), mc_sample_no)
        cumulative, losses = lax.scan(sample_gradients, init=cumulative, xs=keys)

        average_losses = jnp.mean(losses)
        avg_gradient = cumulative[0]
        avg_squared_gradient = cumulative[1]
        model_state = cumulative[2]

        return avg_gradient, avg_squared_gradient, average_losses, model_state

    @staticmethod
    @eqx.filter_jit
    def _decay_alpha(alpha):
        return alpha / 10

    @staticmethod
    @eqx.filter_jit
    def _move_tau(ti, tf, epoch, n_epochs):
        return ((tf - ti) / n_epochs) * epoch + ti

    def validate_single_task(self, loader):
        loss = 0.0
        for imgs, labels in loader:
            batch_loss = 0.0
            y = self.one_hot(labels)

            keys = jr.split(jr.key(0), self.cfg.mc_sample_no)
            self.vs = jax.tree.map(
                lambda s: (
                    (
                        self.cfg.N
                        * (s + self.cfg.delta * self.cfg.tau_final * self.cfg.N**-1)
                    )
                    ** -1
                ),
                self.ss,
            )
            for i in range(self.cfg.mc_sample_no):
                k = keys[i]

                sampled_model_parameters = jax.tree.map(
                    lambda m, v, k=k: (
                        m + jr.normal(key=k, shape=v.shape) * jnp.sqrt(v + 1e-8) ** 0.5
                    ),
                    self.mus,
                    self.vs,
                )
                model_params, model_static = eqx.partition(self.model, eqx.is_array)
                model_params = jax.tree.map(
                    lambda sp, p: sp, sampled_model_parameters, model_params
                )
                sampled_model = eqx.combine(model_params, model_static)
                sampled_model_loss, _ = self.ce_loss(
                    sampled_model, imgs, y, self.model_state
                )
                batch_loss += sampled_model_loss / self.cfg.mc_sample_no

            # Average batch loss over model sample number.
            loss += batch_loss

        loss = loss / len(loader)
        return loss

    def train_single_task(self, idx, loader, epochs):

        @eqx.filter_jit
        def step(mus, sigmas, ms, X, y, model_state, key, *, cfg, tau, N):
            avg_grads, avg_squared_grads, average_losses, model_state = (
                self.get_gradients(
                    (mus, sigmas),
                    self.model,
                    cfg.mc_sample_no,
                    self.ce_loss,
                    model_state,
                    X,
                    y,
                    key,
                )
            )

            delta_twiddle = tau * cfg.delta * N**-1
            ms = jax.tree.map(
                lambda m, mu, g: cfg.beta1 * m + (delta_twiddle * mu + g),
                ms,
                mus,
                avg_grads,
            )
            ss = jax.tree.map(
                lambda s, sg: (1 - tau * cfg.beta2) * s + cfg.beta2 * sg,
                sigmas,
                avg_squared_grads,
            )
            mus = jax.tree.map(
                lambda mu, s, m: mu - cfg.alpha * m / (delta_twiddle + s + cfg.gamma),
                mus,
                ss,
                ms,
            )

            return (mus, ss, ms), model_state, average_losses

        current_losses = []

        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0

            for imgs, labels in loader:
                key = int(time.time_ns() - round(time.time_ns()))
                y = jax.nn.one_hot(labels, self.model.cfg.layer_sizes[-1])
                (self.mus, self.ss, self.ms), self.model_state, batch_loss = step(
                    self.mus,
                    self.ss,
                    self.ms,
                    imgs,
                    y,
                    self.model_state,
                    key,
                    cfg=self.cfg,
                    tau=self.tau,
                    N=self.cfg.N,
                )

                epoch_loss += batch_loss

            if (
                self.cfg.alpha_schedule is not None
                and epoch % self.cfg.alpha_schedule == 0
            ):
                self.alpha = self._decay_alpha(self.alpha)

            self.tau = self._move_tau(
                self.cfg.tau_init, self.cfg.tau_final, epoch, epochs
            )

            epoch_loss = epoch_loss / len(loader)
            self.validate_tasks(excluded_idx=idx)

            if epoch == 1 or epoch % 5 == 0:
                print(f"Loss at epoch {epoch}: {epoch_loss}")

            current_losses.append(epoch_loss)

        print(len(current_losses))
        return current_losses

    @timer
    def run_continual_learning_loop(self, epochs):
        no_tasks = len(self.dataloader_dict)

        if isinstance(epochs, int):
            epochs = [epochs for i in range(no_tasks)]
        if isinstance(epochs, list) and len(epochs) != len(self.dataloader_dict):
            raise ValueError(
                "If passing epoch nu mbers as list, list have same number of entries as tasks in the dataloader."
            )

        self.validate_tasks()
        for i, loader in self.dataloader_dict.items():
            print(f"Task {i}")

            current_losses = self.train_single_task(
                idx=i, loader=loader, epochs=epochs[i]
            )

            self.stats[i]["losses"] += current_losses

        print(self.stats)

        self.epochs = epochs

        self.vs = jax.tree.map(
            lambda s: (
                (self.cfg.N * (s + self.cfg.delta * self.tau * self.cfg.N**-1)) ** -1
            ),
            self.ss,
        )
        self.sigmas = jax.tree.map(lambda v: jnp.sqrt(v + 1e-8), self.vs)

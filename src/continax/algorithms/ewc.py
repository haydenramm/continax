import equinox as eqx
import jax
import jax.numpy as jnp

from continax.algorithms import Algorithm


class EWC(Algorithm):
    algorithm_name: str = "EWC"

    def __init__(
        self,
        model: eqx.Module,
        dataloader_dict: dict,
        optimizer,
        *,
        lam: float,
    ):
        super().__init__(model, dataloader_dict, optimizer)
        self.lam = lam
        self.old_models = []

    @staticmethod
    @eqx.filter_jit
    def ewc_penalty(model, old_model, fisher_diag, lam):

        model_params, _ = eqx.partition(model, eqx.is_array)
        old_model_params, _ = eqx.partition(old_model, eqx.is_array)
        penalty = jax.tree.map(
            lambda f, t, ot: jnp.sum(f * (t - ot) ** 2),
            fisher_diag,
            model_params,
            old_model_params,
        )
        return 0.5 * lam * sum(jax.tree.leaves(penalty))

    def train_single_task(self, idx, loader, epochs):

        @staticmethod
        @eqx.filter_jit
        def calculate_fisher_diag(model, X, y):
            g, _ = eqx.filter_grad(self.ce_loss, has_aux=True)(model, X, y)
            fisher_diag = jax.tree.map(lambda g: g * g, g)
            return fisher_diag

        @eqx.filter_jit
        def step_without_ewc(model, state, imgs, labels):
            (ce_loss, acc), ce_g = eqx.filter_value_and_grad(
                self.ce_loss, has_aux=True
            )(model, imgs, labels)
            updates, state = self.opt.update(ce_g, state)

            return eqx.apply_updates(model, updates), state, ce_loss, acc

        @eqx.filter_jit
        def step_with_ewc(model, old_models: list, state, imgs, labels, lam):

            # First calculate ce loss and ce gradients
            (ce_loss, acc), ce_g = eqx.filter_value_and_grad(
                self.ce_loss, has_aux=True
            )(model, imgs, labels)

            ewc_g = jax.tree.map(lambda p: 0, eqx.partition(model, eqx.is_array))[0]
            ewc_losses = []
            for om in old_models:
                fisher_diag = calculate_fisher_diag(om, imgs, labels)
                ewc_loss, ewc_gi = eqx.filter_value_and_grad(self.ewc_penalty)(
                    model, om, fisher_diag, lam
                )
                ewc_losses.append(ewc_loss)
                ewc_g = jax.tree.map(lambda cg, g: cg + g, ewc_g, ewc_gi)

            # Aggregate losses and gradients, backpropagate.
            total_loss = sum(ewc_losses) + ce_loss
            total_g = jax.tree.map(lambda cg, eg: cg + eg, ce_g, ewc_g)
            updates, state = self.opt.update(total_g, state)
            return eqx.apply_updates(model, updates), state, total_loss, acc

        current_accs = []
        current_losses = []

        state = self.opt.init(eqx.filter(self.model, eqx.is_array))
        for epoch in range(1, epochs + 1):
            loss = 0.0
            epoch_acc = 0.0

            # TRAIN ON CURRENT TASK
            for imgs, labels in loader:
                y = self.one_hot(labels)

                if len(self.old_models) == 0:
                    self.model, state, batch_loss, acc = step_without_ewc(
                        self.model, state, imgs, y
                    )
                else:
                    self.model, state, batch_loss, acc = step_with_ewc(
                        self.model,
                        self.old_models,
                        state,
                        imgs,
                        y,
                        lam=self.lam,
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

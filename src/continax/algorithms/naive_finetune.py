import equinox as eqx
import jax.numpy as jnp

from continax.algorithms import Algorithm


class NaiveFinetune(Algorithm):
    algorithm_name: str = "NaiveFinetune"

    def __init__(self, model, dataloader_dict, optimizer):
        super().__init__(model, dataloader_dict, optimizer)

    def train_single_task(self, idx, loader, epochs):

        @eqx.filter_jit
        def step_ce(model, state, imgs, labels):
            (batch_loss, acc), g = eqx.filter_value_and_grad(
                self.ce_loss, has_aux=True
            )(model, imgs, labels)
            updates, state = self.opt.update(g, state)
            return eqx.apply_updates(model, updates), state, batch_loss, acc

        current_accs = []
        current_losses = []

        state = self.opt.init(eqx.filter(self.model, eqx.is_array))
        for epoch in range(1, epochs + 1):
            loss = 0.0
            epoch_acc = 0.0

            for imgs, labels in loader:
                labels = self.one_hot(labels)

                self.model, state, batch_loss, acc = step_ce(
                    self.model, state, imgs, labels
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

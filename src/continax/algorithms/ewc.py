import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from continax.benchmarks import SplitMNIST
from continax.models import MLP, MLPCfg


class EWC:
    def __init__(
        self,
        model: eqx.Module,
        opt,
        dataloader_dict: dict,
        no_classes: int,
        *,
        lam: float,
    ):
        self.model = model
        self.dataloader_dict = dataloader_dict
        self.lam = lam
        self.old_thetas = []
        self.no_classes = no_classes
        self.opt = opt

    @staticmethod
    @eqx.filter_jit
    def ce_loss(model, X, y):
        logits = jax.vmap(model)(X)
        acc = jnp.mean(jnp.argmax(logits, 1) == jnp.argmax(y, 1))
        return jnp.mean(optax.softmax_cross_entropy(logits, y)), acc

    @staticmethod
    @eqx.filter_jit
    def ewc_penalty(model, old_model, fisher_diag, lam):
        penalty = jax.tree.map(
            lambda f, t, ot: jnp.sum(f * (t - ot) ** 2), fisher_diag, model, old_model
        )
        return 0.5 * lam * sum(jax.tree.leaves(penalty))

    def validate_single_task(self, loader):
        acc = 0.0
        for imgs, labels in loader:
            logits = jax.jit(jax.vmap(self.model))(imgs)
            acc += jnp.mean(jnp.argmax(logits, 1) == labels)
        return acc / len(loader)

    def train_single_task(self, loader, epochs):

        @staticmethod
        @eqx.filter_jit
        def calculate_fisher_diag(model, X, y):
            g, _ = jax.grad(self.ce_loss, has_aux=True)(model, X, y)
            fisher_diag = jax.tree.map(lambda g: g * g, g)
            return fisher_diag

        @eqx.filter_jit
        def step_ce(model, state, imgs, labels):
            (batch_loss, acc), g = jax.value_and_grad(
                self.ce_loss, argnums=0, has_aux=True
            )(model, imgs, labels)
            updates, state = self.opt.update(g, state)
            return optax.apply_updates(model, updates), state, batch_loss, acc

        @eqx.filter_jit
        def step_ewc(model, state, old_model, imgs, labels, lam):
            fisher_diag = calculate_fisher_diag(old_model, imgs, labels)
            loss, g = jax.value_and_grad(self.ewc_penalty)(
                model, old_model, fisher_diag, lam
            )
            updates, state = self.opt.update(g, state)
            return optax.apply_updates(model, updates), state, loss

        state = self.opt.init(eqx.filter(self.model, eqx.is_array))
        for epoch in range(1, epochs + 1):
            loss = 0.0
            epoch_acc = 0.0
            for imgs, labels in loader:
                labels = jax.nn.one_hot(labels, self.no_classes)
                self.model, state, batch_loss, acc = step_ce(
                    self.model, state, imgs, labels
                )

                for old_model in self.old_thetas:
                    self.model, state, ewc_loss = step_ewc(
                        self.model, state, old_model, imgs, labels, self.lam
                    )
                    batch_loss += ewc_loss

                loss += jnp.mean(batch_loss)
                epoch_acc += acc

            epoch_acc = epoch_acc / len(loader)
            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"Epoch {epoch} --- loss: {loss / len(loader):.4f}, acc: {epoch_acc:.4f}"
                )
            # for j, p_loader in

        self.old_thetas.append(self.model)

    def run_continual_learning_loop(self, epochs: int | list):

        if isinstance(epochs, int):
            epochs = [epochs for i in range(len(self.dataloader_dict))]
        if isinstance(epochs, list) and len(epochs) != len(self.dataloader_dict):
            raise ValueError(
                "If passing epoch numbers as list, list have same number of entries as tasks in the dataloader."
            )

        for i, loader in self.dataloader_dict.items():
            print(f"task {i}")
            self.train_single_task(loader, epochs[i])

            for j, previous_loader in self.dataloader_dict.items():
                if j < i:
                    val_accuracy = self.validate_single_task(loader=previous_loader)
                    print(f"Accuracy on task {j}: {val_accuracy:.4f}")


if __name__ == "__main__":
    splitmnist_dict = SplitMNIST(
        batch_size=256,
        data_path="./data",
        train=True,
        download=False,
        classes_list=[[0, 1], [2, 3], [4, 5]],
        downsample_size=14,
    )
    opt = optax.adam(1e-3)
    cfg = MLPCfg(layer_sizes=(14 * 14, 32, 32, 10))
    net = MLP(key=jax.random.key(0), cfg=cfg)

    algo = EWC(net, opt, splitmnist_dict, no_classes=10, lam=1e3)
    algo.run_continual_learning_loop(epochs=5)
    # print(eqx.filter(net, eqx.is_array).activation)

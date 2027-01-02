import equinox as eqx
import jax
import jax.numpy as jnp
from torch.utils.data import ConcatDataset, DataLoader

from continax.algorithms import Algorithm
from continax.benchmarks.timing import timer
from continax.benchmarks.vision import numpy_collate


class Joint(Algorithm):
    algorithm_name: str = "Joint"
    combined_stats: dict
    stats: dict
    combined_loader: DataLoader

    def __init__(
        self,
        model: eqx.Module,
        dataloader_dict: dict,
        optimizer: callable,
        *,
        model_state: tuple | None = None,
    ):
        super().__init__(model, dataloader_dict, optimizer, model_state=model_state)
        self.combined_stats = {"accs": [], "losses": []}
        self.combined_loader = self._combine_loaders(dataloader_dict)

    def _combine_loaders(self, dataloader_dict: dict):

        batch_size = dataloader_dict[0].batch_size
        datasets = [d_loader.dataset for d_loader in dataloader_dict.values()]

        unified_dataset = ConcatDataset(datasets)
        combined_loader = DataLoader(
            unified_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=numpy_collate,
        )
        return combined_loader

    def validate_all_tasks(self):
        # VALIDATE ON OLD TASK
        for j in range(len(self.dataloader_dict)):
            acc_j, loss_j = self.validate_single_task(loader=self.dataloader_dict[j])
            self.stats[j]["accs"].append(acc_j)
            self.stats[j]["losses"].append(loss_j)

    def train_single_task(self, epochs: int):

        @eqx.filter_jit
        def step_ce(
            model: eqx.Module,
            opt_state: tuple,
            model_state,
            imgs: jax.Array,
            y: jax.Array,
        ):
            (batch_loss, (acc, new_model_state)), g = eqx.filter_value_and_grad(
                self.ce_loss, has_aux=True
            )(model, imgs, y, model_state=model_state)
            updates, state = self.opt.update(g, opt_state)
            return (
                eqx.apply_updates(model, updates),
                state,
                new_model_state,
                batch_loss,
                acc,
            )

        current_accs = []
        current_losses = []
        loader = self.combined_loader

        zero_epoch_loss = 0.0
        zero_epoch_acc = 0.0

        for imgs, labels in loader:
            y = self.one_hot(labels)
            batch_loss, (acc, _) = self.ce_loss(self.model, imgs, y, self.model_state)
            zero_epoch_loss += jnp.mean(batch_loss)
            zero_epoch_acc += acc
        zero_epoch_acc = zero_epoch_acc / len(loader)
        zero_epoch_loss = zero_epoch_loss / len(loader)

        current_losses.append(zero_epoch_loss)
        current_accs.append(zero_epoch_acc)
        print(f"zero hour acc: {zero_epoch_acc}")
        print(f"zero hour loss: {zero_epoch_loss}")

        self.validate_all_tasks()

        opt_state = self.opt.init(eqx.filter(self.model, eqx.is_array))
        for epoch in range(1, epochs + 1):
            print(f"Epoch {epoch}")
            epoch_loss = 0.0
            epoch_acc = 0.0

            for imgs, labels in loader:
                y = self.one_hot(labels)

                self.model, opt_state, self.model_state, batch_loss, acc = step_ce(
                    self.model, opt_state, self.model_state, imgs, y
                )

                epoch_loss += jnp.mean(batch_loss)
                epoch_acc += acc

            self.validate_all_tasks()
            epoch_acc = epoch_acc / len(loader)
            loss = epoch_loss / len(loader)
            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch} --- loss: {loss:.4f}, acc: {epoch_acc:.4f}")

            current_accs.append(epoch_acc)
            current_losses.append(loss)

        print(len(current_accs), len(current_losses))

        return current_accs, current_losses

    @timer
    def run_continual_learning_loop(self, epochs: int | list) -> eqx.Module:

        no_tasks = len(self.dataloader_dict)
        if isinstance(epochs, int):
            epochs = [epochs for i in range(no_tasks)]
        if isinstance(epochs, list) and len(epochs) != len(self.dataloader_dict):
            raise ValueError(
                "If passing epoch numbers as list, list have same number of entries as tasks in the dataloader."
            )

        print("Joint Task")
        current_accs, current_losses = self.train_single_task(epochs[0])
        self.combined_stats["accs"] = current_accs
        self.combined_stats["losses"] = current_losses

        self.epochs = epochs

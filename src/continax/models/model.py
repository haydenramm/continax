import equinox as eqx

from continax.models.config import AttrDict


class Model(eqx.Module):
    # cfg: AttrDict

    def __init__(self, cfg: AttrDict | None = None):
        super().__init__()

        if cfg is not None:
            self.cfg.update(cfg)


if __name__ == "__main__":
    Model()

import equinox as eqx

from continax.models.config import CfgDict


class Model(eqx.Module):
    # cfg: CfgDict

    def __init__(self, cfg: CfgDict | None = None):
        super().__init__()

        if cfg is not None:
            self.cfg.update(cfg)


if __name__ == "__main__":
    Model()

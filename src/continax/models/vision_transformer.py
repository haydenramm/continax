from dataclasses import dataclass, replace

import equinox as eqx


@dataclass
class VisionTransformerCfg:
    pass


class VisionTransformer(eqx.Module):
    """Implementation of the vision transformer class"""

    def __init__(self, cfg: VisionTransformerCfg | dict | None = None):
        self.cfg = replace(VisionTransformerCfg(), cfg)
        super().__init__(cfg)

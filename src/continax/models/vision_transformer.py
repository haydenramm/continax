from continax.models.config import CfgDict
from continax.models.model import Model


class VisionTransformer(Model):
    """Implementation of the vision transformer class"""

    def __init__(self, cfg: CfgDict | None = None):
        self.cfg = CfgDict({})
        super().__init__(cfg)

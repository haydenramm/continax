from continax.models.config import AttrDict
from continax.models.model import Model


class VisionTransformer(Model):
    """Implementation of the vision transformer class"""

    def __init__(self, cfg: AttrDict | None = None):
        self.cfg = AttrDict({})
        super().__init__(cfg)

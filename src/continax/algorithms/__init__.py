from .algorithm import Algorithm
from .ewc import EWC
from .gem import GEM
from .joint import Joint
from .naive_finetune import NaiveFinetune
from .vcl_deprecated import VCL
from .vogn import VOGN

__all__ = ["EWC", "GEM", "VCL", "VOGN", "Algorithm", "Joint", "NaiveFinetune"]

"""TGF-PNCA: task-guided IR-VIS fusion with programmed neural cellular automata."""

from .model import ProgrammedNCAFusion
from .policy import ProgramPolicyNet

__all__ = ["ProgrammedNCAFusion", "ProgramPolicyNet"]
__version__ = "1.0.0"

"""
AAA-GDPPO: PPO-based Network Dismantling System

A PyTorch implementation of Proximal Policy Optimization (PPO) for network dismantling,
providing an alternative to DQN-based approaches with improved exploration and stability.
"""

__version__ = "0.1.0"
__author__ = "Research Team"
__description__ = "PPO-based Network Dismantling System"

# Import main components for easy access
try:
    from .src.models import *
    from .src.training import *
    from .src.evaluation import *
    from .src.utils import *
except ImportError:
    # Handle case when package is not properly installed
    pass

# from .src.models import *
# from .src.training import *
# from .src.evaluation import *
# from .src.utils import *

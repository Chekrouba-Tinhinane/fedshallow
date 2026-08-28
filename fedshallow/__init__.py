"""FedShallow: a federated flow-level DDoS detector whose contribution is the
evaluation and operating-point protocol, not the architecture."""

__version__ = "0.1.0"

from .config import Config
from .data.adapters import load_dataset
from .data.partition import build_federation
from .server import FederatedServer

__all__ = ["Config", "load_dataset", "build_federation", "FederatedServer", "__version__"]

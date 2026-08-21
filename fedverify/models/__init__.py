from .mlp import MLPModel

__all__ = ["MLPModel"]

try:
    from .graphsage import GraphSAGEModel
    __all__.append("GraphSAGEModel")
except ImportError:
    # torch_geometric is an optional dependency (only needed for the
    # GraphSAGE/ogbn-arxiv experiment) -- don't break MLP-only usage
    # for environments that haven't installed it.
    pass

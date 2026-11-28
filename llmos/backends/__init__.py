from .numpy_backend import NumpyBackend

__all__ = ["NumpyBackend", "make_gpu_backend"]


def make_gpu_backend(device: str):
    from .torch_backend import TorchBackend
    return TorchBackend(device)

"""Process-local workaround for this machine's broken torch stack (torchvision 0.20 vs torch 2.3.1,
numpy 2 vs a torch built for numpy 1), so the GAT's text-embedding features load as in the paper's run.
Changes nothing on disk."""
import importlib.util
import sys

_orig = importlib.util.find_spec


def _fs(name, *a, **k):
    if name == "torchvision" or name.startswith("torchvision."):
        return None
    return _orig(name, *a, **k)


importlib.util.find_spec = _fs
sys.modules["torchvision"] = None

import numpy as np  # noqa: E402
import torch  # noqa: E402

try:
    torch.zeros(1).numpy()
except RuntimeError:
    torch.Tensor.numpy = lambda self, *a, **k: np.asarray(self.detach().cpu().tolist(),
                                                          dtype=str(self.dtype).replace("torch.", ""))

# torch built for numpy 1 cannot read numpy-2 arrays: route ndarray / numpy scalars through lists.
_NP2T = {"float32": torch.float32, "float64": torch.float64, "int64": torch.int64, "int32": torch.int32,
         "bool": torch.bool, "float16": torch.float16, "uint8": torch.uint8, "int8": torch.int8, "int16": torch.int16}
try:
    torch.tensor(np.ones(2, dtype=np.float32))
except (RuntimeError, TypeError):
    def _wrap(fn):
        def inner(data, *a, **k):
            if isinstance(data, (np.ndarray, np.generic)):
                if "dtype" not in k and not a:
                    k["dtype"] = _NP2T.get(str(data.dtype), torch.float32)
                data = data.tolist()
            return fn(data, *a, **k)
        return inner
    torch.tensor = _wrap(torch.tensor)
    torch.as_tensor = _wrap(torch.as_tensor)
    torch.from_numpy = lambda arr: torch.tensor(arr)

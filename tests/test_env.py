"""Environment smoke tests for NumPy and PyTorch."""

import numpy as np
import torch


def test_numpy_matmul() -> None:
    """Verify basic NumPy matrix multiplication works as expected."""
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[2.0, 0.0], [1.0, 2.0]])
    expected = np.array([[4.0, 4.0], [10.0, 8.0]])
    np.testing.assert_allclose(a @ b, expected)


def test_torch_tensor_and_autograd() -> None:
    """Verify PyTorch tensor operations and autograd work on the available device."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    x = torch.tensor([2.0, 3.0], device=device, requires_grad=True)
    y = (x**2).sum()
    y.backward()

    assert y.item() == 13.0
    assert torch.allclose(x.grad, torch.tensor([4.0, 6.0], device=device))

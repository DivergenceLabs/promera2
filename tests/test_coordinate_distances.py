import pytest
import torch

from promera2.utils.geometry import coordinate_distances


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_distance_partition_and_fp64_reference(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires GPU')
    torch.set_float32_matmul_precision('high')
    pos = (torch.randn(2, 291, 3, device=device) * 10 + 60).requires_grad_()
    with torch.autocast(device, dtype=torch.bfloat16):
        joint = coordinate_distances(pos, pos)
        split = torch.cat([coordinate_distances(x, x) for x in pos.split(1)])
    torch.testing.assert_close(joint, split, rtol=0, atol=0)
    reference = coordinate_distances(pos.detach().double(), pos.detach().double())
    torch.testing.assert_close(joint.double(), reference, atol=2e-5, rtol=1e-6)
    joint.sum().backward()
    assert torch.isfinite(pos.grad).all()
    assert joint.dtype == torch.float32

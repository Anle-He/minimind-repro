import torch

from minimind_repro.layers import RMSNorm


def test_matches_torch_rmsnorm_fp32():
    torch.manual_seed(0)
    dim = 768
    x = torch.randn(4, 16, dim)
    ours = RMSNorm(dim, eps=1e-6)
    ref = torch.nn.RMSNorm(dim, eps=1e-6)
    torch.testing.assert_close(ours(x), ref(x), rtol=1e-5, atol=1e-6)


def test_preserves_input_dtype():
    x = torch.randn(2, 8, 64, dtype=torch.float16)
    out = RMSNorm(64)(x)
    assert out.dtype == torch.float16


def test_fp16_large_values_survive_via_fp32_compute():
    # |x| > sqrt(65504) ~= 256 would overflow x**2 in fp16; fp32 internals must not
    x = torch.full((2, 4, 64), 300.0, dtype=torch.float16)
    out = RMSNorm(64)(x)
    assert torch.isfinite(out.float()).all()
    ref = RMSNorm(64)(x.float())
    torch.testing.assert_close(out.float(), ref, rtol=1e-3, atol=1e-3)

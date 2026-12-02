"""Image metrics on [-1, 1] model outputs, measured on the [0, 1] intensity scale."""
import numpy as np
import pytest
import torch

from viewgan.metrics import psnr, ssim


def _model_space(x01):
    return torch.as_tensor(x01, dtype=torch.float32) * 2.0 - 1.0


def test_psnr_of_a_constant_0_1_offset_is_20_db():
    target = _model_space(np.zeros((2, 1, 16, 16)))
    pred = _model_space(np.full((2, 1, 16, 16), 0.1))
    torch.testing.assert_close(psnr(pred, target), torch.tensor([20.0, 20.0]))


def test_ssim_of_identical_images_is_one():
    x = _model_space(np.random.default_rng(0).random((3, 1, 32, 32)))
    torch.testing.assert_close(ssim(x, x), torch.ones(3))


def test_ssim_of_flat_images_is_the_luminance_term():
    # mu_x = 0.5, mu_y = 0.25, no variance: (2*0.125 + C1) / (0.25 + 0.0625 + C1), C1 = 1e-4
    a = _model_space(np.full((1, 1, 32, 32), 0.5))
    b = _model_space(np.full((1, 1, 32, 32), 0.25))
    torch.testing.assert_close(ssim(a, b), torch.tensor([0.2501 / 0.3126]), atol=1e-5, rtol=0)


def test_ssim_matches_scikit_image_gaussian_ssim():
    metrics = pytest.importorskip("skimage.metrics")
    rng = np.random.default_rng(1)
    x = rng.random((40, 40))
    y = np.clip(x + 0.2 * rng.standard_normal((40, 40)), 0, 1)
    ref = metrics.structural_similarity(x, y, data_range=1.0, gaussian_weights=True, sigma=1.5,
                                        use_sample_covariance=False)
    got = ssim(_model_space(y[None, None]), _model_space(x[None, None]))
    assert got.item() == pytest.approx(ref, abs=1e-4)

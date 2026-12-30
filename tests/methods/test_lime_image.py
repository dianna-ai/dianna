"""Unit tests for LIME image."""
from unittest import TestCase
import numpy as np
import pytest
import dianna
from dianna.methods.lime_image import LIMEImage
from tests.methods.test_onnx_runner import generate_data
from tests.utils import get_dummy_model_function


class LimeOnImages(TestCase):
    """Suite of Lime tests for the image case."""

    @staticmethod
    def test_lime_function():
        """Test if lime runs and outputs are correct given some data and a model function."""
        input_data = np.random.random((224, 224, 3))
        relevances_expected = np.load('tests/test_data/heatmap_lime_function.npy')
        labels = [1]

        explainer = LIMEImage(random_state=42)
        relevances = explainer.explain(get_dummy_model_function(n_outputs=2),
                                    input_data,
                                    labels,
                                    num_samples=100)

        assert relevances[0].shape == input_data.shape[:2]
        assert np.allclose(relevances, relevances_expected, atol=1e-5)

    @staticmethod
    def test_lime_filename():
        """Test if lime runs and outputs are correct given some data and a model file."""
        model_filename = 'tests/test_data/mnist_model.onnx'
        input_data = generate_data(batch_size=1)[0].astype(np.float32)
        axis_labels = ('channels', 'y', 'x')
        labels = [1]

        relevances = dianna.explain_image(model_filename,
                                       input_data,
                                       method='LIME',
                                       labels=labels,
                                       random_state=42,
                                       axis_labels=axis_labels)

        relevances_expected = np.load('tests/test_data/heatmap_lime_filename.npy')
        assert relevances[0].shape == input_data[0].shape
        assert np.allclose(relevances, relevances_expected, atol=1e-5)

    @staticmethod
    def test_lime_values():
        """Test if get_explanation_values function works correctly."""
        input_data = np.random.random((224, 224, 3))
        relevances_expected = np.load('tests/test_data/heatmap_lime_values.npy')
        labels = [1]

        explainer = LIMEImage(random_state=42)
        relevances = explainer.explain(get_dummy_model_function(n_outputs=2),
                                    input_data,
                                    labels,
                                    return_masks=False,
                                    num_samples=100)

        assert relevances[0].shape == input_data.shape[:2]
        assert np.allclose(relevances, relevances_expected, atol=1e-5)

    def setUp(self) -> None:
        """Set seed."""
        np.random.seed(42)


def test_lime_background():
    """Hidden superpixels are filled with the image mean colour by default, or with the given background."""
    input_data = np.random.uniform(0.5, 1, (32, 32, 3))
    for background, expected_fill in [(None, input_data.mean(axis=(0, 1))), (0, np.zeros(3))]:
        seen = []

        def model(batch):
            seen.append(batch.copy())
            return np.ones((len(batch), 2)) / 2

        LIMEImage(random_state=42, axis_labels={2: 'channels'}).explain(model, input_data, [1], num_samples=20,
                                                                        background=background)
        pixels = np.concatenate(seen).reshape(-1, 3)
        hidden = ~np.isin(pixels, input_data).all(axis=1)
        assert hidden.any()
        assert np.allclose(pixels[hidden], expected_fill)


@pytest.mark.parametrize('n_channels', [2, 4, 5, 10])
@pytest.mark.parametrize('return_masks', [True, False])
def test_lime_multichannel_images(n_channels, return_masks):
    """LIME explains images with arbitrary channel counts using SLIC by default."""
    rng = np.random.default_rng(0)
    input_data = rng.uniform(0.1, 0.9, (16, 20, n_channels)).astype(np.float32)

    def model(batch):
        assert batch.shape[1:] == input_data.shape
        score = batch.mean(axis=(1, 2, 3))
        return np.stack([score, 1.0 - score], axis=1)

    explainer = LIMEImage(random_state=42, axis_labels={-1: 'channels'})
    relevances = explainer.explain(model,
                                   input_data,
                                   labels=[0, 1],
                                   num_samples=20,
                                   return_masks=return_masks)

    assert relevances.shape == (2, 16, 20)
    assert np.isfinite(relevances).all()
    assert explainer.explanation is not None
    assert set(explainer.explanation.intercept) == {0, 1}


def test_lime_multichannel_reproducible():
    """Repeated LIME runs on a multi-channel image with the same random_state match."""
    rng = np.random.default_rng(1)
    input_data = rng.uniform(0.0, 1.0, (16, 16, 5)).astype(np.float32)

    def model(batch):
        score = batch[..., 4].mean(axis=(1, 2))
        return np.stack([score, 1.0 - score], axis=1)

    first = LIMEImage(random_state=42, axis_labels={2: 'channels'}).explain(
        model, input_data, labels=[0], num_samples=25, return_masks=False)
    second = LIMEImage(random_state=42, axis_labels={2: 'channels'}).explain(
        model, input_data, labels=[0], num_samples=25, return_masks=False)
    np.testing.assert_allclose(first, second)


def test_lime_multichannel_background():
    """Hidden superpixels in a multi-channel image use the per-channel mean, scalar, or per-channel background."""
    rng = np.random.default_rng(2)
    input_data = rng.uniform(0.5, 1.0, (16, 16, 5))
    per_channel = [0.1, 0.2, 0.3, 0.4, 0.5]
    cases = [
        (None, input_data.mean(axis=(0, 1))),
        (0, np.zeros(5)),
        (per_channel, np.array(per_channel)),
    ]
    for background, expected_fill in cases:
        seen = []

        def model(batch, seen=seen):
            seen.append(batch.copy())
            return np.full((len(batch), 2), 0.5)

        LIMEImage(random_state=42, axis_labels={2: 'channels'}).explain(
            model, input_data, [0], num_samples=20, background=background)
        pixels = np.concatenate(seen).reshape(-1, 5)
        hidden = ~np.isin(pixels, input_data).all(axis=1)
        assert hidden.any()
        assert np.allclose(pixels[hidden], expected_fill)


def test_lime_multichannel_custom_segmentation_fn():
    """A user-supplied segmentation_fn is honoured on multi-channel images without mutating kwargs."""
    input_data = np.random.default_rng(3).uniform(0.0, 1.0, (16, 16, 5)).astype(np.float32)
    calls = []

    def custom_seg(image):
        calls.append(image.shape)
        return (np.arange(16 * 16).reshape(16, 16) // 64).astype(np.int64)

    def model(batch):
        score = batch.mean(axis=(1, 2, 3))
        return np.stack([score, 1.0 - score], axis=1)

    extra_kwargs = {'segmentation_fn': custom_seg, 'batch_size': 5}
    extra_kwargs_before = dict(extra_kwargs)
    relevances = dianna.explain_image(model,
                                      input_data,
                                      method='LIME',
                                      labels=[0],
                                      random_state=42,
                                      axis_labels=('y', 'x', 'channels'),
                                      num_samples=20,
                                      explain_instance_kwargs=extra_kwargs)
    assert calls == [(16, 16, 5)]
    assert relevances.shape == (1, 16, 16)
    assert extra_kwargs == extra_kwargs_before


def test_lime_multichannel_requires_axis_labels():
    """A multi-channel image without axis_labels raises a clear ValueError."""
    input_data = np.zeros((16, 16, 5), dtype=np.float32)
    with pytest.raises(ValueError, match='axis_labels'):
        LIMEImage(random_state=42).explain(get_dummy_model_function(n_outputs=2),
                                           input_data,
                                           labels=[0],
                                           num_samples=10)

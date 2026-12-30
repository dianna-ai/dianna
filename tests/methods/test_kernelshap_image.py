"""Unit tests for KernelSHAP image."""
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np
import pytest
import dianna
from dianna.methods.kernelshap_image import KERNELSHAPImage
from dianna.methods.kernelshap_image import _create_relevances
from tests.utils import save_two_input_model


class ShapOnImages(TestCase):
    """Suite of Kernelshap tests for the image case."""

    def test_shap_segment_image(self):
        """Test if the segmentation of images are correct given some data."""
        input_data = np.random.random((28, 28, 1))

        explainer = KERNELSHAPImage()
        # most arguments are chosen by default
        # https://scikit-image.org/docs/dev/api/skimage.segmentation.html#skimage.segmentation.slic
        n_segments = 50
        compactness = 10.0
        sigma = 0
        image_segments = explainer._segment_image(
            input_data,
            n_segments,
            compactness,
            sigma,
        )
        # check segments index
        assert np.amax(image_segments) <= n_segments
        # check image shape after segmentation
        assert image_segments.shape == input_data[:, :, 0].shape

    def test_shap_mask_image(self):
        """Test if the images masks are correct given some data."""
        input_data = np.random.random((28, 28, 1))
        explainer = KERNELSHAPImage()
        n_segments = 50
        compactness = 10.0
        sigma = 0
        background = 0
        segments_slic = explainer._segment_image(
            input_data,
            n_segments,
            compactness,
            sigma,
        )
        masked_image = explainer._mask_image(
            np.zeros((1, n_segments)),
            segments_slic,
            input_data,
            background,
        )
        # check if all points are masked
        assert np.array_equal(masked_image[0], np.zeros(input_data.shape))

    def test_shap_explain_image(self):
        """Tests exact expected output given an image and model for Kernelshap."""
        input_data = np.random.random((1, 28, 28))
        onnx_model_path = "./tests/test_data/mnist_model.onnx"
        n_segments = 50
        explainer = KERNELSHAPImage()
        labels = [0]

        # mnist_model has two outputs
        # so, shap_values is a list of two arrays
        relevances = explainer.explain(
            onnx_model_path,
            input_data,
            labels,
            nsamples=1000,
            background=0,
            n_segments=n_segments,
            compactness=10.0,
            sigma=0,
        )
        # Check if shape of relevances is correct
        assert relevances[0].shape[0] == input_data.shape[1]
        assert relevances[0].shape[1] == input_data.shape[2]
        assert relevances.shape[0] == len(labels)

    def test_shap_explain_image_with_function(self):
        """Tests Kernelshap accepts a model runner function instead of an ONNX path."""
        from dianna.utils.onnx_runner import SimpleModelRunner
        input_data = np.random.random((1, 28, 28))
        runner = SimpleModelRunner("./tests/test_data/mnist_model.onnx")
        labels = [0]

        relevances = KERNELSHAPImage().explain(runner, input_data, labels, nsamples=100, background=0, n_segments=50)

        assert relevances.shape == (len(labels), *input_data.shape[1:])

    def test_shap_explain_image_multiple_inputs(self):
        """Tests if Kernelshap feeds all inputs of a model with multiple inputs."""
        with TemporaryDirectory() as tmpdir:
            onnx_model_path = f'{tmpdir}/two_inputs.onnx'
            save_two_input_model(onnx_model_path)
            explainer = KERNELSHAPImage(
                preprocess_function=lambda x:
                [x, np.zeros((len(x), 2), dtype=np.float32)])
            relevances = explainer.explain(onnx_model_path,
                                         np.random.random((28, 28, 1)), [0],
                                         nsamples=100,
                                         n_segments=10)
        assert relevances.shape == (1, 28, 28)

    def test_shap_explain_image_all_segments(self):
        """Every segment gets a shap value by default, not only the top 10 (shap's own default)."""
        input_data = np.random.random((1, 28, 28))
        explainer = KERNELSHAPImage()
        relevances = explainer.explain("./tests/test_data/mnist_model.onnx", input_data, [0],
                                    nsamples=1000, background=0, n_segments=50)[0]
        assert np.count_nonzero(np.unique(relevances)) > 10

    def test_shap_explain_image_batch_size(self):
        """Running the model in batches gives the same heatmap as running all samples at once."""
        input_data = np.random.random((1, 28, 28))
        relevances = []
        for batch_size in (7, 10000):
            np.random.seed(0)
            relevances.append(KERNELSHAPImage().explain("./tests/test_data/mnist_model.onnx", input_data, [0],
                                                      nsamples=100, background=0, n_segments=20,
                                                      batch_size=batch_size))
        np.testing.assert_allclose(relevances[0], relevances[1], atol=1e-6)


def test_model_evaluations_do_not_grow_with_labels():
    """Explaining more labels does not run the model more often."""
    from dianna.utils.onnx_runner import SimpleModelRunner
    runner = SimpleModelRunner('./tests/test_data/mnist_model.onnx')
    image = np.random.default_rng(0).random((1, 28, 28))
    n_evaluated = {}
    for labels in ([0], [0, 1], [1, 0, 1]):
        counter = {'n': 0}

        def counting_runner(data, counter=counter):
            counter['n'] += len(data)
            return runner(data)

        np.random.seed(0)
        relevances = KERNELSHAPImage().explain(counting_runner, image, labels, nsamples=100, background=0,
                                               n_segments=20)
        assert relevances.shape == (len(labels), 28, 28)
        n_evaluated[len(labels)] = counter['n']
    assert len(set(n_evaluated.values())) == 1, f'model evaluations per number of labels: {n_evaluated}'


def test_feature_maps_to_matching_segment():
    """Feature j masks segment label j, and its shap value lands on that segment in the heatmap."""
    segments = np.array([[0, 0, 1, 1], [2, 2, 3, 3]])
    features = np.ones((4, 4)) - np.eye(4)  # sample j switches off only feature j
    masked = KERNELSHAPImage()._mask_image(features, segments, np.ones((2, 4, 1)), 0)[..., 0]
    for j in range(4):
        np.testing.assert_array_equal(masked[j] == 0, segments == j)
    shap_values = np.arange(4)[None, :, None]  # (n_samples, n_features, n_classes)
    np.testing.assert_array_equal(_create_relevances(shap_values, segments)[0], segments)


@pytest.mark.parametrize('start_label', [0, 1])
def test_segments_are_zero_based_for_any_start_label(start_label):
    """The segmentation is relabelled to 0..n-1 whatever slic's start_label is."""
    image = np.random.default_rng(0).random((28, 28, 1))
    segments = KERNELSHAPImage._segment_image(image, 16, 10.0, 0, {'start_label': start_label})
    np.testing.assert_array_equal(np.unique(segments), np.arange(segments.max() + 1))


def test_start_label_does_not_change_explanation():
    """Through the public API, start_label=0 and 1 give the same heatmap."""
    img = np.zeros((1, 28, 28), dtype=np.float32)
    img[0, 4:24, 11:17] = 1.0
    results = []
    for start_label in (0, 1):
        np.random.seed(0)
        results.append(dianna.explain_image('tests/test_data/mnist_model.onnx', img, 'KernelSHAP', labels=[0],
                                            nsamples=100, n_segments=16,
                                            segmentation_kwargs={'start_label': start_label}))
    np.testing.assert_allclose(results[0], results[1])


@pytest.mark.parametrize('shape, axis_labels', [
    ((5, 16, 20), {0: 'channels'}),
    ((16, 5, 20), {1: 'channels'}),
    ((16, 20, 5), {2: 'channels'}),
])
@pytest.mark.parametrize('background', [None, 0, [0.1, 0.2, 0.3, 0.4, 0.5]])
def test_shap_multichannel_all_channel_axes(shape, axis_labels, background):
    """KernelSHAP preserves multi-channel input layout across any channel axis and background."""
    rng = np.random.default_rng(0)
    image = rng.uniform(0.2, 0.8, shape).astype(np.float32)

    def model(batch):
        assert batch.shape[1:] == shape
        score = batch.mean(axis=(1, 2, 3))
        return np.stack([score, 1.0 - score], axis=1)

    relevances = dianna.explain_image(model,
                                      image,
                                      method='KernelSHAP',
                                      labels=[0, 1],
                                      axis_labels=axis_labels,
                                      nsamples=30,
                                      n_segments=8,
                                      background=background)
    assert relevances.shape == (2, 16, 20)
    assert np.isfinite(relevances).all()

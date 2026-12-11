"""The explainers keep LIME's and SHAP's own results, beyond the relevances they return."""
import numpy as np
import pytest
from dianna.methods.kernelshap_image import KERNELSHAPImage
from dianna.methods.kernelshap_tabular import KERNELSHAPTabular
from dianna.methods.lime_image import LIMEImage
from dianna.methods.lime_tabular import LIMETabular
from dianna.methods.lime_text import LIMEText
from dianna.methods.lime_timeseries import LIMETimeseries
from dianna.utils.onnx_runner import SimpleModelRunner
from tests.utils import get_dummy_model_function
from tests.utils import load_movie_review_model

MNIST = 'tests/test_data/mnist_model.onnx'


def _image():
    image = np.zeros((1, 28, 28), dtype=np.float32)
    image[0, 4:24, 11:17] = 1.0
    return image


def _assert_surrogate_consistent(explanation, label):
    """LIME's surrogate predicts intercept + the weights of the features it used for the (all features on) input."""
    weights = [weight for _, weight in explanation.local_exp[label]]
    np.testing.assert_allclose(explanation.local_pred, explanation.intercept[label] + sum(weights))
    assert np.isfinite(explanation.score)


def test_lime_image_keeps_explanation():
    """LIMEImage exposes lime's ImageExplanation, with an intercept for every explained label."""
    explainer = LIMEImage(random_state=0)
    assert explainer.explanation is None
    labels = [0, 1]
    explainer.explain(SimpleModelRunner(MNIST), _image(), labels, num_samples=200, return_masks=False)
    assert set(explainer.explanation.intercept) == set(labels)
    _assert_surrogate_consistent(explainer.explanation, labels[-1])


def test_lime_text_keeps_explanation():
    """LIMEText exposes lime's Explanation."""
    runner = load_movie_review_model()
    explainer = LIMEText(random_state=0)
    explainer.explain(runner, 'such a bad movie', labels=[0], tokenizer=runner.tokenizer, num_samples=100)
    _assert_surrogate_consistent(explainer.explanation, 0)


def test_lime_tabular_keeps_explanation():
    """LIMETabular exposes lime's Explanation; score and local_pred belong to the most probable class."""
    rng = np.random.default_rng(0)
    explainer = LIMETabular(rng.random((20, 3)), mode='classification', random_state=0)
    explainer.explain(get_dummy_model_function(n_outputs=2), rng.random(3), labels=[1], num_samples=200)
    # LIMETabular explains all classes in ascending order of probability, so the last one is top_labels[0]
    _assert_surrogate_consistent(explainer.explanation, explainer.explanation.top_labels[0])


def test_lime_timeseries_keeps_explanation():
    """LIMETimeseries exposes the Explanation it builds, with an intercept for every explained label."""
    explainer = LIMETimeseries()
    labels = (0, 1)
    explainer.explain(get_dummy_model_function(n_outputs=2), np.random.random((10, 1)), labels=labels,
                      class_names=('a', 'b'), num_features=10, num_samples=20, num_slices=10)
    assert set(explainer.explanation.intercept) == set(labels)
    assert np.isfinite(explainer.explanation.score)


@pytest.mark.parametrize('label', [0, 1])
def test_kernelshap_image_relevances_add_up_to_prediction(label):
    """KERNELSHAPImage exposes shap's explainer: expected_value plus all segment relevances is the prediction."""
    image = _image()
    runner = SimpleModelRunner(MNIST)
    explainer = KERNELSHAPImage()
    assert explainer.explainer is None
    relevances = explainer.explain(runner, image, [label], nsamples=500, background=0, n_segments=20)[0]

    segments = explainer.image_segments
    total = sum(relevances[segments == segment][0] for segment in np.unique(segments))
    prediction = runner(image[np.newaxis])[0, label]
    np.testing.assert_allclose(explainer.explainer.expected_value[label] + total, prediction, rtol=1e-4, atol=1e-5)


def test_kernelshap_tabular_relevances_add_up_to_prediction():
    """KERNELSHAPTabular's explainer: expected_value plus all feature relevances is the prediction."""
    rng = np.random.default_rng(0)
    model = get_dummy_model_function(n_outputs=2)
    input_data = rng.random(3)
    explainer = KERNELSHAPTabular(rng.random((10, 3)), mode='classification', silent=True)
    relevances = explainer.explain(model, input_data)
    prediction = model(input_data[np.newaxis])[0]
    np.testing.assert_allclose(explainer.explainer.expected_value + relevances.sum(axis=1), prediction,
                               rtol=1e-4, atol=1e-5)

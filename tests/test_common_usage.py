import numpy as np
import pytest
import dianna
import dianna.visualization
from tests.utils import get_dummy_model_function


def test_common_RISE_image_pipeline():  # noqa: N802 ignore case
    """No errors thrown while creating a relevance map and visualizing it."""
    input_image = np.random.random((5, 5, 3))
    axis_labels = {-1: 'channels'}
    labels = [0, 1]

    relevances = dianna.explain_image(get_dummy_model_function(n_outputs=2),
                                   input_image,
                                   'RISE',
                                   labels,
                                   axis_labels=axis_labels)[0]
    dianna.visualization.plot_image(relevances, show_plot=False)
    dianna.visualization.plot_image(relevances,
                                    original_data=input_image[0],
                                    show_plot=False)


@pytest.mark.parametrize('method, kwargs', [
    ('RISE', {'n_masks': 50, 'p_keep': .5}),
    ('LIME', {'num_samples': 20}),
    ('KernelSHAP', {'nsamples': 20, 'n_segments': 4}),
])
def test_greyscale_image_without_channels_axis(method, kwargs):
    """A 2D greyscale image is explained and the model receives it without channels axis (#410)."""
    input_image = np.random.random((8, 8)).astype(np.float32)

    def model(data):
        assert data.shape[1:] == input_image.shape
        return np.stack([data.mean(axis=(1, 2)), 1 - data.mean(axis=(1, 2))], axis=1)

    relevances = dianna.explain_image(model, input_image, method, [0], **kwargs)
    assert relevances.shape == (1, *input_image.shape)


@pytest.mark.parametrize('method, kwargs', [
    ('RISE', {'n_masks': 200, 'p_keep': 0.5}),
    ('LIME', {'num_samples': 200, 'random_state': 42, 'return_masks': False}),
    ('KernelSHAP', {'nsamples': 150, 'n_segments': 8, 'background': 0}),
])
@pytest.mark.parametrize('channels_axis', [0, 1, 2])
def test_multichannel_image_signal_beyond_rgb(method, kwargs, channels_axis):
    """All image explainers accept >3 channels in any axis order and attribute signal in channel 4 (#334)."""
    np.random.seed(0)
    img_hwc = np.zeros((16, 16, 5), dtype=np.float32)
    img_hwc[:8, :, 4] = 1.0  # signal lives strictly in the 5th channel (index 4)
    input_image = np.moveaxis(img_hwc, -1, channels_axis)
    axis_labels = {channels_axis: 'channels'}

    def model(batch):
        assert batch.shape[1:] == input_image.shape
        ch4 = np.take(batch, 4, axis=channels_axis + 1)
        score = ch4.mean(axis=(1, 2))
        return np.stack([score, 1.0 - score], axis=1)

    relevances = dianna.explain_image(model,
                                      input_image,
                                      method,
                                      [0],
                                      axis_labels=axis_labels,
                                      **kwargs)
    assert relevances.shape == (1, 16, 16)
    assert np.isfinite(relevances).all()
    assert relevances[0, :8, :].mean() > relevances[0, 8:, :].mean()


@pytest.mark.parametrize('method, kwargs', [
    ('RISE', {'n_masks': 40, 'p_keep': 0.5}),
    ('LIME', {'num_samples': 20, 'random_state': 42}),
    ('KernelSHAP', {'nsamples': 20, 'n_segments': 8}),
])
def test_multichannel_image_onnx_model(tmp_path, method, kwargs):
    """All image explainers run end-to-end on a 5-channel ONNX model (#334)."""
    from onnx import TensorProto
    from onnx import helper

    model_path = str(tmp_path / 'five_channel.onnx')
    x_info = helper.make_tensor_value_info('x', TensorProto.FLOAT, ['N', 5, 16, 16])
    y_info = helper.make_tensor_value_info('y', TensorProto.FLOAT, ['N', 2])
    axes_tensor = helper.make_tensor('axes', TensorProto.INT64, [3], [1, 2, 3])
    shape_tensor = helper.make_tensor('out_shape', TensorProto.INT64, [2], [-1, 1])
    neg_tensor = helper.make_tensor('neg', TensorProto.FLOAT, [1], [-1.0])
    one_tensor = helper.make_tensor('one', TensorProto.FLOAT, [1], [1.0])
    nodes = [
        helper.make_node('ReduceMean', ['x', 'axes'], ['p0_raw'], keepdims=0),
        helper.make_node('Reshape', ['p0_raw', 'out_shape'], ['p0']),
        helper.make_node('Mul', ['p0', 'neg'], ['neg_p0']),
        helper.make_node('Add', ['neg_p0', 'one'], ['p1']),
        helper.make_node('Concat', ['p0', 'p1'], ['y'], axis=1),
    ]
    graph = helper.make_graph(nodes, 'five_channel_model', [x_info], [y_info],
                              initializer=[axes_tensor, shape_tensor, neg_tensor, one_tensor])
    onnx_model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid('', 18)])
    with open(model_path, 'wb') as f:
        f.write(onnx_model.SerializeToString())

    input_image = np.random.default_rng(0).uniform(0.0, 1.0, (5, 16, 16)).astype(np.float32)
    relevances = dianna.explain_image(model_path,
                                      input_image,
                                      method,
                                      [0, 1],
                                      axis_labels=('channels', 'y', 'x'),
                                      **kwargs)
    assert relevances.shape == (2, 16, 16)
    assert np.isfinite(relevances).all()


def test_common_RISE_timeseries_pipeline():  # noqa: N802 ignore case
    """No errors thrown while creating a relevance map and visualizing it."""
    input_timeseries = np.random.random((31, 1))
    labels = [0]

    relevances = dianna.explain_timeseries(get_dummy_model_function(n_outputs=2),
                                        input_timeseries, 'RISE', labels)[0]
    segments = []
    for channel_number in range(relevances.shape[1]):
        relevances_channel = relevances[:, channel_number]
        for i in range(len(relevances_channel) - 1):
            segments.append({
                'index': i,
                'start': i,
                'stop': i + 1,
                'weight': relevances_channel[i],
                'channel': channel_number
            })
    r = range(len(relevances_channel))

    dianna.visualization.plot_timeseries(r,
                                         input_timeseries,
                                         segments,
                                         show_plot=False)

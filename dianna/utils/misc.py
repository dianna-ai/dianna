import functools
import inspect
import warnings
from pathlib import Path
import numpy as np
import numpy.typing


def get_function(model_or_function, preprocess_function=None):
    """Converts input to callable function.

    Any keyword arguments are given to the ModelRunner class if the input is a model path.

    Args:
        model_or_function: Can be either model path or function.
            If input is a function, the function is returned unchanged.
        preprocess_function: function to be run to preprocess the data
    """
    from dianna.utils.onnx_runner import SimpleModelRunner  # pylint: disable=import-outside-toplevel

    if isinstance(model_or_function, Path):
        model_or_function = str(model_or_function)

    if isinstance(model_or_function, (str, bytes, Path)):
        runner = SimpleModelRunner(model_or_function,
                                   preprocess_function=preprocess_function)
    elif callable(model_or_function):
        if preprocess_function is None:
            runner = model_or_function
        else:

            def runner(input_data):
                return model_or_function(preprocess_function(input_data))
    else:
        raise TypeError(
            'model_or_function argument must be string (path to model), '
            'bytes (serialized onnx model), or function')
    return runner


def get_kwargs_applicable_to_function(function, kwargs):
    """Returns a subset of `kwargs` of only arguments and keyword arguments of `function`.

    Uses `inspect.signature`, which sees through decorators. Names caught by a `*args` or `**kwargs`
    of `function` are not matched.
    """
    params = inspect.signature(function).parameters.values()
    names = {p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
    return {key: value for key, value in kwargs.items() if key in names}


def to_xarray(data: numpy.typing.ArrayLike, axis_labels, required_labels=None):
    """Converts numpy data and axes labels to an xarray object."""
    if isinstance(axis_labels, dict):
        # key = axis index, value = label
        # not all axes have to be present in the input, but we need to provide
        # a name for each axis
        # first ensure negative indices are converted to positive ones
        indices = list(axis_labels.keys())
        for index in indices:
            if index < 0:
                axis_labels[np.ndim(data) + index] = axis_labels.pop(index)
        labels = [
            axis_labels[index] if index in axis_labels else f'dim_{index}'
            for index in range(np.ndim(data))
        ]
    else:
        labels = list(axis_labels)

    # check if the required labels are present
    if required_labels is not None:
        for label in required_labels:
            assert label in labels, f'Required axis-label missing: {label}'

    # import here because it's slow
    import xarray as xr  # pylint: disable=import-outside-toplevel

    return xr.DataArray(data, dims=labels)


def move_axis(data, label, new_position):
    """Moves a named axis to a new position in an xarray DataArray object.

    Args:
        data (DataArray): Object with named axes
        label (str): Name of the axis to move
        new_position (int): Numerical new position of the axis.
                            Negative indices are accepted.

    Returns:
        data with axis in new position
    """
    # find current position of axis
    try:
        pos = data.dims.index(label)
    except ValueError as e:
        raise ValueError(
            f'Axis name {label} does not exist in input data') from e

    # create list of labels with new ordering
    axis_labels = list(data.dims)
    # the new position will be _before_ the given index, so will fail with a negative index
    # convert to a positive index in that case
    if new_position < 0:
        new_position += len(axis_labels)
    axis_labels.insert(new_position, axis_labels.pop(pos))
    # do the move
    return data.transpose(*axis_labels)


def onnx_model_node_loader(model_path):
    """Onnx model and node labels loader.

    Load onnx model and return the labels of its input/output nodes and the data type of input node.

    Args:
        model_path (str): The path to a ONNX model on disk.

    Returns:
        tuple: A 4-tuple of:
            - onnx_model (onnx.ModelProto): The loaded ONNX model.
            - label_input_node (str): Name of the first input node.
            - dtype_input_node (numpy.dtype): Numpy dtype of the first input node.
            - label_output_node (str): Name of the first output node.
    """
    # these imports are done in the function because they are slow
    import onnx
    onnx_model = onnx.load(model_path)  # load onnx model
    label_input_node = onnx_model.graph.input[0].name
    label_output_node = onnx_model.graph.output[0].name
    elem_type = onnx_model.graph.input[0].type.tensor_type.elem_type
    dtype_input_node = onnx.helper.tensor_dtype_to_np_dtype(elem_type)

    return onnx_model, label_input_node, dtype_input_node, label_output_node


def locate_channels_axis(data_shape):
    """Determine index of (colour) channels axis in input data.

    The channels axis is assumed to have size 3 (for colour images) or 1
    (for greyscale images). An error is raised if this is not the case or the channels
    axis could not be found.

    Args:
        data_shape (tuple): The shape of one data item, without a batch axis

    Returns:
        0 or -1 indicating the index of the channels axis.
    """
    # check for channels axis of size 1 or 3
    channels_axis_index = None
    sizes = (1, 3)
    for size in sizes:
        # check if the first or last axis has the given size
        channels_first = data_shape[0] == size
        channels_last = data_shape[-1] == size
        # if both are true, we cannot determine the location of the channels axis
        if channels_first and channels_last:
            raise ValueError(
                f'Could not automatically determine the location of the colour channels axis'
                f' because both the first and last axis have size {size}. Please provide the'
                f' location of the channels axis using the axis_labels argument'
            )
        # if one of the two is true, we return the corresponding axis location
        if channels_first:
            channels_axis_index = 0
            break
        if channels_last:
            channels_axis_index = -1
            break

    # if channels_axis_index is still None, the location could not be determined
    if channels_axis_index is None:
        raise ValueError(
            'Could not automatically determine location of the colour channels axis.'
            ' Please provide the location of the channels axis using the axis_labels argument'
        )
    warnings.warn(
        f'The index of the colour channels axis in the input data was automatically determined'
        f' to be {channels_axis_index}. Use the axis_labels to manually specify the index of'
        f' the channels axis if this is incorrect.')
    return channels_axis_index


def renamed_kwargs(**renames):
    """Decorator that keeps accepting deprecated keyword argument names.

    Args:
        renames: mapping of old keyword name to new keyword name.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for old, new in renames.items():
                if old in kwargs:
                    if new in kwargs:
                        raise TypeError(f'{func.__name__}() got both {old!r} and {new!r}')
                    warnings.warn(f'{func.__name__}(): {old!r} is deprecated, use {new!r} instead.',
                                  FutureWarning,
                                  stacklevel=2)
                    kwargs[new] = kwargs.pop(old)
            return func(*args, **kwargs)

        return wrapper

    return decorator

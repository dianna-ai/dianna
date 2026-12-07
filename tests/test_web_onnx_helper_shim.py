"""Test the browser stand-in for onnx.helper (web/shims/onnx/helper.py) against onnx itself."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from onnx import TensorProto
from onnx import helper

SHIM = Path(__file__).parents[1] / 'web' / 'shims' / 'onnx' / 'helper.py'


def _load_shim():
    spec = importlib.util.spec_from_file_location('onnx_helper_shim', SHIM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('tensor_type', [
    TensorProto.FLOAT16, TensorProto.FLOAT, TensorProto.DOUBLE,
    TensorProto.INT8, TensorProto.INT16, TensorProto.INT32, TensorProto.INT64,
    TensorProto.UINT8, TensorProto.UINT16, TensorProto.UINT32, TensorProto.UINT64,
    TensorProto.BOOL,
])
def test_tensor_dtype_to_np_dtype_matches_onnx(tensor_type):
    """The shim maps each numeric ONNX element type to the same numpy dtype as onnx does."""
    assert _load_shim().tensor_dtype_to_np_dtype(tensor_type) == np.dtype(helper.tensor_dtype_to_np_dtype(tensor_type))

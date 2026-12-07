"""Test the browser stand-in for onnxruntime (web/shims/onnxruntime.py) in Pyodide.

Runs with the browser dashboard tests: pytest -v -m dashboard --dashboard --web
"""
import base64
import json
from pathlib import Path
import numpy as np
import onnx
import pytest

pytestmark = pytest.mark.dashboard

SHIMS = Path(__file__).parents[1] / 'web' / 'shims'
SHIM = SHIMS / 'onnxruntime.py'
PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/pyodide.mjs'

RUN_SHIM = """
import base64, json
import numpy as np
import onnxruntime as ort
session = ort.InferenceSession(base64.b64decode(MODEL))
probs, label = session.run(None, {'x': np.array([[0.1, 0.7, 0.2]], dtype=np.float32)})
json.dumps({'probs': [str(probs.dtype), probs.tolist()], 'label': [str(label.dtype), label.tolist()]})
"""


def _model_with_int64_output():
    """A model that returns its float32 input and, like a classifier's label, its argmax as int64."""
    from onnx import TensorProto
    from onnx import helper
    graph = helper.make_graph(
        [helper.make_node('Identity', ['x'], ['probs']),
         helper.make_node('ArgMax', ['x'], ['label'], axis=1)],
        'int64_output',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info('probs', TensorProto.FLOAT, [1, 3]),
         helper.make_tensor_value_info('label', TensorProto.INT64, [1, 1])],
    )
    # IR version 8: onnxruntime-web 1.20 rejects the newer default of recent onnx versions
    return helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8).SerializeToString()


def _identity_model(tensor_type):
    """A model that returns its input unchanged, with input and output of the given ONNX type."""
    from onnx import helper
    graph = helper.make_graph(
        [helper.make_node('Identity', ['x'], ['y'])],
        'identity',
        [helper.make_tensor_value_info('x', tensor_type, [1, 3])],
        [helper.make_tensor_value_info('y', tensor_type, [1, 3])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8).SerializeToString()


@pytest.fixture(scope='module')
def pyodide_page(request, browser):
    """One page with Pyodide, numpy and the shims for onnxruntime and onnx, shared by the tests of this module."""
    if not request.config.getoption('--web'):
        pytest.skip('Use `--web` to test the browser version.')
    # the shims for onnxruntime and onnx (which needs protobuf), laid out as web/build.py does
    files = {
        'onnxruntime.py': SHIM.read_text(),
        'onnx/__init__.py': (SHIMS / 'onnx' / '__init__.py').read_text(),
        'onnx/helper.py': (SHIMS / 'onnx' / 'helper.py').read_text(),
        'onnx/onnx_ml_pb2.py': Path(onnx.onnx_ml_pb2.__file__).read_text(),
    }
    page = browser.new_page()
    page.evaluate(
        """async ([url, files]) => {
            const {loadPyodide} = await import(url);
            const pyodide = await loadPyodide();
            await pyodide.loadPackage(['numpy', 'micropip']);
            // onnx_ml_pb2 needs a newer protobuf than the one Pyodide bundles
            await pyodide.pyimport('micropip').install('protobuf>=6');
            pyodide.FS.mkdirTree('/home/pyodide/onnx');
            for (const [path, text] of Object.entries(files)) {
                pyodide.FS.writeFile('/home/pyodide/' + path, text);
            }
            window.pyodide = pyodide;
        }""",
        [PYODIDE_URL, files],
    )
    yield page
    page.close()


def _run_in_pyodide(page, model, code):
    """Run `code` in Pyodide with the model (base64) in MODEL; returns the JSON that `code` ends with, parsed."""
    return json.loads(page.evaluate(
        """async ([model, code]) => {
            window.pyodide.globals.set('MODEL', model);
            return await window.pyodide.runPythonAsync(code);
        }""",
        [base64.b64encode(model).decode(), code],
    ))


def test_shim_keeps_output_dtypes(pyodide_page):
    """The shim returns each output with the model's type, so an int64 output stays int64."""
    result = _run_in_pyodide(pyodide_page, _model_with_int64_output(), RUN_SHIM)
    assert result['label'] == ['int64', [[1]]]
    assert result['probs'][0] == 'float32'
    assert result['probs'][1][0] == pytest.approx([0.1, 0.7, 0.2])


@pytest.mark.parametrize('dtype', ['float16', 'float64', 'int8', 'int32', 'uint8', 'uint64', 'bool'])
def test_shim_passes_dtypes_through(pyodide_page, dtype):
    """Inputs reach the model with their own dtype, as with onnxruntime, and outputs come back with theirs.

    float16 also covers onnxruntime-web returning a Float16Array, which Pyodide cannot proxy.
    """
    from onnx import helper
    tensor_type = helper.np_dtype_to_tensor_dtype(np.dtype(dtype))
    code = f"""
import base64, json
import numpy as np
import onnxruntime as ort
session = ort.InferenceSession(base64.b64decode(MODEL))
(y,) = session.run(None, {{'x': np.array([[0, 1, 2]]).astype('{dtype}')}})
json.dumps([str(y.dtype), y.tolist()])
"""
    result = _run_in_pyodide(pyodide_page, _identity_model(tensor_type), code)
    assert result == [dtype, np.array([[0, 1, 2]]).astype(dtype).tolist()]


def test_shim_python_ints_reach_int64_input(pyodide_page):
    """Python ints become int32 in Pyodide but int64 on desktop; an int64 input gets int64, as with onnxruntime."""
    from onnx import TensorProto
    code = """
import base64, json
import onnxruntime as ort
session = ort.InferenceSession(base64.b64decode(MODEL))
(y,) = session.run(None, {'x': [[0, 1, 2]]})
json.dumps([str(y.dtype), y.tolist()])
"""
    assert _run_in_pyodide(pyodide_page, _identity_model(TensorProto.INT64), code) == ['int64', [[0, 1, 2]]]

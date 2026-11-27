"""Test the browser stand-in for onnxruntime (web/shims/onnxruntime.py) in Pyodide.

Runs with the browser dashboard tests: pytest -v -m dashboard --dashboard --web
"""
import base64
import json
from pathlib import Path
import pytest

pytestmark = pytest.mark.dashboard

SHIM = Path(__file__).parents[1] / 'web' / 'shims' / 'onnxruntime.py'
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


def test_shim_keeps_output_dtypes(request, browser):
    """The shim returns each output with the model's type, so an int64 output stays int64."""
    if not request.config.getoption('--web'):
        pytest.skip('Use `--web` to test the browser version.')
    page = browser.new_page()
    try:
        result = page.evaluate(
            """async ([url, shim, model, code]) => {
                const {loadPyodide} = await import(url);
                const pyodide = await loadPyodide();
                await pyodide.loadPackage('numpy');
                pyodide.FS.writeFile('/home/pyodide/onnxruntime.py', shim);
                pyodide.globals.set('MODEL', model);
                return await pyodide.runPythonAsync(code);
            }""",
            [PYODIDE_URL, SHIM.read_text(), base64.b64encode(_model_with_int64_output()).decode(), RUN_SHIM],
        )
    finally:
        page.close()
    result = json.loads(result)
    assert result['label'] == ['int64', [[1]]]
    assert result['probs'][0] == 'float32'
    assert result['probs'][1][0] == pytest.approx([0.1, 0.7, 0.2])

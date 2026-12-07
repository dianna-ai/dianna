"""Browser stand-in for onnxruntime (which has no Pyodide build): runs the model in onnxruntime-web.

The explainers call the model synchronously from inside their loops, so the JS promises are awaited with
JSPI (`run_sync`). Only the part of the API that dianna uses is implemented.
"""
import js
import numpy as np
from pyodide.code import run_js
from pyodide.ffi import run_sync
from pyodide.ffi import to_js

ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs'
ort = run_sync(run_js(f'import("{ORT_URL}")'))
ort.env.wasm.numThreads = 1  # threads need cross-origin isolation, which a static host does not give


class SessionOptions:
    """Accepted and ignored."""


class _Node:

    def __init__(self, name):
        self.name = name


# Tensors are converted to and from raw bytes in JS: Pyodide cannot proxy every typed array (e.g. Float16Array).
# Like onnxruntime, the shim passes an input on with its own dtype (the type names match numpy's), so a mismatch with
# the model raises instead of being converted. onnxruntime-web wants float16 in a Float16Array where the browser has
# one, else as its bits in a Uint16Array.
_DTYPES = ('float16', 'float32', 'float64', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64',
           'bool')
_make_tensor = run_js('''(ort) => (type, bytes, dims) => {
  const arrays = {
    float16: globalThis.Float16Array ?? Uint16Array, float32: Float32Array, float64: Float64Array,
    int8: Int8Array, int16: Int16Array, int32: Int32Array, int64: BigInt64Array,
    uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array, uint64: BigUint64Array, bool: Uint8Array,
  };
  return new ort.Tensor(type, new arrays[type](bytes.slice().buffer), dims);
}''')(ort)
_tensor_bytes = run_js('(t) => new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength)')


def _input_dtypes(model):
    """The numpy dtype names of the model's inputs, by input name (left out if numpy has no such dtype)."""
    import onnx
    dtypes = {}
    for node in onnx.ModelProto.FromString(model).graph.input:
        try:
            dtypes[node.name] = onnx.helper.tensor_dtype_to_np_dtype(node.type.tensor_type.elem_type).name
        except KeyError:
            pass
    return dtypes


class InferenceSession:
    """An onnxruntime-web session for a model given as bytes or as a file path."""

    def __init__(self, model, sess_options=None, providers=None):
        """Create the session; the options are ignored."""
        if not isinstance(model, bytes):
            with open(model, 'rb') as f:
                model = f.read()
        self._session = run_sync(ort.InferenceSession.create(to_js(model)))
        self._input_dtypes = _input_dtypes(model)

    def get_inputs(self):
        """Input nodes (only their names)."""
        return [_Node(name) for name in self._session.inputNames]

    def get_outputs(self):
        """Output nodes (only their names)."""
        return [_Node(name) for name in self._session.outputNames]

    def run(self, output_names, input_feed, run_options=None):
        """Run the model; returns the outputs as arrays of the model's output types."""
        feeds = js.Object.new()
        for name, value in input_feed.items():
            value = np.asarray(value)
            # numpy makes Python ints int32 in Pyodide (wasm32), but int64 on the 64-bit platforms dianna runs on.
            # Needed by the text page: MovieReviewsModelRunner (dianna/dashboard/_movie_model.py) passes a list
            # of token ids to a model with an int64 input.
            if value.dtype == np.int32 and self._input_dtypes.get(name) == 'int64':
                value = value.astype(np.int64)
            dtype = value.dtype.name
            if dtype not in _DTYPES:
                raise TypeError(f'Input {name!r} has dtype {dtype}, which the browser version does not support')
            setattr(feeds, name, _make_tensor(dtype, to_js(value.tobytes()), to_js(list(value.shape))))
        out = run_sync(self._session.run(feeds)).as_object_map()
        names = output_names or list(self._session.outputNames)
        return [
            np.frombuffer(_tensor_bytes(out[n]).to_py(),
                          dtype=out[n].type).reshape(out[n].dims.to_py()).copy()
            for n in names
        ]

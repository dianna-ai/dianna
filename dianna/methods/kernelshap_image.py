import logging
import numpy as np
import shap
import skimage.segmentation
from dianna import utils
from dianna._logging_utils import LoggingContext
from dianna.utils.predict import make_predictions


class KERNELSHAPImage:
    """Kernel SHAP implementation based on shap https://github.com/slundberg/shap.

    After `explain`, `explainer` holds shap's KernelExplainer. Its `expected_value` is the model output
    with all segments masked, per class: for each class, the relevance of each segment adds up to the
    model output for the full image minus `expected_value`.
    """

    def __init__(self, axis_labels=None, preprocess_function=None):
        """Kernelshap initializer.

        Arguments:
            axis_labels (dict/list, optional): If a dict, key,value pairs of axis index, name.
                                               If a list, the name of each axis where the index
                                               in the list is the axis index
            preprocess_function (callable, optional): Function to preprocess input data with
        """
        self.preprocess_function = preprocess_function
        self.axis_labels = axis_labels if axis_labels is not None else []
        self.explainer = None

    @staticmethod
    def _segment_image(image, n_segments, compactness, sigma, segmentation_kwargs=None):
        """Create segmentation to explain by segment, not every pixel.

        This could help speed-up the calculation when the input size is very large.

        This function segments image using k-means clustering in Color-(x,y,z) space. It uses
        scikit-image.

        Args:
            image (np.ndarray): Input image to be segmented.
            n_segments (int): The (approximate) number of labels in the segmented output image
            compactness (int): Balances color proximity and space proximity.
            sigma (float): Width of Gaussian smoothing kernel
            segmentation_kwargs (dict, optional): Extra keyword arguments for skimage.segmentation.slic

        Returns:
            integer mask indicating segment labels with the shape of the input image.
            Labels are consecutive and start at 0, whatever slic's `start_label`, so label k is feature k.
            the number of segments is less than or equal to n_segments.

        Check keyword arguments for the skimage.segmentation.slic function
        via the following link:
        https://scikit-image.org/docs/dev/api/skimage.segmentation.html#skimage.segmentation.slic
        """
        image_segments = skimage.segmentation.slic(image=image,
                                                   n_segments=n_segments,
                                                   compactness=compactness,
                                                   sigma=sigma,
                                                   **(segmentation_kwargs or {}))
        # relabel to 0..n-1 so segment labels index the SHAP features directly
        return np.unique(image_segments, return_inverse=True)[1].reshape(image_segments.shape)

    def explain(
        self,
        model_or_function,
        input_data,
        labels,
        nsamples='auto',
        background=None,
        n_segments=100,
        compactness=10.0,
        sigma=0,
        l1_reg=False,
        batch_size=100,
        segmentation_kwargs=None,
        shap_values_kwargs=None,
    ):
        """Run the KernelSHAP explainer.

        The model will be called with the function of image segmentation.

        Args:
            model_or_function (callable or str): The function that runs the model to be explained _or_
                                                 the path to a ONNX model on disk.
            input_data (np.ndarray): Data to be explained. It is mandatory to only
                                     provide a single example as input. This is because
                                     KernelShap is generally used for sample-based
                                     interpretability, training a separate interpretable
                                     model to explain a model prediction on each individual
                                     example. Can be a 2D greyscale image, a 1- or 3-channel
                                     image, or an image with any number of channels (specify
                                     `axis_labels` when the channels axis does not have size
                                     1 or 3).
            labels (Iterable(int)): Indices of classes to be explained
            nsamples ("auto" or int): Number of times to re-evaluate the model when
                                      explaining each prediction. More samples lead
                                      to lower variance estimates of the SHAP values.
                                      The "auto" setting uses
                                      `nsamples = 2 * X.shape[1] + 2048`
            background (int, float or array-like, optional): Background colour (scalar or
                                     per-channel sequence matching the channels axis) for the
                                     masked image. None (default) uses the per-channel mean.
            n_segments (int): The (approximate) number of labels in the segmented output image
            compactness (int): Balances color proximity and space proximity. Higher values give
                               more weight to space proximity, making superpixel shapes more
                               square/cubic.
            sigma (float): Width of Gaussian smoothing kernel for pre-processing for
                           each dimension of the image. Zero means no smoothing.
            l1_reg (str, float or bool): Feature selection of the SHAP regression, see shap's
                                         KernelExplainer.shap_values. False (default) gives every
                                         segment a value, e.g. "num_features(10)" keeps only the top 10.
            batch_size (int): Number of masked images to create and run through the model at once.
            segmentation_kwargs (dict, optional): Extra keyword arguments passed on to
                skimage.segmentation.slic, e.g. {'start_label': 0, 'max_num_iter': 20}. See
                https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.slic
            shap_values_kwargs (dict, optional): Extra keyword arguments passed on to
                shap.KernelExplainer.shap_values, e.g. {'gc_collect': True}. See
                https://github.com/shap/shap/blob/master/shap/explainers/_kernel.py

        Returns:
            Relevance scores (Shapley values) for each class (np.ndarray).
        """
        if callable(model_or_function):
            self.input_node_dtype = np.float32
            self.model = model_or_function
        else:
            onnx_model, _, self.input_node_dtype, \
                output_node = utils.onnx_model_node_loader(model_or_function)
            # create onnxruntime session once for efficient repeated inference
            import onnxruntime as rt  # pylint: disable=import-outside-toplevel
            onnx_session = rt.InferenceSession(onnx_model.SerializeToString())
            input_names = [node.name for node in onnx_session.get_inputs()]

            def run_onnx(model_input):
                if not isinstance(model_input, (list, tuple)):
                    model_input = [model_input]
                return onnx_session.run([output_node], dict(zip(input_names, model_input, strict=True)))[0]

            self.model = run_onnx
        self.labels = labels
        self.input_data = self._prepare_image_data(input_data)
        self.background = background
        self.batch_size = batch_size

        # call the segment method to create segmentation of input image
        self.image_segments = self._segment_image(self.input_data, n_segments,
                                                  compactness, sigma,
                                                  segmentation_kwargs)
        n_segments = np.unique(self.image_segments).size

        # Explain one instance (all segments on) against one background (all segments off). shap's model
        # evaluations scale with background rows x instances, and shap returns all classes either way.
        self.explainer = explainer = shap.KernelExplainer(self._runner, np.zeros((1, n_segments)))

        # Temporarily hide warnings, because shap is very spammy
        # `shap_values_list` has shape (n_samples, n_features, n_classes) in shap 0.46+
        with LoggingContext(level=logging.CRITICAL):
            shap_values_list = explainer.shap_values(np.ones((1, n_segments)),
                                                     nsamples=nsamples,
                                                     l1_reg=l1_reg,
                                                     **(shap_values_kwargs or {}))

        # create relevances where shape is (n_classes, *image_segments.shape)
        relevances = _create_relevances(shap_values_list, self.image_segments)

        if labels is not None:
            relevances = relevances[list(labels)]

        return relevances

    def _prepare_image_data(self, input_data):
        """Transforms the data to be of the shape and type KernelSHAP expects.

        Args:
            input_data (NumPy-compatible array): Data to be explained
        Returns:
            transformed input data
        """
        # a greyscale image without channels axis gets one, which is removed again before running the model
        self.no_channels = np.ndim(input_data) == 2
        if self.no_channels:
            input_data = np.asarray(input_data)[..., np.newaxis]
            self.axis_labels = {2: 'channels'}
        # automatically determine the location of the channels axis if no axis_labels were provided
        axis_label_names = self.axis_labels.values() if isinstance(
            self.axis_labels, dict) else self.axis_labels
        if not axis_label_names:
            channels_axis_index = utils.locate_channels_axis(input_data.shape)
            self.axis_labels = {channels_axis_index: 'channels'}
        elif 'channels' not in axis_label_names:
            raise ValueError(
                'When providing axis_labels it is required to provide the location'
                ' of the channels axis')

        input_data = utils.to_xarray(input_data, self.axis_labels)
        # ensure channels axis is last and keep track of where it was so we can move it back
        self.channels_axis_index = input_data.dims.index('channels')
        input_data = utils.move_axis(input_data, 'channels', -1)

        return input_data

    def _mask_image(self,
                    features,
                    segmentation,
                    image,
                    background=None,
                    channels_axis_index=2,
                    datatype=np.float32):
        """Define a function that depends on a binary mask representing if an image region is hidden.

        Args:
            features (np.ndarray): A matrix of samples (# samples x # features)
                                   on which to explain the model's output.
            segmentation (np.ndarray): Image segmentations generated by
                                       the function _segment_image (labels 0..n_features-1)
            image (np.ndarray): Image to be explained
            background (int): Background color for the masked image
            channels_axis_index (int): See the function _prepare_image_data
            datatype (np.dtype): Datatype for the returned value
        """
        image = np.asarray(image)
        # check the background color
        if background is None:
            background = image.mean(axis=(0, 1))

        hidden = features == 0
        # cast before selecting so the (large) output is allocated once, in the target dtype
        out = np.where(hidden[:, segmentation, np.newaxis],
                       np.asarray(background).astype(datatype),
                       image.astype(datatype))

        # move channels axis back to its original position (+1 for the batch axis)
        if channels_axis_index != 2:
            out = np.moveaxis(out, -1, channels_axis_index + 1)

        return out

    def _runner(self, features):
        """Define a runner/wrapper to load models and values.

        Masks and runs the samples in batches, so memory does not grow with the number of samples.

        Args:
            features (np.ndarray): A matrix of samples (# samples x # features)
                                   on which to explain the model's output.
        """
        return make_predictions(features, self._run_batch, self.batch_size)

    def _run_batch(self, features):
        """Mask the image for a batch of samples and run the model on it."""
        model_input = self._mask_image(features, self.image_segments,
                                       self.input_data, self.background,
                                       self.channels_axis_index,
                                       self.input_node_dtype)
        if self.no_channels:
            model_input = model_input[..., 0]
        if self.preprocess_function is not None:
            model_input = self.preprocess_function(model_input)
        return self.model(model_input)


def _create_relevances(shap_values_list, image_segments):
    """Create relevance scores from the shap values and the image segments.

    The result has a shape of (n_classes, *image_segments.shape).
    """
    # shap 0.46+ returns an array of shape (n_samples, n_features, n_classes).
    # Take sample 0 and transpose to (n_classes, n_features/n_segments).
    shap_array = np.asarray(shap_values_list)
    per_class_values = shap_array[0].T.astype(
        np.float64)  # (n_classes, n_segments)
    return per_class_values[:, image_segments]

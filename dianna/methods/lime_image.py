"""LIME image explainer."""

import numpy as np
import skimage.segmentation
from lime.lime_image import ImageExplanation
from lime.lime_image import LimeImageExplainer
from dianna import utils


def _segment_multichannel_image(image: np.ndarray) -> np.ndarray:
    """Segment a non-RGB image with SLIC, relabelled consecutively from 0.

    LIME's default segmentation (quickshift) converts inputs to Lab colour space,
    which only accepts 3-channel RGB images. SLIC supports arbitrary channel counts
    when ``channel_axis=-1`` and ``convert2lab=False``.
    """
    segments = skimage.segmentation.slic(image,
                                         channel_axis=-1,
                                         convert2lab=False,
                                         start_label=0)
    # LIME indexes superpixels 0..n-1 directly; relabel consecutively in case SLIC skips a label
    return np.unique(segments, return_inverse=True)[1].reshape(segments.shape)


class LIMEImage:
    """Wrapper around the LIME explainer.

    Lime explainer byMarco Tulio Correia Ribeiro
    (https://github.com/marcotcr/lime).

    After `explain`, `explanation` holds LIME's own result (lime.lime_image.ImageExplanation): per label the
    `intercept` of LIME's linear surrogate model, plus `score` (R² of the surrogate on the perturbed
    samples; low means the relevances are unreliable) and `local_pred` (the surrogate's prediction for
    the input, to compare with the model's). lime 0.2 keeps `score` and `local_pred` for the last
    explained label only.
    """

    def __init__(self,
                 kernel_width=25,
                 kernel=None,
                 verbose=False,
                 feature_selection='auto',
                 random_state=None,
                 axis_labels=None,
                 preprocess_function=None,
                 ):
        """Initializes Lime explainer.

        Args:
            kernel_width (int, optional): kernel width
            kernel (callable, optional): kernel
            verbose (bool, optional): verbose
            feature_selection (str, optional): feature selection
            random_state (int or np.RandomState, optional): seed or random state
            axis_labels (dict/list, optional): If a dict, key,value pairs of axis index, name.
                                               If a list, the name of each axis where the index
                                               in the list is the axis index
            preprocess_function (callable, optional): Function to preprocess input data with

        """
        self.preprocess_function = preprocess_function
        self.axis_labels = axis_labels if axis_labels is not None else []
        self.explanation = None
        self.explainer = LimeImageExplainer(kernel_width,
                                            kernel,
                                            verbose,
                                            feature_selection,
                                            random_state,
                                            )

    def explain(self,
                model_or_function,
                input_data,
                labels,
                top_labels=None,
                num_features=10,
                num_samples=5000,
                return_masks=True,
                positive_only=False,
                hide_rest=True,
                background=None,
                explain_instance_kwargs=None,
                image_mask_kwargs=None,
                ):
        """Run the LIME explainer.

        Args:
            model_or_function (callable or str): The function that runs the model to be explained _or_
                                                 the path to a ONNX model on disk.
            input_data (np.ndarray): Data to be explained. Can be a 2D greyscale image, a 1- or 3-channel
                                     image, or an image with any number of channels (specify `axis_labels`
                                     when the channels axis does not have size 1 or 3).
            labels (Iterable(int)): Indices of classes to be explained
            top_labels: Top labels
            num_features (int): Number of features
            num_samples (int): Number of samples
            return_masks (bool): If true, return discretized masks. Otherwise, return LIME scores
            positive_only (bool): Positive only
            hide_rest (bool): Hide rest
            background: Colour (scalar or per-channel sequence matching the channels axis) that hidden
                        superpixels are filled with, in the range of input_data. None (default) uses
                        the per-channel mean of the image.
            explain_instance_kwargs (dict, optional): Extra keyword arguments passed on to
                LimeImageExplainer.explain_instance, e.g. {'batch_size': 50, 'segmentation_fn': fn}.
                For images with a channel count other than 1 or 3, SLIC segmentation is used by
                default unless `segmentation_fn` is provided. See
                https://lime-ml.readthedocs.io/en/latest/lime.html#lime.lime_image.LimeImageExplainer.explain_instance
            image_mask_kwargs (dict, optional): Extra keyword arguments passed on to
                ImageExplanation.get_image_and_mask (only used if return_masks is True), e.g.
                {'min_weight': 0.1}. See
                https://lime-ml.readthedocs.io/en/latest/lime.html#lime.lime_image.ImageExplanation.get_image_and_mask

        Returns:
            np.ndarray: An array (np.ndarray) containing the LIME explanations for each class.
        """
        input_data, full_preprocess_function = self._prepare_image_data(input_data)
        hide_color = input_data.mean(axis=(0, 1)) if background is None else background
        runner = utils.get_function(model_or_function, preprocess_function=full_preprocess_function)

        extra_explain_kwargs = dict(explain_instance_kwargs or {})
        if input_data.shape[-1] != 3 and extra_explain_kwargs.get('segmentation_fn') is None:
            extra_explain_kwargs['segmentation_fn'] = _segment_multichannel_image

        # run the explanation.
        explanation = self.explainer.explain_instance(input_data,
                                                      runner,
                                                      labels=labels,
                                                      top_labels=top_labels,
                                                      num_features=num_features,
                                                      num_samples=num_samples,
                                                      hide_color=hide_color,
                                                      **extra_explain_kwargs,
                                                      )
        self.explanation = explanation
        if return_masks:
            maps = [explanation.get_image_and_mask(label, positive_only=positive_only, hide_rest=hide_rest,
                                                   num_features=num_features, **(image_mask_kwargs or {}))[1]
                    for label in labels]
        else:
            maps = [self._get_explanation_values(label, explanation) for label in labels]

        # convert to numpy array with shape[labels, map_dims_0, map_dims_1]
        map_shape = maps[0].shape
        maps = np.concatenate(maps).reshape(len(labels), *map_shape)
        return maps

    def _prepare_image_data(self, input_data):
        """Transforms the data to be of the shape and type LIME expects.

        Args:
            input_data (NumPy-compatible array): Data to be explained

        Returns:
            transformed input data, preprocessing function to use with utils.get_function()
        """
        # a greyscale image without channels axis gets one, which is removed again before running the model
        no_channels = np.ndim(input_data) == 2
        if no_channels:
            input_data = np.asarray(input_data)[..., np.newaxis]
            self.axis_labels = {2: 'channels'}
        # automatically determine the location of the channels axis if no axis_labels were provided
        axis_label_names = self.axis_labels.values() if isinstance(self.axis_labels, dict) else self.axis_labels
        if not axis_label_names:
            channels_axis_index = utils.locate_channels_axis(input_data.shape)
            self.axis_labels = {channels_axis_index: 'channels'}
        elif 'channels' not in axis_label_names:
            raise ValueError("When providing axis_labels it is required to provide the location"
                             " of the channels axis")

        input_data = utils.to_xarray(input_data, self.axis_labels)
        # ensure channels axis is last and keep track of where it was so we can move it back
        channels_axis_index = input_data.dims.index('channels')
        input_data = utils.move_axis(input_data, 'channels', -1)
        # LIME's quickshift segmentation requires 3 channels and get_image_and_mask requires at least 2.
        # If the input has one channel, assume it is greyscale and duplicate it to 3 identical channels.
        greyscale = False
        if len(input_data['channels']) == 1:
            greyscale = True
            input_data = input_data.sel(channels=0).expand_dims({'channels': 3}, axis=input_data.dims.index('channels'))
        # create preprocessing function that puts model input generated by LIME into the right shape and dtype,
        # followed by running the user's preprocessing function
        full_preprocess_function = self._get_full_preprocess_function(channels_axis_index, input_data.dtype,
                                                                      greyscale, no_channels)
        # LIME requires float64 numpy data
        return input_data.values.astype(np.float64), full_preprocess_function

    def _get_full_preprocess_function(self, channel_axis_index, dtype, greyscale=False, no_channels=False):
        """Creates a full preprocessing function.

        Creates a preprocessing function that incorporates both the (optional) user's
        preprocessing function, as well as any needed dtype and shape conversions

        Args:
            channel_axis_index (int): Axis index of the channels in the input data
            dtype (type): Data type of the input data (e.g. np.float32)
            greyscale (bool): Whether or not the data is greyscale (i.e. one channel)
            no_channels (bool): Remove the channels axis altogether (greyscale input without channels axis)

        Returns:
            Function that first ensures the data has the same shape and type as the input data,
            then runs the users' preprocessing function
        """
        # LIME generates numpy arrays, so numpy is used to move the channel axis back to where it
        # was in the input data
        # one is added to the channels axis index because there is an extra first axis: the batch axis
        # if the data was greyscale, also remove the extra channels
        if no_channels:
            def moveaxis_function(data):
                return data[..., 0].astype(dtype)
        elif greyscale:
            def moveaxis_function(data):
                return np.moveaxis(data[..., [0]], -1, channel_axis_index + 1).astype(dtype)
        else:
            def moveaxis_function(data):
                return np.moveaxis(data, -1, channel_axis_index + 1).astype(dtype)

        if self.preprocess_function is None:
            return moveaxis_function
        return lambda data: self.preprocess_function(moveaxis_function(data))

    def _get_explanation_values(self, label: int, explanation: ImageExplanation) -> np.ndarray:
        """Get the importance scores from LIME in a salience map.

        Leverages the `ImageExplanation` class from LIME to generate salience maps.
        These salience maps are constructed using the segmentation masks from
        the explanation and fills these with the scores from the surrogate model
        (default for LIME is Ridge regression) used for the explanation.

        Args:
            label: The class label for the given explanation
            explanation: An Image Explanation generated by LIME

        Returns:
            A salience map containing the feature importances from LIME
        """
        class_explanation = explanation.local_exp[label]
        salience_map = np.zeros(explanation.segments.shape,
                                dtype=class_explanation[0][1].dtype) # Ensure same dataype for segment values

        # Fill segments
        for segment_id, segment_val in class_explanation:
            salience_map[segment_id == explanation.segments] = segment_val
        return salience_map

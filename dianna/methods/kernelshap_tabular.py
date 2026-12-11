from typing import Callable
from typing import Iterable
from typing import List
from typing import Optional
from typing import Union
import numpy as np
import shap
from shap import KernelExplainer


class KERNELSHAPTabular:
    """Wrapper around the SHAP Kernel explainer for tabular data.

    After `explain`, `explainer` holds shap's KernelExplainer. Its `expected_value` is the mean model
    output over the training data (per class): the relevances of an input add up to the model output
    for that input minus `expected_value`.
    """

    def __init__(
        self,
        training_data: np.ndarray,
        mode: str = "classification",
        feature_names: Optional[List[str]] = None,
        training_data_kmeans: Optional[int] = None,
        silent: bool = False,
    ) -> None:
        """Initializer of KERNELSHAPTabular.

        Training data must be provided for the explainer to estimate the expected
        values.

        More information can be found in the API guide:
        https://github.com/shap/shap/blob/master/shap/explainers/_kernel.py

        Arguments:
            training_data (np.array): training data, which should be numpy 2d array
            mode (str, optional): "classification" or "regression"
            feature_names (list(str), optional): list of names corresponding to the columns
                                                 in the training data.
            training_data_kmeans(int, optional): summarize the whole training set with
                                                 weighted kmeans
            silent (bool, optional): whether to print progress messages
        """
        if training_data_kmeans:
            self.training_data = shap.kmeans(training_data,
                                             training_data_kmeans)
        else:
            self.training_data = training_data
        self.feature_names = feature_names
        self.mode = mode
        self.explainer: KernelExplainer
        self.silent = silent

    def explain(
        self,
        model_or_function: Union[str, Callable],
        input_tabular: np.ndarray,
        labels: Optional[Iterable[int]] = None,
        link: str = "identity",
        explainer_kwargs: Optional[dict] = None,
        shap_values_kwargs: Optional[dict] = None,
    ) -> np.ndarray:
        """Run the KernelSHAP explainer.

        Args:
            model_or_function (callable or str): The function that runs the model to be explained
                                                 or the path to a ONNX model on disk.
            input_tabular (np.ndarray): Data to be explained.
            labels (Iterable(int), optional): Not used, explanations for all classes are returned.
                                              Accepted so `dianna.explain_tabular` can pass it.
            link (str): A generalized linear model link to connect the feature importance values
                        to the model. Must be either "identity" or "logit".
            explainer_kwargs (dict, optional): Extra keyword arguments passed on to
                shap.KernelExplainer, e.g. {'keep_index': True}.
            shap_values_kwargs (dict, optional): Extra keyword arguments passed on to
                shap.KernelExplainer.shap_values, e.g. {'nsamples': 500, 'l1_reg': 'num_features(5)'}.

        See https://github.com/shap/shap/blob/master/shap/explainers/_kernel.py for both.

        Returns:
            An array (np.ndarray) containing the KernelExplainer explanations for each class.
        """
        self.explainer = KernelExplainer(model_or_function, self.training_data,
                                         link=link, **(explainer_kwargs or {}))

        saliency = np.array(self.explainer.shap_values(input_tabular, silent=self.silent,
                                                       **(shap_values_kwargs or {})))

        if self.mode == 'regression':
            # shap 0.46+ output format depends on input dimensionality:
            # - 1D input (single sample): returns (n_features,) for single-output
            #   or (n_features, n_outputs) for multi-output.
            # - 2D input (batch): returns (n_samples, n_features) for single-output
            #   or (n_samples, n_features, n_outputs) for multi-output.
            # In both cases we take only the first output for multi-output models.
            if np.ndim(input_tabular) == 1:
                # 1D input: multi-output gives (n_features, n_outputs); take first output
                if saliency.ndim == 2:
                    saliency = saliency[:, 0]
            else:
                # 2D input: multi-output gives (n_samples, n_features, n_outputs); take first output
                if saliency.ndim == 3:
                    saliency = saliency[:, :, 0]
            return saliency

        # Classification: shap 0.46+ returns (n_features, n_classes).
        # Transpose to (n_classes, n_features) to match dianna's convention.
        return saliency.T

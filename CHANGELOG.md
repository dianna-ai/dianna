# Changelog

All notable changes to DIANNA are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and DIANNA uses
[semantic versioning](https://semver.org/). Releases before 2.0.0 are
described on the [GitHub releases page](https://github.com/dianna-ai/dianna/releases).

## [Unreleased]

These changes will be released as 2.0.0.

### Breaking changes

- **Upstream options go in one dict per upstream call** (#950). Calling the
  explainer classes directly with flat upstream keyword arguments now raises
  `TypeError`; pass them in the matching dict instead:

  | class | dicts |
  |---|---|
  | `KERNELSHAPImage.explain` | `segmentation_kwargs` (slic), `shap_values_kwargs` |
  | `KERNELSHAPTabular.explain` | `explainer_kwargs`, `shap_values_kwargs` |
  | `LIMEImage.explain` | `explain_instance_kwargs`, `image_mask_kwargs` |
  | `LIMEText.explain` | `explain_instance_kwargs` |
  | `LIMETabular` | `explainer_kwargs` (constructor), `explain_instance_kwargs` (`explain`) |

  For example, `KERNELSHAPTabular(...).explain(x, nsamples=500)` becomes
  `explain(x, shap_values_kwargs={'nsamples': 500})`. Calls through
  `dianna.explain_*` keep working, and now accept many options that were
  rejected before (see Added).
- **Python 3.10 is no longer supported.** DIANNA now supports Python
  3.11–3.14 (#918).
- **Default results change** for several explainers, so relevances will
  differ from those of 1.8.1:
  - RISE image adds masks until the result converges (`n_masks=None`) instead
    of using a fixed number. Pass `n_masks` for the old fixed-count behaviour
    (#920).
  - RISE image fills masked pixels with the mean colour per channel instead
    of zeros (`mask_type='mean'`, #926).
  - LIME image fills hidden superpixels with the mean colour of the image
    instead of each superpixel's own mean colour (`background=None`, #930).
  - KernelSHAP image gives every segment a value (`l1_reg=False`). shap ≥ 0.46
    defaults to `l1_reg="num_features(10)"`, which left all but 10 segments
    empty; pass that value for the old behaviour (#930).
  - KernelSHAP image values now land on the right segments; see Fixed (#919).

### Added

- Upstream LIME, SHAP and `slic` options can be passed through
  `dianna.explain_*`, for example LIME `batch_size`, `segmentation_fn`,
  `distance_metric`, `model_regressor` and `random_seed`, SHAP `nsamples`,
  `l1_reg` and `link`, and slic `max_num_iter` and `start_label` (#950).
  Misspelled options raise an error in the upstream function instead of
  being dropped.
- The explainers keep the upstream results after `explain` (#965):
  LIME explainers have an `explanation` attribute (the surrogate model's
  `intercept`, `score` and `local_pred`), and `KERNELSHAPImage` has an
  `explainer` attribute with SHAP's `expected_value`, as `KERNELSHAPTabular`
  already had. These are available when using the explainer classes
  directly, not through `dianna.explain_*`.
- RISE image `mask_type`: `'mean'`, `'black'`, `'white'`, `'blur'`,
  `'noise'` or a callable (#926).
- `KERNELSHAPImage` accepts a model function, not only an ONNX file (#925).
- ONNX models with several inputs: `preprocess_function` may return one array
  per model input (#927).
- Image explainers accept greyscale images without a channel axis (#937).
- ImageNet preprocessing helper; the dashboard reads the input shape from the
  model instead of assuming a 224×224 ImageNet model (#930).
- Dashboard: bar chart of the model output per class (#928) and a drawing
  canvas for the MNIST example (#929).
- The dashboard runs in the browser, without installing anything, at
  <https://dianna.readthedocs.io/en/latest/dashboard/> (#947).

### Changed

- The visualization parameters `heatmap`, `heatmap_cmap` and `heatmap_range`
  are renamed to `relevances`, `relevances_cmap` and `relevances_range`. The
  old names still work but emit a `FutureWarning` (#924).
- Packaging moved from `setup.cfg` to `pyproject.toml` (#918).
- The documentation on Read the Docs is built from the READMEs (#948). The
  GitHub Pages site is no longer served.

### Fixed

- KernelSHAP image masked and drew segments one position apart, so each
  segment was shown with its neighbour's SHAP value (#919).
- KernelSHAP image evaluated the model len(labels)² times too often when
  explaining several labels (#957).
- KernelSHAP tabular ignored `link` (it was passed as `feature_names`)
  (#950).
- KernelSHAP image results no longer depend on slic's `start_label` (#950).

### Performance

- The ONNX inference session is created once per explanation instead of once
  per batch (#916). KernelSHAP over a month of the land-atmosphere tutorial
  went from 23 s to 5 s.
- KernelSHAP image masking and relevance-map construction are vectorized
  (#919). With #957, one KernelSHAP image explanation of a 1000-class
  224×224 classifier takes about 3 s instead of about 18 minutes.
- LIME image and RISE with a fixed number of masks are 18–24% faster. RISE
  with default settings is slower, because it now adds masks until the
  result converges (#920).

[Unreleased]: https://github.com/dianna-ai/dianna/compare/v1.8.1...HEAD

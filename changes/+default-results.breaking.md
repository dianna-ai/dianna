Default results change for several explainers, so relevances will differ from those of 1.8.1:
- RISE image adds masks until the result converges (`n_masks=None`) instead of using a fixed number. Pass `n_masks` for the old fixed-count behaviour (#920).
- RISE image fills masked pixels with the mean colour per channel instead of zeros (`mask_type='mean'`, #926).
- LIME image fills hidden superpixels with the mean colour of the image instead of each superpixel's own mean colour (`background=None`, #930).
- KernelSHAP image gives every segment a value (`l1_reg=False`). shap ≥ 0.46 defaults to `l1_reg="num_features(10)"`, which left all but 10 segments empty; pass that value for the old behaviour (#930).
- KernelSHAP image values now land on the right segments; see Fixed (#919).

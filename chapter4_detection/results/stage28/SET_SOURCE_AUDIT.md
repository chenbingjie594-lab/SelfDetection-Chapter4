# SET source audit

Official HBS builds a foreground rectangle mask from GT, nearest-resizes it per feature level, applies a residual two-convolution denoiser only to background, and restores foreground features unchanged. Kernel size is `(floor(log2(stride))/2*2)+1`.

Official API separately differentiates FCOS classification, box and centerness losses with respect to each feature, globally normalizes each gradient, averages them, multiplies by a configured factor, and adds the result after HBS. A second detection loss is computed on enhanced features and added to the original losses. HBS/API exist only in `forward_train`; inference has no GT dependency or extra module path.

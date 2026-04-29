# mapping_SC_FC local reproduction

This workspace mirrors the original repository at:

https://github.com/sarwart/mapping_SC_FC

## Notes

- The original code targets TensorFlow 1.x and hard-codes GPU usage.
- This local version uses `tensorflow.compat.v1` so it can still run on modern TensorFlow 2.x installations.
- Model outputs are written to `outputs/` by default.
- The sample dataset `example_data.mat` has been downloaded and validated locally with:
  - `sc.shape == (100, 2278)`
  - `fc.shape == (100, 2278)`
- This machine currently has only Python `3.14.2`. TensorFlow is not available for that interpreter here, so training cannot start until you use a TensorFlow-supported Python version.

## Recommended environment

Use Python `3.11` or `3.12`, then install:

```bash
pip install numpy scipy tensorflow
```

## Train

```bash
python train.py
```

## Inference

```bash
python reload.py --data-path example_data.mat --model-path outputs/model.ckpt-10 --save-path outputs/predicted.mat
```

## Current blocker

Running `python train.py` on the current machine fails immediately with:

```text
ImportError: TensorFlow is required. Install a TF 2.x build that still provides tensorflow.compat.v1.
```

That is an environment issue, not a repository code issue.

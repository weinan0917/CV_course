# MotionBERT

The vendored DSTformer and DropPath code come from the official [MotionBERT repository](https://huggingface.co/walterzhu/MotionBERT/tree/370a9196aa3c89198b134c82476143b01c0fb32c) at revision `370a9196aa3c89198b134c82476143b01c0fb32c`. See LICENSE for Apache 2.0 terms. DSTformer uses a local relative import and PyTorch scaled dot-product attention for its spatial and temporal attention paths. The pinned official MotionBERT-Lite checkpoint is loaded separately when training.


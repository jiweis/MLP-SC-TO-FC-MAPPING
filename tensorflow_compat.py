try:
    import tensorflow.compat.v1 as _tf

    _tf.disable_v2_behavior()

    def glorot_initializer():
        return _tf.glorot_uniform_initializer()

    def __getattr__(name):
        return getattr(_tf, name)

except ImportError as exc:
    raise ImportError(
        "TensorFlow is required. Install a TF 2.x build that still provides tensorflow.compat.v1."
    ) from exc

"""Baseline 1D-CNN from the article (Step 2, Appendix B).

Four conv blocks (16, 32, 32, 64 filters; kernels 7, 5, 5, 3), each Conv(1 x k, no bias)
-> BatchNorm(momentum 0.9) -> ReLU -> MaxPool(1x2); global average pooling -> 64 values;
concat 4 RR features -> Dense(32, ReLU) -> Dense(5, softmax).
Convs are 2-D with a 1 x k kernel on a 1 x 256 input (TFLite Micro / QAT friendly).
Trainable parameters: 16,597 (matches the article only when the convs have NO bias,
which is the usual choice before BatchNorm).
"""
import tensorflow as tf
from tensorflow.keras import layers

import ecg_config as C


def build_model(filters=(16, 32, 32, 64), kernels=(7, 5, 5, 3), dense=32):
    beat = layers.Input(shape=(1, C.WIN, 1), name="beat")
    rr = layers.Input(shape=(4,), name="rr")
    x = beat
    for f, k in zip(filters, kernels):
        x = layers.Conv2D(f, (1, k), padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D((1, 2))(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Concatenate()([x, rr])
    x = layers.Dense(dense, activation="relu")(x)
    out = layers.Dense(len(C.CLASSES), activation="softmax", name="cls")(x)
    return tf.keras.Model([beat, rr], out, name="ecg_cnn")


if __name__ == "__main__":
    m = build_model()
    m.summary()
    trainable = sum(int(tf.size(w)) for w in m.trainable_weights)
    print("trainable params:", trainable)

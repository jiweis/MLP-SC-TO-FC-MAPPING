import numpy as np
from scipy.stats import pearsonr

import tensorflow_compat as tf


# Network Parameters
conn_dim = 2278  # upper-triangle of connectivity matrix
layer_dim = 1024
EPS = 1e-12
initializer = tf.glorot_initializer()

# Store layers weight & bias
weights = {
    "hidden1": tf.Variable(initializer([conn_dim, layer_dim]), name="hidden1_weight"),
    "hidden2": tf.Variable(initializer([layer_dim, layer_dim]), name="hidden2_weight"),
    "hidden3": tf.Variable(initializer([layer_dim, layer_dim]), name="hidden3_weight"),
    "hidden4": tf.Variable(initializer([layer_dim, layer_dim]), name="hidden4_weight"),
    "hidden5": tf.Variable(initializer([layer_dim, layer_dim]), name="hidden5_weight"),
    "hidden6": tf.Variable(initializer([layer_dim, layer_dim]), name="hidden6_weight"),
    "hidden7": tf.Variable(initializer([layer_dim, layer_dim]), name="hidden7_weight"),
    "pred_out": tf.Variable(initializer([layer_dim, conn_dim]), name="pred_out_weight"),
}
biases = {
    "hidden1": tf.Variable(initializer([layer_dim]), name="hidden1_bias"),
    "hidden2": tf.Variable(initializer([layer_dim]), name="hidden2_bias"),
    "hidden3": tf.Variable(initializer([layer_dim]), name="hidden3_bias"),
    "hidden4": tf.Variable(initializer([layer_dim]), name="hidden4_bias"),
    "hidden5": tf.Variable(initializer([layer_dim]), name="hidden5_bias"),
    "hidden6": tf.Variable(initializer([layer_dim]), name="hidden6_bias"),
    "hidden7": tf.Variable(initializer([layer_dim]), name="hidden7_bias"),
    "pred_out": tf.Variable(initializer([conn_dim]), name="pred_out_bias"),
}


def predictor(x, keep_prob):
    hidden_layer1 = tf.matmul(x, weights["hidden1"])
    hidden_layer1 = tf.add(hidden_layer1, biases["hidden1"])
    hidden_layer1 = tf.nn.dropout(hidden_layer1, keep_prob)
    hidden_layer1 = tf.nn.leaky_relu(hidden_layer1, 0.2)

    hidden_layer2 = tf.matmul(hidden_layer1, weights["hidden2"])
    hidden_layer2 = tf.add(hidden_layer2, biases["hidden2"])
    hidden_layer2 = tf.nn.dropout(hidden_layer2, keep_prob)
    hidden_layer2 = tf.nn.tanh(hidden_layer2)

    hidden_layer3 = tf.matmul(hidden_layer2, weights["hidden3"])
    hidden_layer3 = tf.add(hidden_layer3, biases["hidden3"])
    hidden_layer3 = tf.nn.dropout(hidden_layer3, keep_prob)
    hidden_layer3 = tf.nn.leaky_relu(hidden_layer3, 0.2)

    hidden_layer4 = tf.matmul(hidden_layer3, weights["hidden4"])
    hidden_layer4 = tf.add(hidden_layer4, biases["hidden4"])
    hidden_layer4 = tf.nn.dropout(hidden_layer4, keep_prob)
    hidden_layer4 = tf.nn.tanh(hidden_layer4)

    hidden_layer5 = tf.matmul(hidden_layer4, weights["hidden5"])
    hidden_layer5 = tf.add(hidden_layer5, biases["hidden5"])
    hidden_layer5 = tf.nn.dropout(hidden_layer5, keep_prob)
    hidden_layer5 = tf.nn.leaky_relu(hidden_layer5, 0.2)

    hidden_layer6 = tf.matmul(hidden_layer5, weights["hidden6"])
    hidden_layer6 = tf.add(hidden_layer6, biases["hidden6"])
    hidden_layer6 = tf.nn.dropout(hidden_layer6, keep_prob)
    hidden_layer6 = tf.nn.tanh(hidden_layer6)

    hidden_layer7 = tf.matmul(hidden_layer6, weights["hidden7"])
    hidden_layer7 = tf.add(hidden_layer7, biases["hidden7"])
    hidden_layer7 = tf.nn.dropout(hidden_layer7, keep_prob)
    hidden_layer7 = tf.nn.leaky_relu(hidden_layer7, 0.2)

    out_layer = tf.matmul(hidden_layer7, weights["pred_out"])
    out_layer = tf.add(out_layer, biases["pred_out"])
    out_layer = tf.nn.tanh(out_layer)
    return out_layer


def compute_corr_loss(gen_sample, batch_size):
    intra_corr = 0
    count = 0
    for i in range(batch_size):
        start = gen_sample[i, :]
        for j in range(batch_size):
            if j != i:
                count += 1
                temp = gen_sample[j, :]
                corr = correlation_coefficient_loss(start, temp)
                intra_corr += corr
    return intra_corr / count


def correlation_coefficient_loss(x, y):
    mx = tf.reduce_mean(x)
    my = tf.reduce_mean(y)
    xm = tf.subtract(x, mx)
    ym = tf.subtract(y, my)
    r_num = tf.reduce_sum(tf.multiply(xm, ym))
    r_den = tf.sqrt(tf.multiply(tf.reduce_sum(tf.square(xm)), tf.reduce_sum(tf.square(ym))))
    r = r_num / (r_den + EPS)
    return r


def compute_corr(sample):
    sp_corr = 0.0
    count = 0
    for i in range(np.shape(sample)[0]):
        start = sample[i, :]
        for j in range(np.shape(sample)[0]):
            if j != i:
                count += 1
                corr, _ = pearsonr(np.transpose(start), np.transpose(sample[j, :]))
                sp_corr += corr
    return sp_corr / count

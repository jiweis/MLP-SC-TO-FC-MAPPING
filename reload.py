from __future__ import absolute_import, division, print_function

import argparse
import os

import numpy as np
import scipy.io

import tensorflow_compat as tf
from network import predictor


conn_dim = 2278  # upper-triangle of connectivity matrix


with tf.device("/device:CPU:0"):
    sc_input = tf.placeholder(tf.float32, shape=[None, conn_dim], name="SC")
    fc_output = tf.placeholder(tf.float32, shape=[None, conn_dim], name="FC")
    keep_prob = tf.placeholder(tf.float32, name="dropout")
    fc_generated = predictor(sc_input, keep_prob)

    init = tf.global_variables_initializer()
    init_l = tf.local_variables_initializer()
    saver = tf.train.Saver()


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with a saved SC->FC model.")
    parser.add_argument("--data-path", required=True, help="Path to a .mat file containing sc and fc arrays")
    parser.add_argument("--model-path", required=True, help="Checkpoint prefix, e.g. outputs/model.ckpt-10")
    parser.add_argument("--save-path", required=True, help="Where to write the predicted FC .mat file")
    parser.add_argument("--batch-size", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    meta_file = args.model_path + ".meta"
    if not os.path.exists(meta_file):
        raise FileNotFoundError(f"Missing checkpoint metadata: {meta_file}")

    input_data = scipy.io.loadmat(args.data_path)["sc"]
    output_data = scipy.io.loadmat(args.data_path)["fc"]

    output = np.zeros(np.shape(output_data), dtype=np.float32)
    sc_values = np.zeros(np.shape(input_data), dtype=np.float32)
    estimated = np.zeros(np.shape(output_data), dtype=np.float32)
    total = -1

    with tf.Session(config=tf.ConfigProto(allow_soft_placement=True)) as sess:
        sess.run(init)
        sess.run(init_l)
        saver.restore(sess, args.model_path)

        for iters in range(0, np.shape(input_data)[0], args.batch_size):
            batch_in = input_data[iters : iters + args.batch_size, :]
            actual_output = output_data[iters : iters + args.batch_size, :]

            pred = sess.run(fc_generated, feed_dict={sc_input: batch_in, keep_prob: 1.0})

            for row_idx in range(batch_in.shape[0]):
                total += 1
                sc_values[total, :] = batch_in[row_idx, :]
                output[total, :] = actual_output[row_idx, :]
                estimated[total, :] = pred[row_idx, :]

    scipy.io.savemat(args.save_path, {"in": sc_values, "out": output, "predicted": estimated})


if __name__ == "__main__":
    main()

from __future__ import absolute_import, division, print_function

import os

import numpy as np
import scipy.io

import tensorflow_compat as tf
from network import compute_corr, compute_corr_loss, predictor


# Training Parameters
epochs = 20000
nepoch = 10
batch_size = 10
learning_rate = 1e-5
drop_out = 0.5
reg_param = 0.4
reg_constant = 0.001

# Number of connections at input and output
conn_dim = 2278  # upper-triangle of connectivity matrix
data_path = "example_data.mat"

# Paths to save model and training results
save_dir = os.path.join("outputs", "model.ckpt")
save_files = os.path.join("outputs", "training_output.mat")


with tf.device("/device:CPU:0"):
    # Network Inputs
    sc_input = tf.placeholder(tf.float32, shape=[None, conn_dim], name="SC")
    fc_output = tf.placeholder(tf.float32, shape=[None, conn_dim], name="FC")
    keep_prob = tf.placeholder(tf.float32, name="dropout")

    fc_generated = predictor(sc_input, keep_prob)
    fc_gen = predictor(sc_input, 1.0)
    reg = compute_corr_loss(fc_gen, batch_size)
    loss = tf.losses.mean_squared_error(fc_output, fc_generated) + reg_constant * tf.abs(
        reg - reg_param
    )

    optimizer_gen = tf.train.AdamOptimizer(learning_rate)
    train_gen = optimizer_gen.minimize(loss)

    init = tf.global_variables_initializer()
    init_l = tf.local_variables_initializer()
    saver = tf.train.Saver()


def main():
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing training data: {data_path}")

    os.makedirs(os.path.dirname(save_dir), exist_ok=True)

    input_data = scipy.io.loadmat(data_path)["sc"]
    output_data = scipy.io.loadmat(data_path)["fc"]

    if input_data.shape[1] != conn_dim or output_data.shape[1] != conn_dim:
        raise ValueError(
            f"Expected input/output width {conn_dim}, got {input_data.shape[1]} and {output_data.shape[1]}"
        )
    if input_data.shape[0] < batch_size or output_data.shape[0] < batch_size:
        raise ValueError("Dataset must have at least batch_size rows for the current loss.")

    with tf.Session(config=tf.ConfigProto(allow_soft_placement=True)) as sess:
        sess.run(init)
        sess.run(init_l)

        corr = np.zeros((epochs), dtype=np.float32)
        nnloss = np.zeros((epochs), dtype=np.float32)

        for i in range(epochs):
            loss_temp = 0.0
            ci = 0.0
            num_batches = 0

            for iters in range(0, input_data.shape[0], batch_size):
                batch_out = output_data[iters : iters + batch_size, :]
                batch_in = input_data[iters : iters + batch_size, :]
                if batch_in.shape[0] != batch_size:
                    continue

                feed_dict = {fc_output: batch_out, sc_input: batch_in, keep_prob: drop_out}
                _, lt = sess.run([train_gen, loss], feed_dict=feed_dict)

                feed_dict = {fc_output: batch_out, sc_input: batch_in, keep_prob: 1.0}
                generated = sess.run(fc_generated, feed_dict=feed_dict)
                corr_intra = compute_corr(generated)

                loss_temp += lt
                ci += corr_intra
                num_batches += 1

            if num_batches == 0:
                raise RuntimeError("No full batches were available for training.")

            nnloss[i] = loss_temp / num_batches
            corr[i] = ci / num_batches
            print("Epoch %d: G loss: %f Corr: %f" % (i, nnloss[i], corr[i]))

            if (i + 1) % nepoch == 0:
                save_path = saver.save(sess, save_dir, global_step=i + 1)
                print("Model saved in file: %s" % save_path)
                scipy.io.savemat(save_files, {"loss": nnloss, "corr": corr})


if __name__ == "__main__":
    main()

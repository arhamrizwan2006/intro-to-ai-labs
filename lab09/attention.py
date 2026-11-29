"""
Custom Bahdanau-style attention layer for the seq2seq summarization model.

The original tutorial this lab is based on imports an internal path
(tensorflow.python.keras.layers.Layer) and uses K.rnn loops that no longer
work with the current TensorFlow/Keras version. This version computes the
same additive (Bahdanau) attention score, but fully vectorized across all
decoder timesteps at once using batched matrix multiplication instead of
an RNN loop, which is both compatible with current TF and considerably
faster to train.

score(i, t) = V_a^T * tanh(W_a @ encoder_out[i] + U_a @ decoder_out[t])
attention_weights[:, i, t] = softmax over i of score(i, t)
context[t] = sum_i attention_weights[i, t] * encoder_out[i]
"""

import tensorflow as tf
from tensorflow.keras.layers import Layer


class AttentionLayer(Layer):
    """
    Bahdanau-style additive attention between an encoder output sequence
    and a decoder output sequence.

    Inputs:  [encoder_outputs (batch, Tx, enc_dim), decoder_outputs (batch, Ty, dec_dim)]
    Outputs: [context_vectors (batch, Ty, enc_dim), attention_weights (batch, Ty, Tx)]
    """

    def __init__(self, units=None, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        encoder_shape, decoder_shape = input_shape
        enc_dim = encoder_shape[-1]
        dec_dim = decoder_shape[-1]
        units = self.units or enc_dim

        self.W_a = self.add_weight(
            name='W_a', shape=(enc_dim, units),
            initializer='glorot_uniform', trainable=True)
        self.U_a = self.add_weight(
            name='U_a', shape=(dec_dim, units),
            initializer='glorot_uniform', trainable=True)
        self.V_a = self.add_weight(
            name='V_a', shape=(units, 1),
            initializer='glorot_uniform', trainable=True)
        super(AttentionLayer, self).build(input_shape)

    def call(self, inputs):
        encoder_out, decoder_out = inputs
        # encoder_out: (batch, Tx, enc_dim)
        # decoder_out: (batch, Ty, dec_dim)

        encoder_proj = tf.tensordot(encoder_out, self.W_a, axes=[[2], [0]])   # (batch, Tx, units)
        decoder_proj = tf.tensordot(decoder_out, self.U_a, axes=[[2], [0]])   # (batch, Ty, units)

        encoder_proj = tf.expand_dims(encoder_proj, axis=2)   # (batch, Tx, 1, units)
        decoder_proj = tf.expand_dims(decoder_proj, axis=1)   # (batch, 1, Ty, units)

        combined = tf.nn.tanh(encoder_proj + decoder_proj)   # (batch, Tx, Ty, units)
        scores = tf.tensordot(combined, self.V_a, axes=[[3], [0]])   # (batch, Tx, Ty, 1)
        scores = tf.squeeze(scores, axis=-1)                 # (batch, Tx, Ty)

        attn_weights = tf.nn.softmax(scores, axis=1)         # softmax over Tx, per Ty

        # context[t] = sum_i attn_weights[i, t] * encoder_out[i]
        # encoder_out: (batch, Tx, enc_dim) -> (batch, Tx, 1, enc_dim)
        encoder_out_exp = tf.expand_dims(encoder_out, axis=2)           # (batch, Tx, 1, enc_dim)
        weighted = tf.expand_dims(attn_weights, axis=-1) * encoder_out_exp  # (batch, Tx, Ty, enc_dim)
        context_vectors = tf.reduce_sum(weighted, axis=1)               # (batch, Ty, enc_dim)

        attn_weights_out = tf.transpose(attn_weights, perm=[0, 2, 1])   # (batch, Ty, Tx)

        return context_vectors, attn_weights_out

    def compute_output_shape(self, input_shape):
        encoder_shape, decoder_shape = input_shape
        return [
            tf.TensorShape((decoder_shape[0], decoder_shape[1], encoder_shape[2])),
            tf.TensorShape((decoder_shape[0], decoder_shape[1], encoder_shape[1])),
        ]

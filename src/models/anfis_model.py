# src/models/anfis_model.py
"""
TensorFlow ANFIS Implementation (fixed variable registration)
- Ensures GaussianMF sublayers are registered as attributes so Keras
  tracks their trainable variables.
"""

import tensorflow as tf
import numpy as np

EPS = 1e-8

class GaussianMF(tf.keras.layers.Layer):
    def __init__(self, init_mean, init_sigma, name=None):
        super().__init__(name=name)
        # trainable mean
        self.mean = tf.Variable(initial_value=float(init_mean), dtype=tf.float32, trainable=True)
        # sigma param via softplus
        self._sigma_unconstrained = tf.Variable(
            initial_value=float(np.log(np.exp(init_sigma) - 1.0 + EPS)),
            dtype=tf.float32, trainable=True
        )

    def sigma(self):
        return tf.nn.softplus(self._sigma_unconstrained) + EPS

    def call(self, x):
        x = tf.reshape(x, (-1,))
        m = self.mean
        s = self.sigma()
        return tf.exp(-0.5 * tf.square((x - m) / s))


class ANFIS(tf.keras.Model):
    def __init__(self, n_inputs, mfs_per_input=3, init_mf_spread=0.5):
        """
        n_inputs : number of inputs (features)
        mfs_per_input : number of membership functions per input
        """
        super().__init__()
        self.n_inputs = n_inputs
        self.mfs_per_input = mfs_per_input

        # We'll keep a nested list for logic, but ALSO register each MF
        # as an attribute (self.mf_<i>_<j>) so Keras tracks them.
        self._mfs_nested = []  # internal nested list (not required for tracking)
        for i in range(n_inputs):
            input_mfs = []
            # initialize means evenly in [-1, 1]
            means = np.linspace(-1.0, 1.0, mfs_per_input)
            for j, mu in enumerate(means):
                mf = GaussianMF(init_mean=mu, init_sigma=init_mf_spread, name=f"mf_{i}_{j}")
                # Register as attribute to ensure tracking:
                setattr(self, f"mf_{i}_{j}", mf)
                input_mfs.append(mf)
            self._mfs_nested.append(input_mfs)

        # Number of rules
        self.num_rules = (mfs_per_input ** n_inputs)

        # Consequent parameters for first-order TSK: (num_rules, n_inputs + 1)
        self.consequents = tf.Variable(
            tf.random.normal([self.num_rules, self.n_inputs + 1], mean=0.0, stddev=0.5),
            dtype=tf.float32, trainable=True
        )

    def _compute_memberships(self, X):
        """
        Return list length n_inputs with tensors shape (batch, mfs_per_input)
        """
        mems = []
        for i in range(self.n_inputs):
            xi = X[:, i:i+1]  # (batch, 1)
            degs = []
            for j in range(self.mfs_per_input):
                # access registered MF by attribute (ensures we use the same object)
                mf = getattr(self, f"mf_{i}_{j}")
                d = mf(xi)  # returns (batch,)
                degs.append(tf.reshape(d, (-1,1)))
            degs = tf.concat(degs, axis=1)  # (batch, mfs_per_input)
            mems.append(degs)
        return mems

    def _compute_rule_firings(self, mems):
        firing = mems[0]  # (batch, m)
        for i in range(1, len(mems)):
            m = mems[i]
            firing = tf.einsum('br,bs->brs', firing, m)  # (batch, r, m)
            firing = tf.reshape(firing, (tf.shape(firing)[0], -1))  # (batch, r*m)
        firing = tf.clip_by_value(firing, EPS, 1e9)
        return firing

    def call(self, X):
        """
        Forward pass. Returns raw output (not sigmoid-ed).
        X shape: (batch, n_inputs)
        """
        mems = self._compute_memberships(X)
        firing = self._compute_rule_firings(mems)  # (batch, num_rules)

        firing_sum = tf.reduce_sum(firing, axis=1, keepdims=True) + EPS
        norm_firing = firing / firing_sum  # (batch, num_rules)

        batch = tf.shape(X)[0]
        X_bias = tf.concat([tf.ones((batch,1), dtype=tf.float32), X], axis=1)  # (batch, n_inputs+1)

        # rule outputs: (batch, num_rules) = X_bias @ consequents.T
        rule_outputs = tf.matmul(X_bias, self.consequents, transpose_b=True)

        # weighted sum (aggregation)
        out = tf.reduce_sum(norm_firing * rule_outputs, axis=1, keepdims=True)  # (batch,1)
        return out

    def explain(self, X, top_k_rules=5):
        """
        Explain returns memberships per feature and top fired rules for each sample.
        X: 1D (n_inputs,) or 2D (batch, n_inputs)
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X = tf.convert_to_tensor(X, dtype=tf.float32)

        mems = self._compute_memberships(X)
        firing = self._compute_rule_firings(mems)
        firing_sum = tf.reduce_sum(firing, axis=1, keepdims=True) + EPS
        norm_firing = firing / firing_sum

        explanations = []
        for b in range(int(X.shape[0])):
            mem_dict = {}
            for i in range(self.n_inputs):
                mem_dict[f'feature_{i}'] = mems[i][b].numpy().tolist()

            nf = norm_firing[b].numpy()
            top_idx = np.argsort(-nf)[:top_k_rules]
            top_rules = []
            for idx in top_idx:
                top_rules.append({
                    'rule_index': int(idx),
                    'norm_firing': float(nf[idx]),
                    'consequent': self.consequents[idx].numpy().tolist()
                })
            explanations.append({'memberships': mem_dict, 'top_rules': top_rules})

        return explanations

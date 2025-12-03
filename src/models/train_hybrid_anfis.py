# src/models/train_hybrid_anfis.py
"""
Hybrid ANFIS training (neural antecedents + least-squares consequents)
- Each epoch:
    1) Compute membership degrees & normalized rule firings for ALL train samples
    2) Solve for TSK linear consequents by weighted least squares (closed-form)
    3) Assign consequents to model
    4) Run gradient descent step(s) updating only antecedent variables (means & sigma params)
This produces a fully neural ANFIS (antecedents trained by backprop, consequents fitted by LSE each epoch).
"""

import os
import sys
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import tensorflow as tf
import matplotlib.pyplot as plt

# ensure local module import works
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.anfis_model import ANFIS

# ---------------- Config ----------------
TOP_K = 4               # number of selected features (keep small to manage rule count)
MFS_PER_INPUT = 3
EPOCHS = 30
GD_STEPS_PER_EPOCH = 4  # number of small gradient steps on MF params per epoch
LR = 3e-3
MODEL_DIR = 'anfis_hybrid_saved'
BATCH_SIZE = 32  # used for gradient steps only
RNG = 42
# ----------------------------------------

def load_splits():
    X_train = np.load('X_train.npy')
    X_val = np.load('X_val.npy')
    X_test = np.load('X_test.npy')
    y_train = np.load('y_train.npy')
    y_val = np.load('y_val.npy')
    y_test = np.load('y_test.npy')
    return X_train, X_val, X_test, y_train, y_val, y_test

def select_top_k(X_train, y_train, k):
    rf = RandomForestClassifier(n_estimators=200, random_state=RNG, n_jobs=-1)
    rf.fit(X_train, y_train)
    idx = np.argsort(-rf.feature_importances_)[:k]
    print("Top feature indices:", idx)
    return idx

def prepare(X, idx):
    return X[:, idx].astype(np.float32)

def compute_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_true, y_prob))
    }

def compute_all_mems_and_normfirings(model, X):
    """
    For full dataset X (N,d) compute:
      - mems_list: list length n_inputs of arrays (N, mfs_per_input)
      - normalized firings: (N, num_rules)
    """
    X_tf = tf.convert_to_tensor(X, dtype=tf.float32)
    mems_tf = model._compute_memberships(X_tf)  # list of tensors (N, m)
    mems = [m.numpy() for m in mems_tf]
    # compute rule firings
    firing = mems[0]
    for i in range(1, len(mems)):
        m = mems[i]
        # use outer product per sample: we'll vectorize using einsum-like approach in numpy
        # firing shape (N, r), m shape (N, m)
        # compute new = np.einsum('nr,nm->nrm', firing, m) then reshape to (N, r*m)
        firing = np.einsum('nr,nm->nrm', firing, m)
        firing = firing.reshape(firing.shape[0], -1)
    firing = np.clip(firing, 1e-8, None)
    firing_sum = np.sum(firing, axis=1, keepdims=True) + 1e-8
    norm_firing = firing / firing_sum
    return mems, norm_firing

def solve_consequents_by_LS(norm_firing, X_design, y):
    """
    Solve for consequent parameters A (num_rules, d+1) in weighted least squares form.
    For each rule r, weight samples by norm_firing[:, r] and solve:
        (X^T W_r X) a_r = X^T W_r y
    We'll vectorize: for each rule compute using numpy.
    Inputs:
      norm_firing: (N, R)
      X_design: (N, d+1)
      y: (N,)
    Returns:
      consequents: (R, d+1)
    """
    N, R = norm_firing.shape
    d1 = X_design.shape[1]
    consequents = np.zeros((R, d1), dtype=np.float32)
    # solve per-rule; R usually small (<= 81)
    for r in range(R):
        w = norm_firing[:, r]  # (N,)
        # Weighted normal equations
        # A = X^T W X ; b = X^T W y
        # To avoid large diagonal matrix, do:
        Xw = X_design * w[:, None]  # (N, d1)
        A = X_design.T @ Xw  # (d1, d1)
        b = X_design.T @ (w * y)  # (d1,)
        # regularize
        A += 1e-6 * np.eye(d1)
        try:
            sol = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(A, b, rcond=None)[0]
        consequents[r, :] = sol
    return consequents

def collect_antecedent_vars(model):
    """
    Return list of MF variables (antecedent parameters) to train by gradient descent:
      - each mf.mean
      - each mf._sigma_unconstrained
    """
    vars_list = []
    for i in range(model.n_inputs):
        for j in range(model.mfs_per_input):
            mf = getattr(model, f"mf_{i}_{j}", None)
            if mf is None:
                continue
            if hasattr(mf, 'mean') and isinstance(mf.mean, tf.Variable):
                vars_list.append(mf.mean)
            if hasattr(mf, '_sigma_unconstrained') and isinstance(mf._sigma_unconstrained, tf.Variable):
                vars_list.append(mf._sigma_unconstrained)
    # dedupe
    seen = set(); uniq=[]
    for v in vars_list:
        if id(v) not in seen:
            seen.add(id(v)); uniq.append(v)
    return uniq

def train():
    Xtr, Xv, Xt, ytr, yv, yt = load_splits()
    top_idx = select_top_k(Xtr, ytr, TOP_K)
    Xtr_sel = prepare(Xtr, top_idx)
    Xv_sel = prepare(Xv, top_idx)
    Xt_sel = prepare(Xt, top_idx)

    # build model
    model = ANFIS(n_inputs=TOP_K, mfs_per_input=MFS_PER_INPUT)
    # do dummy pass to create variables
    _ = model(tf.convert_to_tensor(Xtr_sel[:8], dtype=tf.float32))

    # collect antecedent vars (means & sigma unconstrained) for gradient updates
    antecedent_vars = collect_antecedent_vars(model)
    print("Antecedent variables count:", len(antecedent_vars))
    for i,v in enumerate(antecedent_vars):
        try:
            print(f" var[{i}] = {v.name} shape={v.shape}")
        except Exception:
            pass

    optimizer = tf.keras.optimizers.Adam(learning_rate=LR)

    # design matrix for consequents (X_bias) -> used in LS
    X_design = np.concatenate([np.ones((Xtr_sel.shape[0],1)), Xtr_sel], axis=1)  # (N, d+1)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_loss = 1e9

    for epoch in range(1, EPOCHS+1):
        # 1) compute membership degrees & normalized rule firings across all training data
        mems_train, norm_firing_train = compute_all_mems_and_normfirings(model, Xtr_sel)  # norm_firing_train: (N, R)

        # 2) solve for consequents by LSE using norm_firing_train
        consequents = solve_consequents_by_LS(norm_firing_train, X_design, ytr)
        # assign consequents to model (tf.Variable)
        try:
            model.consequents.assign(consequents.astype(np.float32))
        except Exception:
            # fallback assign by re-creating variable (rare)
            model.consequents = tf.Variable(consequents.astype(np.float32), dtype=tf.float32, trainable=True)
        # 3) compute training loss with current consequents (and optionally do several gradient steps on antecedents)
        # Use dataset batching to compute gradients on antecedent vars only
        train_ds = tf.data.Dataset.from_tensor_slices((Xtr_sel.astype(np.float32), ytr.astype(np.float32))).shuffle(1000, seed=RNG).batch(BATCH_SIZE)
        total_loss = 0.0; steps = 0; correct = 0; total = 0
        for gd_step in range(GD_STEPS_PER_EPOCH):
            # one full pass over train_ds per gd_step
            for xb, yb in train_ds:
                xb = tf.cast(xb, tf.float32); yb = tf.cast(yb, tf.float32)
                with tf.GradientTape() as tape:
                    out = model(xb)           
                    logits = tf.reshape(out, (-1,))
                    loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=logits))
                grads = tape.gradient(loss, antecedent_vars)
                grads_and_vars = [(g,v) for g,v in zip(grads, antecedent_vars) if g is not None]
                if grads_and_vars:
                    optimizer.apply_gradients(grads_and_vars)
                total_loss += float(loss.numpy()); steps += 1
                preds = (tf.sigmoid(logits).numpy() >= 0.5).astype(int)
                correct += int((preds == yb.numpy()).sum()); total += len(yb)

        # compute epoch-level train metrics
        train_loss = total_loss / max(1, steps)
        train_acc = correct / total if total>0 else 0.0

        # validation evaluation (use current model: consequents fixed from LS, antecedents updated)
        v_out = model(tf.convert_to_tensor(Xv_sel.astype(np.float32)))
        v_logits = tf.reshape(v_out, (-1,)).numpy()
        v_probs = 1.0/(1.0 + np.exp(-v_logits))
        val_loss = float(np.mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.convert_to_tensor(yv.astype(np.float32)), logits=v_logits)))
        val_acc = float(np.mean((v_probs>=0.5).astype(int) == yv))

        history['train_loss'].append(train_loss); history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc); history['val_acc'].append(val_acc)

        print(f"Epoch {epoch:02d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        # save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(MODEL_DIR, exist_ok=True)
            # save consequents & mf params
            try:
                np.save(os.path.join(MODEL_DIR, 'consequents.npy'), model.consequents.numpy())
            except Exception as e:
                print("Warning saving consequents:", e)
            mf_params=[]
            for i in range(model.n_inputs):
                for j in range(model.mfs_per_input):
                    mf = getattr(model, f"mf_{i}_{j}", None)
                    if mf is not None:
                        try:
                            mf_params.append({'mean': float(mf.mean.numpy()), 'sigma': float(mf.sigma().numpy())})
                        except Exception:
                            mf_params.append({'mean': None, 'sigma': None})
            joblib.dump({'top_idx': top_idx.tolist(), 'mf_params': mf_params}, os.path.join(MODEL_DIR, 'meta.joblib'))
            print("Saved best hybrid ANFIS to", MODEL_DIR)

    # final test evaluation
    t_out = model(tf.convert_to_tensor(Xt_sel.astype(np.float32)))
    t_logits = tf.reshape(t_out, (-1,)).numpy()
    t_probs = 1.0/(1.0 + np.exp(-t_logits))
    test_metrics = compute_metrics(yt, t_probs)
    print("Final test metrics:", test_metrics)

    np.savez('history_hybrid_anfis_pima.npz', **history, test_probs=t_probs, test_y=yt)

    # plot history
    plot_history(history, title='Hybrid-ANFIS (Pima)', save_as='plot_hybrid_anfis_pima.png')

def plot_history(history, title='Model', save_as='plot.png'):
    epochs = list(range(1, len(history['train_acc'])+1))
    fig, axes = plt.subplots(1,2, figsize=(14,5))
    if len(epochs) > 0:
        axes[0].plot(epochs, history['train_acc'], label='Training Accuracy', linewidth=2)
        axes[0].plot(epochs, history['val_acc'], label='Validation Accuracy', linewidth=2)
    axes[0].set_title(f'{title} - Accuracy Over Epochs'); axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy'); axes[0].legend()

    if len(epochs) > 0:
        axes[1].plot(epochs, history['train_loss'], label='Training Loss', linewidth=2)
        axes[1].plot(epochs, history['val_loss'], label='Validation Loss', linewidth=2)
    axes[1].set_title(f'{title} - Loss Over Epochs'); axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss'); axes[1].legend()
    plt.tight_layout(); plt.savefig(save_as, dpi=150); plt.show()

if __name__ == '__main__':
    train()

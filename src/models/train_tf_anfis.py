# src/models/train_tf_anfis.py
"""
TF ANFIS training for Pima dataset (uses splits created by data_exploration.py)
This version explicitly collects trainable variables from the ANFIS model
(consequents + each MF's mean & _sigma_unconstrained) and computes gradients
w.r.t. that list so we don't rely on model.trainable_variables being populated.
"""

import os
import sys
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import tensorflow as tf
import matplotlib.pyplot as plt

# ensure src/ is on PYTHONPATH so we can import models package
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.anfis_model import ANFIS


# Config
TOP_K = 4                # reduce to keep rule count manageable (3^4=81 rules)
MFS_PER_INPUT = 3
BATCH_SIZE = 32
EPOCHS = 25
LR = 1e-3
MODEL_DIR = 'anfis_tf_saved'
RNG = 42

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
        'precision': float(precision_score(y_true, y_pred)),
        'recall': float(recall_score(y_true, y_pred)),
        'f1': float(f1_score(y_true, y_pred)),
        'roc_auc': float(roc_auc_score(y_true, y_prob))
    }

def collect_trainable_vars(model):
    """
    Collect variables to train explicitly:
      - model.consequents
      - for each MF: mf.mean and mf._sigma_unconstrained (both tf.Variable)
    Returns list of tf.Variable objects.
    """
    vars_list = []
    # consequents
    try:
        vars_list.append(model.consequents)
    except Exception:
        pass

    # MFs: access via getattr('mf_i_j')
    for i in range(model.n_inputs):
        for j in range(model.mfs_per_input):
            mf = getattr(model, f"mf_{i}_{j}", None)
            if mf is None:
                continue
            # mean
            if hasattr(mf, 'mean') and isinstance(getattr(mf, 'mean'), tf.Variable):
                vars_list.append(mf.mean)
            # unconstrained sigma variable (name may differ if implementation changes)
            # common name used in our GaussianMF: _sigma_unconstrained
            if hasattr(mf, '_sigma_unconstrained') and isinstance(getattr(mf, '_sigma_unconstrained'), tf.Variable):
                vars_list.append(mf._sigma_unconstrained)
            # fallback: check layer.weights
            else:
                for w in getattr(mf, 'weights', []):
                    if isinstance(w, tf.Variable):
                        vars_list.append(w)
    # Remove duplicates while preserving order
    seen = set()
    uniq = []
    for v in vars_list:
        if id(v) not in seen:
            seen.add(id(v))
            uniq.append(v)
    return uniq

def train():
    Xtr, Xv, Xt, ytr, yv, yt = load_splits()
    top_idx = select_top_k(Xtr, ytr, TOP_K)
    Xtr_sel = prepare(Xtr, top_idx)
    Xv_sel = prepare(Xv, top_idx)
    Xt_sel = prepare(Xt, top_idx)

    model = ANFIS(n_inputs=TOP_K, mfs_per_input=MFS_PER_INPUT)
    optimizer = tf.keras.optimizers.Adam(LR)

    # Prepare datasets (ensure float32)
    train_ds = tf.data.Dataset.from_tensor_slices((Xtr_sel.astype(np.float32), ytr.astype(np.float32))).shuffle(1000, seed=RNG).batch(BATCH_SIZE)
    val_ds = tf.data.Dataset.from_tensor_slices((Xv_sel.astype(np.float32), yv.astype(np.float32))).batch(BATCH_SIZE)

    # ensure model variables are created by running a dummy forward pass
    dummy_x = tf.convert_to_tensor(Xtr_sel[:min(8, len(Xtr_sel))], dtype=tf.float32)
    try:
        _ = model(dummy_x)
    except Exception as e:
        print("Warning: dummy forward pass raised:", e)

    # Collect trainable vars explicitly
    trainable_vars = collect_trainable_vars(model)
    print(f"Collected {len(trainable_vars)} trainable variables (explicit).")
    for i, v in enumerate(trainable_vars):
        try:
            print(f" var[{i}] name={v.name} shape={v.shape}")
        except Exception:
            print(f" var[{i}] (unable to show name/shape)")

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_loss = 1e9

    for epoch in range(1, EPOCHS+1):
        # train loop (explicit grads)
        total_loss = 0.0; steps = 0; correct = 0; total = 0
        for step, (xb, yb) in enumerate(train_ds, start=1):
            xb = tf.cast(xb, tf.float32)
            yb = tf.cast(yb, tf.float32)
            with tf.GradientTape() as tape:
                out = model(xb)  # (batch,1)
                logits = tf.reshape(out, (-1,))
                loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=logits))

            # compute grads for explicit trainable_vars
            grads = tape.gradient(loss, trainable_vars)

            # DIAGNOSTIC: first batch
            if epoch == 1 and step == 1:
                none_count = sum(1 for g in grads if g is None)
                print("DEBUG: grads length:", len(grads), " None grads:", none_count)

            # filter None grads and pair with vars
            grads_and_vars = []
            for g, v in zip(grads, trainable_vars):
                if g is None:
                    # print first-batch warnings only
                    if epoch == 1 and step == 1:
                        try:
                            print(f"WARNING: None gradient for var: {v.name}")
                        except Exception:
                            print("WARNING: None gradient for a variable (name unknown).")
                    continue
                grads_and_vars.append((g, v))

            if len(grads_and_vars) == 0:
                # no valid gradients -> skip optimizer step
                print(f"WARNING: No valid gradients on epoch {epoch} step {step}. Skipping optimizer step.")
            else:
                optimizer.apply_gradients(grads_and_vars)

            total_loss += float(loss.numpy()); steps += 1
            preds = (tf.sigmoid(logits).numpy() >= 0.5).astype(int)
            correct += int((preds == yb.numpy()).sum()); total += len(yb)

        train_loss = total_loss / max(1, steps)
        train_acc = correct / total if total > 0 else 0.0

        # validation
        v_losses = []; v_preds = []; v_trues = []
        for xb, yb in val_ds:
            xb = tf.cast(xb, tf.float32)
            out = model(xb)
            logits = tf.reshape(out, (-1,))
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=yb, logits=logits))
            v_losses.append(float(loss.numpy()))
            probs = tf.sigmoid(logits).numpy()
            v_preds.extend((probs >= 0.5).astype(int).tolist())
            v_trues.extend(yb.numpy().tolist())
        val_loss = float(np.mean(v_losses)) if len(v_losses) > 0 else 0.0
        val_acc = sum(np.array(v_preds) == np.array(v_trues)) / len(v_trues) if len(v_trues) > 0 else 0.0

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch:02d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        # save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(MODEL_DIR, exist_ok=True)
            try:
                np.save(os.path.join(MODEL_DIR, 'consequents.npy'), model.consequents.numpy())
            except Exception as e:
                print("Warning saving consequents:", e)
            mf_params = []
            for i in range(model.n_inputs):
                for j in range(model.mfs_per_input):
                    mf = getattr(model, f"mf_{i}_{j}", None)
                    if mf is not None:
                        try:
                            mf_params.append({'mean': float(mf.mean.numpy()), 'sigma': float(mf.sigma().numpy())})
                        except Exception:
                            mf_params.append({'mean': None, 'sigma': None})
            joblib.dump({'top_idx': top_idx.tolist(), 'mf_params': mf_params}, os.path.join(MODEL_DIR, 'meta.joblib'))
            print("Saved best model to", MODEL_DIR)

    # final test evaluation (load best if exists)
    if os.path.exists(os.path.join(MODEL_DIR, 'consequents.npy')):
        cons = np.load(os.path.join(MODEL_DIR, 'consequents.npy'))
        try:
            model.consequents.assign(cons)
        except Exception as e:
            print("Warning restoring consequents:", e)

    logits = model(tf.convert_to_tensor(Xt_sel.astype(np.float32))).numpy().reshape(-1)
    probs = 1/(1+np.exp(-logits))
    metrics = compute_metrics(yt, probs)
    print("Test metrics:", metrics)
    np.savez('history_tf_anfis_pima.npz', **history, test_probs=probs, test_y=yt)

    # plot
    plot_history(history, title='TF-ANFIS (Pima)', save_as='plot_tf_anfis_pima.png')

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

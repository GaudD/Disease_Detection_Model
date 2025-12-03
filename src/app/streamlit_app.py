# src/app/streamlit_app.py
"""
Streamlit demo front-end for your Neuro-Fuzzy Medical Diagnosis System.
- Enter patient values -> get predictions from TF-ANFIS and Hybrid-ANFIS (if available).
- Uses saved artifacts in project root:
    ./anfis_tf_saved/meta.joblib
    ./anfis_tf_saved/consequents.npy
    ./anfis_cmeans_saved/meta.joblib (and optionally consequents.npy)
    ./scaler.joblib  (optional)
"""

import os, sys
import numpy as np
import joblib
import streamlit as st
import tensorflow as tf

# Fix path so we can import your models package
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))        # .../src/app
SRC_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))      # .../src
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))  # project root
sys.path.append(SRC_DIR)  # allows: from models.anfis_model import ANFIS

from models.anfis_model import ANFIS  # your existing class

st.set_page_config(page_title="Neuro-Fuzzy Medical Diagnosis Demo", layout="centered")

st.title("🩺 Neuro-Fuzzy Medical Diagnosis — Live Demo")
st.write("Enter patient features below and click **Predict**. The app will run your saved ANFIS models and return risk probabilities and explanations.")

# -------------------------
# Paths to artifacts (project-root relative)
# -------------------------
TF_DIR = os.path.join(PROJECT_ROOT, "anfis_tf_saved")
HYBRID_DIR = os.path.join(PROJECT_ROOT, "anfis_cmeans_saved")
SCALER_PATH = os.path.join(PROJECT_ROOT, "scaler.joblib")

tf_meta_path = os.path.join(TF_DIR, "meta.joblib")
tf_consequents_path = os.path.join(TF_DIR, "consequents.npy")

hybrid_meta_path = os.path.join(HYBRID_DIR, "meta.joblib")
hybrid_consequents_path = os.path.join(HYBRID_DIR, "consequents.npy")

# helper
def safe_load_joblib(p):
    try:
        return joblib.load(p)
    except Exception:
        return None

# -------------------------
# Load scaler (optional)
# -------------------------
# -------------------------
# Load scaler (optional)
# -------------------------
scaler = None
if os.path.exists(SCALER_PATH):
    scaler = safe_load_joblib(SCALER_PATH)
    if scaler is not None:
        st.info("Scaler loaded from project root (inputs will be scaled).")
    else:
        st.warning("Found scaler.joblib but failed to load it. Inputs will not be scaled.")
else:
    # No scaler on disk — continue with unscaled inputs
    scaler = None


# -------------------------
# Load TF-ANFIS artifacts (required for TF predictions)
# -------------------------
tf_available = True
if not os.path.exists(tf_meta_path) or not os.path.exists(tf_consequents_path):
    st.error(f"TensorFlow ANFIS artifacts not found in {TF_DIR}. Please run training script to produce them.")
    tf_available = False

if tf_available:
    tf_meta = safe_load_joblib(tf_meta_path)
    tf_top_idx = tf_meta.get("top_idx", None) if tf_meta else None
    tf_mf_params = tf_meta.get("mf_params", None) if tf_meta else None
    tf_consequents = np.load(tf_consequents_path)

    # Build TF ANFIS model and assign parameters
    try:
        n_inputs_tf = len(tf_top_idx) if tf_top_idx is not None else tf_consequents.shape[1] - 1
        tf_model = ANFIS(n_inputs=n_inputs_tf, mfs_per_input=3)  # ensure mfs_per_input matches training
        # dummy forward to ensure variables exist
        _ = tf_model(tf.convert_to_tensor(np.zeros((1, n_inputs_tf), dtype=np.float32)))
        # assign consequents
        try:
            tf_model.consequents.assign(tf_consequents.astype(np.float32))
        except Exception:
            # fallback if variable shape mismatch
            st.warning("Couldn't assign consequents directly to TF model; consequents will be used for manual inference.")
            tf_model_consequents_fallback = tf_consequents
            tf_model = None
        # try to set MF params if available
        if tf_mf_params is not None:
            # tf_mf_params stored as list of dicts per mf in order
            idx = 0
            for i in range(n_inputs_tf):
                for j in range(tf_model.mfs_per_input):
                    mf = getattr(tf_model, f"mf_{i}_{j}", None)
                    if mf is not None and idx < len(tf_mf_params):
                        p = tf_mf_params[idx]
                        try:
                            mf.mean.assign(float(p.get("mean", 0.0)))
                            # sigma param stored as 'sigma' (in positive space) -> convert back to unconstrained for _sigma_unconstrained
                            if hasattr(mf, "_sigma_unconstrained") and p.get("sigma") is not None:
                                sigma = float(p.get("sigma"))
                                # invert softplus: x = log(exp(s)-1)
                                sigma_unconstrained = np.log(np.exp(max(sigma - 1e-8, 1e-8)) - 1.0 + 1e-8)
                                mf._sigma_unconstrained.assign(sigma_unconstrained)
                        except Exception:
                            pass
                    idx += 1
    except Exception as e:
        st.error(f"Failed to construct TF-ANFIS model: {e}")
        tf_available = False

# -------------------------
# Load Hybrid ANFIS artifacts (optional)
# -------------------------
hybrid_available = False
hybrid_meta = None
hybrid_consequents = None
hybrid_mf_params = None

if os.path.exists(hybrid_meta_path):
    hybrid_meta = safe_load_joblib(hybrid_meta_path)
    hybrid_top_idx = hybrid_meta.get("top_idx", None)
    hybrid_mf_params = hybrid_meta.get("mf_params", None)
    if os.path.exists(hybrid_consequents_path):
        try:
            hybrid_consequents = np.load(hybrid_consequents_path)
            hybrid_available = True
        except Exception:
            hybrid_consequents = None

# if not hybrid_available:
#     st.info("Hybrid ANFIS artifacts not fully available. Hybrid predictions will be skipped unless consequents are present in 'anfis_cmeans_saved'.")

# -------------------------
# Input form: 8 features (Pima)
# order used in many Pima CSVs: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
# -------------------------
st.header("Patient Input")
with st.form("patient_form"):
    preg = st.number_input("Pregnancies", min_value=0, max_value=20, value=2, step=1)
    glucose = st.number_input("Glucose", min_value=0.0, max_value=300.0, value=120.0)
    bp = st.number_input("Blood Pressure", min_value=0.0, max_value=200.0, value=72.0)
    skin = st.number_input("Skin Thickness", min_value=0.0, max_value=100.0, value=20.0)
    insulin = st.number_input("Insulin", min_value=0.0, max_value=900.0, value=80.0)
    bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=28.0)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=10.0, value=0.5, format="%.3f")
    age = st.number_input("Age", min_value=10, max_value=120, value=33, step=1)

    submitted = st.form_submit_button("Predict")

if not submitted:
    st.info("Fill the patient data and click Predict.")
    st.stop()

# Collect array in original training order
X = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]], dtype=float)

# optionally scale using scaler
if scaler is not None:
    try:
        X_scaled = scaler.transform(X)
    except Exception:
        st.warning("Scaler failed to transform input; proceeding with unscaled inputs.")
        X_scaled = X.copy()
else:
    X_scaled = X.copy()

# -------------------------
# Helper: compute Gaussian MF degree (scalar inputs)
# -------------------------
def gaussian(x, mean, sigma):
    sigma = max(sigma, 1e-6)
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2)

# Map to TF model selected features
results = {}

if tf_available:
    try:
        idx = tf_top_idx if tf_top_idx is not None else list(range(X_scaled.shape[1]))
        X_tf = X_scaled[:, idx].astype(np.float32)
        # If tf_model exists (we set it earlier), use its forward pass
        if 'tf_model' in globals() and tf_model is not None:
            logits = tf_model(tf.convert_to_tensor(X_tf)).numpy().reshape(-1)
            tf_prob = 1.0 / (1.0 + np.exp(-logits))[0]
            results['TF-ANFIS'] = {'prob': float(tf_prob)}
            # explanation: top-k rules
            try:
                expl = tf_model.explain(X_tf[0], top_k_rules=5)
                results['TF-ANFIS']['explain'] = expl[0]
            except Exception:
                results['TF-ANFIS']['explain'] = None
        else:
            # fallback: manual inference using saved consequents (if available)
            if 'tf_consequents' in globals():
                cons = tf_consequents  # (R, d+1)
                # compute mems from tf_mf_params (if available)
                if tf_mf_params is None:
                    st.warning("No MF params saved for TF model; fallback inference may be inaccurate.")
                    raise RuntimeError("TF MF params missing")
                # compute membership arrays
                mems = []
                for i in range(len(idx)):
                    xi = X_tf[0, i]
                    row = []
                    for j in range(3):  # assuming mfs_per_input = 3
                        mp = tf_mf_params[i*3 + j]
                        row.append(gaussian(xi, mp['mean'], mp['sigma']))
                    mems.append(np.array(row))
                # compute rule firings
                firing = mems[0]
                for m in mems[1:]:
                    firing = np.einsum('r,m->rm', firing, m).reshape(-1)
                firing = np.clip(firing, 1e-8, None)
                norm = firing / (np.sum(firing) + 1e-8)
                # build X_design (1, d+1)
                Xd = np.concatenate([np.ones((1,1)), X_tf], axis=1).astype(float)  # (1, d+1)
                rule_outputs = (Xd @ cons.T).reshape(-1)  # (R,)
                out = np.dot(norm, rule_outputs)
                prob = 1.0 / (1.0 + np.exp(-out))
                results['TF-ANFIS'] = {'prob': float(prob), 'explain': None}
    except Exception as e:
        st.error(f"TF-ANFIS inference failed: {e}")
        tf_available = False

if hybrid_available:
    try:
        idx_h = hybrid_top_idx if hybrid_top_idx is not None else list(range(X_scaled.shape[1]))
        X_h = X_scaled[:, idx_h].astype(float)
        if hybrid_consequents is not None and hybrid_mf_params is not None:
            # compute mems and do inference (same as fallback logic)
            mems = []
            for i in range(len(idx_h)):
                xi = X_h[0, i]
                row = []
                for j in range(3):  # expecting 3 mfs per input used during training
                    mp = hybrid_mf_params[i*3 + j]
                    row.append(gaussian(xi, mp['mean'], mp['sigma']))
                mems.append(np.array(row))
            firing = mems[0]
            for m in mems[1:]:
                firing = np.einsum('r,m->rm', firing, m).reshape(-1)
            firing = np.clip(firing, 1e-8, None)
            norm = firing / (np.sum(firing) + 1e-8)
            Xd = np.concatenate([np.ones((1,1)), X_h], axis=1).astype(float)
            rule_outputs = (Xd @ hybrid_consequents.T).reshape(-1)
            out = np.dot(norm, rule_outputs)
            prob = 1.0 / (1.0 + np.exp(-out))
            results['Hybrid-ANFIS'] = {'prob': float(prob)}
        else:
            st.warning("Hybrid consequents or MF params missing; cannot run Hybrid inference.")
    except Exception as e:
        st.error(f"Hybrid ANFIS inference failed: {e}")
        hybrid_available = False

# -------------------------
# Display results
# -------------------------
st.subheader("Results")
if not results:
    st.error("No model produced results. Check logs above for missing artifacts.")
else:
    for k, v in results.items():
        prob = v.get('prob', None)
        if prob is not None:
            st.markdown(f"**{k} probability of diabetes:** `{prob:.4f}`")
            if prob >= 0.7:
                st.markdown("**Risk:** ⚠️ **High**")
            elif prob >= 0.4:
                st.markdown("**Risk:** 🟡 **Medium**")
            else:
                st.markdown("**Risk:** 🟢 **Low**")

            # show explanation if present
            expl = v.get('explain', None)
            if expl:
                st.markdown(f"**{k} — Top rule activations and consequents:**")
                st.json(expl)

st.markdown("---")
st.caption("Notes: The interface uses saved model artifacts in the project root. If predictions are missing, run training scripts from the project root to regenerate artifacts: `python src/models/train_tf_anfis.py` and `python src/models/train_cmeans_anfis.py`.")

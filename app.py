import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.set_page_config(page_title="PRISM-BC Demo", layout="wide")

st.title("PRISM-BC: Causal Treatment Recommender")
st.markdown(
    "**Personalized Regimen Identification through Statistical Modeling in Breast Cancer** — "
    "Causal Machine Learning for HR⁺/HER2⁻ patients."
)

@st.cache_resource
def load_models():
    cf = joblib.load('models/causal_forest.pkl')
    outcome_model = joblib.load('models/outcome_model.pkl')
    return cf, outcome_model

try:
    cf, outcome_model = load_models()
except Exception as e:
    st.error(f"Failed to load models. Please ensure Phase 3 has run. Error: {e}")
    st.stop()

FEATURE_NAMES = ['Age', 'Grade', 'Stage', 'Tumor Size (mm)', 'Lymph Nodes+',
                 'ER+', 'PR+', 'HER2+', 'PAM50', 'NPI', 'Mutation Count']

PAM50_MAP = {'Luminal A': 0, 'Luminal B': 1, 'Normal': 2,
             'Basal': 3, 'Her2': 4, 'Claudin-low': 5}

TREATMENT_LABELS = {0: "Endocrine Therapy", 1: "Chemotherapy", 2: "Combined (Chemo + Hormone)"}

# ── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.header("🧬 Patient Profile")
age          = st.sidebar.slider("Age at Diagnosis", 20, 90, 55)
stage        = st.sidebar.selectbox("Tumor Stage", [1, 2, 3, 4])
grade        = st.sidebar.selectbox("Histologic Grade", [1, 2, 3])
tumor_size   = st.sidebar.slider("Tumor Size (mm)", 1, 150, 25)
lymph_nodes  = st.sidebar.slider("Positive Lymph Nodes", 0, 30, 0)
er_pos       = st.sidebar.radio("ER Status", ['Positive', 'Negative'], index=0)
pr_pos       = st.sidebar.radio("PR Status", ['Positive', 'Negative'], index=0)
her2_pos     = st.sidebar.radio("HER2 Status", ['Positive', 'Negative'], index=1)
pam50        = st.sidebar.selectbox("PAM50 Subtype",
               ['Luminal A', 'Luminal B', 'Normal', 'Basal', 'Her2', 'Claudin-low'], index=0)
npi_score    = st.sidebar.slider("Nottingham Prognostic Index (NPI)", 2.0, 7.0, 4.0, step=0.1)
mut_count    = st.sidebar.slider("Mutation Count", 1, 50, 5)

run = st.sidebar.button("⚡ Generate Recommendation", use_container_width=True)

# ── Validation ─────────────────────────────────────────────────────────────
if run:
    if her2_pos == "Positive":
        st.error("⚠️ **PRISM-BC is designed for HER2⁻ patients only.** "
                 "HER2+ patients require a different pathway (e.g., Trastuzumab). "
                 "Please set HER2 Status to **Negative**.")
        st.stop()
    if pam50 == "Basal":
        st.warning("⚠️ **Basal subtype** is typically ER⁻/PR⁻/HER2⁻ (Triple Negative). "
                   "PRISM-BC is optimised for Luminal subtypes — results may be unreliable.")

    # ── Feature vector ──────────────────────────────────────────────────────
    x = np.array([[
        age, grade, stage, tumor_size, lymph_nodes,
        1 if er_pos == 'Positive' else 0,
        1 if pr_pos == 'Positive' else 0,
        1 if her2_pos == 'Positive' else 0,
        PAM50_MAP[pam50], npi_score, mut_count
    ]], dtype=float)

    # ── Predictions ─────────────────────────────────────────────────────────
    with st.spinner("Running Causal Forest inference…"):
        ite_chemo    = float(cf.effect(x, T0=0, T1=1)[0])
        ite_combined = float(cf.effect(x, T0=0, T1=2)[0])

        lb_c, ub_c = cf.effect_interval(x, T0=0, T1=1, alpha=0.05)
        lb_k, ub_k = cf.effect_interval(x, T0=0, T1=2, alpha=0.05)
        lb_c, ub_c = float(lb_c[0]), float(ub_c[0])
        lb_k, ub_k = float(lb_k[0]), float(ub_k[0])

    def significance(lb, ub):
        """Returns whether the CI excludes zero."""
        if lb > 0: return "✅ Significant"
        if ub < 0: return "✅ Significant"
        return "❌ Not significant"

    # Build ranked list (sorted by gain descending)
    arms = [
        {"Treatment": "Endocrine Therapy",        "Gain": 0.0,        "CI_lo": 0.0,  "CI_hi": 0.0,  "T": 0},
        {"Treatment": "Chemotherapy",              "Gain": ite_chemo,  "CI_lo": lb_c, "CI_hi": ub_c, "T": 1},
        {"Treatment": "Combined (Chemo + Hormone)","Gain": ite_combined,"CI_lo": lb_k,"CI_hi": ub_k, "T": 2},
    ]
    arms.sort(key=lambda a: a["Gain"], reverse=True)
    medals = ["🥇", "🥈", "🥉"]

    # ── Recommendation banner ────────────────────────────────────────────────
    top = arms[0]
    st.subheader("📋 Personalized Recommendations")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.success(f"**Top Recommendation**\n\n### {top['Treatment']}")
        gain_txt = f"+{top['Gain']:.2f}" if top['Gain'] >= 0 else f"{top['Gain']:.2f}"
        st.metric("Predicted Survival Gain vs. Endocrine", f"{gain_txt} months")

    with col_b:
        # Build HTML table manually to get proper row colouring
        html_rows = ""
        for rank, arm in enumerate(arms):
            medal = medals[rank]
            t_name = arm["Treatment"]
            gain   = arm["Gain"]
            lo, hi = arm["CI_lo"], arm["CI_hi"]
            sig    = significance(lo, hi)

            gain_str = f"+{gain:.2f}" if gain > 0 else (f"—" if gain == 0.0 else f"{gain:.2f}")
            ci_str   = "— (baseline)" if arm["T"] == 0 else f"[{lo:.2f} to {hi:.2f}]"

            # Row colour
            if rank == 0:
                bg = "#d4edda"  # green
            elif gain < 0 and hi < 0:
                bg = "#f8d7da"  # red — negative and fully below zero
            else:
                bg = "#ffffff"

            html_rows += (
                f'<tr style="background:{bg};">'
                f'<td style="padding:8px;font-weight:bold;">{medal} Rank {rank+1}</td>'
                f'<td style="padding:8px;font-weight:bold;">{t_name}</td>'
                f'<td style="padding:8px;text-align:center;">{gain_str} months</td>'
                f'<td style="padding:8px;text-align:center;font-family:monospace;">{ci_str}</td>'
                f'<td style="padding:8px;text-align:center;">{sig}</td>'
                f'</tr>'
            )

        table_html = (
            '<table style="width:100%;border-collapse:collapse;font-size:14px;">'
            '<thead><tr style="background:#f0f2f6;">'
            '<th style="padding:8px;text-align:left;">Rank</th>'
            '<th style="padding:8px;text-align:left;">Treatment</th>'
            '<th style="padding:8px;text-align:center;">Predicted Gain</th>'
            '<th style="padding:8px;text-align:center;">95% Confidence Interval</th>'
            '<th style="padding:8px;text-align:center;">Statistical Significance</th>'
            '</tr></thead>'
            f'<tbody>{html_rows}</tbody>'
            '</table>'
        )
        st.markdown(table_html, unsafe_allow_html=True)

    st.caption("Predicted Gain = months of additional survival vs. Endocrine Therapy baseline. "
               "Confidence intervals from 500-tree bootstrap resampling.")

    # ── SHAP Reasoning ──────────────────────────────────────────────────────
    st.divider()
    st.subheader("🔍 Why was this recommended? (SHAP Attribution)")

    with st.spinner("Computing SHAP explanations…"):
        shap_vals = cf.shap_values(x)

    y_key  = list(shap_vals.keys())[0]
    t_keys = list(shap_vals[y_key].keys())  # e.g. ['T0_1', 'T0_2']

    # sv_* are arrays of shape (1, n_features); take [0] for this patient
    sv_chemo    = np.array(shap_vals[y_key][t_keys[0]][0])
    sv_combined = np.array(shap_vals[y_key][t_keys[1]][0])

    sv_map = {1: sv_chemo, 2: sv_combined}  # T index → SHAP vector

    def top_drivers(sv, n=3, direction="positive"):
        """Return the top N features driving the ITE up or down."""
        if direction == "positive":
            idx = np.argsort(sv)[::-1]
            idx = [i for i in idx if sv[i] > 0][:n]
        else:
            idx = np.argsort(sv)
            idx = [i for i in idx if sv[i] < 0][:n]
        return [(FEATURE_NAMES[i], sv[i]) for i in idx]

    for rank, arm in enumerate(arms):
        medal = medals[rank]
        t_name = arm["Treatment"]
        t_code = arm["T"]

        with st.expander(f"{medal} {t_name}", expanded=(rank == 0)):
            if rank == 0:
                st.markdown(f"**Why `{t_name}` is the top recommendation:**")
            else:
                st.markdown(f"**Why `{t_name}` is *not* the top recommendation:**")

            if t_code == 0:
                # Endocrine is baseline — explain why chemo/combined don't help
                st.markdown("Endocrine therapy is the safest default. Both alternative arms "
                            "show no statistically significant benefit for this patient's profile.")
                st.markdown("Key protective factors:")
                neg_c = top_drivers(sv_chemo, n=2, direction="negative")
                if neg_c:
                    for feat, val in neg_c:
                        st.markdown(f"  - **{feat}** `({val:+.3f})` → suppresses benefit from Chemotherapy")
                neg_k = top_drivers(sv_combined, n=2, direction="negative")
                if neg_k:
                    for feat, val in neg_k:
                        st.markdown(f"  - **{feat}** `({val:+.3f})` → suppresses benefit from Combined")
            else:
                sv = sv_map[t_code]
                if rank == 0:
                    drivers = top_drivers(sv, n=3, direction="positive")
                    if drivers:
                        for feat, val in drivers:
                            st.markdown(f"  ✅ **{feat}** `({val:+.3f})` → pushes ITE upward for {t_name}")
                    else:
                        st.markdown("  *(No strong positive SHAP drivers — marginal recommendation.)*")
                else:
                    # Not recommended
                    neg_drivers = top_drivers(sv, n=2, direction="negative")
                    if neg_drivers:
                        for feat, val in neg_drivers:
                            st.markdown(f"  ❌ **{feat}** `({val:+.3f})` → reduces expected benefit of {t_name}")
                    else:
                        st.markdown(f"  *(Benefit of {t_name} is marginal compared to the top choice.)*")

    st.divider()
    st.caption("SHAP values computed directly on the Causal Forest model. Positive values increase "
               "the predicted treatment effect (ITE); negative values decrease it.")

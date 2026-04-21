# ============================================
# FRAUD DETECTION — Streamlit Dashboard
# ============================================
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import shap
import matplotlib.pyplot as plt

# ============================================
# Page Config
# ============================================
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide"
)

# ============================================
# Load Model
# ============================================
@st.cache_resource
def load_model():
    with open('fraud_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('fraud_scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('fraud_features.json', 'r') as f:
        features = json.load(f)
    return model, scaler, features

model, scaler, feature_names = load_model()

# ============================================
# Helper Functions
# ============================================
def prepare_input(amount, hour, v_features):
    input_dict = {col: 0.0 for col in feature_names}

    # Basic features
    input_dict['Amount_Log'] = np.log1p(amount)
    input_dict['Hour']       = hour
    input_dict['Is_Night']   = 1 if (
        hour <= 6 or hour >= 20) else 0

    # V features
    for i, val in enumerate(v_features, 1):
        if f'V{i}' in input_dict:
            input_dict[f'V{i}'] = val

    # Engineered features
    input_dict['V17_V14_Combined'] = (
        input_dict.get('V17', 0) *
        input_dict.get('V14', 0)
    )
    input_dict['V3_V10_Combined'] = (
        input_dict.get('V3', 0) *
        input_dict.get('V10', 0)
    )

    # Amount category
    if amount <= 10:
        input_dict['Amount_Category_Small']      = 0
        input_dict['Amount_Category_Medium']     = 0
        input_dict['Amount_Category_Large']      = 0
        input_dict['Amount_Category_Very_Large'] = 0
    elif amount <= 50:
        input_dict['Amount_Category_Small']      = 1
    elif amount <= 200:
        input_dict['Amount_Category_Medium']     = 1
    elif amount <= 1000:
        input_dict['Amount_Category_Large']      = 1
    else:
        input_dict['Amount_Category_Very_Large'] = 1

    return pd.DataFrame([input_dict])[feature_names]

# ============================================
# Header
# ============================================
st.title("🔍 Credit Card Fraud Detection")
st.markdown("""
**Real-time transaction fraud analysis**
*XGBoost Model | ROC-AUC: 0.982 | Recall: 88.4%*
""")
st.divider()

# ============================================
# Tabs
# ============================================
tab1, tab2 = st.tabs([
    "🔍 Single Transaction",
    "📊 Batch Analysis"
])

# ============================================
# TAB 1 — Single Transaction
# ============================================
with tab1:
    st.subheader("Check Single Transaction")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 💳 Transaction Details")
        amount = st.number_input(
            "Transaction Amount (₹)",
            min_value=0.01,
            max_value=50000.0,
            value=100.0,
            step=10.0
        )
        hour = st.slider(
            "Transaction Hour (0-23)",
            min_value=0,
            max_value=23,
            value=12
        )

        # Hour info
        if hour <= 6 or hour >= 20:
            st.warning("⚠️ Night transaction — Higher risk!")
        else:
            st.success("✅ Day transaction — Normal hours")

    with col2:
        st.markdown("#### 📊 Transaction Scores")
        st.caption(
            "These are internal bank scores "
            "(Lower = More suspicious)")

        v4  = st.slider("V4  (Authentication Score)",
                        -5.0, 15.0, 0.0, 0.1)
        v14 = st.slider("V14 (Location Score)",
                        -20.0, 10.0, 0.0, 0.1)
        v12 = st.slider("V12 (Pattern Score)",
                        -18.0, 7.0, 0.0, 0.1)
        v10 = st.slider("V10 (Behavior Score)",
                        -24.0, 23.0, 0.0, 0.1)
        v3  = st.slider("V3  (Velocity Score)",
                        -48.0, 9.0, 0.0, 0.1)

    # V features list
    v_features = [0.0] * 28
    v_features[3]  = v4
    v_features[9]  = v10
    v_features[11] = v12
    v_features[13] = v14
    v_features[2]  = v3

    # Predict button
    if st.button("🔍 Analyze Transaction",
                 use_container_width=True,
                 type="primary"):

        # Prepare input
        input_df = prepare_input(
            amount, hour, v_features)

        # Scale
        input_scaled = scaler.transform(input_df)

        # Predict
        probability = model.predict_proba(
            input_scaled)[0][1]

        st.divider()

        # Result
        col_r1, col_r2, col_r3 = st.columns(3)

        with col_r1:
            st.metric(
                "Fraud Probability",
                f"{probability*100:.1f}%"
            )

        with col_r2:
            if probability < 0.3:
                st.success("✅ SAFE TRANSACTION")
            elif probability < 0.6:
                st.warning("⚠️ REVIEW NEEDED")
            else:
                st.error("❌ HIGH FRAUD RISK")

        with col_r3:
            if probability < 0.3:
                risk = "LOW RISK"
            elif probability < 0.6:
                risk = "MEDIUM RISK"
            else:
                risk = "HIGH RISK"
            st.metric("Risk Level", risk)

        # Progress bar
        st.progress(float(probability))

        # SHAP Explanation
        st.markdown("#### 🤖 AI Explanation (SHAP)")
        try:
            explainer   = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(
                input_df)

            fig, ax = plt.subplots(figsize=(10, 4))
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[0],
                    base_values=explainer.expected_value,
                    data=input_df.iloc[0],
                    feature_names=feature_names
                ),
                show=False,
                max_display=10
            )
            st.pyplot(fig)
            plt.close()
        except Exception as e:
            st.info(f"SHAP: {str(e)}")

# ============================================
# TAB 2 — Batch Analysis
# ============================================
with tab2:
    st.subheader("📊 Batch Transaction Analysis")
    st.markdown("""
    Upload a CSV file with transaction data.
    Required columns: `Amount`, `Hour`, `V1`-`V28`
    """)

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=['csv']
    )

    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)
        st.success(f"✅ Loaded {len(df_batch):,} transactions")

        # Preview
        st.markdown("#### Preview")
        st.dataframe(df_batch.head())

        if st.button("🔍 Analyze All Transactions",
                     type="primary"):
            with st.spinner("Analyzing..."):

                # Prepare features
                try:
                    # Amount log
                    df_batch['Amount_Log'] = np.log1p(
                        df_batch['Amount'])
                    df_batch['Is_Night'] = df_batch[
                        'Hour'].apply(
                        lambda x: 1 if (
                            x <= 6 or x >= 20) else 0)
                    df_batch['V17_V14_Combined'] = (
                        df_batch['V17'] * df_batch['V14'])
                    df_batch['V3_V10_Combined'] = (
                        df_batch['V3'] * df_batch['V10'])

                    # Amount category
                    df_batch['Amount_Category'] = pd.cut(
                        df_batch['Amount'],
                        bins=[0,10,50,200,1000,50000],
                        labels=['Micro','Small',
                                'Medium','Large',
                                'Very_Large']
                    )
                    df_batch = pd.get_dummies(
                        df_batch,
                        columns=['Amount_Category'],
                        drop_first=True
                    )

                    # Align features
                    for col in feature_names:
                        if col not in df_batch.columns:
                            df_batch[col] = 0

                    X_batch = df_batch[feature_names]
                    X_scaled = scaler.transform(X_batch)

                    # Predict
                    probas = model.predict_proba(
                        X_scaled)[:, 1]
                    df_batch['Fraud_Probability'] = probas
                    df_batch['Risk_Level'] = pd.cut(
                        probas,
                        bins=[0, 0.3, 0.6, 1.0],
                        labels=['Low', 'Medium', 'High']
                    )

                    # Results
                    st.divider()
                    col1, col2, col3 = st.columns(3)

                    high_risk = (probas >= 0.5).sum()
                    med_risk  = (
                        (probas >= 0.3) &
                        (probas < 0.5)).sum()

                    col1.metric(
                        "Total Transactions",
                        f"{len(df_batch):,}")
                    col2.metric(
                        "High Risk",
                        f"{high_risk}",
                        delta=f"{high_risk/len(df_batch)*100:.1f}%"
                    )
                    col3.metric(
                        "Medium Risk",
                        f"{med_risk}"
                    )

                    # Flagged transactions
                    st.markdown(
                        "#### 🚨 High Risk Transactions")
                    flagged = df_batch[
                        df_batch['Fraud_Probability'] >= 0.5
                    ][['Amount',
                       'Hour',
                       'Fraud_Probability',
                       'Risk_Level']].sort_values(
                        'Fraud_Probability',
                        ascending=False
                    )

                    if len(flagged) > 0:
                        st.dataframe(
                            flagged.style.background_gradient(
                                subset=['Fraud_Probability'],
                                cmap='Reds'
                            )
                        )

                        # Download
                        csv = flagged.to_csv(index=False)
                        st.download_button(
                            "📥 Download Flagged Report",
                            csv,
                            "flagged_transactions.csv",
                            "text/csv",
                            use_container_width=True
                        )
                    else:
                        st.success(
                            "✅ No high risk transactions!")

                except Exception as e:
                    st.error(f"Error: {str(e)}")

    else:
        # Sample data dikhao
        st.info(
            "💡 No file? Use sample data below:")
        sample = pd.DataFrame({
            'Amount': [100, 5000, 25, 1200],
            'Hour'  : [14, 2, 10, 23],
            'V1'    : [0.1, -3.5, 0.5, -2.1],
            'V2'    : [0.2, 2.1, -0.1, 1.8],
        })
        st.dataframe(sample)

# ============================================
# Footer
# ============================================
st.divider()
st.markdown("""
<div style='text-align:center; color:gray;'>
Built with XGBoost + Streamlit | 
Dataset: Kaggle Credit Card Fraud | 
ROC-AUC: 0.982
</div>
""", unsafe_allow_html=True)
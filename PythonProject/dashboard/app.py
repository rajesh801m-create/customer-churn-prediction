import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")

# ---------- Load model files ----------
ROOT = Path(__file__).resolve().parent.parent

def find_file(name):
    for folder in ["models", "notebooks"]:
        p = ROOT / folder / name
        if p.exists():
            return p
    raise FileNotFoundError(f"{name} not found in models/ or notebooks/")

@st.cache_resource
def load_files():
    model = joblib.load(find_file("best_churn_model.pkl"))
    scaler = joblib.load(find_file("churn_scaler.pkl"))
    features = joblib.load(find_file("churn_features.pkl"))
    return model, scaler, features

model, scaler, features = load_files()

# ---------- UI ----------
st.title("📉 Customer Churn Predictor")
st.write("Customer details kudunga, churn aaga chance evlo nu predict pannum.")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Customer")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)

with col2:
    st.subheader("📞 Services")
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = "No phone service"
    if phone == "Yes":
        multiple = st.selectbox("Multiple Lines", ["No", "Yes"])

    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    extras = {}
    for name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                 "TechSupport", "StreamingTV", "StreamingMovies"]:
        if internet == "No":
            extras[name] = "No internet service"
        else:
            extras[name] = st.selectbox(name, ["No", "Yes"])

with col3:
    st.subheader("💳 Billing")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0, step=1.0)
    total = st.number_input("Total Charges", 0.0, 10000.0,
                            float(round(monthly * tenure, 2)), step=10.0)

# ---------- Build the input row ----------
def tenure_group(t):
    if t <= 12: return "0-12"
    if t <= 24: return "13-24"
    if t <= 36: return "25-36"
    if t <= 48: return "37-48"
    return "49-72"

row = {f: 0 for f in features}
row["SeniorCitizen"] = 1 if senior == "Yes" else 0
row["tenure"] = tenure
row["MonthlyCharges"] = monthly
row["TotalCharges"] = total

categorical = {
    "gender": gender, "Partner": partner, "Dependents": dependents,
    "PhoneService": phone, "MultipleLines": multiple,
    "InternetService": internet, "Contract": contract,
    "PaperlessBilling": paperless, "PaymentMethod": payment,
    "tenure_group": tenure_group(tenure), **extras,
}
for col, val in categorical.items():
    key = f"{col}_{val}"
    if key in row:      # baseline values (e.g. DSL, Month-to-month) stay 0
        row[key] = 1

df = pd.DataFrame([row])[features]

# ---------- Scale + Predict ----------
if hasattr(scaler, "feature_names_in_"):
    cols = list(scaler.feature_names_in_)
    df[cols] = scaler.transform(df[cols])
elif scaler.n_features_in_ == len(features):
    df[:] = scaler.transform(df)
else:
    cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    df[cols] = scaler.transform(df[cols])

if st.button("🔮 Predict Churn", type="primary"):
    prob = model.predict_proba(df)[0][1]
    st.progress(min(float(prob), 1.0))
    st.metric("Churn Probability", f"{prob*100:.1f}%")

    if prob >= 0.5:
        st.error("⚠️ High risk: indha customer churn aaga chance adhigam.")
    elif prob >= 0.3:
        st.warning("🟡 Medium risk: kavanikkanum.")
    else:
        st.success("✅ Low risk: indha customer stay aaga chance adhigam.")
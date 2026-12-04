"""
Credit Default Risk Predictor
DataHarbor Analytics, Accra
CS4232 Machine Learning, Academic City University
Student: Albert Afful, 10022300075
"""

import joblib
import pandas as pd
import streamlit as st

# This import is required so the saved scikit learn pipeline can be unpickled.
from cleaning import clean_data

# ----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Default Risk Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="auto",
)

# ----------------------------------------------------------------------------
# 2. GLOBAL STYLES
# Every HTML block below is written at column zero so Streamlit never renders
# it as a code block.
# ----------------------------------------------------------------------------
st.markdown("""
<style>
html, body, [class*="css"] { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; }
.stApp { background: #f4f6f9; }
.block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; max-width: 1180px; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu { visibility: hidden; }

/* Header banner */
.hero { background: linear-gradient(135deg, #0b2545 0%, #123c6b 55%, #0e6f6a 100%);
        border-radius: 18px; padding: 26px 30px; color: #ffffff;
        box-shadow: 0 10px 26px rgba(11,37,69,0.18); margin-bottom: 20px; }
.hero-title { font-size: 31px; font-weight: 700; letter-spacing: 0.2px; }
.hero-sub { font-size: 15px; color: #cfe0f2; margin-top: 7px; }
.badges { margin-top: 16px; }
.badge { display: inline-block; background: rgba(255,255,255,0.14);
         border: 1px solid rgba(255,255,255,0.28); color: #ffffff;
         font-size: 12px; padding: 5px 12px; border-radius: 999px; margin: 0 8px 8px 0; }

/* Section headers inside the form */
.sec { font-size: 13px; font-weight: 700; color: #0b2545; letter-spacing: 0.9px;
       text-transform: uppercase; border-left: 4px solid #1b6ca8;
       padding-left: 11px; margin: 14px 0 12px 0; }
.sec-hot { border-left-color: #0e6f6a; }
.hint { font-size: 12.5px; color: #5b6b7c; margin: -6px 0 12px 0; }

/* Form card */
[data-testid="stForm"] { background: #ffffff; border: 1px solid #e1e7ef;
        border-radius: 18px; padding: 20px 24px 10px 24px;
        box-shadow: 0 6px 18px rgba(11,37,69,0.06); }
[data-testid="stFormSubmitButton"] > button { width: 100%; background: #0b2545;
        color: #ffffff; border: none; border-radius: 12px; padding: 14px 20px;
        font-size: 16px; font-weight: 700; margin-top: 8px; }
[data-testid="stFormSubmitButton"] > button:hover { background: #123c6b; color: #ffffff; }

/* Result card */
.result { border-radius: 18px; padding: 24px 28px; color: #ffffff;
          box-shadow: 0 10px 26px rgba(11,37,69,0.16); margin-bottom: 18px; }
.result-high { background: linear-gradient(135deg, #8c1d18, #b3261e); }
.result-moderate { background: linear-gradient(135deg, #8a5200, #c07a00); }
.result-low { background: linear-gradient(135deg, #0b5d3b, #12855a); }
.result-label { font-size: 12px; letter-spacing: 1.4px; text-transform: uppercase; opacity: 0.92; }
.result-class { font-size: 25px; font-weight: 700; margin-top: 5px; }
.result-prob { font-size: 54px; font-weight: 800; line-height: 1.05; margin: 6px 0 2px 0; }
.result-rec { font-size: 14.5px; margin-top: 14px; background: rgba(255,255,255,0.16);
              border-radius: 12px; padding: 12px 15px; }

/* White panels */
.panel { background: #ffffff; border: 1px solid #e1e7ef; border-radius: 16px;
         padding: 18px 20px; box-shadow: 0 6px 18px rgba(11,37,69,0.06); }
.panel-title { font-size: 12.5px; font-weight: 700; letter-spacing: 0.9px;
               text-transform: uppercase; color: #0b2545; margin-bottom: 6px; }

/* Risk gauge */
.gauge-wrap { position: relative; margin: 18px 0 4px 0; }
.gauge-track { display: flex; height: 16px; border-radius: 999px; overflow: hidden; }
.zone-low { background: #12855a; width: 30%; height: 100%; }
.zone-mid { background: #d99400; width: 20%; height: 100%; }
.zone-high { background: #b3261e; width: 50%; height: 100%; }
.gauge-threshold { position: absolute; top: -6px; height: 28px; width: 0;
                   border-left: 2px dashed #0b2545; opacity: 0.55; left: 50%; }
.gauge-marker { position: absolute; top: -5px; height: 26px; width: 5px;
                background: #0b2545; border-radius: 3px;
                box-shadow: 0 0 0 2px #ffffff; transform: translateX(-2px); }
.gauge-legend { display: flex; justify-content: space-between; font-size: 12px;
                color: #5b6b7c; margin-top: 9px; }

/* Warning notes panel */
.notes { background: #ffffff; border: 1px solid #e1e7ef; border-left: 4px solid #d99400;
         border-radius: 14px; padding: 18px 20px; }
.notes-ok { border-left-color: #12855a; }
.notes h4 { margin: 0 0 10px 0; font-size: 12.5px; color: #0b2545;
            letter-spacing: 0.9px; text-transform: uppercase; }
.notes ul { margin: 0; padding-left: 18px; color: #34455a; font-size: 14px; }
.notes li { margin-bottom: 7px; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #0b2545; }
section[data-testid="stSidebar"] button, section[data-testid="stSidebar"] button * { color: #ffffff !important; fill: #ffffff !important; }
.side-title { color: #ffffff; font-size: 12px; font-weight: 700; letter-spacing: 1.2px;
              text-transform: uppercase; margin: 4px 0 10px 0; }
.side-row { display: flex; justify-content: space-between; gap: 10px; font-size: 13.5px;
            color: #d5e3f2; padding: 7px 0; border-bottom: 1px solid rgba(255,255,255,0.12); }
.side-row span:last-child { font-weight: 700; color: #ffffff; text-align: right; }
.side-note { font-size: 12px; color: #9fb6cd; line-height: 1.55; margin-top: 10px; }
.side-gap { height: 22px; }

/* Small print and footer */
.fineprint { font-size: 12.5px; color: #6b7c8f; line-height: 1.55; margin-top: 10px; }
.footer { margin-top: 28px; padding-top: 14px; border-top: 1px solid #e1e7ef;
          font-size: 12.5px; color: #6b7c8f; text-align: center; }

/* Beginner friendly result area */
.verdict { border-radius: 18px; padding: 24px 28px; color: #ffffff;
           box-shadow: 0 10px 26px rgba(11,37,69,0.16); margin: 6px 0 18px 0; }
.verdict-high { background: linear-gradient(135deg, #8c1d18, #b3261e); }
.verdict-moderate { background: linear-gradient(135deg, #8a5200, #c07a00); }
.verdict-low { background: linear-gradient(135deg, #0b5d3b, #12855a); }
.verdict-top { font-size: 13px; letter-spacing: 1.4px; text-transform: uppercase; opacity: 0.92; }
.verdict-head { font-size: 28px; font-weight: 800; margin: 6px 0 4px 0; line-height: 1.2; }
.verdict-sub { font-size: 16px; opacity: 0.95; }
.stats { display: flex; gap: 14px; margin-top: 18px; flex-wrap: wrap; }
.stat { background: rgba(255,255,255,0.16); border-radius: 12px; padding: 12px 16px; flex: 1; min-width: 180px; }
.stat-label { font-size: 12px; letter-spacing: 0.8px; text-transform: uppercase; opacity: 0.9; }
.stat-value { font-size: 30px; font-weight: 800; margin-top: 2px; }
.stat-note { font-size: 13px; opacity: 0.92; }
.box { background: #ffffff; border: 1px solid #e1e7ef; border-radius: 16px;
       padding: 18px 20px; box-shadow: 0 6px 18px rgba(11,37,69,0.06); height: 100%; }
.box h4 { margin: 0 0 12px 0; font-size: 15px; color: #0b2545; }
.reason { padding: 9px 12px; border-radius: 10px; margin-bottom: 8px; font-size: 14.5px; color: #1f2937; }
.reason-bad { background: #fdecea; border-left: 4px solid #b3261e; }
.reason-good { background: #e8f5ee; border-left: 4px solid #12855a; }
.step { display: flex; gap: 12px; align-items: flex-start; margin-bottom: 10px; font-size: 14.5px; color: #1f2937; }
.step-num { background: #0b2545; color: #ffffff; border-radius: 999px; min-width: 26px; height: 26px;
            display: flex; align-items: center; justify-content: center; font-size: 13px; font-weight: 700; }
.zone-names { display: flex; font-size: 12.5px; font-weight: 700; margin-top: 8px; }
.zone-names span { text-align: center; }
.you { position: absolute; top: -30px; transform: translateX(-50%); background: #0b2545; color: #ffffff;
       font-size: 11.5px; font-weight: 700; padding: 3px 8px; border-radius: 6px; white-space: nowrap; }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# 3. CONSTANTS AND CODING MAPS
# The user sees friendly words, the model receives the numeric codes.
# ----------------------------------------------------------------------------
# Amounts are entered in Ghana cedis (GH₵). The model was trained on New Taiwan
# dollar amounts, so every amount is converted before it reaches the model.
# Approximate rate: 1 GH₵ is about 2 NT dollars (late 2026). Update if needed.
GHS_TO_NTD = 2.0

SEX_MAP = {"Male": 1, "Female": 2}
EDUCATION_MAP = {"Graduate school": 1, "University": 2, "High school": 3, "Others": 4}
MARRIAGE_MAP = {"Married": 1, "Single": 2, "Others": 3}

# Repayment status labels and their matching codes, ordered from best to worst.
PAY_LABELS = [
    "No balance to pay",
    "Paid in full",
    "Paid the minimum",
    "1 month late",
    "2 months late",
    "3 months late",
    "4 months late",
    "5 months late",
    "6 months late",
    "7 months late",
    "8 or more months late",
]
PAY_CODES = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]


def pay_code(label: str) -> int:
    """Convert a friendly repayment label into the code the model expects."""
    return PAY_CODES[PAY_LABELS.index(label)]


# ----------------------------------------------------------------------------
# 4. MODEL LOADING
# @st.cache_resource keeps the pipeline in memory between reruns.
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model(path: str = "credit_default_model.joblib"):
    """Load the trained scikit learn pipeline from disk once per session."""
    return joblib.load(path)


try:
    model = load_model()
except Exception:
    st.error(
        "The model file credit_default_model.joblib could not be loaded. "
        "Make sure it sits in the same folder as app.py."
    )
    st.stop()

# ----------------------------------------------------------------------------
# 5. SIDEBAR: MODEL PERFORMANCE AND PROJECT DETAILS
# ----------------------------------------------------------------------------
st.sidebar.markdown("""
<div class="side-title">Model performance</div>
<div class="side-row"><span>Test F1, default class</span><span>0.536</span></div>
<div class="side-row"><span>Recall</span><span>61.5%</span></div>
<div class="side-row"><span>Precision</span><span>47.6%</span></div>
<div class="side-row"><span>ROC AUC</span><span>0.78</span></div>
<div class="side-note">Measured on the unseen test set of the UCI Default of Credit Card Clients dataset, 30,000 clients.</div>
<div class="side-gap"></div>
<div class="side-title">About</div>
<div class="side-row"><span>Firm</span><span>DataHarbor Analytics</span></div>
<div class="side-row"><span>Client</span><span>Microfinance institution, Accra</span></div>
<div class="side-gap"></div>
<div class="side-title">Currency</div>
<div class="side-note">Amounts are entered in Ghana cedis (GH₵) and converted to New Taiwan dollars, the currency of the training data, at about 1 GH₵ to 2 NT dollars.</div>
<div class="side-gap"></div>
<div class="side-title">Reading the score</div>
<div class="side-note">The model was trained with class weights, so treat the probability as a risk score rather than an exact likelihood.</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# 6. HEADER BANNER
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero">
<div class="hero-title">Credit Default Risk Predictor</div>
<div class="hero-sub">Estimate the probability that a borrower will default on the next repayment</div>
<div class="badges">
<span class="badge">XGBoost classifier</span>
<span class="badge">Test F1 0.536</span>
<span class="badge">ROC AUC 0.78</span>
<span class="badge">30,000 client records</span>
</div>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# 7. INPUT FORM
# st.form guarantees the model only runs when the user presses the button.
# ----------------------------------------------------------------------------
with st.form("borrower_form", clear_on_submit=False):

    # ---- Section 1: borrower profile ---------------------------------------
    st.markdown('<div class="sec">1. Borrower profile</div>', unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3)
    sex_label = p1.selectbox("Sex", list(SEX_MAP.keys()))
    education_label = p2.selectbox("Education", list(EDUCATION_MAP.keys()))
    marriage_label = p3.selectbox("Marital status", list(MARRIAGE_MAP.keys()))

    p4, p5 = st.columns(2)
    age = p4.number_input("Age in years", min_value=21, max_value=79, value=35, step=1)
    limit_ghs = p5.number_input(
        "Credit limit in Ghana cedis (GH₵)",
        min_value=5000,
        max_value=500000,
        value=60000,
        step=5000,
    )

    # ---- Section 2: repayment history (the strongest part of the profile) --
    st.markdown(
        '<div class="sec sec-hot">2. Repayment history, last 6 months</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hint">This is the strongest signal in the model. '
        "The most recent month carries the most weight, followed by the months just before it.</div>",
        unsafe_allow_html=True,
    )
    r1, r2, r3 = st.columns(3)
    pay_0_label = r1.selectbox("September, most recent", PAY_LABELS, index=2)
    pay_2_label = r2.selectbox("August", PAY_LABELS, index=2)
    pay_3_label = r3.selectbox("July", PAY_LABELS, index=2)
    r4, r5, r6 = st.columns(3)
    pay_4_label = r4.selectbox("June", PAY_LABELS, index=2)
    pay_5_label = r5.selectbox("May", PAY_LABELS, index=2)
    pay_6_label = r6.selectbox("April", PAY_LABELS, index=2)

    # ---- Section 3: typical monthly amounts --------------------------------
    st.markdown(
        '<div class="sec">3. Typical monthly amounts</div>', unsafe_allow_html=True
    )
    st.markdown(
        '<div class="hint">Enter one typical month. The same value is applied to all six months '
        "to keep the form short. All amounts are in Ghana cedis (GH₵).</div>",
        unsafe_allow_html=True,
    )
    a1, a2 = st.columns(2)
    bill_ghs = a1.number_input(
        "Typical monthly bill in Ghana cedis (GH₵)",
        min_value=0,
        max_value=500000,
        value=25000,
        step=500,
    )
    pay_ghs = a2.number_input(
        "Typical monthly payment in Ghana cedis (GH₵)",
        min_value=0,
        max_value=500000,
        value=2500,
        step=500,
    )

    submitted = st.form_submit_button("Assess default risk")

# ----------------------------------------------------------------------------
# 8. PREDICTION
# Runs only after the submit button is pressed, then stores the result in
# session state so it survives later reruns.
# ----------------------------------------------------------------------------
if submitted:
    # Convert the Ghana cedi amounts into NT dollars, the currency the model learned from.
    limit_bal = limit_ghs * GHS_TO_NTD
    bill_amt = bill_ghs * GHS_TO_NTD
    pay_amt = pay_ghs * GHS_TO_NTD

    # One row DataFrame with the 23 numeric columns the pipeline expects.
    borrower = {
        "LIMIT_BAL": int(limit_bal),
        "SEX": SEX_MAP[sex_label],
        "EDUCATION": EDUCATION_MAP[education_label],
        "MARRIAGE": MARRIAGE_MAP[marriage_label],
        "AGE": int(age),
        "PAY_0": pay_code(pay_0_label),
        "PAY_2": pay_code(pay_2_label),
        "PAY_3": pay_code(pay_3_label),
        "PAY_4": pay_code(pay_4_label),
        "PAY_5": pay_code(pay_5_label),
        "PAY_6": pay_code(pay_6_label),
        "BILL_AMT1": int(bill_amt),
        "BILL_AMT2": int(bill_amt),
        "BILL_AMT3": int(bill_amt),
        "BILL_AMT4": int(bill_amt),
        "BILL_AMT5": int(bill_amt),
        "BILL_AMT6": int(bill_amt),
        "PAY_AMT1": int(pay_amt),
        "PAY_AMT2": int(pay_amt),
        "PAY_AMT3": int(pay_amt),
        "PAY_AMT4": int(pay_amt),
        "PAY_AMT5": int(pay_amt),
        "PAY_AMT6": int(pay_amt),
    }

    # Always reorder the columns to match the order seen during training.
    X_new = pd.DataFrame([borrower])[list(model.feature_names_in_)]

    # Probability of the default class and the hard class label at threshold 0.5.
    probability = float(model.predict_proba(X_new)[0, 1])
    prediction = int(model.predict(X_new)[0])

    st.session_state["result"] = {
        "probability": probability,
        "prediction": prediction,
        "pay_codes": [
            pay_code(pay_0_label),
            pay_code(pay_2_label),
            pay_code(pay_3_label),
            pay_code(pay_4_label),
            pay_code(pay_5_label),
            pay_code(pay_6_label),
        ],
        "bill": int(bill_amt),
        "payment": int(pay_amt),
        "limit": int(limit_bal),
    }

# ----------------------------------------------------------------------------
# 9. HELPER: plain language reasons
# These are simple rules on the user inputs, not the model internal logic.
# ----------------------------------------------------------------------------
def build_reasons(pay_codes_list, bill, payment, limit):
    """Return (warning signs, good signs) written in everyday language."""
    bad, good = [], []
    pay_0 = pay_codes_list[0]
    late_months = sum(1 for code in pay_codes_list if code >= 1)

    if pay_0 >= 1:
        label = PAY_LABELS[PAY_CODES.index(pay_0)].lower()
        bad.append(f"Their most recent payment (September) is {label}. "
                   "This is the biggest warning sign the model looks at.")
    else:
        good.append("They were not late on their most recent payment (September).")

    if late_months >= 2:
        bad.append(f"They were late in {late_months} of the last 6 months, so this is a pattern, not a one off.")
    elif late_months == 0:
        good.append("They were never late in the last 6 months.")

    if payment == 0:
        bad.append("They usually pay nothing towards their bill.")
    elif bill > 0 and payment >= bill:
        good.append("They usually pay their whole bill.")
    elif bill > 0 and payment / bill < 0.10:
        bad.append(f"They usually pay only {payment / bill * 100:.0f}% of their bill.")

    if limit > 0 and bill / limit >= 0.90:
        bad.append("Their bill is almost as high as their credit limit, so they have very little room left.")

    return bad, good


# ----------------------------------------------------------------------------
# 10. RESULTS, written so a beginner can understand them
# ----------------------------------------------------------------------------
if "result" in st.session_state:
    res = st.session_state["result"]
    prob = res["probability"]
    pred = res["prediction"]
    prob_pct = prob * 100.0

    if pred == 1:
        level = "high"
        top = "🔴 High risk"
        headline = "This borrower is likely to MISS their next payment"
        sub = "The model predicts this person will default next month."
        prediction_text = "Will default"
        steps = [
            "Call the borrower before their next due date.",
            "Ask if they are having money problems and offer a new repayment plan.",
            "Check their account again after the next payment date.",
        ]
    elif prob >= 0.30:
        level = "moderate"
        top = "🟡 Medium risk"
        headline = "This borrower will probably pay, but keep an eye on them"
        sub = "The model predicts no default, but the risk is higher than usual."
        prediction_text = "Will not default"
        steps = [
            "No call needed yet.",
            "Add the borrower to a watch list.",
            "Check that their next payment arrives on time.",
        ]
    else:
        level = "low"
        top = "🟢 Low risk"
        headline = "This borrower is likely to PAY on time"
        sub = "The model predicts this person will not default next month."
        prediction_text = "Will not default"
        steps = [
            "No action needed.",
            "Keep the normal monthly checks.",
        ]

    # ---- 1. The answer in one sentence -------------------------------------
    st.markdown("### Result")
    st.markdown(f"""
<div class="verdict verdict-{level}">
<div class="verdict-top">{top}</div>
<div class="verdict-head">{headline}</div>
<div class="verdict-sub">{sub}</div>
<div class="stats">
<div class="stat"><div class="stat-label">Chance of default</div><div class="stat-value">{prob_pct:.1f}%</div><div class="stat-note">Predicted probability of default</div></div>
<div class="stat"><div class="stat-label">Model prediction</div><div class="stat-value">{prediction_text}</div><div class="stat-note">Predicted class {pred} (1 means default, 0 means no default)</div></div>
</div>
</div>
""", unsafe_allow_html=True)

    # ---- 2. Where the borrower sits on the risk scale ----------------------
    marker_left = max(0.0, min(100.0, prob_pct))
    label_left = max(9.0, min(91.0, prob_pct))  # keeps the label inside the bar
    st.markdown(f"""
<div class="panel">
<div class="panel-title">Where this borrower sits on the risk scale</div>
<div class="gauge-wrap" style="margin-top:34px;">
<div class="gauge-track">
<div class="zone-low"></div>
<div class="zone-mid"></div>
<div class="zone-high"></div>
</div>
<div class="gauge-threshold"></div>
<div class="gauge-marker" style="left:{marker_left:.1f}%"></div>
<div class="you" style="left:{label_left:.1f}%">This borrower {prob_pct:.0f}%</div>
</div>
<div class="zone-names">
<span style="width:30%; color:#12855a;">Low risk (below 30%)</span>
<span style="width:20%; color:#a86f00;">Medium (30% to 50%)</span>
<span style="width:50%; color:#b3261e;">High risk (50% and above)</span>
</div>
<div class="fineprint">If the marker is past the dashed line at 50%, the model predicts the borrower will default.</div>
</div>
""", unsafe_allow_html=True)

    st.write("")

    # ---- 3. Why, and what to do -------------------------------------------
    left, right = st.columns([1, 1])
    bad, good = build_reasons(res["pay_codes"], res["bill"], res["payment"], res["limit"])

    with left:
        items = "".join(f'<div class="reason reason-bad">⚠️ {r}</div>' for r in bad)
        items += "".join(f'<div class="reason reason-good">✅ {r}</div>' for r in good)
        st.markdown(f"""
<div class="box">
<h4>Why did we get this result?</h4>
{items}
<div class="fineprint">These notes are simple checks on the values you entered, based on what mattered most in our analysis. They are not the model's exact reasoning.</div>
</div>
""", unsafe_allow_html=True)

    with right:
        step_html = "".join(
            f'<div class="step"><div class="step-num">{i}</div><div>{text}</div></div>'
            for i, text in enumerate(steps, start=1)
        )
        st.markdown(f"""
<div class="box">
<h4>What should the loan officer do?</h4>
{step_html}
</div>
""", unsafe_allow_html=True)

    # ---- 4. Help for first time users -------------------------------------
    with st.expander("How do I read this result?"):
        st.markdown(
            "**Chance of default** is how likely the model thinks it is that this borrower "
            "will miss their next payment. A higher number means more risk.\n\n"
            "**Model prediction** is the final yes or no answer. The model says *Will default* "
            "when the chance is 50% or more.\n\n"
            "**The colours:** green means low risk, amber means watch closely, red means act now.\n\n"
            "**Important:** the model was trained to pay extra attention to borrowers who default, "
            "so it leans towards caution. Treat the percentage as a risk score for comparing "
            "borrowers, not as an exact prediction. The final decision always belongs to the loan officer."
        )

# ----------------------------------------------------------------------------
# 11. FOOTER
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="footer">This tool is for decision support only. '
    "Final lending decisions rest with the loan officer.</div>",
    unsafe_allow_html=True,
)
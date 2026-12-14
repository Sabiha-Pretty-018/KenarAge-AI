from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from core import MAIN_ASPECTS, advisory
from models import load_saved

ROOT = Path(__file__).resolve().parent
LOCAL_MODEL_DIR = ROOT / "model"
METRICS_FILE = ROOT / "benchmark_metrics.json"

LABEL_BN = {
    "negative": "নেতিবাচক",
    "positive": "ইতিবাচক",
    "zero": "স্পষ্ট polarity নেই",
    "normal": "সাধারণ মেসেজ",
    "promo": "প্রচারমূলক",
    "smish": "Smishing সংকেত",
    "neutral": "নিরপেক্ষ",
    "sarcastic": "ব্যঙ্গের সম্ভাবনা",
    "non-sarcastic": "ব্যঙ্গ শনাক্ত হয়নি",
    "unclear": "স্পষ্ট cue নেই",
}
CONSISTENCY_BN = {
    "aligned": "Model ও evidence মিলেছে",
    "conflict": "অমিল — যাচাই প্রয়োজন",
    "unclear": "অস্পষ্ট",
    "no_evidence": "নির্দিষ্ট evidence পাওয়া যায়নি",
}
ASPECT_BN = {
    "quality": "পণ্যের মান",
    "packaging": "প্যাকেজিং",
    "price": "দাম",
    "delivery": "ডেলিভারি",
    "seller": "বিক্রেতা",
    "authenticity": "আসল/নকল",
}

st.set_page_config(
    page_title="KenarAge AI | Trust Signals for Online Shopping",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Hind+Siliguri:wght@400;500;600;700&display=swap');
    :root {
      --ink:#14243b; --muted:#64748b; --navy:#0b1830; --teal:#0e9384;
      --mint:#d9f6ee; --line:#e5edf4; --paper:#f5f8fc; --white:#ffffff;
    }
    html, body, [class*="css"] { font-family:'Hind Siliguri','DM Sans',sans-serif; }
    .stApp { background:var(--paper); color:var(--ink); }
    [data-testid="stHeader"] { background:rgba(245,248,252,.88); }
    .main .block-container { max-width:1320px; padding:1.15rem 2rem 3rem; }
    [data-testid="stSidebar"] { background:#0b1830; border-right:1px solid #1e3654; }
    [data-testid="stSidebar"] * { color:#e8f2fa !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#b7c8d8 !important; }
    [data-testid="stSidebar"] hr { border-color:#263d57; }
    .brand-mini { display:flex; align-items:center; gap:10px; padding:.35rem 0 .9rem; }
    .brand-mark { width:42px; height:42px; display:flex; align-items:center; justify-content:center;
      border-radius:14px; background:linear-gradient(135deg,#14b8a6,#0d9488); font-size:22px;
      box-shadow:0 8px 22px rgba(20,184,166,.24); }
    .brand-name { font:800 18px 'DM Sans',sans-serif; color:white; letter-spacing:-.5px; }
    .brand-sub { font-size:11px; color:#9fb4c8; margin-top:-2px; }
    .hero { position:relative; overflow:hidden; padding:28px 32px; border-radius:24px;
      background:radial-gradient(circle at 85% 10%,rgba(45,212,191,.25),transparent 28%),
      linear-gradient(118deg,#0b1830 0%,#123b50 58%,#087e79 100%);
      color:white; box-shadow:0 18px 42px rgba(11,24,48,.15); margin-bottom:20px; }
    .hero:after { content:""; position:absolute; width:260px; height:260px; right:-70px; bottom:-165px;
      border:1px solid rgba(255,255,255,.18); border-radius:50%; box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025); }
    .eyebrow { font:700 10px 'DM Sans',sans-serif; letter-spacing:2.2px; text-transform:uppercase; color:#8ce8d7; }
    .hero h1 { font:800 clamp(30px,4vw,43px) 'DM Sans','Hind Siliguri',sans-serif; color:#fff; margin:9px 0 4px; letter-spacing:-1.3px; }
    .hero p { color:#d8e9f0; font-size:15px; margin:0; max-width:740px; }
    .hero-chip { display:inline-flex; gap:7px; align-items:center; margin-top:17px; padding:6px 11px;
      border:1px solid rgba(193,255,240,.22); border-radius:999px; color:#d4fff3; background:rgba(255,255,255,.08); font-size:11px; }
    .section-kicker { font:700 10px 'DM Sans',sans-serif; color:#0e9384; letter-spacing:1.8px; text-transform:uppercase; }
    .section-heading { color:#14243b; font-size:22px; font-weight:700; margin:2px 0 4px; }
    .section-help { color:#64748b; font-size:13px; margin-bottom:12px; }
    .feature-card { background:white; border:1px solid var(--line); border-radius:17px; padding:16px 17px;
      min-height:112px; box-shadow:0 5px 18px rgba(19,43,68,.035); }
    .feature-icon { width:34px; height:34px; display:flex; align-items:center; justify-content:center;
      border-radius:11px; background:#e8f8f4; font-size:17px; margin-bottom:9px; }
    .feature-title { font-weight:700; color:#152842; font-size:14px; }
    .feature-desc { color:#718096; font-size:11px; margin-top:2px; }
    div[data-testid="stForm"] { background:#fff; border:1px solid var(--line); border-radius:19px;
      padding:18px 19px; box-shadow:0 6px 22px rgba(19,43,68,.04); }
    div.stButton > button, div.stFormSubmitButton > button, .stDownloadButton > button {
      border-radius:11px; min-height:43px; font-weight:700; border:1px solid #dbe7ef; }
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
      background:linear-gradient(105deg,#0f766e,#0d9488); border:0; color:white; }
    div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:15px; padding:12px 14px; }
    div[data-testid="stMetricLabel"] { color:#64748b; }
    div[data-testid="stMetricValue"] { color:#13263e; font-weight:800; }
    div[data-testid="stTabs"] button { font-weight:700; }
    div[data-testid="stTabs"] button[aria-selected="true"] { color:#087e79; }
    .result-label { color:#64748b; font-size:11px; font-weight:600; }
    .result-value { color:#13263e; font-size:19px; font-weight:800; }
    .status-pill { display:inline-block; padding:4px 9px; border-radius:999px; font-size:11px; font-weight:700; }
    .pill-green { background:#dcfce7; color:#166534; }
    .pill-amber { background:#fef3c7; color:#92400e; }
    .pill-red { background:#fee2e2; color:#991b1b; }
    .privacy-note { padding:11px 14px; background:#eef7f7; border:1px solid #d8eeee; border-radius:12px;
      color:#42616b; font-size:12px; }
    .footer { border-top:1px solid #e2eaf1; margin-top:30px; padding-top:15px; color:#8190a2; font-size:11px; }
    .stAlert { border-radius:13px; }
    </style>
    """,
    unsafe_allow_html=True,
)

def setting(key: str, default: str = "") -> str:
    try:
        value = st.secrets.get(key, default)
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(key, default)

def resolve_model_dir(model_repo: str, token: str) -> Path:
    config_file = LOCAL_MODEL_DIR / "xlmr_config.json"
    weights_file = LOCAL_MODEL_DIR / "xlmr_delta.pt"
    if config_file.is_file() and weights_file.is_file():
        return LOCAL_MODEL_DIR

    if not model_repo:
        raise FileNotFoundError(
            "Local model files পাওয়া যায়নি এবং KENARAGE_MODEL_REPO সেট করা নেই। "
            "model/xlmr_config.json + model/xlmr_delta.pt রাখুন, অথবা Streamlit Secrets-এ "
            "KENARAGE_MODEL_REPO = \"username/model-repository\" দিন।"
        )

    from huggingface_hub import hf_hub_download
    config_path = hf_hub_download(
        repo_id=model_repo, filename="xlmr_config.json", token=token or None
    )
    hf_hub_download(
        repo_id=model_repo, filename="xlmr_delta.pt", token=token or None
    )
    return Path(config_path).parent

@st.cache_resource(show_spinner=False)
def get_engine(model_repo: str, token: str, device: str):
    model_dir = resolve_model_dir(model_repo, token)
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return load_saved(model_dir, device)

def label_bn(value: str) -> str:
    return LABEL_BN.get(value, value)

def aspect_bn(value: str) -> str:
    return ASPECT_BN.get(value, value.replace("_", " ").title())

def run_analysis(engine, seller_text: str, review_text: str, aspects: list[str]):
    review_lines = [line.strip() for line in review_text.splitlines() if line.strip()]
    if not seller_text.strip() and not review_lines:
        st.warning("অন্তত একটি বিক্রেতার মেসেজ অথবা একটি ক্রেতার রিভিউ দিন।")
        return None
    if len(review_lines) > 20:
        st.warning("একবারে সর্বোচ্চ ২০টি রিভিউ বিশ্লেষণ করা যাবে।")
        return None
    return advisory(engine, seller_text, review_lines, aspects)

def flatten_result(result: dict) -> pd.DataFrame:
    rows = []
    if result.get("seller"):
        seller = result["seller"]
        rows.append({
            "type": "seller_message",
            "task": "smishing",
            "model_prediction": seller.get("model_label", seller.get("label")),
            "risk_signal": seller.get("risk_signal"),
            "evidence_text": "; ".join(
                item.get("quoted_text", "") for item in seller.get("matched_evidence", [])
            ),
            "decision_note": seller.get("decision_note", ""),
        })
    for review in result.get("reviews", []):
        rows.append({
            "type": "review",
            "task": "sarcasm",
            "model_prediction": review.get("sarcasm", ""),
            "risk_signal": "",
            "evidence_text": review.get("review_excerpt", ""),
            "decision_note": "",
        })
        for item in review.get("aspects", []):
            rows.append({
                "type": "aspect",
                "task": item.get("aspect", ""),
                "model_prediction": item.get("model_label", item.get("label", "")),
                "risk_signal": "",
                "evidence_text": item.get("quoted_text", ""),
                "decision_note": item.get("consistency", ""),
            })
    return pd.DataFrame(rows)

def render_results(result: dict):
    st.markdown('<div class="section-kicker">ANALYSIS OUTPUT</div><div class="section-heading">আপনার বিশ্লেষণের ফলাফল</div>', unsafe_allow_html=True)
    for message in result.get("summary", []):
        st.info(message)

    seller = result.get("seller")
    if seller:
        st.markdown("#### 01 · Seller message risk")
        with st.container(border=True):
            left, right = st.columns([1, 1])
            left.metric("Model prediction", label_bn(seller.get("model_label", seller["label"])))
            right.metric("Independent safety cue", "ঝুঁকির সংকেত" if seller.get("risk_signal") else "উচ্চ ঝুঁকি ফ্ল্যাগ হয়নি")
            if seller.get("risk_signal"):
                st.error("সতর্কতা: OTP/PIN বা অন্য ঝুঁকির সংকেত পাওয়া গেছে। টাকা বা গোপন কোড দেওয়ার আগে অফিসিয়াল প্ল্যাটফর্মে যাচাই করুন।")
            if seller.get("decision_note"):
                st.warning(seller["decision_note"])
            for item in seller.get("matched_evidence", []):
                st.markdown(f"**{item.get('signal','Evidence')}**")
                st.code(item.get("quoted_text", ""), language=None)

    reviews = result.get("reviews", [])
    if reviews:
        st.markdown("#### 02 · Customer review intelligence")
        for idx, review in enumerate(reviews, start=1):
            with st.container(border=True):
                st.markdown(f"**Review {idx}** · Sarcasm: `{label_bn(review.get('sarcasm',''))}`")
                st.write(review.get("review_excerpt", ""))
                if review.get("aspects"):
                    table_rows = []
                    for item in review["aspects"]:
                        table_rows.append({
                            "Aspect": aspect_bn(item["aspect"]),
                            "Model prediction": label_bn(item.get("model_label", item["label"])),
                            "Phrase-level cue": label_bn(item.get("evidence_sentiment", "unclear")),
                            "Evidence check": CONSISTENCY_BN.get(item.get("consistency", ""), item.get("consistency", "")),
                            "Evidence phrase": item.get("quoted_text") or "নির্দিষ্ট phrase পাওয়া যায়নি",
                        })
                    st.dataframe(pd.DataFrame(table_rows), hide_index=True, use_container_width=True)
                    conflicts = [row for row in review["aspects"] if row.get("consistency") == "conflict"]
                    if conflicts:
                        st.warning(
                            f"{len(conflicts)}টি Aspect-এ Model prediction ও phrase-level cue মেলেনি। "
                            "এই অমিলগুলো ইচ্ছাকৃতভাবে দৃশ্যমান রাখা হয়েছে—ম্যানুয়ালি যাচাই করুন।"
                        )

    st.caption(
        "Model prediction হলো trained model-এর output। Phrase-level cue হলো আলাদা, নিয়মভিত্তিক সহায়ক পরীক্ষা—"
        "এটি Model prediction নয়। গুরুত্বপূর্ণ সিদ্ধান্তের আগে মানবীয় যাচাই প্রয়োজন।"
    )
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    csv_bytes = flatten_result(result).to_csv(index=False).encode("utf-8-sig")
    a, b = st.columns(2)
    a.download_button(
        "↓ Download JSON", payload.encode("utf-8"),
        file_name="kenarage_analysis.json", mime="application/json", use_container_width=True,
    )
    b.download_button(
        "↓ Download CSV", csv_bytes,
        file_name="kenarage_analysis.csv", mime="text/csv", use_container_width=True,
    )

# Sidebar / brand
with st.sidebar:
    st.markdown(
        """
        <div class="brand-mini">
          <div class="brand-mark">🛍️</div>
          <div><div class="brand-name">KenarAge AI</div><div class="brand-sub">TRUST SIGNALS FOR E-COMMERCE</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Workspace")
    st.caption("বাংলা ও code-mixed e-commerce text analysis")
    st.divider()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st.markdown(f"**Runtime:** {'GPU' if device == 'cuda' else 'CPU'}")
    st.markdown("**Model:** Shared XLM-R")
    selected_aspects = st.multiselect(
        "যে Aspect বিশ্লেষণ করবেন",
        options=list(MAIN_ASPECTS),
        default=list(MAIN_ASPECTS),
        format_func=aspect_bn,
    )
    st.divider()
    st.markdown("**Quick guide**")
    st.caption("১. মেসেজ বা রিভিউ দিন")
    st.caption("২. Analyse চাপুন")
    st.caption("৩. Prediction ও evidence মিলিয়ে দেখুন")
    st.divider()
    st.caption("Research prototype · Not a fraud verdict")

model_repo = setting("KENARAGE_MODEL_REPO")
hf_token = setting("HF_TOKEN")
device = "cuda" if torch.cuda.is_available() else "cpu"

st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">BANGLA NLP · E-COMMERCE TRUST INTELLIGENCE</div>
      <h1>Shop smarter. <span style="color:#8ce8d7">Trust with evidence.</span></h1>
      <p>বিক্রেতার মেসেজে ঝুঁকির সংকেত শনাক্ত করুন, রিভিউয়ের ব্যঙ্গ বুঝুন এবং প্রতিটি Aspect-এর sentiment বিশ্লেষণ করুন।</p>
      <div class="hero-chip">● Research demo &nbsp; · &nbsp; Shared XLM-R &nbsp; · &nbsp; Human review recommended</div>
    </section>
    """,
    unsafe_allow_html=True,
)

f1, f2, f3 = st.columns(3)
for col, icon, title, desc in [
    (f1, "🛡️", "Smishing signals", "OTP/PIN ও সন্দেহজনক seller message"),
    (f2, "💬", "Sarcasm detection", "Customer review-এ ব্যঙ্গের সম্ভাবনা"),
    (f3, "🎯", "Aspect sentiment", "Quality, price, delivery ও আরও বিষয়"),
]:
    col.markdown(
        f'<div class="feature-card"><div class="feature-icon">{icon}</div>'
        f'<div class="feature-title">{title}</div><div class="feature-desc">{desc}</div></div>',
        unsafe_allow_html=True,
    )

st.write("")
with st.spinner("Trained XLM-R model লোড হচ্ছে — প্রথমবার কয়েক মিনিট লাগতে পারে…"):
    try:
        engine, model_name = get_engine(model_repo, hf_token, device)
        model_error = None
    except Exception as exc:
        engine, model_name = None, "Unavailable"
        model_error = exc

if model_error:
    st.error("Trained model লোড করা যায়নি।")
    st.code(str(model_error), language=None)
    st.markdown(
        """
        **Model setup ঠিক করুন:**
        - Local: `model/xlmr_config.json` এবং `model/xlmr_delta.pt`—দুটি ফাইলই রাখুন।
        - Cloud: Streamlit Secrets-এ `KENARAGE_MODEL_REPO = "HUGGINGFACE_USERNAME/MODEL_REPO"` দিন।
        - Private Hugging Face model হলে `HF_TOKEN = "hf_..."` Secret-এ দিন।
        """
    )
    st.stop()

st.success(f"Model ready · {model_name} · {'GPU' if device == 'cuda' else 'CPU'}")

tab_live, tab_lab, tab_metrics, tab_about = st.tabs(
    ["✦ Live analysis", "🧪 Demo lab", "📊 Benchmark", "ⓘ Project"]
)

with tab_live:
    st.markdown('<div class="section-kicker">LIVE WORKSPACE</div><div class="section-heading">মেসেজ ও রিভিউ পরীক্ষা করুন</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-help">বিক্রেতার মেসেজ এবং প্রতি লাইনে একটি করে ক্রেতার রিভিউ লিখুন। একবারে সর্বোচ্চ ২০টি রিভিউ।</div>', unsafe_allow_html=True)
    with st.form("live_form", clear_on_submit=False):
        left, right = st.columns(2)
        with left:
            seller_input = st.text_area(
                "বিক্রেতার মেসেজ",
                height=175,
                max_chars=5000,
                placeholder="উদাহরণ: অর্ডার কনফার্ম করতে OTP দিন…",
            )
        with right:
            review_input = st.text_area(
                "ক্রেতার রিভিউ · প্রতি লাইনে একটি",
                height=175,
                max_chars=15000,
                placeholder="উদাহরণ: পণ্যের মান ভালো, কিন্তু দাম বেশি…",
            )
        st.markdown(
            '<div class="privacy-note">🔒 এই Research Demo-তে input history/database-এ সংরক্ষণ করা হয় না। '
            'পরীক্ষার জন্য বাস্তব OTP, PIN, কার্ড নম্বর বা ব্যক্তিগত তথ্য দেবেন না।</div>',
            unsafe_allow_html=True,
        )
        submitted = st.form_submit_button("✦ Analyse message & reviews", type="primary", use_container_width=True)
    if submitted:
        output = run_analysis(engine, seller_input, review_input, selected_aspects)
        if output is not None:
            st.session_state["last_result"] = output
    if st.session_state.get("last_result"):
        render_results(st.session_state["last_result"])

with tab_lab:
    st.markdown('<div class="section-kicker">DEMO LAB</div><div class="section-heading">প্রস্তুত test cases</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-help">প্রতিটি নমুনার expected cue মানুষের পাঠ অনুযায়ী দেওয়া; Model-এর output আলাদাভাবে যাচাই করুন।</div>', unsafe_allow_html=True)
    demos = {
        "Mixed review + OTP request": {
            "seller": "অর্ডার কনফার্ম করতে OTP দিন।",
            "reviews": "বাহ! কী দারুণ ফোন, এক দিনেই নষ্ট! প্যাকেজিং ভালো, কিন্তু দাম বেশি।",
            "expected": "OTP request risk cue; quality negative cue; packaging positive cue; price negative cue.",
        },
        "Normal seller message": {
            "seller": "আপনার অর্ডারটি নিশ্চিত হয়েছে। ডেলিভারির সময় পণ্য বুঝে নিন।",
            "reviews": "",
            "expected": "No explicit OTP/PIN request cue.",
        },
        "Promotional seller message": {
            "seller": "আজ সব পণ্যে ২০% ছাড়। অফারটি নিতে অর্ডার করুন।",
            "reviews": "",
            "expected": "Promotional wording; compare with model output.",
        },
        "Sarcasm example": {
            "seller": "",
            "reviews": "দারুণ সার্ভিস! পাঁচ দিনেও পার্সেল পাঠাতে পারেননি!",
            "expected": "Possible sarcasm; context-dependent.",
        },
        "Multi-aspect review": {
            "seller": "",
            "reviews": "পণ্যের মান ভালো, প্যাকেজিং সুন্দর, কিন্তু দাম বেশি এবং ডেলিভারি দেরিতে হয়েছে।",
            "expected": "Quality positive; packaging positive; price negative; delivery negative.",
        },
        "Negative quality review": {
            "seller": "",
            "reviews": "ফোনটি এক দিনেই নষ্ট হয়ে গেছে।",
            "expected": "Quality negative cue.",
        },
    }
    demo_name = st.selectbox("Test case নির্বাচন করুন", list(demos))
    demo = demos[demo_name]
    with st.container(border=True):
        st.markdown(f"**{demo_name}**")
        st.text_area("Seller message", value=demo["seller"], height=75, disabled=True, key="demo_seller")
        st.text_area("Customer review", value=demo["reviews"], height=95, disabled=True, key="demo_review")
        st.info("Expected cue: " + demo["expected"])
        if st.button("▶ Run selected test", type="primary", use_container_width=True):
            output = run_analysis(engine, demo["seller"], demo["reviews"], selected_aspects)
            if output is not None:
                st.session_state["last_demo_result"] = output
    if st.session_state.get("last_demo_result"):
        render_results(st.session_state["last_demo_result"])

with tab_metrics:
    st.markdown('<div class="section-kicker">RESEARCH EVALUATION</div><div class="section-heading">Held-out benchmark results</div>', unsafe_allow_html=True)
    if METRICS_FILE.is_file():
        data = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        frame = pd.DataFrame(data.get("rows", []))
        if not frame.empty:
            frame["Accuracy"] = frame["accuracy"].map(lambda x: f"{x*100:.2f}%")
            frame["Macro-F1"] = frame["macro_f1"].map(lambda x: f"{x*100:.2f}%")
            st.caption("Source: V3 research run · held-out benchmark test split. Live predictions are not guaranteed to match these scores.")
            st.dataframe(
                frame[["task_name", "model_name", "support", "Accuracy", "Macro-F1"]],
                hide_index=True,
                use_container_width=True,
            )
            st.warning(
                "Accuracy ও Macro-F1 আলাদা metric। Aspect task-এ SVM Accuracy 93.67% হলেও "
                "Macro-F1 67.34%; তাই minority class performance-ও বিবেচনা করতে হবে।"
            )
        st.caption(data.get("note", ""))
    else:
        st.info("benchmark_metrics.json ফাইলটি app folder-এ নেই।")

with tab_about:
    st.markdown('<div class="section-kicker">ABOUT THE RESEARCH</div><div class="section-heading">KenarAge AI কী করে?</div>', unsafe_allow_html=True)
    st.write(
        "KenarAge AI একটি Bangla ও code-mixed e-commerce NLP research prototype। "
        "এটি seller message-এর smishing signal, customer review-এর sarcasm এবং aspect-level sentiment বিশ্লেষণ করে।"
    )
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            st.markdown("**Research components**")
            st.markdown("- TF-IDF + Linear SVM baseline\n- Shared XLM-R multi-task model\n- Dedicated BanglaBERT/ELECTRA sarcasm experiment")
    with b:
        with st.container(border=True):
            st.markdown("**Responsible use**")
            st.markdown("- Prediction fraud-এর চূড়ান্ত প্রমাণ নয়\n- Evidence cue trained model নয়\n- Model/evidence mismatch হলে human review\n- Test result ও live result আলাদা")
    st.markdown("**Research scope**")
    st.caption("The system is intended for academic demonstration and exploratory review analysis, not automated enforcement or financial decisions.")

st.markdown(
    '<div class="footer">KENARAGE AI · BANGLA NLP RESEARCH DEMO · Built for transparent review analysis. '
    'Verify important decisions independently.</div>',
    unsafe_allow_html=True,
)

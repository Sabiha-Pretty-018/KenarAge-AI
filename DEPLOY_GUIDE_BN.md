# KenarAge AI — Public Launch (বাংলা)

## সবচেয়ে সহজ পদ্ধতি

ZIP Extract করুন, Extracted folder-এ PowerShell খুলে চালান:

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force
.\\ONE_CLICK_PUBLIC_LAUNCH.ps1
```

Script:
- আগের project files backup করে upgraded UI/code বসাবে;
- আপনার existing `.venv` ও model folder reuse করার চেষ্টা করবে;
- model files detect করবে;
- dependencies install/check করবে;
- evidence smoke test চালাবে;
- local website চালু করবে;
- চাইলে Hugging Face-এ model weights upload করবে;
- চাইলে GitHub repository তৈরি করে source push করবে।

## Accounts / login

প্রথমবার GitHub CLI ও Hugging Face login লাগতে পারে। এগুলো browser/token authorization-এর জন্য আপনার নিজস্ব approval চায়; password/token কাউকে পাঠাবেন না।

## Public deployment

GitHub push শেষ হলে https://share.streamlit.io খুলবে।

1. GitHub দিয়ে sign in করুন।
2. Create app নির্বাচন করুন।
3. Repository নির্বাচন করুন; branch `main`; main file path `app.py`।
4. Advanced settings-এ Python `3.12` নির্বাচন করুন।
5. Secrets-এ লিখুন:

```toml
KENARAGE_MODEL_REPO = "YOUR_HF_USERNAME/YOUR_MODEL_REPO"
```

6. Deploy চাপুন।

Streamlit Community Cloud app-গুলো GitHub repository থেকে build হয় এবং GitHub push করলে update হয়। Official docs: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Resource note

Shared XLM-R + PyTorch model heavy হতে পারে। Streamlit Community Cloud-এর resource limits আছে; memory limit ছাড়ালে app slow বা unavailable হতে পারে. প্রথম deploy-এ Cloud logs দেখুন। Official docs: https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app

## Model hosting

Hugging Face Model repo-তে কেবল:
- `xlmr_config.json`
- `xlmr_delta.pt`

Upload করুন। Raw datasets, user messages, OTP/PIN, private credentials GitHub/Hugging Face-এ দেবেন না।

## Research integrity

Benchmark values `benchmark_metrics.json`-এ থাকা test split ফলাফল থেকে অপরিবর্তিত রাখা হয়েছে। Accuracy এবং Macro-F1 আলাদা metric; 90%+ সব task-এ হয়েছে এমন দাবি করবেন না। Live user input test set নয় এবং demo prediction-কে fraud-এর চূড়ান্ত প্রমাণ ধরা যাবে না।

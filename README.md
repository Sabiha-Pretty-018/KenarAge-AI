# KenarAge AI — Public Research Web App

A Bangla/code-mixed e-commerce NLP research demo for:
- Seller-message smishing signals
- Sarcasm detection in customer reviews
- Aspect-based sentiment analysis

**Important:** This is an academic research prototype. Predictions are advisory signals, not proof of fraud or a substitute for human review.

## App architecture

- `app.py` — Streamlit user interface
- `core.py` — preprocessing, evidence checks, advisory output
- `models.py` — Shared XLM-R inference implementation
- `benchmark_metrics.json` — V3 held-out benchmark snapshot
- Trained task-specific weights — stored in a Hugging Face Model repository (recommended), not in GitHub

## 1. Prepare the trained model repository

Create a Model repository on Hugging Face Hub. Upload these two files from the extracted `KenarAge_Streamlit_xlmr.zip`:
- `xlmr_config.json`
- `xlmr_delta.pt`

Do not upload the original datasets or private information. The base `FacebookAI/xlm-roberta-base` checkpoint is downloaded by Transformers from its original public model repository.

## 2. Local run

Python 3.12 is recommended for deployment parity. Python 3.13 can work locally if compatible PyTorch wheels are available.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Put the two trained files inside `model/`, then:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Or configure environment variables before starting:

```powershell
$env:KENARAGE_MODEL_REPO="YOUR_HF_USERNAME/YOUR_MODEL_REPO"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For a private Hugging Face model repository, also set `HF_TOKEN` locally or in the deployment secrets. Never commit tokens.

## 3. Deploy publicly with Streamlit Community Cloud

1. Create a GitHub repository and upload this project folder.
2. Do not upload `.venv`, raw datasets, `secrets.toml`, API tokens, or unrelated research files.
3. Keep the Hugging Face model repository public for token-free model download, or keep it private and provide a read token through Streamlit Secrets.
4. Open https://share.streamlit.io and sign in with GitHub.
5. Choose **Create app**, select this repository, branch `main`, and entrypoint `app.py`.
6. In **Advanced settings**, select Python 3.12.
7. In the **Secrets** box, add:

```toml
KENARAGE_MODEL_REPO = "YOUR_HF_USERNAME/YOUR_MODEL_REPO"
# Only if the Hugging Face model repository is private:
# HF_TOKEN = "hf_your_read_token"
```

8. Deploy. The public website will receive a `*.streamlit.app` URL.

Streamlit Community Cloud connects to GitHub and updates the app when you push commits. Free resources are limited; XLM-R may be memory-intensive. If the cloud logs show resource-limit errors, use a higher-memory host or deploy a lighter baseline model.

## Source visibility

- Public GitHub repository: anyone can view and clone the source code.
- Private GitHub repository: the app can still be public if Community Cloud is authorized to access the private repo.

## Security and privacy checklist

- Never commit Hugging Face tokens, passwords, `.streamlit/secrets.toml`, `.env`, or private keys.
- Do not upload raw customer data, private messages, phone numbers, OTPs, or original datasets to a public repository.
- The demo does not intentionally store user inputs in a database. Hosting providers may still process operational logs and metadata.
- Review dataset and pretrained-model licences before redistributing data or model artifacts.

## Validation status

The app, core modules, and model-loader code are syntax-checked. The evidence-check smoke test is included as `test_evidence_logic.py`. Full XLM-R inference and public deployment must be tested after adding your actual trained weights and model repository ID.

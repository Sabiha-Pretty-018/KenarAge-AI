# KenarAge AI — Browser Demo (Streamlit)

এই প্যাকেজটি আপনার V3 trained XLM-R model-এর জন্য একটি browser-based local website/demo।
এটি নতুন করে model train করে না এবং test data পরিবর্তন করে না।

## 1. প্রথমে trained model যোগ করুন

1. Google Drive খুলুন: `My Drive/KenarAge_AI/runs/v3/research/`
2. `KenarAge_Streamlit_xlmr.zip` ডাউনলোড করে Extract করুন।
3. Extract করা package-এর `model` folder এই `KenarAge_AI_Web_Demo` folder-এ কপি করুন।
4. নিশ্চিত করুন এই ফাইল দুটি আছে:
   - `model/xlmr_config.json`
   - `model/xlmr_delta.pt`

এই ZIP-এ model weights নেই; আপনার Colab-এ তৈরি trained weights-ই ব্যবহার করতে হবে।

## 2. Windows-এ চালান

Python 3.11 বা 3.12 ইনস্টল থাকতে হবে। এই folder-এ `run_windows.bat` double-click করুন।
প্রথমবার package install হতে কিছু সময় লাগতে পারে। তারপর browser-এ `http://localhost:8501` খুলবে।

PowerShell থেকে manual command:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 3. Demo-তে কী আছে

- Live seller-message and customer-review analysis
- Quick test cases
- Task-wise benchmark Accuracy and Macro-F1 snapshot
- JSON/CSV result export
- Model prediction বনাম phrase-level evidence cue consistency check

## 4. Prediction interpretation

- `Model prediction` হলো trained model-এর আসল output; app এটি বদলায় না।
- `Phrase-level cue` হলো ছোট, স্বচ্ছ rule-based text check; এটি trained model নয়।
- দুইটির মধ্যে অমিল হলে app `manual review` দেখায়। এতে ভুল prediction লুকানো হয় না।
- OTP/PIN rule signal আলাদা safety flag। Model class `normal` হলেও OTP/PIN request rule trigger হতে পারে।

## 5. Important

- Local website: শুধু আপনার PC-তে `localhost:8501` থেকে চলবে; public internet-এ publish করা হয়নি।
- Live input-এর accuracy benchmark test accuracy দিয়ে নিশ্চয়তা দেওয়া যায় না।
- Smishing signal fraud-এর চূড়ান্ত প্রমাণ নয়। Official platform দিয়ে যাচাই করুন।

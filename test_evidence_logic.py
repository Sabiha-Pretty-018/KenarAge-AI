"""Offline smoke test for the evidence-check layer; does not test model accuracy."""
import numpy as np
from core import MAIN_ASPECTS, advisory

class DummyEngine:
    aspects = list(MAIN_ASPECTS)
    def predict(self, task, texts):
        n = len(texts)
        if task == "seller":
            return np.tile([0.90, 0.05, 0.05], (n, 1))  # deliberately predicts normal
        if task == "sarcasm":
            return np.tile([0.80, 0.10, 0.10], (n, 1))
        if task == "aspect":
            out = np.zeros((n, len(self.aspects), 3))
            for i, aspect in enumerate(self.aspects):
                if aspect in ("quality", "price"):
                    out[:, i, :] = [0.10, 0.10, 0.80]  # deliberately predicts positive
                else:
                    out[:, i, :] = [0.10, 0.80, 0.10]  # deliberately predicts zero
            return out
        raise ValueError(task)

result = advisory(
    DummyEngine(),
    "অর্ডার কনফার্ম করতে OTP দিন।",
    ["বাহ! কী দারুণ ফোন, এক দিনেই নষ্ট! প্যাকেজিং ভালো, কিন্তু দাম বেশি।"],
    MAIN_ASPECTS,
)
assert result["seller"]["model_label"] == "normal"
assert result["seller"]["risk_signal"] is True
aspects = {row["aspect"]: row for row in result["reviews"][0]["aspects"]}
assert aspects["quality"]["quoted_text"] == "এক দিনেই নষ্ট"
assert aspects["quality"]["evidence_sentiment"] == "negative"
assert aspects["packaging"]["quoted_text"] == "প্যাকেজিং ভালো"
assert aspects["packaging"]["evidence_sentiment"] == "positive"
assert aspects["price"]["quoted_text"] == "দাম বেশি"
assert aspects["price"]["evidence_sentiment"] == "negative"
print("PASS: OTP risk flag and phrase-level evidence consistency checks.")
print("NOTE: This tests transparent rule checks only, not trained-model accuracy.")

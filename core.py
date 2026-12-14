"""Shared acquisition, preprocessing, and advisory functions."""
import hashlib
import html
import json
import re
import time
import unicodedata
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

SEED = 42
SMS_REPO = 'shariul-islam/bengali-sms-smishing-dataset'
SMS_REV = '9d7c131cc63187c54dfd069d8070776c82f0be45'
MODEL_ID = 'FacebookAI/xlm-roberta-base'
MODEL_REV = 'e73636d4f797dec63c3081bb6ed5c7b0bb3f2089'
FOLDS = ('train', 'validation', 'test')
TASKS = ('seller', 'sarcasm', 'aspect')
LABELS = {
    'seller': ['normal', 'promo', 'smish'],
    'sarcasm': ['non-sarcastic', 'neutral', 'sarcastic'],
    'aspect': ['negative', 'zero', 'positive'],
}
IGNORE = -100
MAIN_ASPECTS = ('quality', 'packaging', 'price', 'delivery', 'seller', 'authenticity')
ASPECT_ALIASES = {'price value': 'price', 'delivery service': 'delivery', 'text': 'print text'}
LANGS = ('Bangla', 'Banglish', 'English', 'Code-Mixed')
TRANSLATE_DIGITS = str.maketrans('০১২৩৪৫৬৭৮৯', '0123456789')
URL = re.compile(r'(?i)\b(?:https?://|www\.)[^\s<>()]+')
EMAIL = re.compile(r'(?i)\b[\w.%+\-]+@[\w.\-]+\.[a-z]{2,}\b')
PHONE = re.compile(r'(?<!\w)(?:(?:\+?88)[ -]?)?01[3-9](?:[ -]?\d){8}(?!\w)')
PRIVATE_NUMBER = re.compile(r'(?<!\d)(?:\d[ -]?){9,18}\d(?!\d)')
OTP_VALUE = re.compile(r'(?i)(\b(?:otp|pin|ওটিপি|পিন|কোড|code)\s*(?:[:=#-]|is|হলো)?\s*)\d{4,8}\b')
HANDLE = re.compile(r'(?<![\w@])@[\w.\-]{2,}', re.UNICODE)
TOKEN = re.compile(r'\[(?:url|email|phone|number|code|user)\]')
OTP_TERM = r'(?:\botp\b|\bpin\b|\bcvv\b|ওটিপি|পিন|ভেরিফিকেশন কোড)'
ASK_TERM = r'(?:share|send|provide|tell|give|din\b|den\b|patha(?:n|o|ben)|দিন|দেন|পাঠা|বলুন)'
DONT_SHARE = re.compile(r"(?i)(?:do\s*not|don['’]?t|never|not\s+share|দেবেন না|দিবেন না|বলবেন না|পাঠাবেন না|শেয়ার করবেন না|শেয়ার করবেন না|শেয়ার না|কাউকে দেবেন না|share korben na|diben na|di(y|e)en na)")
SIGNALS = {
    'OTP/PIN চাওয়ার ইঙ্গিত': re.compile(fr'(?i){OTP_TERM}[^.!?।]{{0,52}}{ASK_TERM}|{ASK_TERM}[^.!?।]{{0,52}}{OTP_TERM}'),
    'অগ্রিম পেমেন্টের উল্লেখ': re.compile(r'(?i)advance (?:payment|fee)|(?:advance|অ্যাডভান্স)\s*(?:টাকা|পেমেন্ট|দিন|পাঠান|korun)|অগ্রিম\s*(?:টাকা|পেমেন্ট|ফি)'),
    'লিংকের উল্লেখ': re.compile(r'(?i)\[url\]'),
}
ASPECT_TERMS = {
    'quality': ('quality', 'build quality', 'কোয়ালিটি', 'কোয়ালিটি', 'গুণমান', 'নষ্ট', 'noshto', 'broke', 'broken', 'stopped working'),
    'packaging': ('packaging', 'package', 'packing', 'প্যাকেজিং', 'প্যাকেট'),
    'price': ('price', 'dam', 'daam', 'দাম', 'মূল্য', 'expensive', 'overpriced'),
    'delivery': ('delivery', 'shipping', 'ডেলিভারি', 'পৌঁছ', 'পৌছ', 'দেরিতে'),
    'seller': ('seller', 'shop', 'বিক্রেতা', 'দোকানদার', 'সেলার'),
    'authenticity': ('authentic', 'original', 'fake', 'অরিজিনাল', 'আসল', 'নকল'),
}

SOURCES = {
    'BanglaSarc3 (Original).xlsx': (
        'https://data.mendeley.com/public-files/datasets/7tn76wdhsr/files/6f006369-c431-42c7-8c4d-e85fbe5ba712/file_downloaded',
        'https://data.mendeley.com/public-api/zip/7tn76wdhsr/download/1',
        'd36cf23f0f14849be154361ff5fc57c4b0c9c3ed4aa8f1f45641d9bf1ae1a05f',
    ),
    'Product_Reviews_Main.xlsx': (
        'https://data.mendeley.com/public-files/datasets/77dpfy4h9p/files/b991aea9-baee-4880-bda3-4ce3524273b5/file_downloaded',
        'https://data.mendeley.com/public-api/zip/77dpfy4h9p/download/1',
        '68da2db142c6f187b61da6903e7e2bb247932d46fd969158386821abf9a42dcc',
    ),
}
SMS_HASHES = dict(zip(FOLDS, (
    '9fb92ea7e185297f4dd66442a7ed5f11ffc82d501c1ca2ea38385f430b9fe18e',
    'a6a652087bbc328618cc39720a3ec66be53e106d9184dcf83791bc4da705a1fc',
    '2719d61aaf82b4b38e256e7e0d5ecee4a19588a7f522b863c713a435d0dffa31',
)))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return digest(value.encode('utf-8'))


def write_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def csv_read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')


def clean_text(value):
    if pd.isna(value):
        return ''
    text = unicodedata.normalize('NFC', html.unescape(str(value))).translate(TRANSLATE_DIGITS)
    for character in ('\u200b', '\ufeff', '\u202a', '\u202b', '\u202c', '\u202d', '\u202e'):
        text = text.replace(character, '')
    text = URL.sub(lambda m: '[url]' + (m[0][-1] if m[0][-1] in '.!?।,' else ''), text)
    text = EMAIL.sub('[email]', text)
    text = PHONE.sub('[phone]', text)
    text = OTP_VALUE.sub(r'\1[code]', text)
    text = PRIVATE_NUMBER.sub('[number]', text)
    text = HANDLE.sub('[user]', text)
    return ' '.join(text.split()).strip()


def normalized_key(text, template=False):
    value = unicodedata.normalize('NFKC', text).casefold().replace('\u200d', '').replace('\u200c', '')
    if template:
        value = re.sub(r'\d+', '0', value)
    return ''.join(c for c in value if unicodedata.category(c)[0] in 'LMN' or (template and c in '[]'))


def script_slice(text):
    bare = TOKEN.sub('', text)
    bangla = re.search(r'[\u0985-\u09b9\u09ce\u09dc-\u09e1]', bare)
    latin = re.search(r'[A-Za-z]', bare)
    if bangla and latin:
        return 'Bengali + Latin script'
    if bangla:
        return 'Bengali script'
    if latin:
        return 'Latin script (language unverified)'
    return 'Other / undetermined'


def fetch(url):
    headers = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json, */*'}
    last_error = None
    for attempt in range(2):
        try:
            with urlopen(Request(url, headers=headers), timeout=75) as response:
                data = response.read(25 * 1024 * 1024 + 1)
            if len(data) > 25 * 1024 * 1024:
                raise ValueError('Response exceeded dataset size limit')
            return data
        except (OSError, ValueError) as error:
            last_error = error
            if attempt == 0:
                time.sleep(1)
    raise RuntimeError(f'Dataset download failed from {url}: {last_error}')


def verified(path, expected):
    return path.is_file() and digest(path.read_bytes()) == expected


def install_verified(path, data, expected):
    if digest(data) != expected:
        raise ValueError(f'Checksum mismatch for {path.name}. Use the specified original file.')
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def prepare_raw(raw_dir):
    """Use the exact primary-source versions or byte-identical manual copies."""
    import io

    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, (direct, archive, expected) in SOURCES.items():
        path = raw / name
        if verified(path, expected):
            acquired_from = 'verified local copy'
        else:
            try:
                install_verified(path, fetch(direct), expected)
                acquired_from = direct
            except (RuntimeError, ValueError):
                try:
                    with zipfile.ZipFile(io.BytesIO(fetch(archive))) as bundle:
                        member = next(p for p in bundle.namelist() if Path(p).name == name)
                        install_verified(path, bundle.read(member), expected)
                    acquired_from = archive
                except (RuntimeError, ValueError, zipfile.BadZipFile, StopIteration) as error:
                    raise RuntimeError(
                        f'Automatic download failed. Download the original {name} and upload it into {raw}, then rerun.'
                    ) from error
        manifest.append({'file': name, 'sha256': expected, 'acquired_from': acquired_from})
    for split, expected in SMS_HASHES.items():
        name = f'{split}-00000-of-00001.parquet'
        path = raw / name
        source = f'https://huggingface.co/datasets/{SMS_REPO}/resolve/{SMS_REV}/data/{name}'
        acquired_from = 'verified local copy'
        if not verified(path, expected):
            try:
                install_verified(path, fetch(source), expected)
            except (RuntimeError, ValueError) as error:
                raise RuntimeError(f'Download {name} from the Hugging Face revision and place it in {raw}.') from error
            acquired_from = source
        manifest.append({'file': name, 'sha256': expected, 'acquired_from': acquired_from})
    return manifest


def split_sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.!?।！？])\s*|\n+', text) if s.strip()]


def seller_evidence(text):
    evidence = []
    for sentence in split_sentences(text):
        for reason, pattern in SIGNALS.items():
            match = pattern.search(sentence)
            if match and not (reason == 'OTP/PIN চাওয়ার ইঙ্গিত' and DONT_SHARE.search(sentence)):
                evidence.append({'signal': reason, 'quoted_text': match[0]})
    return [dict(t) for t in dict.fromkeys(tuple(item.items()) for item in evidence)]



# --- Transparent phrase-level evidence checks for the interactive demo ---
POSITIVE_CUES = (
    'ভালো', 'ভাল', 'দারুণ', 'চমৎকার', 'সুন্দর', 'অসাধারণ', 'সন্তোষজনক',
    'excellent', 'good', 'great', 'nice', 'satisfied', 'works well', 'durable',
)
NEGATIVE_CUES = (
    'খারাপ', 'নষ্ট', 'ভাঙা', 'ভেঙে', 'সমস্যা', 'ত্রুটি', 'দেরি', 'দেরিতে',
    'বিলম্ব', 'পৌঁছায়নি', 'পৌছায়নি', 'কাজ করছে না', 'কাজ করেনি',
    'broken', 'bad', 'poor', 'damaged', 'defective', 'late', 'delay',
    'not working', 'failed', 'overpriced', 'expensive',
)
NEGATED_POSITIVE = re.compile(
    r'(?:ভালো|ভাল|দারুণ|চমৎকার|সুন্দর|excellent|good|great|nice)\s*(?:না|নয়|নেই|not)',
    re.I,
)
NEGATED_NEGATIVE = re.compile(
    r'(?:খারাপ|নষ্ট|broken|bad|poor)\s*(?:না|নয়|নেই|not)',
    re.I,
)

def split_clauses(text):
    """Split review text into short clauses so evidence is not an unrelated full sentence."""
    parts = re.split(
        r'\s*(?:[,،;；.!?।！？]|\bbut\b|\bhowever\b|\byet\b|কিন্তু|তবে|অথচ)\s*',
        text,
        flags=re.I,
    )
    return [part.strip() for part in parts if part and part.strip()]

def _aspect_match_pattern(aspect):
    terms = ASPECT_TERMS.get(aspect, (aspect.replace('_', ' '),))
    western = [re.escape(t) for t in terms if t.isascii()]
    bangla = [re.escape(t) for t in terms if not t.isascii()]
    alternatives = []
    if western:
        alternatives.append(r'(?<!\w)(?:' + '|'.join(western) + r')(?!\w)')
    alternatives.extend(bangla)
    if aspect == 'quality':
        alternatives.extend([r'গুণগত মান', r'মান ভালো', r'মান খারাপ', r'ভেঙে গেছে'])
    if aspect == 'price':
        alternatives.extend([r'দাম বেশি', r'দাম কম', r'অতিরিক্ত দাম', r'উচ্চমূল্য'])
    return re.compile('|'.join(alternatives), re.I) if alternatives else re.compile(re.escape(aspect), re.I)

def aspect_evidence(text, aspect):
    """Return only aspect-matching clauses, not an unrelated full sentence."""
    pattern = _aspect_match_pattern(aspect)
    clauses = split_clauses(text)
    matches = [clause for clause in clauses if pattern.search(clause)]
    if not matches:
        matches = [sentence for sentence in split_sentences(text) if pattern.search(sentence)]
    return ' ; '.join(matches[:2])[:220]

def evidence_polarity(evidence, aspect=''):
    """A lightweight lexical cue, explicitly separate from the trained model output."""
    if not evidence:
        return 'unclear'
    value = evidence.casefold()
    if NEGATED_POSITIVE.search(value):
        return 'negative'
    if NEGATED_NEGATIVE.search(value):
        return 'positive'
    if any(term in value for term in NEGATIVE_CUES):
        return 'negative'
    if aspect == 'price' and any(term in value for term in ('বেশি', 'অতিরিক্ত', 'উচ্চমূল্য')):
        return 'negative'
    if any(term in value for term in POSITIVE_CUES):
        return 'positive'
    if aspect == 'price' and any(term in value for term in ('কম', 'সাশ্রয়ী', 'সস্তা', 'affordable', 'cheap')):
        return 'positive'
    return 'unclear'

def advisory(engine, seller='', reviews=(), aspects=MAIN_ASPECTS):
    """Return model predictions plus independent, transparent evidence checks."""
    seller = clean_text(seller)
    reviews = [clean_text(review) for review in reviews]
    reviews = [review for review in reviews if normalized_key(review)]
    requested = [a for a in aspects if a in engine.aspects]

    seller_result = None
    if seller:
        prediction = engine.predict('seller', [seller])[0]
        index = int(np.argmax(prediction))
        model_label = LABELS['seller'][index]
        evidence = seller_evidence(seller)
        otp_request = any(item['signal'] == 'OTP/PIN চাওয়ার ইঙ্গিত' for item in evidence)
        model_smish = model_label == 'smish'
        risk = model_smish or otp_request
        if otp_request and model_label != 'smish':
            decision_note = (
                'মডেল শ্রেণি এবং নিরাপত্তা-নিয়মে অমিল আছে: মডেল '
                f'{model_label} বলেছে, কিন্তু মেসেজে OTP/PIN চাওয়ার সংকেত আছে। '
                'এটিকে সন্দেহজনক ধরে অফিসিয়াল প্ল্যাটফর্মে যাচাই করুন।'
            )
        elif model_smish:
            decision_note = 'মডেল smishing শ্রেণি দিয়েছে। অফিসিয়াল চ্যানেলে যাচাই করুন।'
        else:
            decision_note = 'নির্দিষ্ট OTP/PIN অনুরোধের নিয়মভিত্তিক সংকেত পাওয়া যায়নি। তবুও সতর্ক থাকুন।'
        seller_result = {
            'label': model_label,
            'model_label': model_label,
            'risk_signal': bool(risk),
            'rule_based_risk': bool(otp_request),
            'matched_evidence': evidence,
            'decision_note': decision_note,
        }

    review_results = []
    if reviews:
        sarcasm = engine.predict('sarcasm', reviews)
        opinions = engine.predict('aspect', reviews)
        for text, sarc, opinions_for_review in zip(reviews, sarcasm, opinions):
            sarc_label = LABELS['sarcasm'][int(np.argmax(sarc))]
            rows = []
            for aspect in requested:
                scores = opinions_for_review[engine.aspects.index(aspect)]
                model_label = LABELS['aspect'][int(np.argmax(scores))]
                evidence = aspect_evidence(text, aspect)
                cue = evidence_polarity(evidence, aspect)
                if cue in ('positive', 'negative') and cue != model_label:
                    consistency = 'conflict'
                elif cue in ('positive', 'negative'):
                    consistency = 'aligned'
                elif evidence:
                    consistency = 'unclear'
                else:
                    consistency = 'no_evidence'
                if evidence or model_label != 'zero':
                    rows.append({
                        'aspect': aspect,
                        'label': model_label,
                        'model_label': model_label,
                        'evidence_sentiment': cue,
                        'consistency': consistency,
                        'quoted_text': evidence,
                    })
            review_results.append({
                'sarcasm': sarc_label,
                'aspects': rows,
                'review_excerpt': text[:220],
            })

    conflicts = [
        row for item in review_results for row in item['aspects']
        if row['consistency'] == 'conflict'
    ]
    summary = []
    if seller_result:
        summary.append(
            'মেসেজে ঝুঁকির সংকেত মিলেছে। প্ল্যাটফর্মের অর্ডার ও পেমেন্ট চ্যানেলে যাচাই করুন।'
            if seller_result['risk_signal']
            else 'মেসেজ বিশ্লেষণে উচ্চ ঝুঁকির সংকেত ফ্ল্যাগ হয়নি।'
        )
    if any(item['sarcasm'] == 'sarcastic' for item in review_results):
        summary.append('মডেল কিছু রিভিউয়ে ব্যঙ্গের সম্ভাবনা শনাক্ত করেছে।')
    if conflicts:
        summary.append(
            f'{len(conflicts)}টি aspect-এ Model prediction এবং phrase-level evidence cue-এর অমিল আছে; '
            'সেগুলো ম্যানুয়ালি যাচাই করুন।'
        )
    if review_results and not conflicts:
        summary.append('Aspect prediction-এর পাশে আলাদা evidence cue দেখানো হয়েছে; প্রসঙ্গ মিলিয়ে দেখুন।')
    return {'summary': summary, 'seller': seller_result, 'reviews': review_results}

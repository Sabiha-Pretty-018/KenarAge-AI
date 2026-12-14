"""TF-IDF + SVM baseline and shared XLM-R with a sarcasm-conditioned aspect head."""
import json
import math
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from core import IGNORE, MODEL_ID, MODEL_REV, SEED, TASKS, write_json

TASK_INDEX = {task: i for i, task in enumerate(TASKS)}


class Baseline:
    """A word/character TF-IDF representation and one SVM per available output."""

    def __init__(self, aspects):
        self.aspects = list(aspects)
        self.estimators = {}

    def fit(self, train):
        for task in TASKS:
            frame = train[task]
            vectorizer = FeatureUnion([
                ('word', TfidfVectorizer(ngram_range=(1, 2), token_pattern=r'(?u)\S+',
                                         sublinear_tf=True, max_features=85000, dtype=np.float32)),
                ('char', TfidfVectorizer(analyzer='char', ngram_range=(2, 5),
                                         sublinear_tf=True, max_features=125000, dtype=np.float32)),
            ])
            features = vectorizer.fit_transform(frame.text)
            targets = self.aspects if task == 'aspect' else ['label']
            classifiers = []
            for target in targets:
                labels = frame[target].to_numpy(dtype=int)
                mask = labels != IGNORE
                distinct = np.unique(labels[mask])
                if len(distinct) == 0:
                    classifiers.append(None)
                    continue
                clf = LinearSVC(C=1, class_weight='balanced', dual='auto', max_iter=5000, random_state=SEED)
                if len(distinct) == 1:
                    clf = DummyClassifier(strategy='most_frequent')
                classifiers.append(clf.fit(features[mask], labels[mask]))
            self.estimators[task] = vectorizer, classifiers
        return self

    def predict(self, task, texts, aware=True):
        vectorizer, classifiers = self.estimators[task]
        labels = []
        for start in range(0, len(texts), 1024):
            features = vectorizer.transform(list(texts[start:start + 1024]))
            columns = [classifier.predict(features) if classifier is not None else np.ones(features.shape[0], dtype=int)
                       for classifier in classifiers]
            labels.append(np.stack(columns, axis=1).astype(int))
        predictions = np.concatenate(labels, axis=0)
        scores = np.eye(3, dtype=np.float32)[predictions]
        return scores if task == 'aspect' else scores[:, 0, :]

    def save(self, folder):
        path = Path(folder) / 'baseline.joblib'
        temp = path.with_suffix('.tmp')
        joblib.dump(self, temp, compress=3)
        temp.replace(path)


class UnifiedXLMR(nn.Module):
    def __init__(self, encoder, aspect_count):
        super().__init__()
        self.encoder = encoder
        dim = encoder.config.hidden_size
        self.aspect_count = aspect_count
        self.dropout = nn.Dropout(.12)
        self.seller = nn.Linear(dim, 3)
        self.sarcasm = nn.Linear(dim, 3)
        self.aspect = nn.Linear(dim, aspect_count * 3)
        self.sarcasm_effect = nn.Linear(3, aspect_count * 3, bias=False)
        nn.init.zeros_(self.sarcasm_effect.weight)

    def forward(self, batch):
        hidden = self.dropout(self.encoder(**batch).last_hidden_state[:, 0])
        scam = self.seller(hidden)
        sarcasm = self.sarcasm(hidden)
        plain = self.aspect(hidden)
        sarcasm_features = sarcasm.float().softmax(-1).detach() - (1 / 3)
        aware = plain + self.sarcasm_effect(sarcasm_features)
        return scam, sarcasm, plain.reshape(-1, self.aspect_count, 3), aware.reshape(-1, self.aspect_count, 3)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def initialize(aspects, unfreeze_layers, device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    encoder = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, use_safetensors=True, add_pooling_layer=False)
    model = UnifiedXLMR(encoder, len(aspects))
    encoder.requires_grad_(False)
    if unfreeze_layers:
        for layer in encoder.encoder.layer[-unfreeze_layers:]:
            layer.requires_grad_(True)
    return model.to(device), tokenizer


def rows_for(train, aspects):
    rows = []
    for task in TASKS:
        targets = aspects if task == 'aspect' else ['label']
        for record in train[task][['text', *targets]].itertuples(index=False, name=None):
            labels = [IGNORE] * (len(aspects) + 2)
            idx = TASK_INDEX[task]
            if task == 'aspect':
                labels[2:] = record[1:]
            else:
                labels[idx] = record[1]
            rows.append((record[0], labels))
    return rows


def class_weights(train, aspects, device):
    weights = []
    for task in TASKS:
        columns = aspects if task == 'aspect' else ['label']
        for col in columns:
            target = train[task][col].to_numpy(dtype=int)
            counts = np.bincount(target[target != IGNORE], minlength=3)
            reference = max(counts.sum() / 3, 1)
            weights.append(np.clip(np.sqrt(reference / np.maximum(counts, 1)), .35, 5))
    return torch.tensor(np.asarray(weights), dtype=torch.float32, device=device)


def supervision(logits, labels, weights):
    losses = nn.functional.cross_entropy(
        logits.reshape(-1, 3).float(), labels.reshape(-1), ignore_index=IGNORE, reduction='none'
    ).reshape(labels.shape)
    class_weight = weights[
        torch.arange(labels.shape[1], device=labels.device).expand_as(labels),
        labels.clamp_min(0)
    ]
    active = labels.ne(IGNORE)
    return (losses * class_weight * active).sum() / (class_weight * active).sum().clamp_min(1)


def combined_loss(outputs, targets, weights):
    seller, sarc, plain, aware = outputs
    seller_loss = supervision(seller[:, None, :], targets[:, :1], weights[:1])
    sarc_loss = supervision(sarc[:, None, :], targets[:, 1:2], weights[1:2])
    plain_loss = supervision(plain, targets[:, 2:], weights[2:])
    aware_loss = supervision(aware, targets[:, 2:], weights[2:])
    active = torch.stack([targets[:, :1].ne(IGNORE).any(), targets[:, 1:2].ne(IGNORE).any(),
                          targets[:, 2:].ne(IGNORE).any()]).sum().clamp_min(1)
    return (seller_loss + sarc_loss + .5 * (plain_loss + aware_loss)) / active


def trainable_state(model, compact=False):
    result = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            tensor = parameter.detach().cpu()
            result[name] = tensor.half() if compact and tensor.is_floating_point() else tensor.clone()
    return result


def restore_trainable(model, state):
    names = {name for name, param in model.named_parameters() if param.requires_grad}
    if set(state) != names:
        raise ValueError('Checkpoint parameter names differ from the training configuration.')
    model.load_state_dict(state, strict=False)


def atomic_torch_save(obj, path):
    tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


class TransformerEngine:
    def __init__(self, model, tokenizer, aspects, device, max_length, batch_size=16):
        self.model = model
        self.tokenizer = tokenizer
        self.aspects = list(aspects)
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size

    def encode(self, texts):
        return self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.max_length,
                              return_tensors='pt').to(self.device)

    @torch.inference_mode()
    def predict_variants(self, task, texts):
        self.model.eval()
        base, aware = [], []
        for start in range(0, len(texts), self.batch_size):
            outputs = self.model(self.encode(texts[start:start + self.batch_size]))
            left = outputs[TASK_INDEX[task]]
            right = outputs[3] if task == 'aspect' else left
            base.append(left.float().softmax(-1).cpu().numpy())
            if task == 'aspect':
                aware.append(right.float().softmax(-1).cpu().numpy())
        return np.concatenate(base), np.concatenate(aware) if aware else None

    def predict(self, task, texts, aware=True):
        plain, conditioned = self.predict_variants(task, texts)
        return conditioned if aware and conditioned is not None else plain

    def save(self, folder, layers):
        folder = Path(folder)
        weights = trainable_state(self.model, compact=True)
        atomic_torch_save(weights, folder / 'xlmr_delta.pt')
        write_json(folder / 'xlmr_config.json', {
            'aspects': self.aspects, 'unfreeze_layers': layers, 'max_length': self.max_length,
            'model_id': MODEL_ID, 'model_revision': MODEL_REV,
        })

    @classmethod
    def load(cls, folder, config, device='cpu'):
        if (config['model_id'], config['model_revision']) != (MODEL_ID, MODEL_REV):
            raise ValueError('XLM-R checkpoint version differs from this app version.')
        model, tokenizer = initialize(config['aspects'], config['unfreeze_layers'], device)
        state = torch.load(Path(folder) / 'xlmr_delta.pt', map_location='cpu', weights_only=True)
        restore_trainable(model, state)
        return cls(model, tokenizer, config['aspects'], device, config['max_length'])



def load_saved(folder, device='cpu'):
    folder = Path(folder)
    config = folder / 'xlmr_config.json'
    if config.is_file():
        if device == 'cpu':
            torch.set_num_threads(min(4, torch.get_num_threads()))
        engine = TransformerEngine.load(folder, json.loads(config.read_text(encoding='utf-8')), device)
        return engine, 'Shared XLM-R'
    if (folder / 'baseline.joblib').is_file():
        return joblib.load(folder / 'baseline.joblib'), 'TF-IDF + Linear SVM'
    raise FileNotFoundError('No trained model in this folder. Run the notebook or extract its trained app ZIP.')


def validation_score(engine, validation, aspects):
    'Task-balanced pooled 3-class Macro-F1 aligned with benchmark test aggregation.'
    scores = []
    for task in TASKS:
        frame = validation[task]
        target = frame[aspects if task == 'aspect' else ['label']].to_numpy(dtype=int)
        pred = engine.predict(task, frame.text.tolist()).argmax(-1).reshape(target.shape)

        if task == 'aspect':
            mask = target != IGNORE
            y_true = target[mask]
            y_pred = pred[mask]
        else:
            y_true = target.reshape(-1)
            y_pred = pred.reshape(-1)

        if len(y_true):
            scores.append(float(f1_score(
                y_true,
                y_pred,
                labels=[0, 1, 2],
                average='macro',
                zero_division=0
            )))

    return float(np.mean(scores)) if scores else 0.0


def train_xlmr(engine, train, validation, epochs, batch_size, learning_rate, state_file, run_key,
               initial_state=None, grad_accum=2):
    model = engine.model
    device = torch.device(engine.device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=learning_rate, weight_decay=.01, foreach=False)
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp and amp_dtype == torch.float16)
    weights = class_weights(train, engine.aspects, device)
    rows = rows_for(train, engine.aspects)
    state_file = Path(state_file)
    best_state, history, first_epoch, best_score = None, [], 0, -1.
    patience = 2
    stale_epochs = 0
    if state_file.is_file():
        resume = torch.load(state_file, map_location='cpu', weights_only=True)
        if resume['run_key'] != run_key:
            raise ValueError(f'Settings or split changed. Use a new RUN_NAME to start a new experiment: {state_file}')
        restore_trainable(model, resume['last'])
        optimizer.load_state_dict(resume['optimizer'])
        scaler.load_state_dict(resume['scaler'])
        best_state, history, best_score = resume['best'], resume['history'], resume['best_score']
        stale_epochs = int(resume.get('stale_epochs', 0))
        first_epoch = len(history)
        if stale_epochs >= patience:
            first_epoch = epochs
        print(f'Resuming after {len(history)} completed epoch(s).')
        del resume
    elif initial_state is not None:
        restore_trainable(model, initial_state)

    def collate(examples):
        texts, targets = zip(*examples)
        return engine.encode(texts), torch.tensor(targets, dtype=torch.long, device=device)

    for epoch in range(first_epoch, epochs):
        seed_everything(SEED + epoch)
        generator = torch.Generator().manual_seed(SEED + epoch)
        loader = DataLoader(rows, shuffle=True, batch_size=batch_size, collate_fn=collate, generator=generator)
        updates = math.ceil(len(loader) / grad_accum)
        model.train()
        batch_losses = []
        optimizer.zero_grad(set_to_none=True)
        for i, (features, target) in enumerate(loader):
            update = epoch * updates + i // grad_accum
            total = epochs * updates
            warmup = max(1, int(total * .08))
            multiplier = (update + 1) / warmup if update < warmup else max(.1, (total - update) / max(1, total - warmup))
            optimizer.param_groups[0]['lr'] = learning_rate * multiplier
            batch_group_size = min(grad_accum, len(loader) - (i // grad_accum) * grad_accum)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = combined_loss(model(features), target, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss. Try a smaller learning rate.')
            scaler.scale(loss / batch_group_size).backward()
            if (i + 1) % grad_accum == 0 or i + 1 == len(loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            batch_losses.append(float(loss.detach()))
            if (i + 1) % 200 == 0 or i + 1 == len(loader):
                print(f'Epoch {epoch + 1}/{epochs}, batch {i + 1}/{len(loader)}, '
                      f'loss={np.mean(batch_losses[-200:]):.4f}', flush=True)
        score = validation_score(engine, validation, engine.aspects)
        record = {'epoch': epoch + 1, 'train_loss': float(np.mean(batch_losses)), 'validation_score': score}
        history.append(record)
        print(record, flush=True)
        if score > best_score:
            best_score = score
            best_state = trainable_state(model)
            stale_epochs = 0
        else:
            stale_epochs += 1
        atomic_torch_save({
            'run_key': run_key, 'last': trainable_state(model), 'best': best_state,
            'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(), 'history': history,
            'best_score': best_score, 'stale_epochs': stale_epochs,
        }, state_file)
        if stale_epochs >= patience:
            print(f'Early stopping after {patience} validation epoch(s) without improvement.', flush=True)
            break
    if best_state is None:
        raise ValueError('Training needs at least one completed epoch.')
    restore_trainable(model, best_state)
    return history, best_state


def split_frames(frames, split):
    return {task: frame.loc[frame.split.eq(split)].reset_index(drop=True) for task, frame in frames.items()}


def replay_frames(public, shopping_train, max_public_per_task):
    return {
        task: pd.concat([
            public[task].sample(n=min(max_public_per_task, len(public[task])), random_state=SEED),
            *[shopping_train[task]] * 3,
        ], ignore_index=True)
        for task in TASKS
    }

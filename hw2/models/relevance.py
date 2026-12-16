"""Разметка пар и обучение фильтра релевантности."""

import re
from collections import defaultdict

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import precision_recall_curve

from .config import REL_ANCHORS, REL_CANDIDATES, REL_NEGATIVE, REL_POSITIVE, SEED, STOP_WORDS


def build_relevance_pairs(catalog, seed=SEED):
    """Разметить пары по Jaccard, разделив публикации на train/validation/test."""
    title_tokens = {
        item_id: set(re.findall(r'[а-яёa-z0-9]{3,}', title.lower())) - STOP_WORDS
        for item_id, title in catalog[['item', 'title']].itertuples(index=False, name=None)
    }
    text_ids = sorted(item_id for item_id, tokens in title_tokens.items() if len(tokens) >= 3)
    rng = np.random.default_rng(seed)
    text_ids = rng.permutation(text_ids)
    rel_parts = dict(zip(['train', 'validation', 'test'],
                        np.split(text_ids, [int(len(text_ids) * 0.7), int(len(text_ids) * 0.85)])))

    rel_rows = []
    for split, part_ids in rel_parts.items():
        word_items = defaultdict(set)
        for item_id in part_ids:
            for word in sorted(title_tokens[item_id]):
                word_items[word].add(item_id)
        anchors = rng.choice(part_ids, size=min(REL_ANCHORS[split], len(part_ids)), replace=False)
        for anchor in anchors:
            words = sorted(title_tokens[anchor], key=lambda word: (len(word_items[word]), word))[:3]
            lexical_pool = sorted(set().union(*(word_items[word] for word in words)) - {anchor})
            lexical = rng.choice(lexical_pool, size=min(REL_CANDIDATES, len(lexical_pool)), replace=False)
            random_items = rng.choice(part_ids, size=min(REL_CANDIDATES + 1, len(part_ids)), replace=False)
            random_items = [item_id for item_id in random_items if item_id != anchor][:REL_CANDIDATES]
            for candidate in sorted(set(lexical) | set(random_items)):
                left, right = sorted([anchor, candidate])
                a, b = title_tokens[left], title_tokens[right]
                similarity = len(a & b) / len(a | b)
                label = 1 if similarity >= REL_POSITIVE else 0 if similarity <= REL_NEGATIVE else None
                rel_rows.append((left, right, split, similarity, label))

    relevance_pairs_all = pd.DataFrame(
        rel_rows, columns=['anchor', 'item', 'split', 'title_jaccard', 'relevant'],
    ).drop_duplicates(['anchor', 'item']).reset_index(drop=True)
    relevance_pairs = relevance_pairs_all.dropna(subset=['relevant']).copy()
    relevance_pairs['relevant'] = relevance_pairs['relevant'].astype(int)
    return relevance_pairs_all, relevance_pairs


def train_relevance_model(relevance_pairs, feature_builder, seed=SEED):
    """Обучить классификатор и выбрать порог по F1 на валидации."""
    rel_features = feature_builder.pair_features(relevance_pairs)
    rel_labels = relevance_pairs['relevant'].to_numpy()
    rel_masks = {name: relevance_pairs['split'].eq(name).to_numpy()
                 for name in ['train', 'validation', 'test']}
    relevance_model = CatBoostClassifier(
        iterations=500, depth=4, learning_rate=0.05, l2_leaf_reg=5,
        loss_function='Logloss', auto_class_weights='Balanced',
        random_seed=seed, thread_count=1, allow_writing_files=False, verbose=False,
    )
    relevance_model.fit(rel_features.loc[rel_masks['train']], rel_labels[rel_masks['train']])
    rel_scores = relevance_model.predict_proba(rel_features)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        rel_labels[rel_masks['validation']], rel_scores[rel_masks['validation']],
    )
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
        out=np.zeros_like(thresholds), where=(precision[:-1] + recall[:-1]) > 0,
    )
    relevance_threshold = float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])
    return relevance_model, relevance_threshold, rel_scores

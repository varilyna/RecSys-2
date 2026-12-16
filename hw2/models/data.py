"""Воспроизводимые разбиения и выбор пользовательских опор."""

import numpy as np
import pandas as pd

from .config import ANCHORS_PER_USER, ATTR_FRACTION, HISTORY_FRACTION, SEED


def split_ratings(
    df_train, history_fraction=HISTORY_FRACTION, attr_fraction=ATTR_FRACTION,
    seed=SEED,
):
    """Разбить оценки отдельно для каждого пользователя и класса."""
    rng = np.random.default_rng(seed)
    split_indices = {'history': [], 'attr_train': [], 'validation': []}
    for _, group in df_train.sort_values(['user', 'item']).groupby(['user', 'rating']):
        indices = rng.permutation(group.index.to_numpy())
        history_end = int(len(indices) * history_fraction)
        attr_end = history_end + int(len(indices) * attr_fraction)
        split_indices['history'].extend(indices[:history_end])
        split_indices['attr_train'].extend(indices[history_end:attr_end])
        split_indices['validation'].extend(indices[attr_end:])

    df_history = df_train.loc[split_indices['history']].sort_values(['user', 'item']).reset_index(drop=True)
    df_attr_train = df_train.loc[split_indices['attr_train']].sort_values(['user', 'item']).reset_index(drop=True)
    df_validation = df_train.loc[split_indices['validation']].sort_values(['user', 'item']).reset_index(drop=True)

    return df_history, df_attr_train, df_validation


def select_user_anchors(history_available, anchors_per_user=ANCHORS_PER_USER, seed=SEED):
    """Выбрать положительные опоры без возвращения."""
    rng = np.random.default_rng(seed)
    anchor_rows = []
    for user_id, group in history_available[history_available['rating'].eq(1)].groupby('user'):
        positive = group['item'].sort_values().to_numpy()
        anchors = rng.choice(positive, size=min(anchors_per_user, len(positive)), replace=False)
        anchor_rows.extend((user_id, item_id) for item_id in sorted(anchors))
    user_anchors = pd.DataFrame(anchor_rows, columns=['user', 'anchor'])
    return user_anchors

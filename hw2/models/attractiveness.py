"""Подготовка групп и обучение модели аттрактивности PairLogit."""

import numpy as np
from catboost import CatBoostRanker, Pool

from .config import SEED, TOP_K
from .metrics import group_ndcg


def filter_attractiveness_groups(examples, i2i_filtered, require_both_classes=True):
    """Оставить группы с обоими классами или хотя бы одним позитивом."""
    filtered = examples.merge(
        i2i_filtered[['anchor', 'item', 'relevance_score']],
        on=['anchor', 'item'], how='inner',
    )
    stats = filtered.groupby('group_id')['target'].agg(['size', 'sum', 'nunique'])
    keep = stats['nunique'].eq(2) if require_both_classes else stats['sum'].gt(0)
    groups = filtered[filtered['group_id'].isin(stats.index[keep])]
    groups = groups.sort_values(['group_id', 'item']).reset_index(drop=True)
    return groups, stats


def train_attractiveness_model(
    attr_train_groups, attr_validation_groups, feature_builder,
    top_k=TOP_K, seed=SEED,
):
    """Выбрать глубину и число деревьев по групповому NDCG валидации."""
    attr_validation_groups = attr_validation_groups.copy()
    attr_train_features = feature_builder.attractiveness_features(attr_train_groups)
    attr_validation_features = feature_builder.attractiveness_features(attr_validation_groups)
    attr_train_pool = Pool(
        attr_train_features, label=attr_train_groups['target'],
        group_id=attr_train_groups['group_id'],
    )
    attr_validation_pool = Pool(
        attr_validation_features, label=attr_validation_groups['target'],
        group_id=attr_validation_groups['group_id'],
    )

    best_attr_ndcg = -np.inf
    for depth in [2, 4]:
        model = CatBoostRanker(
            iterations=300, depth=depth, learning_rate=0.05, l2_leaf_reg=5,
            loss_function='PairLogit', random_seed=seed, thread_count=1,
            allow_writing_files=False, verbose=False,
        )
        model.fit(attr_train_pool)
        for iterations in [50, 150, 300]:
            attr_validation_groups['attractiveness_score'] = model.predict(
                attr_validation_pool, ntree_end=iterations,
            )
            value = group_ndcg(attr_validation_groups, 'attractiveness_score', top_k=top_k).mean()
            if value > best_attr_ndcg:
                best_attr_ndcg = value
                attractiveness_model = model.copy()
                attractiveness_model.shrink(ntree_end=iterations)
                best_attr_depth = depth

    return attractiveness_model, best_attr_depth

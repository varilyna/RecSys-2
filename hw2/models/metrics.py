"""Метрики релевантности, кандидатогенерации и ранжирования."""

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from .config import M, TOP_K


def relevance_pair_metrics(rel_labels, rel_masks, rel_scores, relevance_threshold):
    """Посчитать Precision, Recall и F1 на отложенных парах."""
    pair_metric_rows = []
    for name in ['validation', 'test']:
        y = rel_labels[rel_masks[name]]
        scores = rel_scores[rel_masks[name]]
        predicted = scores >= relevance_threshold
        pair_metric_rows.append({
            'Часть пар': name, 'Пар': len(y), 'Связанных': int(y.sum()),
            'Precision': precision_score(y, predicted, zero_division=0),
            'Recall': recall_score(y, predicted, zero_division=0),
            'F1': f1_score(y, predicted, zero_division=0),
        })
    pair_metrics = pd.DataFrame(pair_metric_rows)
    return pair_metrics


def related_pair_share(labelled_i2i_test, relevance_threshold):
    """Посчитать долю связанных пар до и после фильтра."""
    share_rows = []
    for stage, part in [
        ('До фильтра', labelled_i2i_test),
        ('После фильтра', labelled_i2i_test[labelled_i2i_test['relevance_score'].ge(relevance_threshold)]),
    ]:
        share_rows.append({
            'Этап': stage, 'Пар': len(part),
            'Связанных пар': int(part['relevant'].sum()),
            'Доля связанных': part['relevant'].mean(),
        })
    relevance_share = pd.DataFrame(share_rows)
    return relevance_share


def candidate_metrics(
    i2i_candidates, i2i_filtered, evaluation_anchor_ids, anchors_by_user,
    evaluation_users, known_validation, validation_targets, m=M,
):
    """Оценить длины списков и Recall@M на общей когорте."""
    candidate_metrics_rows = []

    for stage, lists in [('До фильтра', i2i_candidates), ('После фильтра', i2i_filtered)]:
        user_lists = lists[lists['anchor'].isin(evaluation_anchor_ids)]
        by_anchor = defaultdict(list)
        for anchor, item_id, score in user_lists.itertuples(index=False, name=None):
            by_anchor[anchor].append((item_id, score))
        lengths = user_lists.groupby('anchor').size().reindex(evaluation_anchor_ids, fill_value=0)
        user_metric_rows = []
        for user_id in evaluation_users:
            candidates = {}
            for anchor in anchors_by_user[user_id]:
                for item_id, score in by_anchor[anchor]:
                    if item_id not in known_validation[user_id]:
                        candidates[item_id] = max(candidates.get(item_id, -np.inf), score)
            ordered = sorted(candidates, key=lambda item_id: (-candidates[item_id], item_id))[:m]
            targets = validation_targets[user_id]
            hits = len(set(ordered) & targets)
            user_metric_rows.append({
                'length': len(ordered), 'recall': hits / len(targets),
            })
        per_user = pd.DataFrame(user_metric_rows)
        candidate_metrics_rows.append({
            'Этап': stage, 'Средняя длина i2i': lengths.mean(),
            'Пустых списков опор': int(lengths.eq(0).sum()),
            f'Средняя длина выдачи@{m}': per_user['length'].mean(),
            'Пустых выдач': int(per_user['length'].eq(0).sum()),
            f'Recall@{m}': per_user['recall'].mean(),
        })

    candidate_metrics = pd.DataFrame(candidate_metrics_rows)
    return candidate_metrics


def group_ndcg(frame, score_column, top_k=TOP_K):
    """Вычислить NDCG@K по полным группам с положительной целью."""
    discounts = 1 / np.log2(np.arange(top_k) + 2)
    values = {}
    for group_id, group in frame.groupby('group_id', sort=True):
        ordered = group.sort_values([score_column, 'item'], ascending=[False, True])
        labels = ordered['target'].to_numpy()[:top_k]
        dcg = np.dot(labels, discounts[:len(labels)])
        positive_count = int(group['target'].sum())
        idcg = discounts[:min(top_k, positive_count)].sum()
        values[group_id] = dcg / idcg
    return pd.Series(values, name=f'NDCG@{top_k}')


def evaluate_recommendations(recommendations, evaluation_users, test_targets, top_k=TOP_K):
    """Усреднить NDCG@K, Recall@K и длины выдач по пользователям."""
    final_discounts = 1 / np.log2(np.arange(top_k) + 2)
    final_metric_rows = []
    for name, user_lists in recommendations.items():
        rows = []
        for user_id in evaluation_users:
            ordered = user_lists[user_id]
            targets = test_targets[user_id]
            hits = np.array([item_id in targets for item_id in ordered], dtype=int)
            dcg = np.dot(hits, final_discounts[:len(ordered)])
            idcg = final_discounts[:min(top_k, len(targets))].sum()
            rows.append((user_id, dcg / idcg, hits.sum() / len(targets), len(ordered)))
        per_user = pd.DataFrame(rows, columns=['user', f'NDCG@{top_k}', f'Recall@{top_k}', 'length'])
        final_metric_rows.append({
            'Вариант': name,
            f'NDCG@{top_k}': per_user[f'NDCG@{top_k}'].mean(),
            f'Recall@{top_k}': per_user[f'Recall@{top_k}'].mean(),
            f'Средняя длина top-{top_k}': per_user['length'].mean(),
            'Пустых выдач': int(per_user['length'].eq(0).sum()),
        })
    final_metrics = pd.DataFrame(final_metric_rows)
    return final_metrics

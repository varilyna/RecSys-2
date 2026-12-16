"""Популярность и финальное ранжирование по двум моделям."""

from .config import TOP_K


def build_popularity_order(catalog, df_history):
    """Упорядочить каталог по числу положительных оценок истории."""
    popularity_order = catalog[['item']].copy()
    popularity_order['positive_count'] = popularity_order['item'].map(
        df_history[df_history['rating'].eq(1)].groupby('item').size(),
    ).fillna(0)
    popularity_order = popularity_order.sort_values(
        ['positive_count', 'item'], ascending=[False, True],
    )['item'].tolist()

    return popularity_order


def score_attractiveness_lists(i2i_filtered, anchor_ids, attractiveness_model, feature_builder):
    """Оценить полные i2i-списки моделью аттрактивности."""
    final_pairs = i2i_filtered[
        i2i_filtered['anchor'].isin(anchor_ids)
    ].copy()
    final_pairs['attractiveness_score'] = attractiveness_model.predict(
        feature_builder.attractiveness_features(final_pairs),
    )
    final_by_anchor = {
        anchor: list(part[['item', 'relevance_score', 'attractiveness_score']]
                     .itertuples(index=False, name=None))
        for anchor, part in final_pairs.groupby('anchor')
    }

    return final_by_anchor


def rank_recommendations(
    evaluation_users, known_test, test_anchors, popularity_order, final_by_anchor,
    top_k=TOP_K,
):
    """Исключить известное, чередовать опоры и удалить повторы до top-K."""
    recommendations = {name: {} for name in ['Популярность', 'По релевантности', 'По аттрактивности']}
    for user_id in evaluation_users:
        seen = known_test[user_id]
        popular = []
        for item_id in popularity_order:
            if item_id not in seen:
                popular.append(item_id)
            if len(popular) == top_k:
                break
        recommendations['Популярность'][user_id] = popular

        available = {
            anchor: [row for row in final_by_anchor.get(anchor, []) if row[0] not in seen]
            for anchor in test_anchors[user_id]
        }
        for name, score_index in [('По релевантности', 1), ('По аттрактивности', 2)]:
            merged = []
            for anchor, rows in available.items():
                ordered = sorted(rows, key=lambda row: (-row[score_index], row[0]))
                merged.extend((rank, anchor, row[0]) for rank, row in enumerate(ordered))
            merged.sort()
            unique_items = list(dict.fromkeys(item_id for rank, anchor, item_id in merged))
            recommendations[name][user_id] = unique_items[:top_k]

    return recommendations

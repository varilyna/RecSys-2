"""Поиск HNSW-кандидатов, оценка и фильтрация i2i-списков."""

import faiss
import numpy as np
import pandas as pd

from .config import HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH, HNSW_LINKS, K_PER_SOURCE, SEED


def build_i2i_lists(
    retrieval_anchor_ids, feature_builder, relevance_model, relevance_threshold,
    k_per_source=K_PER_SOURCE, hnsw_links=HNSW_LINKS,
    ef_construction=HNSW_EF_CONSTRUCTION, ef_search=HNSW_EF_SEARCH, seed=SEED,
):
    """Объединить два источника и отфильтровать пары по релевантности."""
    retrieval_anchor_indices = np.array([feature_builder.item_index[item_id] for item_id in retrieval_anchor_ids])

    faiss.omp_set_num_threads(1)
    source_pairs = []
    for vectors in [feature_builder.lexical_vectors, feature_builder.behavior_vectors]:
        indexed = np.flatnonzero(np.linalg.norm(vectors, axis=1) > 0)
        query_indices = retrieval_anchor_indices[
            np.linalg.norm(vectors[retrieval_anchor_indices], axis=1) > 0
        ]
        index = faiss.IndexHNSWFlat(vectors.shape[1], hnsw_links, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = ef_construction
        index.hnsw.efSearch = ef_search
        index.hnsw.rng = faiss.RandomGenerator(seed)
        index.add(np.ascontiguousarray(vectors[indexed], dtype=np.float32))
        similarities, neighbors = index.search(
            np.ascontiguousarray(vectors[query_indices], dtype=np.float32), k_per_source + 1,
        )
        source = pd.DataFrame({
            'anchor_index': np.repeat(query_indices, k_per_source + 1),
            'item_index': indexed[neighbors.ravel()],
            'similarity': similarities.ravel(),
        })
        source = source[source['anchor_index'].ne(source['item_index'])]
        source = (source.sort_values(['anchor_index', 'similarity', 'item_index'],
                                    ascending=[True, False, True])
                  .groupby('anchor_index', sort=False).head(k_per_source))
        source_pairs.append(source[['anchor_index', 'item_index']])

    i2i_indices = pd.concat(source_pairs, ignore_index=True).drop_duplicates()
    i2i_candidates = pd.DataFrame({
        'anchor': feature_builder.item_ids[i2i_indices['anchor_index'].to_numpy()],
        'item': feature_builder.item_ids[i2i_indices['item_index'].to_numpy()],
    }).reset_index(drop=True)
    i2i_candidates['relevance_score'] = 0.0
    for start in range(0, len(i2i_candidates), 8192):
        part = i2i_candidates.iloc[start:start + 8192]
        scores = relevance_model.predict_proba(feature_builder.pair_features(part))[:, 1]
        i2i_candidates.loc[part.index, 'relevance_score'] = scores

    i2i_candidates = i2i_candidates.sort_values(
        ['anchor', 'relevance_score', 'item'], ascending=[True, False, True],
    ).reset_index(drop=True)
    i2i_filtered = i2i_candidates[
        i2i_candidates['relevance_score'].ge(relevance_threshold)
    ].copy()
    return i2i_candidates, i2i_filtered

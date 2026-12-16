"""Расчёт исходных признаков релевантности и аттрактивности."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .config import BEHAVIOR_DIM, LEXICAL_DIM, SEED, STOP_WORDS


class FeatureBuilder:
    """Общие представления и признаки пар для обеих моделей."""

    def __init__(
        self, catalog, df_history, lexical_dim=LEXICAL_DIM,
        behavior_dim=BEHAVIOR_DIM, seed=SEED,
    ):
        """Построить представления только по каталогу и df_history."""
        catalog_ids = set(catalog['item'])
        item_ids = catalog['item'].to_numpy()
        item_index = {item_id: i for i, item_id in enumerate(item_ids)}
        history_user_ids = sorted(df_history['user'].unique())
        history_user_index = {user_id: i for i, user_id in enumerate(history_user_ids)}
        positive_history = df_history[
            df_history['rating'].eq(1) & df_history['item'].isin(catalog_ids)
        ]
        item_user = csr_matrix((
            np.ones(len(positive_history), dtype=np.float32),
            (positive_history['item'].map(item_index),
             positive_history['user'].map(history_user_index)),
        ), shape=(len(item_ids), len(history_user_ids)))

        tfidf_model = TfidfVectorizer(
            min_df=2, max_features=50_000, ngram_range=(1, 2),
            stop_words=sorted(STOP_WORDS), sublinear_tf=True, dtype=np.float32,
        )
        title_tfidf = tfidf_model.fit_transform(catalog['title']).tocsr()
        lexical_svd = TruncatedSVD(n_components=lexical_dim, random_state=seed)
        behavior_svd = TruncatedSVD(n_components=behavior_dim, random_state=seed)
        with threadpool_limits(limits=1):
            lexical_vectors = normalize(lexical_svd.fit_transform(title_tfidf))
            behavior_vectors = normalize(behavior_svd.fit_transform(normalize(item_user)))

        positive_counts = np.asarray(item_user.sum(axis=1)).ravel()
        observation_counts = (df_history.groupby('item').size()
                              .reindex(item_ids, fill_value=0).to_numpy())
        positive_rates = positive_counts / np.maximum(observation_counts, 1)
        title_lengths = catalog['title'].str.findall(r'\w+').str.len().to_numpy()
        self.item_ids = item_ids
        self.item_index = item_index
        self.item_user = item_user
        self.tfidf_model = tfidf_model
        self.title_tfidf = title_tfidf
        self.lexical_svd = lexical_svd
        self.behavior_svd = behavior_svd
        self.lexical_vectors = lexical_vectors
        self.behavior_vectors = behavior_vectors
        self.positive_counts = positive_counts
        self.observation_counts = observation_counts
        self.positive_rates = positive_rates
        self.title_lengths = title_lengths

    def pair_features(self, pairs):
        """Вычислить 13 симметричных признаков в исходном порядке столбцов."""
        feature_chunks = []
        for start in range(0, len(pairs), 4096):
            part = pairs.iloc[start:start + 4096]
            a = part['anchor'].map(self.item_index).to_numpy()
            b = part['item'].map(self.item_index).to_numpy()
            shared = np.asarray(self.item_user[a].multiply(self.item_user[b]).sum(axis=1)).ravel()
            audience_cosine = shared / np.sqrt(np.maximum(self.positive_counts[a] * self.positive_counts[b], 1))
            audience_similarity = audience_cosine * shared / (shared + 10)
            audience_similarity[shared < 2] = 0
            feature_chunks.append(pd.DataFrame({
                'tfidf_cosine': np.asarray(self.title_tfidf[a].multiply(self.title_tfidf[b]).sum(axis=1)).ravel(),
                'lexical_cosine': np.einsum('ij,ij->i', self.lexical_vectors[a], self.lexical_vectors[b]),
                'behavior_cosine': np.einsum('ij,ij->i', self.behavior_vectors[a], self.behavior_vectors[b]),
                'audience_similarity': audience_similarity,
                'log_shared_users': np.log1p(shared),
                'min_log_positive': np.log1p(np.minimum(self.positive_counts[a], self.positive_counts[b])),
                'max_log_positive': np.log1p(np.maximum(self.positive_counts[a], self.positive_counts[b])),
                'min_log_observations': np.log1p(np.minimum(self.observation_counts[a], self.observation_counts[b])),
                'max_log_observations': np.log1p(np.maximum(self.observation_counts[a], self.observation_counts[b])),
                'min_positive_rate': np.minimum(self.positive_rates[a], self.positive_rates[b]),
                'max_positive_rate': np.maximum(self.positive_rates[a], self.positive_rates[b]),
                'min_title_words': np.minimum(self.title_lengths[a], self.title_lengths[b]),
                'max_title_words': np.maximum(self.title_lengths[a], self.title_lengths[b]),
            }))
        return pd.concat(feature_chunks, ignore_index=True).astype('float32')

    def attractiveness_features(self, pairs):
        """Добавить шесть направленных признаков опоры и кандидата."""
        features = self.pair_features(pairs)
        a = pairs['anchor'].map(self.item_index).to_numpy()
        b = pairs['item'].map(self.item_index).to_numpy()
        features['anchor_log_positive'] = np.log1p(self.positive_counts[a])
        features['candidate_log_positive'] = np.log1p(self.positive_counts[b])
        features['anchor_log_observations'] = np.log1p(self.observation_counts[a])
        features['candidate_log_observations'] = np.log1p(self.observation_counts[b])
        features['anchor_positive_rate'] = self.positive_rates[a]
        features['candidate_positive_rate'] = self.positive_rates[b]
        return features.astype('float32')

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

class CollaborativeRecommender:
    """CF baseado em fatoração de matriz via TruncatedSVD (sklearn).
    Compatível com Python 3.13 sem dependências Cython.
    """
    def __init__(self, n_components=50, random_state=42):
        self.n_components = n_components
        self.random_state = random_state
        self.user_index = {}
        self.item_index = {}
        self.index_user = {}
        self.index_item = {}
        self.user_factors = None
        self.item_factors = None
        self._fitted = False

    def predict_score(self, user_id, course_id, default=0.0):
        """Prediz o score CF para um par (user, item).
        Se user/item não existem no modelo, retorna default."""
        if not self._fitted:
            return default
        if user_id not in self.user_index or course_id not in self.item_index:
            return default
        uidx = self.user_index[user_id]
        iidx = self.item_index[course_id]
        uvec = self.user_factors[uidx]
        ivec = self.item_factors[iidx]
        return float(np.dot(uvec, ivec))

    def _build_mappings(self, df):
        users = sorted(df['user_id'].unique().tolist())
        items = sorted(df['course_id'].unique().tolist())
        self.user_index = {u: i for i, u in enumerate(users)}
        self.item_index = {it: i for i, it in enumerate(items)}
        self.index_user = {i: u for u, i in self.user_index.items()}
        self.index_item = {i: it for it, i in self.item_index.items()}


    def _build_matrix(self, df):
        rows, cols, data = [], [], []
        for _, row in df.iterrows():
            rows.append(self.user_index[row['user_id']])
            cols.append(self.item_index[row['course_id']])
            data.append(float(row['score']))
        return csr_matrix((data, (rows, cols)),
                          shape=(len(self.user_index), len(self.item_index)))

    def fit(self, df_interactions: pd.DataFrame):
        if df_interactions is None or df_interactions.empty:
            self._fitted = False
            return
        self._build_mappings(df_interactions)
        R = self._build_matrix(df_interactions)
        k = min(self.n_components, min(R.shape)-1) if min(R.shape) > 1 else 1
        svd = TruncatedSVD(n_components=k, random_state=self.random_state)
        U = svd.fit_transform(R)         # (n_users x k)
        Vt = svd.components_             # (k x n_items)
        S = svd.singular_values_         # (k,)
        sroot = np.sqrt(S)
        self.user_factors = U * sroot[np.newaxis, :]
        self.item_factors = (Vt.T) * sroot[np.newaxis, :]
        self._fitted = True

    def recommend_for_user(self, user_id: str, candidate_items: list, topk=5):
        if not self._fitted or user_id not in self.user_index:
            return pd.DataFrame({"course_id": candidate_items,
                                 "score_cf": [0.0]*len(candidate_items)})
        uidx = self.user_index[user_id]
        uvec = self.user_factors[uidx]
        scores = []
        for cid in candidate_items:
            if cid in self.item_index:
                iidx = self.item_index[cid]
                score = float(np.dot(uvec, self.item_factors[iidx]))
            else:
                score = 0.0
            scores.append((cid, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        top = scores[:topk]
        return pd.DataFrame({"course_id": [t[0] for t in top],
                             "score_cf": [t[1] for t in top]})
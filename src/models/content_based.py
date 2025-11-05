import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ..preprocessing import build_course_corpus, build_user_profile_text

class ContentBasedRecommender:
    def __init__(self, max_features=5000, ngram_range=(1,2)):
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
        self.course_vectors = None
        self.course_ids = None

    def fit(self, df_courses):
        corpus = build_course_corpus(df_courses)
        self.course_vectors = self.vectorizer.fit_transform(corpus)
        self.course_ids = df_courses["course_id"].tolist()

    def recommend(self, df_courses, goal, skills, level, topk=5):
        user_text = build_user_profile_text(goal, skills, level)
        user_vec = self.vectorizer.transform([user_text])
        sims = cosine_similarity(user_vec, self.course_vectors).ravel()
        idx = np.argsort(-sims)[:topk]
        recs = df_courses.iloc[idx].copy()
        recs["score_cbf"] = sims[idx]
        return recs

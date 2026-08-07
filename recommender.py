import os
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if os.path.exists(os.path.join(BASE_DIR, 'api', 'ml_models')):
    MODEL_DIR = os.path.join(BASE_DIR, 'api', 'ml_models')
elif os.path.exists(os.path.join(BASE_DIR, 'ml_models')):
    MODEL_DIR = os.path.join(BASE_DIR, 'ml_models')
else:
    MODEL_DIR = BASE_DIR

class RecommenderEngine:
    def __init__(self):
        self.is_loaded = False
        self.product_ids = []
        self.product_to_idx = {}
        self.kmeans_map = {}       # Fast lookup: product_id -> cluster_id
        self.kmeans_groups = {}    # Fast lookup: cluster_id -> list of product_ids
        self.agg_map = {}          # Fast lookup: product_id -> cluster_id
        self.agg_groups = {}       # Fast lookup: cluster_id -> list of product_ids
        self.item_sparse = None
        self.product_ratings_dict = {}

    def _load_pickle(self, filename, default):
        filepath = os.path.join(MODEL_DIR, filename)
        if os.path.exists(filepath):
            try:
                with open(filepath, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"Error loading {filename}: {e}")
        return default

    def load_all(self):
        if self.is_loaded:
            return

        print(f"Loading ML models from: {MODEL_DIR}")
        self.product_ids = [str(p) for p in self._load_pickle('product_ids.pkl', [])]

        raw_p2idx = self._load_pickle('product_to_idx.pkl', {})
        self.product_to_idx = {str(k): v for k, v in raw_p2idx.items()}

        # 1. Fast Load KMeans Cluster Mappings
        kmeans_df = self._load_pickle('kmeans_clusters.pkl', None)
        if kmeans_df is not None and isinstance(kmeans_df, pd.DataFrame):
            kmeans_df["product_id"] = kmeans_df["product_id"].astype(str)
            self.kmeans_map = dict(zip(kmeans_df["product_id"], kmeans_df["cluster"]))
            for pid, cid in self.kmeans_map.items():
                self.kmeans_groups.setdefault(cid, []).append(pid)

        # 2. Fast Load Agglomerative Cluster Mappings
        agg_df = self._load_pickle('agglomerative_clusters.pkl', None)
        if agg_df is not None and isinstance(agg_df, pd.DataFrame):
            agg_df["product_id"] = agg_df["product_id"].astype(str)
            self.agg_map = dict(zip(agg_df["product_id"], agg_df["cluster"]))
            for pid, cid in self.agg_map.items():
                self.agg_groups.setdefault(cid, []).append(pid)

        self.item_sparse = self._load_pickle('item_sparse.pkl', None)

        # 3. Cached Ratings Dict (Instant Load after initial build)
        ratings_pkl_path = os.path.join(MODEL_DIR, 'product_ratings_dict.pkl')
        if os.path.exists(ratings_pkl_path):
            print("Loading cached ratings dictionary...")
            self.product_ratings_dict = self._load_pickle('product_ratings_dict.pkl', {})
        else:
            ratings_path = os.path.join(MODEL_DIR, 'ratings.csv')
            if os.path.exists(ratings_path):
                try:
                    print("Processing ratings.csv (one-time caching)...")
                    ratings_sum = {}
                    ratings_count = {}
                    for chunk in pd.read_csv(
                        ratings_path,
                        header=None,
                        names=["UserID", "ProductID", "Rating", "Timestamp"],
                        usecols=["ProductID", "Rating"],
                        dtype={"ProductID": str, "Rating": float},
                        chunksize=500000
                    ):
                        grouped = chunk.groupby("ProductID")["Rating"].agg(['sum', 'count'])
                        for pid, row in grouped.iterrows():
                            ratings_sum[pid] = ratings_sum.get(pid, 0.0) + row['sum']
                            ratings_count[pid] = ratings_count.get(pid, 0) + row['count']

                    self.product_ratings_dict = {
                        str(pid): round(ratings_sum[pid] / ratings_count[pid], 2)
                        for pid in ratings_sum
                    }
                    # Save cached pickle file for instant startup next time
                    with open(ratings_pkl_path, 'wb') as f:
                        pickle.dump(self.product_ratings_dict, f)
                    print("Ratings cached successfully to product_ratings_dict.pkl!")
                except Exception as e:
                    print(f"Warning: Could not process ratings.csv ({e}). Defaulting ratings to N/A.")

        self.is_loaded = True
        print("Recommender engine initialized successfully!")

    def get_product_ids(self):
        self.load_all()
        return self.product_ids

    def get_rating_for_product(self, product_id):
        self.load_all()
        return self.product_ratings_dict.get(str(product_id), "N/A")

    def recommend(self, product_id, model_choice="KMeans", top_n=10):
        self.load_all()
        product_id_str = str(product_id)
        if model_choice == "KMeans":
            return self._recommend_kmeans(product_id_str, top_n)
        elif model_choice == "Agglomerative":
            return self._recommend_agglomerative(product_id_str, top_n)
        else:
            return self._recommend_item_item(product_id_str, top_n)

    def _recommend_kmeans(self, product_id, top_n=10):
        if product_id not in self.kmeans_map:
            return [], "N/A"
        cluster_id = self.kmeans_map[product_id]
        candidates = self.kmeans_groups.get(cluster_id, [])
        recs = [pid for pid in candidates if pid != product_id][:top_n]
        results = [{"product_id": pid, "rating": self.get_rating_for_product(pid)} for pid in recs]
        return results, int(cluster_id)

    def _recommend_agglomerative(self, product_id, top_n=10):
        if product_id not in self.agg_map:
            return [], "N/A"
        cluster_id = self.agg_map[product_id]
        candidates = self.agg_groups.get(cluster_id, [])
        recs = [pid for pid in candidates if pid != product_id][:top_n]
        results = [{"product_id": pid, "rating": self.get_rating_for_product(pid)} for pid in recs]
        return results, int(cluster_id)

    def _recommend_item_item(self, product_id, top_n=10):
        if self.item_sparse is None or product_id not in self.product_to_idx:
            return [], "N/A"
        idx = self.product_to_idx[product_id]
        target_vector = self.item_sparse[idx]
        similarities = cosine_similarity(target_vector, self.item_sparse).flatten()
        top_indices = np.argsort(similarities)[::-1][1:top_n+1]
        recs = [self.product_ids[i] for i in top_indices]
        results = [{"product_id": str(pid), "rating": self.get_rating_for_product(pid)} for pid in recs]
        return results, "N/A"

engine = RecommenderEngine()
# Eager load on module import to eliminate front-end initial cold-start delay
engine.load_all()
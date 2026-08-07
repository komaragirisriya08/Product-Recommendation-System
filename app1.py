import streamlit as st
import pandas as pd
import numpy as np
import pickle

from sklearn.metrics.pairwise import cosine_similarity


ratings = pd.read_csv(
    "ratings.csv",
    header=None,
    names=[
        "UserID",
        "ProductID",
        "Rating",
        "Timestamp"
    ]
)

user_ids = sorted(
    ratings["UserID"].unique()
)

st.set_page_config(
    page_title="Product Recommendation System",
    layout="wide"
)

@st.cache_resource
def load_models():

    with open(
        "models/product_ids.pkl",
        "rb"
    ) as f:
        product_ids = pickle.load(f)

    with open(
        "models/kmeans_clusters.pkl",
        "rb"
    ) as f:
        kmeans_clusters = pickle.load(f)

    with open(
        "models/agglomerative_clusters.pkl",
        "rb"
    ) as f:
        agg_clusters = pickle.load(f)

    with open(
        "models/item_sparse.pkl",
        "rb"
    ) as f:
        item_sparse = pickle.load(f)

    with open(
        "models/product_to_idx.pkl",
        "rb"
    ) as f:
        product_to_idx = pickle.load(f)

    return (
        product_ids,
        kmeans_clusters,
        agg_clusters,
        item_sparse,
        product_to_idx
    )

(
    product_ids,
    kmeans_clusters,
    agg_clusters,
    item_sparse,
    product_to_idx
) = load_models()

def get_rating_for_product(product_id):

    product_id = str(product_id)

    rating_data = ratings[
        ratings["ProductID"].astype(str) == product_id
    ]["Rating"]

    if len(rating_data) > 0:
        return round(rating_data.mean(), 2)

    return "N/A"
# ==========================
# KMEANS
# ==========================

def recommend_kmeans(product_id, top_n=10):

    if product_id not in set(kmeans_clusters["product_id"]):
        return pd.DataFrame()

    cluster_id = kmeans_clusters[
        kmeans_clusters["product_id"] == product_id
    ]["cluster"].values[0]

    recs = kmeans_clusters[
        kmeans_clusters["cluster"] == cluster_id
    ][["product_id", "cluster"]]

    recs = recs[
        recs["product_id"] != product_id
    ]

    return recs.head(top_n)



def recommend_agglomerative(product_id, top_n=10):

    if product_id not in set(agg_clusters["product_id"]):
        return pd.DataFrame()

    cluster_id = agg_clusters[
        agg_clusters["product_id"] == product_id
    ]["cluster"].values[0]

    recs = agg_clusters[
        agg_clusters["cluster"] == cluster_id
    ][["product_id", "cluster"]]

    recs = recs[
        recs["product_id"] != product_id
    ]

    return recs.head(top_n)


def recommend_item_item(
    product_id,
    top_n=10
):

    if product_id not in product_to_idx:
        return []

    idx = product_to_idx[
        product_id
    ]

    target_vector = item_sparse[idx]

    similarities = cosine_similarity(
        target_vector,
        item_sparse
    ).flatten()

    top_indices = np.argsort(
        similarities
    )[::-1][1:top_n+1]

    recs = [
        product_ids[i]
        for i in top_indices
    ]

    return recs


st.title(
    "Product Recommendation System"
)

selected_product = st.selectbox(
    "Select Product ID",
    product_ids
)

model_choice = st.selectbox(
    "Select Model",
    [
        "KMeans",
        "Agglomerative",
        "Item-Item CF"
    ]
)

if st.button(
    "Get Recommendations"
):

    if model_choice == "KMeans":

        recommendations = recommend_kmeans(
            selected_product
        )

        cluster_id = kmeans_clusters[
            kmeans_clusters["product_id"] == selected_product
        ]["cluster"].values[0]

        st.metric(
            "Selected Product Cluster",
            cluster_id
        )

    elif model_choice == "Agglomerative":

        recommendations = recommend_agglomerative(
            selected_product
        )

        cluster_id = agg_clusters[
            agg_clusters["product_id"] == selected_product
        ]["cluster"].values[0]

        st.metric(
            "Selected Product Cluster",
            cluster_id
        )

    else:

        recommendations = recommend_item_item(
            selected_product
        )

    st.subheader(
        "Recommended Products"
    )

    if len(recommendations) == 0:

        st.warning(
            "No recommendations found."
        )

    else:

        if model_choice in ["KMeans", "Agglomerative"]:

            result_df = recommendations.rename(
            columns={
                "product_id": "Recommended Product ID",
                "cluster": "Cluster"
            }
        )
            result_df["Rating"] = result_df[
                "Recommended Product ID"
            ].apply(get_rating_for_product)

        else:

            result_df = pd.DataFrame({
                
                "Recommended Product ID": recommendations
            })
            result_df["Rating"] = result_df[
                "Recommended Product ID"
            ].apply(get_rating_for_product)

        st.dataframe(
            result_df,
            use_container_width=True
        )
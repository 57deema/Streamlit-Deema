import streamlit as st
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load embeddings
embeddings = np.load("embeddings.npy")

# Load documents
with open("documents.txt", "r", encoding="utf-8") as f:
    documents = f.readlines()

def retrieve_top_k(query_embedding, embeddings, k=5):
    similarities = cosine_similarity(
        query_embedding.reshape(1, -1), embeddings
    )[0]

    top_k_indices = similarities.argsort()[-k:][::-1]
    return [(documents[i], similarities[i]) for i in top_k_indices]

def get_query_embedding(query):
    np.random.seed(abs(hash(query)) % (10**8))
    return np.random.rand(embeddings.shape[1])

# UI
st.title("Information Retrieval using Document Embeddings")

query = st.text_input("Enter your query:")
k = st.slider("Select Top-K Results", 1, 10, 5)

if st.button("Search"):
    if query.strip() == "":
        st.warning("Please enter a query.")
    else:
        query_embedding = get_query_embedding(query)
        results = retrieve_top_k(query_embedding, embeddings, k)

        st.write(f"### Top {k} Relevant Documents:")
        for doc, score in results:
            st.write(f"- **{doc.strip()}**")
            st.write(f"Similarity Score: {score:.4f}")
            st.write("---")

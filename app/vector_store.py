import faiss
import numpy as np

index = None
stored_chunks = []

def create_vector_store(embeddings, chunks):
    global index
    global stored_chunks

    dimension = len(embeddings[0])

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings).astype('float32'))

    stored_chunks = chunks

def search(query_embedding, k=3):
    distances, indices = index.search(
        np.array([query_embedding]).astype('float32'),
        k
    )

    results = [stored_chunks[i] for i in indices[0]]

    return results
from openai import OpenAI
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

# Open AI Embedding Generator
class EmbeddingGeneratorProd:
    def __init__(self, api_key, model, dimension):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.dimension = dimension

    def generate(self, texts: List[str]) -> List[List[float]]:
        response = self.client.embeddings.create(input=texts, model=self.model, dimensions=self.dimension)
        return [data.embedding for data in response.data]

# Local Embedding Generator   
class EmbeddingGeneratorLocal:
    def __init__(self, model, dimension):
        self.model = SentenceTransformer(model) 
        self.target_dim = dimension
        self.native_dim = self.model.get_sentence_embedding_dimension()

    def generate(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        if self.native_dim < self.target_dim:
            padding = np.zeros((len(texts), self.target_dim - self.native_dim))
            embeddings = np.hstack([embeddings, padding])
        
        return embeddings.tolist()

import numpy as np
from sentence_transformers import SentenceTransformer


# Default embedding model
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(
    model_name: str = DEFAULT_MODEL_NAME
) -> SentenceTransformer:
    """
    Load a Sentence Transformer embedding model.

    The model is downloaded automatically the first time
    it is used, then cached locally.
    """

    model = SentenceTransformer(model_name)

    return model


def generate_embeddings(
    texts: list[str],
    model: SentenceTransformer
) -> np.ndarray:
    """
    Convert a list of text passages into numerical vectors.

    Args:
        texts: List of text strings.
        model: Loaded Sentence Transformer model.

    Returns:
        NumPy array containing normalized embeddings.
    """

    if not isinstance(texts, list):
        raise TypeError("texts must be a list of strings.")

    if not all(isinstance(text, str) for text in texts):
        raise TypeError("Every item in texts must be a string.")

    if not texts:
        return np.empty(
            (0, model.get_sentence_embedding_dimension()),
            dtype=np.float32
        )

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embeddings.astype(np.float32)

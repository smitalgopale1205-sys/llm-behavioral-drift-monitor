
"""
analyzer.py
-----------
Measures behavioral stability and behavioral drift
for the LLM Behavioral Stability & Drift Monitor.
"""

import re
import numpy as np
import streamlit as st

from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


# Sentence Transformer model used for semantic comparison.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Initial project-defined threshold.
# This is an experimental setting, not an industry standard.
DEFAULT_DRIFT_THRESHOLD = 20.0


@st.cache_resource
def load_embedding_model():
    """Load the embedding model once and reuse it."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def count_words(text: str) -> int:
    """Count words in a response."""
    return len(text.split())


def count_sentences(text: str) -> int:
    """Estimate the number of sentences."""
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return len(sentences) if sentences else 1


def compute_embeddings(model, texts: list) -> np.ndarray:
    """Convert response texts into numerical embeddings."""
    return model.encode(texts)


def average_pairwise_similarity(embeddings: np.ndarray) -> float:
    """
    Calculate average similarity between every unique pair
    of responses in one experiment.
    """
    if len(embeddings) < 2:
        return 1.0

    similarity_matrix = cosine_similarity(embeddings)

    upper_triangle = similarity_matrix[
        np.triu_indices(len(embeddings), k=1)
    ]

    return float(np.mean(upper_triangle))


def consistency_score_from_similarity(avg_similarity: float) -> float:
    """Convert average cosine similarity into a percentage."""
    return round(float(np.clip(avg_similarity, 0, 1)) * 100, 2)


def analyze_experiment(responses: list) -> dict:
    """
    Analyze responses collected during one experiment.

    Calculates:
    - Word count
    - Sentence count
    - Semantic consistency
    - Average response time
    """

    if len(responses) < 2:
        raise ValueError("At least two responses are required.")

    texts = [r["response_text"] for r in responses]

    for response in responses:
        response["word_count"] = count_words(response["response_text"])
        response["sentence_count"] = count_sentences(
            response["response_text"]
        )

    model = load_embedding_model()
    embeddings = compute_embeddings(model, texts)

    avg_similarity = average_pairwise_similarity(embeddings)
    consistency_score = consistency_score_from_similarity(
        avg_similarity
    )

    return {
        "responses": responses,
        "consistency_score": consistency_score,
        "avg_word_count": round(
            float(np.mean([r["word_count"] for r in responses])), 2
        ),
        "avg_sentence_count": round(
            float(np.mean([r["sentence_count"] for r in responses])), 2
        ),
        "avg_response_time": round(
            float(np.mean([r["response_time"] for r in responses])), 2
        ),
    }


def _average_metric(responses: list, metric: str) -> float:
    """Calculate an average metric, using text-derived counts if needed."""

    values = []

    for response in responses:
        if metric in response and response[metric] is not None:
            values.append(float(response[metric]))
        elif metric == "word_count":
            values.append(float(count_words(response["response_text"])))
        elif metric == "sentence_count":
            values.append(float(count_sentences(response["response_text"])))
        elif metric == "response_time":
            values.append(0.0)

    return float(np.mean(values)) if values else 0.0


def _percentage_change(baseline: float, current: float) -> float:
    """Calculate relative change without dividing by zero."""
    if baseline == 0:
        return 0.0 if current == 0 else 100.0

    return round(
        abs(current - baseline) / abs(baseline) * 100, 2
    )


def analyze_drift(
    baseline_responses: list,
    current_responses: list,
    threshold: float = DEFAULT_DRIFT_THRESHOLD,
) -> dict:
    """
    Compare responses from two different experiments.

    Semantic drift is calculated by comparing every baseline
    response with every current response using cosine similarity.

    A higher drift score means greater semantic difference.
    """

    if not baseline_responses or not current_responses:
        raise ValueError(
            "Both experiments must contain at least one response."
        )

    if threshold < 0 or threshold > 100:
        raise ValueError("Threshold must be between 0 and 100.")

    baseline_texts = [
        r["response_text"] for r in baseline_responses
    ]
    current_texts = [
        r["response_text"] for r in current_responses
    ]

    model = load_embedding_model()

    baseline_embeddings = compute_embeddings(
        model, baseline_texts
    )
    current_embeddings = compute_embeddings(
        model, current_texts
    )

    # Compare every baseline response against every current response.
    cross_similarity = cosine_similarity(
        baseline_embeddings,
        current_embeddings
    )

    mean_similarity = float(np.mean(cross_similarity))

    # Convert semantic similarity into a drift percentage.
    drift_score = round(
        float(np.clip(1 - mean_similarity, 0, 1)) * 100,
        2
    )

    # Supporting structural and performance indicators.
    baseline_words = _average_metric(
        baseline_responses, "word_count"
    )
    current_words = _average_metric(
        current_responses, "word_count"
    )

    baseline_sentences = _average_metric(
        baseline_responses, "sentence_count"
    )
    current_sentences = _average_metric(
        current_responses, "sentence_count"
    )

    baseline_time = _average_metric(
        baseline_responses, "response_time"
    )
    current_time = _average_metric(
        current_responses, "response_time"
    )

    verdict = (
        "Possible Behavioral Drift"
        if drift_score > threshold
        else "Stable"
    )

    return {
        "mean_semantic_similarity": round(mean_similarity, 4),
        "drift_score": drift_score,
        "threshold": float(threshold),
        "verdict": verdict,

        "baseline_avg_word_count": round(baseline_words, 2),
        "current_avg_word_count": round(current_words, 2),
        "word_count_change_percent": _percentage_change(
            baseline_words, current_words
        ),

        "baseline_avg_sentence_count": round(
            baseline_sentences, 2
        ),
        "current_avg_sentence_count": round(
            current_sentences, 2
        ),
        "sentence_count_change_percent": _percentage_change(
            baseline_sentences, current_sentences
        ),

        "baseline_avg_response_time": round(baseline_time, 2),
        "current_avg_response_time": round(current_time, 2),
        "response_time_change_percent": _percentage_change(
            baseline_time, current_time
        ),

        "baseline_response_count": len(baseline_responses),
        "current_response_count": len(current_responses),
    }

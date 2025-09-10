# src/rag/chains.py
"""
Router chain: decides whether to use analytic tools (e.g., churn segmentation, topic trends)
or to answer via RAG + LLM, depending on the query.
"""

from src.rag.query import make_answerer
from src.rag.tools import top_segments_by_churn, trend_topic_among_high_risk


def get_router(dataset: str):
    """
    Build a dataset-specific router for business questions.
    """

    # Dataset-specific answerer (RAG + LLM)
    answerer = make_answerer(dataset)

    def router(query: str):
        """
        Route query to either analytics tools or RAG.
        """
        q = query.lower()

        # Rule-based routing (extendable)
        if "segment" in q or "group" in q:
            return top_segments_by_churn(dataset)
        elif "trend" in q or "topic" in q:
            return trend_topic_among_high_risk(dataset)
        else:
            return answerer(query)

    return router


if __name__ == "__main__":
    # Quick test
    dataset = "sample"
    router = get_router(dataset)
    print(router("Show me customer segments with highest churn risk"))
    print(router("What are common churn reasons in tickets?"))

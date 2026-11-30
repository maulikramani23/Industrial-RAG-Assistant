
"""
Evaluation questions for Industrial RAG Assistant.

These questions will help evaluate retrieval relevance,
answer completeness and evidence grounding.
"""

EVALUATION_QUESTIONS = [
    {
        "id": 1,
        "question": (
            "How can I assign a PROFINET IO device "
            "to an S7-1200 CPU?"
        ),
        "expected_pages": [862],
        "topic": "PROFINET IO device assignment"
    },
    {
        "id": 2,
        "question": (
            "How can I create a PROFINET network "
            "connection between two devices?"
        ),
        "expected_pages": [857, 862],
        "topic": "PROFINET network connection"
    },
    {
        "id": 3,
        "question": (
            "How do I configure a PROFINET S7 connection "
            "using a GET or PUT instruction?"
        ),
        "expected_pages": [929],
        "topic": "PROFINET S7 communication"
    },
    {
        "id": 4,
        "question": (
            "How can two PLCs communicate with each other "
            "over a network?"
        ),
        "expected_pages": [857],
        "topic": "PLC-to-PLC communication"
    },
    {
        "id": 5,
        "question": (
            "How can I configure a PROFIBUS S7 connection?"
        ),
        "expected_pages": [931],
        "topic": "PROFIBUS S7 communication"
    }
]


if __name__ == "__main__":

    print("INDUSTRIAL RAG EVALUATION DATASET")
    print("---------------------------------")

    for item in EVALUATION_QUESTIONS:

        print(f"\nQuestion {item['id']}")
        print("Topic:", item["topic"])
        print("Question:", item["question"])
        print("Expected pages:", item["expected_pages"])

    print(
        f"\nTotal evaluation questions: "
        f"{len(EVALUATION_QUESTIONS)}"
    )

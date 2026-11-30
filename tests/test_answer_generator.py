
from src.generation.answer_generator import generate_answer


# Sample retrieved document
retrieved_documents = [
    {
        "text": (
            "The S7-1200 CPU supports PROFINET communication. "
            "The CPU can communicate with PROFINET IO devices "
            "through its PROFINET interface."
        ),
        "metadata": {
            "source": "s71200_system_manual_en-US_en-US.pdf",
            "page": 756,
            "chunk_index": 1
        },
        "distance": 0.15
    }
]


question = (
    "How does an S7-1200 PLC communicate "
    "with PROFINET IO devices?"
)


print("\nANSWER GENERATION TEST")
print("----------------------")

print("\nQuestion:")
print(question)


answer = generate_answer(
    question=question,
    retrieved_documents=retrieved_documents
)


print("\nGenerated Answer:")
print("-----------------")
print(answer)


assert isinstance(answer, str)
assert len(answer) > 0

print("\nAnswer generation test passed!")

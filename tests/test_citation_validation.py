
from src.generation.answer_generator import (
    validate_and_format_citations
)


documents = [
    {
        "text": "PROFINET connection instructions.",
        "metadata": {
            "source": "siemens_manual.pdf",
            "page": 862,
            "chunk_index": 1
        }
    },
    {
        "text": "S7 connection instructions.",
        "metadata": {
            "source": "machine_manual.pdf",
            "page": 45,
            "chunk_index": 2
        }
    }
]


# TEST 1: Valid citation
claims = [
    {
        "text": "Assign the PROFINET IO device to the CPU.",
        "source_ids": ["S1"]
    }
]

result = validate_and_format_citations(claims, documents)

print("\nTEST 1: VALID CITATION")
print(result)

assert "siemens_manual.pdf" in result
assert "PDF page 862" in result


# TEST 2: Invalid citation
claims = [
    {
        "text": "Configure the connection.",
        "source_ids": ["S5"]
    }
]

result = validate_and_format_citations(claims, documents)

print("\nTEST 2: INVALID CITATION")
print(result)

assert "Evidence not verified" in result


# TEST 3: Multiple valid citations
claims = [
    {
        "text": "Follow the documented procedure.",
        "source_ids": ["S1", "S2"]
    }
]

result = validate_and_format_citations(claims, documents)

print("\nTEST 3: MULTIPLE CITATIONS")
print(result)

assert "siemens_manual.pdf" in result
assert "machine_manual.pdf" in result


# TEST 4: Missing citations
claims = [
    {
        "text": "The PLC supports this configuration.",
        "source_ids": []
    }
]

result = validate_and_format_citations(claims, documents)

print("\nTEST 4: MISSING CITATION")
print(result)

assert "Evidence not verified" in result


# TEST 5: Empty claims
result = validate_and_format_citations([], documents)

print("\nTEST 5: EMPTY CLAIMS")
print(result)

assert "not provide enough verifiable evidence" in result


print("\nAll structured citation tests passed!")

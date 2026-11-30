
from unittest.mock import patch

from src.generation.answer_generator import (
    verify_and_format_claims
)


retrieved_documents = [
    {
        "text": (
            "Select the S7-1200 CPU from the list "
            "of IO controllers and click OK."
        ),
        "metadata": {
            "source": "siemens_manual.pdf",
            "page": 862
        }
    },
    {
        "text": (
            "To create a PROFINET connection, drag "
            "a line between the PROFINET boxes."
        ),
        "metadata": {
            "source": "siemens_manual.pdf",
            "page": 857
        }
    }
]


claims = [
    {
        "text": "Select the S7-1200 CPU and click OK.",
        "source_ids": ["S1"]
    },
    {
        "text": "Restart the PLC after configuration.",
        "source_ids": ["S1"]
    },
    {
        "text": "Create a PROFINET connection by dragging a line.",
        "source_ids": ["S2"]
    },
    {
        "text": "Configure the connection.",
        "source_ids": ["S5"]
    }
]


# Mock the semantic verifier so this test is repeatable
def mock_verify_claim(claim, evidence, model_name):

    if "Select the S7-1200 CPU" in claim:
        return {
            "verdict": "SUPPORTED",
            "reason": "The passage directly supports this instruction."
        }

    if "Restart the PLC" in claim:
        return {
            "verdict": "INSUFFICIENT",
            "reason": "The passage does not mention restarting."
        }

    if "Create a PROFINET connection" in claim:
        return {
            "verdict": "SUPPORTED",
            "reason": "The passage describes creating the connection."
        }

    return {
        "verdict": "INSUFFICIENT",
        "reason": "No supporting evidence was found."
    }


print("\nCLAIM VERIFICATION TEST")
print("-----------------------")


with patch(
    "src.generation.answer_generator.verify_claim",
    side_effect=mock_verify_claim
):

    result = verify_and_format_claims(
        claims=claims,
        retrieved_documents=retrieved_documents
    )


print(result)


# Check expected outcomes
assert "PDF page 862" in result
assert "PDF page 857" in result
assert "Evidence not verified: Restart the PLC" in result
assert "Evidence not verified: Configure the connection." in result

print("\nAll claim verification tests passed!")

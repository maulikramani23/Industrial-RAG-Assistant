
import json

import ollama


DEFAULT_MODEL = "qwen2.5:3b"


def verify_claim(
    claim: str,
    evidence: str,
    model_name: str = DEFAULT_MODEL
) -> dict:
    """
    Check whether a passage supports a technical claim.

    Returns one of:
    SUPPORTED, CONTRADICTED, or INSUFFICIENT.
    """

    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("Claim must be a non-empty string.")

    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("Evidence must be a non-empty string.")

    system_prompt = """
You are a strict evidence verification assistant.

Your task is to determine whether the supplied evidence
supports the supplied technical claim.

Use ONLY the supplied evidence.

Return exactly one of these verdicts:

SUPPORTED:
The evidence directly supports the claim.

CONTRADICTED:
The evidence explicitly conflicts with the claim.

INSUFFICIENT:
The evidence does not provide enough information
to establish or contradict the claim.

Rules:
1. Do not use outside knowledge.
2. Do not assume missing technical details.
3. Similar terminology alone is not sufficient.
4. A partially supported claim must be INSUFFICIENT
   if an important part is not established.
5. Return valid JSON only.

Required JSON format:

{
    "verdict": "SUPPORTED",
    "reason": "Brief explanation based on the evidence."
}
"""

    user_prompt = f"""
CLAIM:
{claim}

EVIDENCE:
{evidence}

Evaluate the claim and return the JSON verdict.
"""

    response = ollama.chat(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        options={
            "temperature": 0.0
        },
        format="json"
    )

    raw_response = response.message.content.strip()

    try:
        result = json.loads(raw_response)
    except json.JSONDecodeError:
        raise ValueError(
            "The verification model returned invalid JSON."
        )

    if not isinstance(result, dict):
        raise ValueError("Unexpected verification response.")

    verdict = result.get("verdict")
    reason = result.get("reason")

    allowed_verdicts = {
        "SUPPORTED",
        "CONTRADICTED",
        "INSUFFICIENT"
    }

    if verdict not in allowed_verdicts:
        raise ValueError(
            f"Invalid verification verdict: {verdict}"
        )

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "The verification model did not provide a reason."
        )

    return {
        "verdict": verdict,
        "reason": reason.strip()
    }


import json

import ollama

from src.generation.evidence_verifier import verify_claim


# Default local LLM configuration
DEFAULT_MODEL = "qwen2.5:3b"


def build_source_map(
    retrieved_documents: list[dict]
) -> dict:
    """
    Create a mapping between source IDs and retrieved documents.

    Example:
        S1 -> first retrieved document
        S2 -> second retrieved document
    """

    source_map = {}

    for index, document in enumerate(
        retrieved_documents,
        start=1
    ):

        if not isinstance(document, dict):
            continue

        metadata = document.get("metadata")

        if not isinstance(metadata, dict):
            continue

        source = metadata.get("source")
        page = metadata.get("page")
        text = document.get("text")

        if not isinstance(source, str) or not source.strip():
            continue

        if not isinstance(page, int) or isinstance(page, bool):
            continue

        if not isinstance(text, str) or not text.strip():
            continue

        source_map[f"S{index}"] = document

    return source_map


def validate_and_format_citations(
    claims: list[dict],
    retrieved_documents: list[dict]
) -> str:
    """
    Validate citation IDs and format PDF references.

    This function checks citation existence only.
    It does not perform semantic evidence verification.
    """

    if not isinstance(claims, list):
        raise TypeError("Claims must be a list.")

    if not isinstance(retrieved_documents, list):
        raise TypeError(
            "Retrieved documents must be a list."
        )

    source_map = build_source_map(retrieved_documents)

    formatted_claims = []

    for claim in claims:

        if not isinstance(claim, dict):
            continue

        claim_text = claim.get("text")

        if not isinstance(claim_text, str):
            continue

        claim_text = claim_text.strip()

        if not claim_text:
            continue

        source_ids = claim.get("source_ids", [])

        if not isinstance(source_ids, list):

            formatted_claims.append(
                f"Evidence not verified: {claim_text}"
            )

            continue

        valid_references = []
        invalid_ids = []

        for source_id in source_ids:

            if not isinstance(source_id, str):
                continue

            if source_id in source_map:

                document = source_map[source_id]
                metadata = document["metadata"]

                reference = (
                    f"[{metadata['source']}, "
                    f"PDF page {metadata['page']}]"
                )

                if reference not in valid_references:
                    valid_references.append(reference)

            elif source_id not in invalid_ids:

                invalid_ids.append(source_id)

        if not valid_references:

            formatted_claims.append(
                f"Evidence not verified: {claim_text}"
            )

            if invalid_ids:
                formatted_claims.append(
                    "Unverified source IDs: "
                    + ", ".join(invalid_ids)
                )

            continue

        formatted_claims.append(
            f"{claim_text} {' '.join(valid_references)}"
        )

        if invalid_ids:

            formatted_claims.append(
                "Warning: Invalid source IDs were ignored: "
                + ", ".join(invalid_ids)
            )

    if not formatted_claims:

        return (
            "The retrieved documents did not provide "
            "enough verifiable evidence to answer this question."
        )

    return "\n\n".join(formatted_claims)


def verify_and_format_claims(
    claims: list[dict],
    retrieved_documents: list[dict],
    model_name: str = DEFAULT_MODEL
) -> str:
    """
    Validate source IDs and semantically verify each claim.

    Only passages classified as SUPPORTED are used
    as verified citations.

    If verification fails, the claim is not presented
    as a verified answer.
    """

    if not isinstance(claims, list):
        raise TypeError("Claims must be a list.")

    if not isinstance(retrieved_documents, list):
        raise TypeError(
            "Retrieved documents must be a list."
        )

    source_map = build_source_map(retrieved_documents)

    formatted_claims = []

    for claim in claims:

        if not isinstance(claim, dict):
            continue

        claim_text = claim.get("text")

        if not isinstance(claim_text, str):
            continue

        claim_text = claim_text.strip()

        if not claim_text:
            continue

        source_ids = claim.get("source_ids", [])

        if not isinstance(source_ids, list):

            formatted_claims.append(
                f"Evidence not verified: {claim_text}"
            )

            continue

        supported_references = []
        verification_notes = []

        processed_ids = set()

        for source_id in source_ids:

            if not isinstance(source_id, str):
                continue

            if source_id in processed_ids:
                continue

            processed_ids.add(source_id)

            document = source_map.get(source_id)

            if document is None:

                verification_notes.append(
                    f"{source_id}: Invalid source ID."
                )

                continue

            metadata = document["metadata"]

            # Verify the claim against its cited passage
            try:

                result = verify_claim(
                    claim=claim_text,
                    evidence=document["text"],
                    model_name=model_name
                )

            except Exception as error:

                verification_notes.append(
                    f"{source_id}: Verification failed: "
                    f"{type(error).__name__}."
                )

                continue

            verdict = result["verdict"]
            reason = result["reason"]

            if verdict == "SUPPORTED":

                reference = (
                    f"[{metadata['source']}, "
                    f"PDF page {metadata['page']}]"
                )

                if reference not in supported_references:
                    supported_references.append(reference)

            else:

                verification_notes.append(
                    f"{source_id}: {verdict} - {reason}"
                )

        # Only retain claims supported by at least one passage
        if supported_references:

            formatted_claims.append(
                f"{claim_text} "
                f"{' '.join(supported_references)}"
            )

            if verification_notes:

                formatted_claims.append(
                    "Additional evidence warnings: "
                    + " | ".join(verification_notes)
                )

        else:

            formatted_claims.append(
                f"Evidence not verified: {claim_text}"
            )

            if verification_notes:

                formatted_claims.append(
                    "Verification details: "
                    + " | ".join(verification_notes)
                )

            else:

                formatted_claims.append(
                    "No valid supporting source was provided."
                )

    if not formatted_claims:

        return (
            "The retrieved documents did not provide "
            "enough verifiable evidence to answer this question."
        )

    return "\n\n".join(formatted_claims)


def generate_answer(
    question: str,
    retrieved_documents: list[dict],
    model_name: str = DEFAULT_MODEL
) -> str:
    """
    Generate a structured answer using Ollama.

    Generated claims are checked for valid source IDs
    and semantically verified against their cited passages.
    """

    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(retrieved_documents, list):
        raise TypeError(
            "Retrieved documents must be a list."
        )

    if not retrieved_documents:
        return (
            "I could not find relevant information "
            "in the available technical documents."
        )

    # Step 1: Build document context
    context_parts = []

    for index, document in enumerate(
        retrieved_documents,
        start=1
    ):

        if not isinstance(document, dict):
            continue

        metadata = document.get("metadata")
        text = document.get("text")

        if not isinstance(metadata, dict):
            continue

        if not isinstance(text, str) or not text.strip():
            continue

        source_id = f"S{index}"

        context_parts.append(
            f"""
Source ID: {source_id}
Document: {metadata.get("source")}
Actual PDF page: {metadata.get("page")}

Content:
{text}
"""
        )

    if not context_parts:
        return (
            "The retrieved documents do not contain "
            "valid text passages for answering this question."
        )

    context = "\n\n".join(context_parts)

    # Step 2: Define improved JSON output instructions
    system_prompt = """
You are an industrial technical documentation assistant
specialized in PLCs, industrial automation and machine manuals.

Your task is to answer the user's technical question using
ONLY the retrieved technical document passages.

STRICT EVIDENCE RULES:

1. Use only information explicitly stated in the retrieved passages.
2. Never use outside knowledge, assumptions or general knowledge.
3. Every claim must be supported by at least one cited source ID.
4. Use only source IDs that actually appear in the retrieved context.
5. Assign source IDs to the specific claims they support.
6. Do not invent technical settings, parameters, menu options,
   configuration steps or troubleshooting procedures.
7. If the documents do not provide enough information,
   clearly indicate what is missing.
8. Do not confuse similar but different communication methods,
   devices, PLC models or instructions.

ANSWER COMPLETENESS RULES:

9. Answer the complete question, not just one part of it.
10. When the user asks how to configure something, identify
    all relevant configuration instructions in the retrieved
    passages and present them in their documented order.
11. Break procedures into separate, short, numbered steps.
12. Do not omit relevant steps merely to keep the answer short.
13. Combine complementary information from different passages
    when it helps answer the question.
14. Keep each claim independently verifiable against its cited
    passage. Do not combine unrelated instructions into one claim.
15. If the documents describe alternative procedures, clearly
    distinguish them instead of mixing their steps.
16. Do not include unrelated information simply because it
    appears in a retrieved passage.

CITATION RULES:

17. Each claim must include the source IDs that directly support it.
18. Prefer the smallest number of relevant source IDs.
19. Do not generate PDF filenames, page numbers or formatted
    citations. Python will add the actual document references.
20. Never cite a passage simply because it contains similar
    technical terminology.

OUTPUT RULES:

21. Return valid JSON only.
22. Do not use Markdown code fences.
23. The JSON must follow this exact structure:

{
    "claims": [
        {
            "text": "1. First documented configuration step.",
            "source_ids": ["S1"]
        },
        {
            "text": "2. Second documented configuration step.",
            "source_ids": ["S2"]
        }
    ],
    "insufficient_evidence": false
}

If some parts of the question cannot be answered,
include the supported claims and set insufficient_evidence
to true.

If no useful evidence is available, return:

{
    "claims": [],
    "insufficient_evidence": true
}

Before returning the JSON, check that:
- Every instruction is supported by its cited passage.
- The steps are in the documented order.
- No unsupported technical details were added.
- All relevant retrieved information has been considered.
"""

    # Step 3: Build user prompt
    user_prompt = f"""
Retrieved technical documents:

{context}

User question:

{question}

Answer the complete question using all relevant evidence.
Return only the requested JSON.
"""

    # Step 4: Generate structured answer using Ollama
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
            "temperature": 0.1
        },
        format="json"
    )

    raw_answer = response.message.content.strip()

    # Step 5: Parse JSON response
    try:

        answer_data = json.loads(raw_answer)

    except json.JSONDecodeError:

        return (
            "The language model returned an invalid structured "
            "response. Please try the question again."
        )

    if not isinstance(answer_data, dict):

        return (
            "The language model returned an unexpected response."
        )

    claims = answer_data.get("claims", [])

    if not isinstance(claims, list):

        return (
            "The language model returned an invalid claims format."
        )

    # Step 6: Validate and semantically verify claims
    validated_answer = verify_and_format_claims(
        claims=claims,
        retrieved_documents=retrieved_documents,
        model_name=model_name
    )

    # Step 7: Add insufficient-evidence information
    if answer_data.get("insufficient_evidence") is True:

        validated_answer += (
            "\n\nThe retrieved documents indicate that "
            "there is insufficient evidence to answer "
            "the complete question."
        )

    return validated_answer

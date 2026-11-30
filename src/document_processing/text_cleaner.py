
import re


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text.

    Args:
        text: Raw text extracted from a PDF page.

    Returns:
        Cleaned text.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Replace multiple spaces and tabs with one space
    text = re.sub(r"[ \t]+", " ", text)

    # Replace excessive blank lines with one newline
    text = re.sub(r"\n\s*\n+", "\n", text)

    # Remove spaces at the beginning and end of lines
    text = "\n".join(line.strip() for line in text.splitlines())

    # Remove unnecessary leading and trailing whitespace
    text = text.strip()

    return text

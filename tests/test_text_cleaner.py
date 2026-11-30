
from src.document_processing.text_cleaner import clean_text


raw_text = """
    INDUSTRIAL MACHINE MANUAL


    Grinding     wheel     speed troubleshooting.


    Check     motor parameters.

    Inspect encoder connections.
"""

cleaned_text = clean_text(raw_text)

print("TEXT CLEANING TEST")
print("------------------")
print(cleaned_text)

# Verify the cleaning results
assert "Grinding wheel speed troubleshooting." in cleaned_text
assert "Check motor parameters." in cleaned_text
assert "Inspect encoder connections." in cleaned_text
assert "     " not in cleaned_text

print("\nAll text cleaning tests passed!")

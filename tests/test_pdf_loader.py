import pymupdf
from pathlib import Path
from src.document_processing.pdf_loader import load_pdf


# Create a sample PDF for testing
test_pdf_path = Path("data/raw/sample_manual.pdf")

test_pdf_path.parent.mkdir(parents=True, exist_ok=True)

doc = pymupdf.open()

page = doc.new_page()

page.insert_text(
    (72, 72),
    "Industrial Machine Maintenance Manual\n"
    "Grinding wheel speed troubleshooting.\n"
    "Check motor parameters and encoder connections."
)

doc.save(test_pdf_path)
doc.close()


# Test the PDF loader
pages = load_pdf(str(test_pdf_path))


# Display extracted information
print("\nPDF EXTRACTION TEST")
print("-------------------")

for page in pages:
    print("Source:", page["metadata"]["source"])
    print("Page:", page["metadata"]["page"])
    print("Extracted text:")
    print(page["text"])

print("\nPDF loader test completed successfully!")
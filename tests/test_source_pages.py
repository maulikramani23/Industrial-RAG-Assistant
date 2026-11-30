
import pymupdf


PDF_PATH = (
    "data/raw/s71200_system_manual_en-US_en-US.pdf"
)

PAGES_TO_CHECK = [
    745,
    756,
    854,
    857,
    858,
    861,
    862,
    863,
    881,
    882,
    884,
    899,
    900,
    903,
    907,
    909,
    911,
    924,
    926,
    927,
    928,
    929,
    931,
    1269
]


with pymupdf.open(PDF_PATH) as document:

    for page_number in PAGES_TO_CHECK:

        page = document[page_number - 1]

        text = page.get_text("text").strip()

        print("\n" + "=" * 70)
        print(f"PDF PAGE: {page_number}")
        print("=" * 70)

        print(text[:2500] if text else "No extractable text.")

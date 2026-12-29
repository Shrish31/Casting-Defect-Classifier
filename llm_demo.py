import os
from google import genai
from google.genai import types
from casting_defect_classifier import classify_defect


def diagnose_casting_defect(shape: str, location: str, process_flag: str = "") -> dict:
    """Classify a foundry casting defect from inspection observations.

    Args:
        shape: Defect shape (round pinhole, jagged cavity, seam or line,
            large smooth cavity, irregular embedded, jagged crack).
        location: Where it appears (surface or top, thick section, thin wall,
            internal or subsurface, near surface, sharp corner or junction).
        process_flag: Optional process issue (high moisture, poor feeding,
            low temp, poor venting, weak mold sand, high constraint).
    """
    flags = [f.strip() for f in process_flag.split(";") if f.strip()]
    return classify_defect(shape, location, flags)


client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

query = input("Describe the casting defect: ")

response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents=query,
    config=types.GenerateContentConfig(
        tools=[diagnose_casting_defect],
        system_instruction=(
            "Always use diagnose_casting_defect to classify defects. "
            "Report the predicted defect, confidence, whether manual review is needed, "
            "root cause, and remedy."
        ),
    ),
)

print("\n" + response.text)
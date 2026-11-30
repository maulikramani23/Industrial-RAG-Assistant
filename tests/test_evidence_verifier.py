
from src.generation.evidence_verifier import verify_claim


# Evidence from Siemens S7-1200 manual, PDF page 862
evidence = """
You can now connect the PROFINET IO device to the CPU:

1. Right-click the "Not assigned" link on the device
   and select "Assign new IO controller".

2. Select your S7-1200 CPU from the list of IO controllers.

3. Click OK to create the network connection.
"""


print("\nSEMANTIC EVIDENCE VERIFICATION TEST")
print("-----------------------------------")


# TEST 1: Supported claim
print("\nTEST 1: SUPPORTED CLAIM")

claim = (
    "Select the S7-1200 CPU from the list of "
    "IO controllers to assign the device."
)

result = verify_claim(claim, evidence)

print("Claim:", claim)
print("Verdict:", result["verdict"])
print("Reason:", result["reason"])

assert result["verdict"] == "SUPPORTED"


# TEST 2: Contradicted claim
print("\nTEST 2: CONTRADICTED CLAIM")

claim = (
    "The manual instructs the user to select "
    "a Siemens S7-1500 CPU."
)

result = verify_claim(claim, evidence)

print("Claim:", claim)
print("Verdict:", result["verdict"])
print("Reason:", result["reason"])

assert result["verdict"] == "CONTRADICTED"


# TEST 3: Insufficient evidence
print("\nTEST 3: INSUFFICIENT EVIDENCE")

claim = (
    "The PLC must be restarted after assigning "
    "the PROFINET IO device."
)

result = verify_claim(claim, evidence)

print("Claim:", claim)
print("Verdict:", result["verdict"])
print("Reason:", result["reason"])

assert result["verdict"] == "INSUFFICIENT"


print("\nAll evidence verification tests passed!")

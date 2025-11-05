from CSD import CSDModule
from QGER import QGERModule  
from MAD import MADModule
import json

if __name__ == "__main__":
    print("----- Step 1: Run CSD -----")
    csd = CSDModule()
    csd_result = csd.run(
        image_path="samp.jpg", 
        caption="Trump spends millions on new White House ballroom"
    )
    print("CSD output:")
    print(json.dumps(csd_result, indent=2))

    combined_claim = csd_result.get("combined_claim")
    if not combined_claim:
        raise ValueError("CSD did not produce a combined claim.")

    claim_to_check = combined_claim.get("unified_claim") or combined_claim.get("conditional_claim")
    if not claim_to_check:
        raise ValueError("No valid claim produced by CSD.")
    
    print(f"\nClaim to check: {claim_to_check}")

    print("\n----- Step 2: Run QGER -----")
    qger = QGERModule()   
    evidence_result = qger.run(claim_to_check)
    print("Evidence retrieved by QGER:")
    print(json.dumps(evidence_result, indent=2))

    print("\n----- Step 3: Run MAD -----")
    mad = MADModule()
    mad_result = mad.run(claim_to_check, evidence_result)
    print("MAD Module Result:")
    print(json.dumps(mad_result, indent=2))
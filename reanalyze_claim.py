import sys
import os
from sqlalchemy import text

# Add project root to path
sys.path.append('c:/Users/ichra/OneDrive/Desktop/insuresmart-ai')

import utils
from ml.fraud_detection import run_fraud_detection

def reanalyze_claim(claim_id):
    try:
        with utils.engine.connect() as conn:
            # 1. Get claim info
            claim = conn.execute(text("SELECT description, photo_path FROM claims WHERE claim_id = :id"), {"id": claim_id}).fetchone()
            if not claim:
                print(f"Claim {claim_id} not found.")
                return

            desc = claim[0]
            photo = claim[1]
            
            print(f"Re-analyzing Claim {claim_id}...")
            print(f"  Description: {desc}")
            print(f"  Photo: {photo}")

            # 2. Run new fraud detection
            # Note: The description might need to be the full one from the user
            # In the screenshot it seems to contain '[IA] ...'
            result = run_fraud_detection(desc, photo)
            
            # 3. Update database
            with utils.engine.begin() as upd_conn:
                upd_conn.execute(text("""
                    UPDATE claims 
                    SET fraud_score = :fs, 
                        fraud_reason = :fr
                    WHERE claim_id = :id
                """), {
                    "fs": result['fraud_score'],
                    "fr": " | ".join(result['issues']),
                    "id": claim_id
                })
            
            print(f"Update Success!")
            print(f"  New Score: {result['fraud_score']}")
            print(f"  New Issues: {result['issues']}")

    except Exception as e:
        print(f"Error during re-analysis: {e}")

if __name__ == "__main__":
    reanalyze_claim(17)

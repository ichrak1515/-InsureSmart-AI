import utils
from sqlalchemy import text
try:
    with utils.engine.begin() as c:
        c.execute(text("ALTER TABLE claims ADD image_hash VARCHAR(64) NULL"))
        print("Success: added image_hash column.")
except Exception as e:
    print(f"Error: {e}")

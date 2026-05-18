import utils
from sqlalchemy import text
try:
    with utils.engine.connect() as c:
        r = c.execute(text("SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='claims'")).fetchall()
        print("Columns in 'claims' table:")
        for row in r:
            print(f"- {row[0]}")
except Exception as e:
    print(f"Error checking columns: {e}")

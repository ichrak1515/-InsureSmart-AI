import utils
from sqlalchemy import text

def create_tables():
    with utils.engine.begin() as c:
        # Create claims table
        c.execute(text("""
        IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='claims' AND xtype='U')
        CREATE TABLE claims (
            claim_id INT IDENTITY(1,1) PRIMARY KEY,
            user_id VARCHAR(50) NOT NULL,
            claim_type VARCHAR(100) NOT NULL,
            incident_date DATE NOT NULL,
            description TEXT NOT NULL,
            status VARCHAR(50) DEFAULT 'En cours d''analyse',
            photo_path VARCHAR(500) NULL,
            reimbursement_amount DECIMAL(10,2) DEFAULT 0,
            fraud_score FLOAT DEFAULT 0,
            fraud_reason NVARCHAR(MAX) NULL,
            created_at DATETIME DEFAULT GETDATE()
        )
        """))

        # Ensure fraud detection columns exist (migration for existing tables)
        for col, coltype in [
            ('photo_path', 'VARCHAR(500) NULL'),
            ('reimbursement_amount', 'DECIMAL(10,2) DEFAULT 0'),
            ('fraud_score', 'FLOAT DEFAULT 0'),
            ('fraud_reason', 'NVARCHAR(MAX) NULL'),
            ('image_hash', 'VARCHAR(64) NULL'),
        ]:
            c.execute(text(f"""
                IF NOT EXISTS (
                    SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
                    WHERE TABLE_NAME='claims' AND COLUMN_NAME='{col}'
                )
                ALTER TABLE claims ADD {col} {coltype}
            """))
        
        # Create billing table
        c.execute(text("""
        IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='billing' AND xtype='U')
        CREATE TABLE billing (
            invoice_id VARCHAR(50) PRIMARY KEY,
            user_id VARCHAR(50) NOT NULL,
            amount DECIMAL(10,2) NOT NULL,
            issue_date DATE NOT NULL,
            status VARCHAR(50) DEFAULT 'En attente'
        )
        """))

if __name__ == "__main__":
    create_tables()
    print("Tables created successfully!")

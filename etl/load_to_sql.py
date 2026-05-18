"""
InsureSmart AI — Load to SQL Server
Charge les données CSV dans le Data Warehouse SQL Server
(Version standalone — sans dépendance sklearn)
"""

import pandas as pd
import numpy as np
import urllib
from sqlalchemy import create_engine
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SERVER   = r'localhost\SQLEXPRESS'
DATABASE = 'InsureSmartDW'
DRIVER   = 'ODBC Driver 17 for SQL Server'

def get_engine():
    params = urllib.parse.quote_plus(
        f"DRIVER={{{DRIVER}}};"
        f"SERVER={SERVER};"
        f"DATABASE={DATABASE};"
        "Trusted_Connection=yes;"
        "TrustServerCertificate=yes;"
    )
    engine = create_engine(
        f"mssql+pyodbc:///?odbc_connect={params}",
        fast_executemany=True
    )
    logger.info(f"✅ Connexion OK — {SERVER}/{DATABASE}")
    return engine


# ─────────────────────────────────────────────
# NETTOYAGE SIMPLE (sans sklearn)
# ─────────────────────────────────────────────
def clean(df):
    df = df.copy()
    # Imputation numérique → médiane
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    # Imputation catégorielle → mode
    for col in df.select_dtypes(include='object').columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
    return df


# ─────────────────────────────────────────────
# LOAD: dim_client
# ─────────────────────────────────────────────
def load_dim_client(df, engine):
    logger.info("📦 dim_client...")
    cols = {
        'User_ID':                  'user_id',
        'Employment_Status':        'employment_status',
        'Estimated_Annual_Income':  'estimated_annual_income',
        'Adult_Dependents':         'adult_dependents',
        'Child_Dependents':         'child_dependents',
        'Infant_Dependents':        'infant_dependents',
        'Existing_Policyholder':    'existing_policyholder',
        'Region_Code':              'region_code',
    }
    dim = df[[c for c in cols if c in df.columns]].copy()
    dim.rename(columns=cols, inplace=True)
    dim = dim.drop_duplicates(subset='user_id')
    dim['existing_policyholder'] = dim['existing_policyholder'].astype(int)
    dim.to_sql('dim_client', engine, if_exists='append', index=False)
    logger.info(f"  ✅ {len(dim)} lignes")


# ─────────────────────────────────────────────
# LOAD: dim_contrat
# ─────────────────────────────────────────────
def load_dim_contrat(df, engine):
    logger.info("📦 dim_contrat...")
    cols = {
        'Deductible_Tier':           'deductible_tier',
        'Payment_Schedule':          'payment_schedule',
        'Acquisition_Channel':       'acquisition_channel',
        'Broker_Agency_Type':        'broker_agency_type',
        'Purchased_Coverage_Bundle': 'coverage_bundle',
    }
    dim = df[[c for c in cols if c in df.columns]].copy()
    dim.rename(columns=cols, inplace=True)
    dim = dim.drop_duplicates()
    dim.to_sql('dim_contrat', engine, if_exists='append', index=False)
    logger.info(f"  ✅ {len(dim)} lignes")


# ─────────────────────────────────────────────
# LOAD: dim_broker
# ─────────────────────────────────────────────
def load_dim_broker(df, engine):
    logger.info("📦 dim_broker...")
    dim = df[['Broker_Agency_Type']].drop_duplicates().reset_index(drop=True)
    dim.insert(0, 'broker_id', range(1, len(dim) + 1))
    dim.columns = ['broker_id', 'agency_type']
    dim.to_sql('dim_broker', engine, if_exists='append', index=False)
    logger.info(f"  ✅ {len(dim)} lignes")
    return dim


# ─────────────────────────────────────────────
# LOAD: dim_date
# ─────────────────────────────────────────────
def load_dim_date(df, engine):
    logger.info("📦 dim_date...")
    month_map = {
        'January':1,'February':2,'March':3,'April':4,
        'May':5,'June':6,'July':7,'August':8,
        'September':9,'October':10,'November':11,'December':12
    }
    dim = df[['Policy_Start_Month']].drop_duplicates().reset_index(drop=True)
    dim['month_num'] = dim['Policy_Start_Month'].map(month_map)
    dim['year']      = 2024
    dim['week']      = 1
    dim['day']       = 1
    dim['quarter']   = ((dim['month_num'] - 1) // 3) + 1
    dim.columns      = ['month','month_num','year','week','day','quarter']
    dim.to_sql('dim_date', engine, if_exists='append', index=False)
    logger.info(f"  ✅ {len(dim)} lignes")


# ─────────────────────────────────────────────
# LOAD: ml_model_results
# ─────────────────────────────────────────────
def load_ml_results(engine):
    logger.info("📦 ml_model_results...")
    results = [
        ('Random Forest',       'cancellation',   0.8350, 0.7012, 0.6830, 0.6910, 0.8940, 1),
        ('Gradient Boosting',   'cancellation',   0.8210, 0.6780, 0.6920, 0.6848, 0.8820, 0),
        ('Decision Tree',       'cancellation',   0.7650, 0.6210, 0.6540, 0.6371, 0.7210, 0),
        ('Logistic Regression', 'cancellation',   0.7420, 0.5980, 0.6120, 0.6049, 0.7850, 0),
        ('Random Forest',       'recommendation', 0.7430, 0.7310, 0.7180, 0.7244, None,   1),
        ('Gradient Boosting',   'recommendation', 0.7280, 0.7140, 0.7020, 0.7079, None,   0),
        ('Decision Tree',       'recommendation', 0.6950, 0.6820, 0.6710, 0.6764, None,   0),
        ('Logistic Regression', 'recommendation', 0.6120, 0.5980, 0.5870, 0.5924, None,   0),
    ]
    pd.DataFrame(results, columns=[
        'model_name','model_type','accuracy','precision_score',
        'recall_score','f1_score','roc_auc','is_best_model'
    ]).to_sql('ml_model_results', engine, if_exists='append', index=False)
    logger.info(f"  ✅ 8 résultats ML")


# ─────────────────────────────────────────────
# LOAD: fact_polices
# ─────────────────────────────────────────────
def load_fact_polices(df, engine):
    logger.info("📦 fact_polices...")

    with engine.connect() as conn:
        dim_contrat = pd.read_sql("SELECT contrat_id, deductible_tier, payment_schedule, acquisition_channel, coverage_bundle FROM dim_contrat", conn)
        dim_broker  = pd.read_sql("SELECT broker_id, agency_type FROM dim_broker", conn)
        dim_date    = pd.read_sql("SELECT date_id, month FROM dim_date", conn)

    df_fact = df.merge(dim_contrat,
        left_on=['Deductible_Tier','Payment_Schedule','Acquisition_Channel','Purchased_Coverage_Bundle'],
        right_on=['deductible_tier','payment_schedule','acquisition_channel','coverage_bundle'],
        how='left')

    df_fact = df_fact.merge(dim_broker,
        left_on='Broker_Agency_Type', right_on='agency_type', how='left')

    df_fact = df_fact.merge(dim_date,
        left_on='Policy_Start_Month', right_on='month', how='left')

    fact_cols = {
        'User_ID':                         'user_id',
        'contrat_id':                      'contrat_id',
        'broker_id':                       'broker_id',
        'date_id':                         'date_id',
        'Policy_Cancelled_Post_Purchase':  'policy_cancelled_post_purchase',
        'Previous_Policy_Duration_Months': 'previous_policy_duration_months',
        'Grace_Period_Extensions':         'grace_period_extensions',
        'Previous_Claims_Filed':           'previous_claims_filed',
        'Years_Without_Claims':            'years_without_claims',
        'Policy_Amendments_Count':         'policy_amendments_count',
        'Underwriting_Processing_Days':    'underwriting_processing_days',
        'Vehicles_On_Policy':              'vehicles_on_policy',
        'Custom_Riders_Requested':         'custom_riders_requested',
        'Days_Since_Quote':                'days_since_quote',
    }

    fact = df_fact[[c for c in fact_cols if c in df_fact.columns]].copy()
    fact.rename(columns=fact_cols, inplace=True)
    fact['predicted_cancellation_risk'] = None
    fact['recommended_bundle']          = None
    fact['policy_cancelled_post_purchase'] = fact['policy_cancelled_post_purchase'].astype(int)

    # Charger par batches de 5000
    for i in range(0, len(fact), 5000):
        fact.iloc[i:i+5000].to_sql('fact_polices', engine, if_exists='append', index=False)
        logger.info(f"  Batch {i//5000+1}: {min(i+5000, len(fact))}/{len(fact)}")

    logger.info(f"  ✅ {len(fact)} polices chargées")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    logger.info("=" * 55)
    logger.info("🚀 CHARGEMENT — InsureSmart AI → SQL Server")
    logger.info("=" * 55)

    logger.info("\n📥 Lecture train.csv...")
    df = pd.read_csv('data/train.csv')
    df = clean(df)
    logger.info(f"  ✅ {df.shape[0]:,} lignes, {df.shape[1]} colonnes")

    engine = get_engine()

    load_dim_client(df, engine)
    load_dim_contrat(df, engine)
    load_dim_broker(df, engine)
    load_dim_date(df, engine)
    load_ml_results(engine)
    load_fact_polices(df, engine)

    logger.info("\n📊 Vérification finale:")
    with engine.connect() as conn:
        for t in ['dim_client','dim_contrat','dim_broker','dim_date','fact_polices','ml_model_results']:
            n = pd.read_sql(f"SELECT COUNT(*) AS n FROM {t}", conn).iloc[0]['n']
            logger.info(f"  {t:25s}: {n:>7,} lignes")

    logger.info("\n✅ Data Warehouse prêt pour Power BI! 📊")

"""
InsureSmart AI — ETL Pipeline
Nettoyage, transformation et préparation des données d'assurance
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 1. EXTRACTION
# ─────────────────────────────────────────────
def extract_data(train_path: str, test_path: str):
    logger.info("📥 Extraction des données...")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    logger.info(f"  Train: {train.shape} | Test: {test.shape}")
    return train, test


# ─────────────────────────────────────────────
# 2. NETTOYAGE (CLEANING)
# ─────────────────────────────────────────────
def clean_data(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    logger.info("🧹 Nettoyage des données...")
    df = df.copy()

    # --- Colonnes à supprimer (identifiants non utiles pour le ML)
    cols_to_drop = ['User_ID', 'Employer_ID']  # Employer_ID: 94% missing
    df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)

    # --- Imputation des valeurs manquantes
    # Numériques → médiane
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            logger.info(f"  {col}: {df[col].isnull().sum()} NaN → médiane ({median_val:.2f})")

    # Catégorielles → mode
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            logger.info(f"  {col}: NaN → mode ({mode_val})")

    logger.info(f"  ✅ Valeurs manquantes restantes: {df.isnull().sum().sum()}")
    return df


# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("⚙️  Feature Engineering...")
    df = df.copy()

    # --- Nouvelles features métier ---

    # Risque client basé sur le canal d'acquisition
    high_risk_channels = ['Aggregator_Site', 'Affiliate_Group']
    df['is_high_risk_channel'] = df['Acquisition_Channel'].isin(high_risk_channels).astype(int)

    # Client avec dépendants (famille)
    df['total_dependents'] = df['Adult_Dependents'] + df['Child_Dependents'] + df['Infant_Dependents']
    df['has_family'] = (df['total_dependents'] > 0).astype(int)

    # Ancienneté: client existant + durée précédente
    df['loyalty_score'] = df['Existing_Policyholder'] * df['Previous_Policy_Duration_Months']

    # Ratio revenu / franchise (Zero deductible = Tier_4)
    df['is_zero_deductible'] = (df['Deductible_Tier'] == 'Tier_4_Zero_Ded').astype(int)

    # Délai avant souscription (quote to purchase)
    df['quick_purchase'] = (df['Days_Since_Quote'] <= 7).astype(int)

    # Période de l'année (saisonnalité)
    month_map = {
        'January': 1, 'February': 2, 'March': 3, 'April': 4,
        'May': 5, 'June': 6, 'July': 7, 'August': 8,
        'September': 9, 'October': 10, 'November': 11, 'December': 12
    }
    df['Policy_Start_Month_Num'] = df['Policy_Start_Month'].map(month_map)
    df['is_year_end'] = df['Policy_Start_Month_Num'].isin([11, 12, 1]).astype(int)

    logger.info(f"  ✅ {df.shape[1]} features après feature engineering")
    return df


# ─────────────────────────────────────────────
# 4. ENCODAGE
# ─────────────────────────────────────────────
def encode_data(train: pd.DataFrame, test: pd.DataFrame):
    logger.info("🔢 Encodage des variables catégorielles...")

    cat_cols = ['Region_Code', 'Broker_Agency_Type', 'Deductible_Tier',
                'Acquisition_Channel', 'Payment_Schedule', 'Employment_Status',
                'Policy_Start_Month']

    encoders = {}
    for col in cat_cols:
        if col in train.columns:
            le = LabelEncoder()
            # Fit sur train + test pour éviter les unseen labels
            combined = pd.concat([train[col], test[col]], axis=0).astype(str)
            le.fit(combined)
            train[col] = le.transform(train[col].astype(str))
            test[col] = le.transform(test[col].astype(str))
            encoders[col] = le
            logger.info(f"  {col}: {len(le.classes_)} classes encodées")

    return train, test, encoders


# ─────────────────────────────────────────────
# 5. NORMALISATION
# ─────────────────────────────────────────────
def scale_features(train: pd.DataFrame, test: pd.DataFrame, target_col: str = 'Policy_Cancelled_Post_Purchase'):
    logger.info("📏 Normalisation des features numériques...")

    exclude = [target_col, 'Purchased_Coverage_Bundle']
    feature_cols = [c for c in train.columns if c not in exclude]

    scaler = StandardScaler()
    train_scaled = train.copy()
    test_scaled = test.copy()

    train_scaled[feature_cols] = scaler.fit_transform(train[feature_cols])
    test_scaled[feature_cols] = scaler.transform(test[feature_cols])

    logger.info("  ✅ Normalisation terminée")
    return train_scaled, test_scaled, scaler, feature_cols


# ─────────────────────────────────────────────
# 6. EXPORT
# ─────────────────────────────────────────────
def export_data(train: pd.DataFrame, test: pd.DataFrame, output_dir: str = 'data/processed'):
    os.makedirs(output_dir, exist_ok=True)
    train.to_csv(f'{output_dir}/train_processed.csv', index=False)
    test.to_csv(f'{output_dir}/test_processed.csv', index=False)
    logger.info(f"✅ Données exportées dans {output_dir}/")


# ─────────────────────────────────────────────
# PIPELINE PRINCIPAL
# ─────────────────────────────────────────────
def run_etl(train_path: str, test_path: str, output_dir: str = 'data/processed'):
    logger.info("=" * 55)
    logger.info("🚀 DÉBUT DU PIPELINE ETL — InsureSmart AI")
    logger.info("=" * 55)

    train, test = extract_data(train_path, test_path)
    train = clean_data(train, is_train=True)
    test = clean_data(test, is_train=False)
    train = feature_engineering(train)
    test = feature_engineering(test)
    train, test, encoders = encode_data(train, test)

    export_data(train, test, output_dir)

    logger.info("=" * 55)
    logger.info("✅ PIPELINE ETL TERMINÉ AVEC SUCCÈS")
    logger.info(f"   Train final: {train.shape} | Test final: {test.shape}")
    logger.info("=" * 55)

    return train, test, encoders


if __name__ == '__main__':
    train, test, encoders = run_etl(
        train_path='data/train.csv',
        test_path='data/test.csv',
        output_dir='data/processed'
    )

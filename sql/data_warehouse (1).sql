-- ============================================================
-- InsureSmart AI — Data Warehouse
-- SQL Server (localhost\SQLEXPRESS)
-- ============================================================

-- ─────────────────────────────────────────────
-- 0. CRÉATION DE LA BASE DE DONNÉES
-- ─────────────────────────────────────────────
IF NOT EXISTS (SELECT name FROM sys.databases WHERE name = 'InsureSmartDW')
BEGIN
    CREATE DATABASE InsureSmartDW;
END
GO

USE InsureSmartDW;
GO

-- ─────────────────────────────────────────────
-- 1. SUPPRESSION DES TABLES (si re-run)
-- ─────────────────────────────────────────────
IF OBJECT_ID('fact_polices',        'U') IS NOT NULL DROP TABLE fact_polices;
IF OBJECT_ID('ml_model_results',    'U') IS NOT NULL DROP TABLE ml_model_results;
IF OBJECT_ID('dim_client',          'U') IS NOT NULL DROP TABLE dim_client;
IF OBJECT_ID('dim_contrat',         'U') IS NOT NULL DROP TABLE dim_contrat;
IF OBJECT_ID('dim_broker',          'U') IS NOT NULL DROP TABLE dim_broker;
IF OBJECT_ID('dim_date',            'U') IS NOT NULL DROP TABLE dim_date;
GO

-- ─────────────────────────────────────────────
-- 2. TABLES DE DIMENSIONS
-- ─────────────────────────────────────────────

CREATE TABLE dim_client (
    user_id                  VARCHAR(20)     PRIMARY KEY,
    employment_status        VARCHAR(50),
    estimated_annual_income  NUMERIC(12,2),
    adult_dependents         INT,
    child_dependents         INT,
    infant_dependents        INT,
    existing_policyholder    BIT,            -- 0/1 au lieu de BOOLEAN
    region_code              VARCHAR(10)
);
GO

CREATE TABLE dim_contrat (
    contrat_id          INT IDENTITY(1,1)   PRIMARY KEY,
    deductible_tier     VARCHAR(30),
    payment_schedule    VARCHAR(30),
    acquisition_channel VARCHAR(50),
    broker_agency_type  VARCHAR(50),
    coverage_bundle     INT
);
GO

CREATE TABLE dim_broker (
    broker_id    INT             PRIMARY KEY,
    agency_type  VARCHAR(50)
);
GO

CREATE TABLE dim_date (
    date_id     INT IDENTITY(1,1)   PRIMARY KEY,
    year        INT,
    month       VARCHAR(20),
    month_num   INT,
    week        INT,
    day         INT,
    quarter     INT
);
GO

-- ─────────────────────────────────────────────
-- 3. TABLE DE FAITS
-- ─────────────────────────────────────────────

CREATE TABLE fact_polices (
    police_id                       INT IDENTITY(1,1)   PRIMARY KEY,
    user_id                         VARCHAR(20)         REFERENCES dim_client(user_id),
    contrat_id                      INT                 REFERENCES dim_contrat(contrat_id),
    broker_id                       INT                 REFERENCES dim_broker(broker_id),
    date_id                         INT                 REFERENCES dim_date(date_id),
    policy_cancelled_post_purchase  BIT,
    previous_policy_duration_months INT,
    grace_period_extensions         INT,
    previous_claims_filed           INT,
    years_without_claims            INT,
    policy_amendments_count         INT,
    underwriting_processing_days    INT,
    vehicles_on_policy              INT,
    custom_riders_requested         INT,
    days_since_quote                INT,
    -- Prédictions ML
    predicted_cancellation_risk     NUMERIC(5,4),
    recommended_bundle              INT
);
GO

-- ─────────────────────────────────────────────
-- 4. TABLE RÉSULTATS ML
-- ─────────────────────────────────────────────

CREATE TABLE ml_model_results (
    run_id          INT IDENTITY(1,1)   PRIMARY KEY,
    run_date        DATETIME            DEFAULT GETDATE(),
    model_name      VARCHAR(50),
    model_type      VARCHAR(30),        -- 'cancellation' ou 'recommendation'
    accuracy        NUMERIC(6,4),
    precision_score NUMERIC(6,4),
    recall_score    NUMERIC(6,4),
    f1_score        NUMERIC(6,4),
    roc_auc         NUMERIC(6,4),
    is_best_model   BIT                 DEFAULT 0
);
GO

-- ─────────────────────────────────────────────
-- 5. VUES ANALYTIQUES (pour Power BI)
-- ─────────────────────────────────────────────

-- Vue: Taux d'annulation par canal d'acquisition
CREATE OR ALTER VIEW vw_cancel_by_channel AS
SELECT
    c.acquisition_channel,
    COUNT(*)                                                                AS total_polices,
    SUM(CAST(f.policy_cancelled_post_purchase AS INT))                      AS nb_annulations,
    ROUND(
        100.0 * SUM(CAST(f.policy_cancelled_post_purchase AS INT)) / COUNT(*), 2
    )                                                                       AS taux_annulation_pct
FROM fact_polices f
JOIN dim_contrat c ON f.contrat_id = c.contrat_id
GROUP BY c.acquisition_channel;
GO

-- Vue: Taux d'annulation par région
CREATE OR ALTER VIEW vw_cancel_by_region AS
SELECT
    cl.region_code,
    COUNT(*)                                                                AS total_polices,
    SUM(CAST(f.policy_cancelled_post_purchase AS INT))                      AS nb_annulations,
    ROUND(
        100.0 * SUM(CAST(f.policy_cancelled_post_purchase AS INT)) / COUNT(*), 2
    )                                                                       AS taux_annulation_pct,
    ROUND(AVG(cl.estimated_annual_income), 2)                              AS revenu_moyen
FROM fact_polices f
JOIN dim_client cl ON f.user_id = cl.user_id
GROUP BY cl.region_code;
GO

-- Vue: Performance des modèles ML
CREATE OR ALTER VIEW vw_ml_performance AS
SELECT
    model_name,
    model_type,
    accuracy,
    precision_score,
    recall_score,
    f1_score,
    roc_auc,
    is_best_model,
    run_date
FROM ml_model_results;
GO

-- Vue: KPIs principaux
CREATE OR ALTER VIEW vw_kpis AS
SELECT
    COUNT(*)                                                                AS total_polices,
    SUM(CAST(f.policy_cancelled_post_purchase AS INT))                      AS total_annulations,
    ROUND(
        100.0 * SUM(CAST(f.policy_cancelled_post_purchase AS INT)) / COUNT(*), 2
    )                                                                       AS taux_annulation_global_pct,
    ROUND(AVG(cl.estimated_annual_income), 2)                              AS revenu_moyen_client,
    ROUND(AVG(f.predicted_cancellation_risk), 4)                           AS risque_moyen_predit,
    COUNT(DISTINCT cl.region_code)                                         AS nb_regions
FROM fact_polices f
JOIN dim_client cl ON f.user_id = cl.user_id;
GO

-- Vue: Annulation par statut d'emploi
CREATE OR ALTER VIEW vw_cancel_by_employment AS
SELECT
    cl.employment_status,
    COUNT(*)                                                                AS total_polices,
    SUM(CAST(f.policy_cancelled_post_purchase AS INT))                      AS nb_annulations,
    ROUND(
        100.0 * SUM(CAST(f.policy_cancelled_post_purchase AS INT)) / COUNT(*), 2
    )                                                                       AS taux_annulation_pct
FROM fact_polices f
JOIN dim_client cl ON f.user_id = cl.user_id
GROUP BY cl.employment_status;
GO

-- Vue: Évolution mensuelle
CREATE OR ALTER VIEW vw_cancel_monthly_trend AS
SELECT
    d.year,
    d.month_num,
    d.month,
    COUNT(*)                                                                AS total_polices,
    SUM(CAST(f.policy_cancelled_post_purchase AS INT))                      AS annulations
FROM fact_polices f
JOIN dim_date d ON f.date_id = d.date_id
GROUP BY d.year, d.month_num, d.month;
GO

-- ─────────────────────────────────────────────
-- 6. STORED PROCEDURE — Insertion résultats ML
-- ─────────────────────────────────────────────

CREATE OR ALTER PROCEDURE sp_insert_ml_results
    @model_name     VARCHAR(50),
    @model_type     VARCHAR(30),
    @accuracy       NUMERIC(6,4),
    @precision      NUMERIC(6,4),
    @recall         NUMERIC(6,4),
    @f1             NUMERIC(6,4),
    @auc            NUMERIC(6,4),
    @is_best        BIT
AS
BEGIN
    INSERT INTO ml_model_results
        (model_name, model_type, accuracy, precision_score, recall_score, f1_score, roc_auc, is_best_model)
    VALUES
        (@model_name, @model_type, @accuracy, @precision, @recall, @f1, @auc, @is_best);
END;
GO

-- ─────────────────────────────────────────────
-- 7. VÉRIFICATION
-- ─────────────────────────────────────────────
SELECT 'dim_client'       AS table_name, COUNT(*) AS nb_rows FROM dim_client       UNION ALL
SELECT 'dim_contrat',                    COUNT(*)            FROM dim_contrat       UNION ALL
SELECT 'dim_broker',                     COUNT(*)            FROM dim_broker        UNION ALL
SELECT 'dim_date',                       COUNT(*)            FROM dim_date          UNION ALL
SELECT 'fact_polices',                   COUNT(*)            FROM fact_polices      UNION ALL
SELECT 'ml_model_results',               COUNT(*)            FROM ml_model_results;
GO
USE InsureSmartDW;

-- Drop et recréer proprement
DROP TABLE IF EXISTS users;

USE InsureSmartDW;
GO

-- 1. Drop d'abord
DROP TABLE IF EXISTS users;
GO

-- 2. Recréer
CREATE TABLE users (
    user_id     INT IDENTITY(1,1) PRIMARY KEY,
    cin         VARCHAR(20)  UNIQUE NOT NULL,
    password    VARCHAR(255) NOT NULL,
    role        VARCHAR(10)  NOT NULL,
    full_name   VARCHAR(100),
    created_at  DATETIME DEFAULT GETDATE()
);
GO

-- 3. Agents seulement (clients s'inscrivent eux-mêmes)
INSERT INTO users (cin, password, role, full_name) VALUES
('admin', '$2b$12$LQv3c1yqBWVHxkd0LHAkCOYz6TtxMlJbekRSU7mvPOg0Zq0GxnTa2', 'agent', 'Agent Principal');
-- password = "admin123"
GO

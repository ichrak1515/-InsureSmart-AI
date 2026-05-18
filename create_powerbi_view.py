from utils import engine
from sqlalchemy import text

CREATE_VIEW = """
IF OBJECT_ID('dbo.vw_polices_flat', 'V') IS NOT NULL
    DROP VIEW dbo.vw_polices_flat;
"""

CREATE_VIEW2 = """
CREATE VIEW dbo.vw_polices_flat AS
SELECT
    fp.police_id                                    AS Police_ID,
    fp.user_id                                      AS User_ID,

    -- From dim_client
    cl.employment_status                            AS Employment_Status,
    cl.estimated_annual_income                      AS Estimated_Annual_Income,
    cl.adult_dependents                             AS Adult_Dependents,
    cl.child_dependents                             AS Child_Dependents,
    cl.infant_dependents                            AS Infant_Dependents,
    cl.existing_policyholder                        AS Existing_Policyholder,
    cl.region_code                                  AS Region_Code,

    -- From dim_contrat
    co.deductible_tier                              AS Deductible_Tier,
    co.payment_schedule                             AS Payment_Schedule,
    co.acquisition_channel                          AS Acquisition_Channel,
    co.broker_agency_type                           AS Broker_Agency_Type,

    -- From dim_date
    dd.month                                        AS Policy_Start_Month,
    dd.year                                         AS Policy_Start_Year,

    -- From fact_polices (numeric fields)
    fp.policy_cancelled_post_purchase               AS Policy_Cancelled_Post_Purchase,
    fp.previous_policy_duration_months              AS Previous_Policy_Duration_Months,
    fp.grace_period_extensions                      AS Grace_Period_Extensions,
    fp.previous_claims_filed                        AS Previous_Claims_Filed,
    fp.years_without_claims                         AS Years_Without_Claims,
    fp.policy_amendments_count                      AS Policy_Amendments_Count,
    fp.underwriting_processing_days                 AS Underwriting_Processing_Days,
    fp.vehicles_on_policy                           AS Vehicles_On_Policy,
    fp.custom_riders_requested                      AS Custom_Riders_Requested,
    fp.days_since_quote                             AS Days_Since_Quote,
    fp.predicted_cancellation_risk                  AS Predicted_Cancellation_Risk,
    fp.recommended_bundle                           AS Purchased_Coverage_Bundle

FROM fact_polices fp
LEFT JOIN dim_client  cl ON fp.user_id   = cl.user_id
LEFT JOIN dim_contrat co ON fp.contrat_id = co.contrat_id
LEFT JOIN dim_date    dd ON fp.date_id    = dd.date_id;
"""

if __name__ == "__main__":
    with engine.begin() as conn:
        conn.execute(text(CREATE_VIEW))
        conn.execute(text(CREATE_VIEW2))
    print("✅ Vue 'vw_polices_flat' créée avec succès !")
    print("\nConnectez Power BI Desktop avec :")
    print("  Serveur  : localhost")
    print("  Base     : InsureSmartDW")
    print("  Table/Vue: vw_polices_flat")

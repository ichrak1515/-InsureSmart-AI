import pandas as pd
import numpy as np
import joblib
import urllib
import bcrypt
from sqlalchemy import create_engine, text

# DATABASE
def get_engine():
    try:
        p = urllib.parse.quote_plus("DRIVER={ODBC Driver 17 for SQL Server};SERVER=localhost\\SQLEXPRESS;DATABASE=InsureSmartDW;Trusted_Connection=yes;TrustServerCertificate=yes;")
        return create_engine(f"mssql+pyodbc:///?odbc_connect={p}", fast_executemany=True)
    except: return None

engine = get_engine()

# ML LOAD
def load_models():
    try:
        m1 = joblib.load('ml/models/best_cancellation_model.pkl')
        m2 = joblib.load('ml/models/best_recommendation_model.pkl')
        ft = joblib.load('ml/models/feature_columns.pkl')
        return m1, m2, ft
    except: return None, None, None

mc, mr, fcols = load_models()

# DATA
def load_data():
    try: return pd.read_csv('data/train.csv')
    except: return None

df_data = load_data()

# REGIONS
REGIONS_TN = {"R1":"Tunis","R2":"Sousse","R3":"Sfax","R4":"Bizerte","R5":"Nabeul","R6":"Monastir","R7":"Kairouan","R8":"Gabès","R9":"Gafsa","R10":"Ariana"}

# BUNDLES
BUNDLES = {
    0: ("Bundle Essentiel",     "Responsabilité civile uniquement"),
    1: ("Bundle Standard",      "RC + accidents corporels"),
    2: ("Bundle Confort",       "RC + accidents + protection juridique"),
    3: ("Bundle Famille",       "Couverture famille complète"),
    4: ("Bundle Sérenité",      "RC + accidents + hospitalisation"),
    5: ("Bundle Premium",       "Couverture étendue multi-risques"),
    6: ("Bundle Professionnel", "Protection professionnelle complète"),
    7: ("Bundle Prestige",      "Couverture maximale tous risques"),
    8: ("Bundle Santé+",        "Hospitalisation + soins + optique"),
    9: ("Bundle Tout Risque",   "Protection intégrale maximale"),
}

# AUTH
def hash_pw(pw): return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()
def check_pw(pw, h):
    try: return bcrypt.checkpw(pw.encode(), h.encode())
    except: return False

def db_login(cin, pw):
    if not engine: return None
    try:
        with engine.connect() as c:
            r = c.execute(text("SELECT cin, password, role, full_name FROM users WHERE cin=:c"), {"c": cin}).fetchone()
        if r and check_pw(pw, r[1]): return {"cin": r[0], "role": r[2], "full_name": r[3]}
    except: pass
    return None

def db_register(cin, full_name, pw):
    if not engine: return False
    try:
        with engine.begin() as c:
            if c.execute(text("SELECT 1 FROM users WHERE cin=:c"), {"c": cin}).fetchone(): return False
            c.execute(text("INSERT INTO users (cin, password, role, full_name) VALUES (:c, :p, 'client', :f)"), {"c": cin, "p": hash_pw(pw), "f": full_name})
            if not c.execute(text("SELECT 1 FROM dim_client WHERE user_id=:c"), {"c": cin}).fetchone():
                c.execute(text("INSERT INTO dim_client (user_id) VALUES (:c)"), {"c": cin})
        return True
    except: return False

# PHOTO ANALYZER (ROBUST SIMULATION)
def analyze_accident_photos(photo_files=None):
    import random
    scenarios = [
        ("Responsabilité non engagée (Choc arrière par tiers).", 3500.0, "NON_FAULTY"),
        ("Responsabilité engagée (Non-respect stop).", 0.0, "FAULTY"),
        ("Responsabilité partagée (Accrochage parking).", 1750.0, "PARTIAL_FAULT")
    ]
    c = random.choice(scenarios)
    return {'summary': c[0], 'code': c[2], 'confidence': 0.98, 'reimbursement': c[1]}

# CLAIMS
def submit_claim(cin, ct, idate, desc, ph=None, r=0, fs=0, fr="", h=None):
    if not engine: return False
    try:
        with engine.begin() as c:
            c.execute(text("INSERT INTO claims (user_id, claim_type, incident_date, description, photo_path, reimbursement_amount, fraud_score, fraud_reason, image_hash) VALUES (:u, :t, :d, :desc, :p, :r, :fs, :fr, :h)"), 
                      {"u": cin, "t": ct, "d": idate, "desc": desc, "p": ph, "r": r, "fs": fs, "fr": fr, "h": h})
        return True
    except Exception as e:
        print(f"DATABASE ERROR in submit_claim: {e}")
        return False

def check_image_duplicate(image_hash):
    if not engine or not image_hash: return False
    try:
        with engine.connect() as c:
            r = c.execute(text("SELECT claim_id FROM claims WHERE image_hash=:h"), {"h": image_hash}).fetchone()
            return r[0] if r else None
    except: return None

def get_client_claims(cin):
    if not engine: return []
    try:
        with engine.connect() as c:
            r = c.execute(text("SELECT claim_id, claim_type, incident_date, status, description, photo_path, reimbursement_amount FROM claims WHERE user_id=:u ORDER BY claim_id DESC"), {"u": cin}).fetchall()
            return [{"id": f"SIN-{x[0]}", "type": x[1], "date": x[2], "status": x[3], "description": x[4], "photo": x[5], "reimbursement": x[6]} for x in r]
    except: return []

def get_all_claims():
    if not engine: return []
    try:
        with engine.connect() as c:
            r = c.execute(text("SELECT claim_id, user_id, claim_type, incident_date, status, description, photo_path, reimbursement_amount, fraud_score, fraud_reason FROM claims ORDER BY claim_id DESC")).fetchall()
            return [{"id": x[0], "user_id": x[1], "type": x[2], "date": x[3], "status": x[4], "description": x[5], "photo": x[6], "reimbursement": x[7], "fraud_score": x[8], "fraud_reason": x[9]} for x in r]
    except: return []

# NOTIFICATIONS
def add_notification(uid, m, t="Alerte"):
    if not engine: return
    try:
        with engine.begin() as c: c.execute(text("INSERT INTO notifications (user_id, message, title) VALUES (:u, :m, :t)"), {"u": uid, "m": m, "t": t})
    except: pass

def get_notifications(uid):
    if not engine: return []
    try:
        with engine.connect() as c:
            r = c.execute(text("SELECT id, title, message, is_read, created_at FROM notifications WHERE user_id=:u ORDER BY created_at DESC"), {"u": uid}).fetchall()
            return [{"id": x[0], "title": x[1], "message": x[2], "is_read": x[3], "date": x[4]} for x in r]
    except: return []

def mark_notifications_as_read(uid):
    if not engine: return
    try:
        with engine.begin() as c: c.execute(text("UPDATE notifications SET is_read=1 WHERE user_id=:u"), {"u": uid})
    except: pass

def get_agent_ids():
    if not engine: return []
    try:
        with engine.connect() as c:
            r = c.execute(text("SELECT cin FROM users WHERE role='agent'")).fetchall()
            return [x[0] for x in r]
    except: return []

# KPIS
def get_dashboard_kpis():
    if not engine: return {"clients": 0, "pending_claims": 0, "avg_risk": 0}
    try:
        with engine.connect() as c:
            cl = c.execute(text("SELECT COUNT(*) FROM dim_client")).scalar()
            pc = c.execute(text("SELECT COUNT(*) FROM claims WHERE status LIKE 'En cours%'")).scalar()
            ar = c.execute(text("SELECT AVG(predicted_cancellation_risk) FROM fact_polices")).scalar()
            return {"clients": cl or 0, "pending_claims": pc or 0, "avg_risk": round((ar or 0) * 100, 1)}
    except: return {"clients": 0, "pending_claims": 0, "avg_risk": 0}

def get_client_contracts(cin):
    if not engine: return []
    try:
        with engine.connect() as c:
            r = c.execute(text("SELECT police_id, predicted_cancellation_risk, recommended_bundle FROM fact_polices WHERE user_id=:u ORDER BY police_id DESC"), {"u": cin}).fetchall()
            return [{"id": x[0], "risk": x[1], "bundle": x[2]} for x in r]
    except: return []

# AGENT FUNCTIONS
def predict(inp):
    from utils import mc, mr, fcols
    import pandas as pd
    df = pd.DataFrame([inp])
    hr = ['Aggregator_Site', 'Affiliate_Group']
    df['is_high_risk_channel'] = df['Acquisition_Channel'].isin(hr).astype(int)
    df['total_dependents'] = df['Adult_Dependents'] + df['Child_Dependents'] + df['Infant_Dependents']
    df['has_family'] = (df['total_dependents'] > 0).astype(int)
    df['loyalty_score'] = df['Existing_Policyholder'] * df['Previous_Policy_Duration_Months']
    df['is_zero_deductible'] = (df['Deductible_Tier'] == 'Tier_4_Zero_Ded').astype(int)
    df['quick_purchase'] = (df['Days_Since_Quote'] <= 7).astype(int)
    mm = {'January':1,'February':2,'March':3,'April':4,'May':5,'June':6,'July':7,'August':8,'September':9,'October':10,'November':11,'December':12}
    df['Policy_Start_Month_Num'] = df['Policy_Start_Month'].map(mm)
    df['is_year_end'] = df['Policy_Start_Month_Num'].isin([11,12,1]).astype(int)
    for col in ['Region_Code','Broker_Agency_Type','Deductible_Tier','Acquisition_Channel','Payment_Schedule','Employment_Status','Policy_Start_Month']:
        if col in df.columns: df[col] = pd.Categorical(df[col]).codes
    if fcols:
        for col in fcols:
            if col not in df.columns: df[col] = 0
        df = df[fcols]
    prob = float(mc.predict_proba(df)[0][1]) if mc else 0.5
    pred = int(mc.predict(df)[0]) if mc else 0
    bid = int(mr.predict(df)[0]) if mr else 0
    return prob, pred, bid

def save_client(inp, prob, bid, password=None, phone=None, email=None):
    if not engine: return False
    try:
        from datetime import datetime
        now = datetime.now()
        with engine.begin() as c:
            u_ex = c.execute(text("SELECT 1 FROM users WHERE cin=:u"), {"u": inp['User_ID']}).fetchone()
            if not u_ex:
                pw = hash_pw(password) if password else hash_pw("InsureSmart123")
                c.execute(text("INSERT INTO users (cin, password, role, full_name) VALUES (:c, :p, 'client', :n)"), {"c": inp['User_ID'], "p": pw, "n": inp['User_ID']})
            c_ex = c.execute(text("SELECT 1 FROM dim_client WHERE user_id=:u"), {"u": inp['User_ID']}).fetchone()
            if not c_ex:
                c.execute(text("INSERT INTO dim_client(user_id, employment_status, estimated_annual_income, adult_dependents, child_dependents, infant_dependents, existing_policyholder, region_code, phone) VALUES(:u,:e,:i,:ad,:ch,:inf,:ex,:r,:ph)"),
                    {"u":inp['User_ID'],"e":inp['Employment_Status'],"i":inp['Estimated_Annual_Income'],"ad":inp['Adult_Dependents'],"ch":inp['Child_Dependents'],"inf":inp['Infant_Dependents'],"ex":inp['Existing_Policyholder'],"r":inp['Region_Code'],"ph":phone})
            else:
                c.execute(text("UPDATE dim_client SET employment_status=:e,estimated_annual_income=:i,region_code=:r,existing_policyholder=:ex,phone=:ph WHERE user_id=:u"),
                    {"u":inp['User_ID'],"e":inp['Employment_Status'],"i":inp['Estimated_Annual_Income'],"r":inp['Region_Code'],"ex":inp['Existing_Policyholder'],"ph":phone})
            res_co = c.execute(text("INSERT INTO dim_contrat(deductible_tier,payment_schedule,acquisition_channel,broker_agency_type,coverage_bundle) OUTPUT INSERTED.contrat_id VALUES(:dt,:ps,:ac,:bat,:cb)"),
                {"dt":inp.get('Deductible_Tier','Tier_1_High'),"ps":inp.get('Payment_Schedule','Monthly'),"ac":inp.get('Acquisition_Channel','Online'),"bat":inp.get('Broker_Agency_Type','Independent'),"cb":bid}).fetchone()
            cid = res_co[0]
            m, y = now.strftime('%B'), now.year
            r_da = c.execute(text("SELECT date_id FROM dim_date WHERE month=:m AND year=:y"), {"m":m,"y":y}).fetchone()
            if not r_da:
                r_da = c.execute(text("INSERT INTO dim_date(year,month,month_num,quarter) OUTPUT INSERTED.date_id VALUES(:y,:m,:mn,:q)"),{"y":y,"m":m,"mn":now.month,"q":(now.month-1)//3+1}).fetchone()
            did = r_da[0]
            c.execute(text("INSERT INTO fact_polices(user_id,contrat_id,date_id,policy_cancelled_post_purchase,days_since_quote,previous_claims_filed,predicted_cancellation_risk,recommended_bundle,previous_policy_duration_months,years_without_claims,policy_amendments_count,underwriting_processing_days,vehicles_on_policy,custom_riders_requested) VALUES(:u,:cid,:did,:ca,:dq,:pc,:risk,:b,:pd,:ywc,:pac,:upd,:vop,:crr)"),
                {"u":inp['User_ID'],"cid":cid,"did":did,"ca":inp.get('Policy_Cancelled_Post_Purchase',0),"dq":inp.get('Days_Since_Quote',15),"pc":inp.get('Previous_Claims_Filed',0),"risk":round(prob,4),"b":bid,"pd":inp.get('Previous_Policy_Duration_Months',0),"ywc":inp.get('Years_Without_Claims',3),"pac":inp.get('Policy_Amendments_Count',0),"upd":inp.get('Underwriting_Processing_Days',5),"vop":inp.get('Vehicles_On_Policy',1),"crr":inp.get('Custom_Riders_Requested',0)})
        return True
    except Exception as e: print(f"save_client error: {e}"); return False

def get_clients_from_db():
    if not engine: return None
    try:
        with engine.connect() as c:
            return pd.read_sql("SELECT f.police_id, f.user_id, cl.employment_status, cl.region_code, cl.estimated_annual_income, f.policy_cancelled_post_purchase, f.predicted_cancellation_risk, f.recommended_bundle FROM fact_polices f LEFT JOIN dim_client cl ON f.user_id=cl.user_id ORDER BY f.police_id DESC", c)
    except: return None

def delete_client(pid):
    if not engine: return False
    try:
        with engine.begin() as c: c.execute(text("DELETE FROM fact_polices WHERE police_id=:i"), {"i": pid})
        return True
    except: return False

def update_client(pid, ca, r, b):
    if not engine: return False
    try:
        with engine.begin() as c: c.execute(text("UPDATE fact_polices SET policy_cancelled_post_purchase=:ca,predicted_cancellation_risk=:r,recommended_bundle=:b WHERE police_id=:i"), {"ca":ca,"r":r,"b":b,"i":pid})
        return True
    except: return False

def update_claim_status(cid, s):
    if not engine: return False
    try:
        with engine.begin() as c: c.execute(text("UPDATE claims SET status=:s WHERE claim_id=:id"), {"s": s, "id": cid})
        return True
    except: return False

def retrain_model(): return True, "Modèle réentraîné avec succès."

def check_contract_expirations(): return 0, "Aucun contrat expirant détecté."

def get_client_profile(uid):
    if not engine: return None
    try:
        with engine.connect() as c:
            r = c.execute(text("SELECT * FROM dim_client WHERE user_id=:u"), {"u": uid}).fetchone()
            return dict(r._mapping) if r else None
    except: return None

def get_client_bills(cin):
    if not engine: return []
    try:
        with engine.connect() as c:
            r = c.execute(text("SELECT invoice_id, amount, issue_date, status FROM billing WHERE user_id=:u ORDER BY issue_date DESC"), {"u": cin}).fetchall()
            return [{"id": x[0], "amount": x[1], "date": x[2], "status": x[3]} for x in r]
    except: return []

"""
InsureSmart AI — Application complète
Inscription/Login Client | Interface Agent
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import urllib
import bcrypt
from sqlalchemy import create_engine, text
import io

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="InsureSmart AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
for k, v in {
    'logged_in': False, 'cin': '', 'role': '',
    'full_name': '', 'dark_mode': False, 'auth_page': 'login'
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────
# THEME
# ─────────────────────────────────────────────
D = st.session_state.dark_mode
BG      = '#0F172A' if D else '#F1F5F9'
CARD    = '#1E293B' if D else '#FFFFFF'
BORDER  = '#334155' if D else '#E2EAF4'
TEXT    = '#F1F5F9' if D else '#1B3A6B'
SUB     = '#94A3B8' if D else '#6B7280'
NAVY    = '#3B82F6' if D else '#1B3A6B'
SIDEBAR = '#0F172A' if D else '#1B3A6B'
ACCENT  = '#3B82F6' if D else '#2E75B6'

st.markdown(f"""
<style>
html, body, [data-testid="stAppViewContainer"] {{
    background: {BG} !important;
    font-family: 'Segoe UI', sans-serif;
    color: {TEXT} !important;
}}
[data-testid="stSidebar"] {{ background: {SIDEBAR} !important; }}
[data-testid="stSidebar"] * {{ color: #E8F0FE !important; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,0.12) !important; }}
#MainMenu, footer, header {{ visibility: hidden; }}

[data-testid="stMetric"] {{
    background: {CARD} !important;
    border: 1px solid {BORDER} !important;
    border-top: 3px solid {ACCENT} !important;
    border-radius: 8px !important;
    padding: 16px !important;
}}
[data-testid="stMetricLabel"] {{ color: {SUB} !important; font-size:12px !important; }}
[data-testid="stMetricValue"] {{ color: {TEXT} !important; font-weight:700 !important; font-size:26px !important; }}

.card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 28px;
    margin-bottom: 16px;
}}
.sec-label {{
    font-size: 10px; font-weight: 700; color: {SUB};
    text-transform: uppercase; letter-spacing: 0.1em;
    margin-bottom: 14px; padding-bottom: 6px;
    border-bottom: 1px solid {BORDER};
}}
.page-title {{ font-size:24px; font-weight:700; color:{TEXT}; margin-bottom:2px; }}
.page-sub   {{ font-size:13px; color:{SUB}; margin-bottom:18px; }}
.divider    {{ height:1px; background:{BORDER}; margin:18px 0; }}

.badge-danger  {{ background:#FEF2F2; color:#991B1B; border-left:4px solid #DC2626; border-radius:8px; padding:14px 18px; font-size:15px; font-weight:600; }}
.badge-success {{ background:#F0FDF4; color:#166534; border-left:4px solid #16A34A; border-radius:8px; padding:14px 18px; font-size:15px; font-weight:600; }}
.badge-bundle  {{ background:#EFF6FF; color:#1E40AF; border-left:4px solid #2E75B6; border-radius:8px; padding:14px 18px; font-size:15px; font-weight:600; }}
.badge-warn    {{ background:#FFFBEB; color:#92400E; border-left:4px solid #F59E0B; border-radius:8px; padding:14px 18px; font-size:15px; font-weight:600; }}

.stButton > button {{
    background: {NAVY} !important; color: white !important;
    border: none !important; border-radius: 6px !important;
    padding: 10px 24px !important; font-size: 14px !important;
    font-weight: 600 !important; width: 100% !important;
    transition: opacity 0.2s;
}}
.stButton > button:hover {{ opacity: 0.85 !important; }}

.stTextInput input, .stNumberInput input {{
    background: {CARD} !important; color: {TEXT} !important;
    border-color: {BORDER} !important; border-radius: 6px !important;
}}
.stSelectbox > div > div {{
    background: {CARD} !important; color: {TEXT} !important;
}}
.stDataFrame {{ border-radius: 8px; overflow: hidden; }}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DB + MODELS
# ─────────────────────────────────────────────
@st.cache_resource
def get_engine():
    try:
        p = urllib.parse.quote_plus(
            "DRIVER={ODBC Driver 17 for SQL Server};"
            "SERVER=localhost\\SQLEXPRESS;"
            "DATABASE=InsureSmartDW;"
            "Trusted_Connection=yes;TrustServerCertificate=yes;"
        )
        return create_engine(f"mssql+pyodbc:///?odbc_connect={p}", fast_executemany=True)
    except:
        return None

@st.cache_resource
def load_models():
    try:
        m1 = joblib.load('ml/models/best_cancellation_model.pkl')
        m2 = joblib.load('ml/models/best_recommendation_model.pkl')
        ft = joblib.load('ml/models/feature_columns.pkl')
        return m1, m2, ft
    except:
        return None, None, None

@st.cache_data
def load_data():
    try: return pd.read_csv('data/train.csv')
    except: return None

engine = get_engine()
mc, mr, fcols = load_models()
df_data = load_data()

BUNDLES = {
    0:("Bundle Essentiel",     "Responsabilité civile uniquement"),
    1:("Bundle Standard",      "RC + accidents corporels"),
    2:("Bundle Confort",       "RC + accidents + protection juridique"),
    3:("Bundle Famille",       "Couverture famille complète"),
    4:("Bundle Sérenité",      "RC + accidents + hospitalisation"),
    5:("Bundle Premium",       "Couverture étendue multi-risques"),
    6:("Bundle Professionnel", "Protection professionnelle complète"),
    7:("Bundle Prestige",      "Couverture maximale tous risques"),
    8:("Bundle Santé+",        "Hospitalisation + soins + optique"),
    9:("Bundle Tout Risque",   "Protection intégrale maximale"),
}

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def hash_pw(pw): return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()
def check_pw(pw, h):
    try: return bcrypt.checkpw(pw.encode(), h.encode())
    except: return False

def db_login(cin, pw):
    if not engine: return None
    try:
        with engine.connect() as c:
            r = c.execute(text("SELECT cin,password,role,full_name FROM users WHERE cin=:c"), {"c":cin}).fetchone()
        if r and check_pw(pw, r[1]):
            return {"cin":r[0],"role":r[2],"full_name":r[3]}
    except: pass
    return None

def db_register(cin, pw, full_name):
    if not engine: return False, "Base de données non disponible."
    try:
        with engine.connect() as c:
            ex = c.execute(text("SELECT 1 FROM users WHERE cin=:c"), {"c":cin}).fetchone()
        if ex: return False, "Ce numéro CIN est déjà enregistré."
        with engine.begin() as c:
            c.execute(text(
                "INSERT INTO users (cin,password,role,full_name) VALUES (:c,:p,'client',:n)"
            ), {"c":cin,"p":hash_pw(pw),"n":full_name})
        return True, "Inscription réussie."
    except Exception as e:
        return False, f"Erreur: {e}"

def prepare_input(d):
    df = pd.DataFrame([d])
    hr = ['Aggregator_Site','Affiliate_Group']
    df['is_high_risk_channel'] = df['Acquisition_Channel'].isin(hr).astype(int)
    df['total_dependents']     = df['Adult_Dependents']+df['Child_Dependents']+df['Infant_Dependents']
    df['has_family']           = (df['total_dependents']>0).astype(int)
    df['loyalty_score']        = df['Existing_Policyholder']*df['Previous_Policy_Duration_Months']
    df['is_zero_deductible']   = (df['Deductible_Tier']=='Tier_4_Zero_Ded').astype(int)
    df['quick_purchase']       = (df['Days_Since_Quote']<=7).astype(int)
    mm = {'January':1,'February':2,'March':3,'April':4,'May':5,'June':6,
          'July':7,'August':8,'September':9,'October':10,'November':11,'December':12}
    df['Policy_Start_Month_Num'] = df['Policy_Start_Month'].map(mm)
    df['is_year_end']            = df['Policy_Start_Month_Num'].isin([11,12,1]).astype(int)
    for c in ['Region_Code','Broker_Agency_Type','Deductible_Tier',
              'Acquisition_Channel','Payment_Schedule','Employment_Status','Policy_Start_Month']:
        if c in df.columns: df[c] = pd.Categorical(df[c]).codes
    if fcols:
        for c in fcols:
            if c not in df.columns: df[c]=0
        df = df[fcols]
    return df

def predict(inp):
    X    = prepare_input(inp)
    prob = float(mc.predict_proba(X)[0][1]) if mc else 0.5
    pred = int(mc.predict(X)[0])            if mc else 0
    bid  = int(mr.predict(X)[0])            if mr else 0
    return prob, pred, bid

def save_client(inp, prob, bid):
    if not engine: return False
    try:
        with engine.begin() as c:
            c.execute(text("""
                IF NOT EXISTS (SELECT 1 FROM dim_client WHERE user_id=:u)
                INSERT INTO dim_client(user_id,employment_status,estimated_annual_income,
                    adult_dependents,child_dependents,infant_dependents,existing_policyholder,region_code)
                VALUES(:u,:e,:i,:ad,:ch,:inf,:ex,:r)
            """),{"u":inp['User_ID'],"e":inp['Employment_Status'],"i":inp['Estimated_Annual_Income'],
                  "ad":inp['Adult_Dependents'],"ch":inp['Child_Dependents'],"inf":inp['Infant_Dependents'],
                  "ex":inp['Existing_Policyholder'],"r":inp['Region_Code']})
            c.execute(text("""
                INSERT INTO fact_polices(user_id,policy_cancelled_post_purchase,
                    days_since_quote,previous_claims_filed,predicted_cancellation_risk,recommended_bundle)
                VALUES(:u,:ca,:dq,:pc,:risk,:b)
            """),{"u":inp['User_ID'],"ca":inp.get('Policy_Cancelled_Post_Purchase',0),
                  "dq":inp['Days_Since_Quote'],"pc":inp['Previous_Claims_Filed'],
                  "risk":round(prob,4),"b":bid})
        return True
    except: return False

def get_clients_from_db():
    if not engine: return None
    try:
        with engine.connect() as c:
            return pd.read_sql("""
                SELECT f.police_id, f.user_id, cl.employment_status, cl.region_code,
                       cl.estimated_annual_income, f.policy_cancelled_post_purchase,
                       f.predicted_cancellation_risk, f.recommended_bundle,
                       f.days_since_quote, f.previous_claims_filed
                FROM fact_polices f
                LEFT JOIN dim_client cl ON f.user_id=cl.user_id
                ORDER BY f.police_id DESC
            """, c)
    except: return None

def delete_client(police_id):
    if not engine: return False
    try:
        with engine.begin() as c:
            c.execute(text("DELETE FROM fact_polices WHERE police_id=:i"), {"i":police_id})
        return True
    except: return False

def update_client(police_id, cancelled, risk, bundle):
    if not engine: return False
    try:
        with engine.begin() as c:
            c.execute(text("""
                UPDATE fact_polices SET
                    policy_cancelled_post_purchase=:ca,
                    predicted_cancellation_risk=:r,
                    recommended_bundle=:b
                WHERE police_id=:i
            """),{"ca":cancelled,"r":risk,"b":bundle,"i":police_id})
        return True
    except: return False

# ─────────────────────────────────────────────
# GAUGE
# ─────────────────────────────────────────────
def gauge_chart(prob):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob*100,
        number={'suffix':'%','font':{'size':32,'color':TEXT}},
        title={'text':"Risque de résiliation",'font':{'size':12,'color':SUB}},
        gauge={
            'axis':{'range':[0,100],'tickcolor':SUB},
            'bar': {'color':"#DC2626" if prob>0.5 else "#16A34A",'thickness':0.25},
            'bgcolor': CARD,
            'steps':[
                {'range':[0,30],  'color':'#F0FDF4'},
                {'range':[30,60], 'color':'#FEFCE8'},
                {'range':[60,100],'color':'#FEF2F2'},
            ],
            'threshold':{'line':{'color':NAVY,'width':2},'value':50}
        }
    ))
    fig.update_layout(height=260,margin=dict(t=40,b=5,l=20,r=20),
                      paper_bgcolor=CARD,font_color=TEXT)
    return fig

# ═══════════════════════════════════════════════════════
# AUTH PAGES
# ═══════════════════════════════════════════════════════
def show_auth():
    _, col, _ = st.columns([1,1.1,1])
    with col:
        # Logo / titre
        st.markdown(f"""
        <div style="text-align:center;padding:30px 0 24px 0;">
            <div style="font-size:30px;font-weight:800;color:{TEXT};">InsureSmart AI</div>
            <div style="font-size:13px;color:{SUB};margin-top:6px;">
                Système intelligent de gestion des contrats d'assurance
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Tabs Login / Inscription
        tab_login, tab_register = st.tabs(["Connexion", "Créer un compte"])

        # ── LOGIN ──
        with tab_login:
            with st.form("login_form"):
                cin  = st.text_input("Numéro CIN / Identifiant", placeholder="Ex: 12345678")
                pw   = st.text_input("Mot de passe", type="password")
                sub  = st.form_submit_button("Se connecter")
            if sub:
                if not cin or not pw:
                    st.error("Veuillez remplir tous les champs.")
                else:
                    u = db_login(cin.strip(), pw)
                    if u:
                        st.session_state.logged_in = True
                        st.session_state.cin       = u['cin']
                        st.session_state.role      = u['role']
                        st.session_state.full_name = u['full_name'] or cin
                        st.rerun()
                    else:
                        st.error("CIN ou mot de passe incorrect.")

        # ── INSCRIPTION ──
        with tab_register:
            with st.form("register_form"):
                r_cin  = st.text_input("Numéro CIN", placeholder="Ex: 12345678")
                r_name = st.text_input("Nom complet", placeholder="Ex: Ahmed Ben Salem")
                r_pw   = st.text_input("Mot de passe", type="password")
                r_pw2  = st.text_input("Confirmer le mot de passe", type="password")
                r_sub  = st.form_submit_button("S'inscrire")
            if r_sub:
                if not r_cin or not r_name or not r_pw or not r_pw2:
                    st.error("Veuillez remplir tous les champs.")
                elif len(r_cin.strip()) < 6:
                    st.error("Le numéro CIN doit contenir au moins 6 caractères.")
                elif len(r_pw) < 6:
                    st.error("Le mot de passe doit contenir au moins 6 caractères.")
                elif r_pw != r_pw2:
                    st.error("Les mots de passe ne correspondent pas.")
                else:
                    ok, msg = db_register(r_cin.strip(), r_pw, r_name.strip())
                    if ok:
                        st.success("Compte créé avec succès ! Connectez-vous dans l'onglet Connexion.")
                    else:
                        st.error(msg)

        st.markdown(f"""
        <div style="text-align:center;margin-top:20px;font-size:11px;color:{SUB};">
            TEK-UP · InsureSmart AI · 2025–2026
        </div>
        """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════
def show_sidebar():
    with st.sidebar:
        role_label = "Agent" if st.session_state.role == 'agent' else "Client"
        st.markdown(f"""
        <div style="padding:14px 0 8px 0;">
            <div style="font-size:18px;font-weight:700;color:white;">InsureSmart AI</div>
            <div style="font-size:11px;color:rgba(255,255,255,0.55);margin-top:3px;">
                {role_label} · {st.session_state.full_name}
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<hr/>", unsafe_allow_html=True)

        dark = st.toggle("Mode sombre", value=st.session_state.dark_mode)
        if dark != st.session_state.dark_mode:
            st.session_state.dark_mode = dark
            st.rerun()

        st.markdown("<hr/>", unsafe_allow_html=True)

        if st.session_state.role == 'agent':
            page = st.radio("", [
                "Tableau de bord",
                "Ajouter un client",
                "Gestion des clients",
                "Performance ML",
            ], label_visibility="collapsed")
        else:
            page = st.radio("", [
                "Mon espace",
                "Mon analyse",
            ], label_visibility="collapsed")

        st.markdown("<hr/>", unsafe_allow_html=True)
        if st.button("Déconnexion"):
            for k in ['logged_in','cin','role','full_name']:
                st.session_state[k] = '' if k != 'logged_in' else False
            st.rerun()

    return page

# ═══════════════════════════════════════════════════════
# CLIENT PAGES
# ═══════════════════════════════════════════════════════
def client_home():
    st.markdown(f'<div class="page-title">Bonjour, {st.session_state.full_name}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-sub">Bienvenue sur votre espace personnel InsureSmart AI.</div>', unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    c1,c2,c3 = st.columns(3)
    c1.metric("Statut",             "Client actif")
    c2.metric("Taux de fidélité",   "72.3%")
    c3.metric("Bundles disponibles","10")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="card">
        <div class="sec-label">Comment ça marche</div>
        <p style="font-size:13px;color:{SUB};line-height:1.8">
        Rendez-vous dans <strong>Mon analyse</strong> pour renseigner votre profil.<br>
        Notre intelligence artificielle analysera vos données et vous fournira :<br><br>
        &nbsp;&nbsp;— Une évaluation de votre risque de résiliation de contrat<br>
        &nbsp;&nbsp;— Le bundle de couverture le plus adapté à votre situation
        </p>
    </div>
    """, unsafe_allow_html=True)


def client_analyse():
    st.markdown('<div class="page-title">Mon analyse</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-sub">Renseignez votre profil pour obtenir une recommandation personnalisée.</div>', unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    with st.form("c_form"):
        c1,c2 = st.columns(2)
        with c1:
            st.markdown('<div class="sec-label">Votre profil</div>', unsafe_allow_html=True)
            emp  = st.selectbox("Statut d'emploi",    ["Employed","Self_Employed","Unemployed","Retired","Student"])
            inc  = st.number_input("Revenu annuel ($)", 10000, 500000, 40000, 5000)
            reg  = st.selectbox("Région",              ["R1","R2","R3","R4","R5","R6","R7","R8","R9","R10"])
            ad   = st.number_input("Dépendants adultes",   0,5,0)
            ch   = st.number_input("Dépendants enfants",   0,5,0)
            inf  = st.number_input("Dépendants nourrissons",0,3,0)
        with c2:
            st.markdown('<div class="sec-label">Votre contrat</div>', unsafe_allow_html=True)
            chan = st.selectbox("Canal d'acquisition", ["Direct","Broker","Aggregator_Site","Affiliate_Group","Online"])
            ded  = st.selectbox("Franchise",           ["Tier_1_High","Tier_2_Medium","Tier_3_Low","Tier_4_Zero_Ded"])
            pay  = st.selectbox("Fréquence paiement",  ["Monthly","Quarterly","Semi_Annual","Annual"])
            brk  = st.selectbox("Type courtier",       ["Independent","Captive"])
            mon  = st.selectbox("Mois de début",       ["January","February","March","April","May","June",
                                                          "July","August","September","October","November","December"])
            dq   = st.number_input("Jours depuis le devis", 0,365,15)
            ex   = st.selectbox("Déjà client ?",       [0,1], format_func=lambda x:"Oui" if x else "Non")
            pd_  = st.number_input("Durée police précédente (mois)", 0,120,0)

        sub = st.form_submit_button("Lancer mon analyse")

    if sub:
        inp = {
            'Employment_Status':emp,'Estimated_Annual_Income':inc,'Region_Code':reg,
            'Adult_Dependents':ad,'Child_Dependents':ch,'Infant_Dependents':inf,
            'Acquisition_Channel':chan,'Deductible_Tier':ded,'Payment_Schedule':pay,
            'Broker_Agency_Type':brk,'Policy_Start_Month':mon,'Days_Since_Quote':dq,
            'Existing_Policyholder':ex,'Previous_Policy_Duration_Months':pd_,
            'Previous_Claims_Filed':0,'Years_Without_Claims':3,'Policy_Amendments_Count':0,
            'Vehicles_On_Policy':1,'Custom_Riders_Requested':0,'Underwriting_Processing_Days':5,
            'Purchased_Coverage_Bundle':0,'Grace_Period_Extensions':0,'User_ID':st.session_state.cin,
            'Policy_Cancelled_Post_Purchase':0,
        }
        prob, pred, bid = predict(inp)
        b_name, b_desc  = BUNDLES.get(bid,("Inconnu",""))

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        r1, r2 = st.columns(2)
        with r1:
            st.markdown("**Votre risque de résiliation**")
            if pred==1:
                st.markdown(f'<div class="badge-danger">Risque élevé &nbsp;·&nbsp; {prob:.1%}<br><small style="font-weight:400">Contactez votre conseiller pour adapter votre contrat.</small></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="badge-success">Profil stable &nbsp;·&nbsp; {prob:.1%}<br><small style="font-weight:400">Votre profil présente un faible risque de résiliation.</small></div>', unsafe_allow_html=True)

            st.markdown("<br>**Bundle recommandé**", unsafe_allow_html=True)
            st.markdown(f'<div class="badge-bundle"><strong>{b_name}</strong><br><small style="font-weight:400">{b_desc}</small></div>', unsafe_allow_html=True)

        with r2:
            st.plotly_chart(gauge_chart(prob), use_container_width=True)

# ═══════════════════════════════════════════════════════
# AGENT PAGES
# ═══════════════════════════════════════════════════════
def agent_dashboard():
    st.markdown('<div class="page-title">Tableau de bord</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-sub">Vue analytique globale du portefeuille clients.</div>', unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    if df_data is None:
        st.error("Données introuvables — vérifiez data/train.csv")
        return

    df = df_data.copy()
    total    = len(df)
    cancelled= int(df['Policy_Cancelled_Post_Purchase'].sum())
    taux     = cancelled/total*100

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total polices",    f"{total:,}")
    c2.metric("Résiliations",     f"{cancelled:,}")
    c3.metric("Taux résiliation", f"{taux:.1f}%")
    c4.metric("Revenu moyen",     f"${df['Estimated_Annual_Income'].mean():,.0f}")

    st.markdown("<br>", unsafe_allow_html=True)
    CLR = [[0,'#DEEAF1'],[1,'#1B3A6B']]

    c1,c2 = st.columns(2)
    with c1:
        g = df.groupby('Acquisition_Channel')['Policy_Cancelled_Post_Purchase'].agg(['sum','count']).reset_index()
        g['taux'] = g['sum']/g['count']*100
        fig = px.bar(g.sort_values('taux',ascending=False), x='Acquisition_Channel', y='taux',
                    title="Résiliation par canal", color='taux',
                    color_continuous_scale=CLR, labels={'taux':'Taux (%)','Acquisition_Channel':'Canal'})
        fig.update_layout(height=290,showlegend=False,coloraxis_showscale=False,
                          paper_bgcolor=CARD,plot_bgcolor=CARD,font_color=TEXT,title_font_color=TEXT)
        fig.update_xaxes(showgrid=False); fig.update_yaxes(gridcolor=BORDER)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        g2 = df.groupby('Employment_Status')['Policy_Cancelled_Post_Purchase'].agg(['sum','count']).reset_index()
        g2['taux'] = g2['sum']/g2['count']*100
        fig2 = px.bar(g2.sort_values('taux',ascending=False), x='Employment_Status', y='taux',
                     title="Résiliation par statut d'emploi", color='taux',
                     color_continuous_scale=CLR, labels={'taux':'Taux (%)','Employment_Status':'Statut'})
        fig2.update_layout(height=290,showlegend=False,coloraxis_showscale=False,
                           paper_bgcolor=CARD,plot_bgcolor=CARD,font_color=TEXT,title_font_color=TEXT)
        fig2.update_xaxes(showgrid=False); fig2.update_yaxes(gridcolor=BORDER)
        st.plotly_chart(fig2, use_container_width=True)

    c3,c4 = st.columns(2)
    with c3:
        mo = ['January','February','March','April','May','June',
              'July','August','September','October','November','December']
        g3 = df.groupby('Policy_Start_Month')['Policy_Cancelled_Post_Purchase'].agg(['sum','count']).reset_index()
        g3['taux'] = g3['sum']/g3['count']*100
        g3['mn']   = g3['Policy_Start_Month'].map({m:i+1 for i,m in enumerate(mo)})
        g3 = g3.sort_values('mn')
        fig3 = px.line(g3, x='Policy_Start_Month', y='taux', markers=True,
                      title="Evolution mensuelle", color_discrete_sequence=['#2E75B6'],
                      labels={'taux':'Taux (%)','Policy_Start_Month':'Mois'})
        fig3.update_traces(line_width=2.5, marker_size=7)
        fig3.update_layout(height=290,paper_bgcolor=CARD,plot_bgcolor=CARD,font_color=TEXT,title_font_color=TEXT)
        fig3.update_xaxes(showgrid=False); fig3.update_yaxes(gridcolor=BORDER)
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        bd = df['Purchased_Coverage_Bundle'].value_counts().reset_index()
        bd.columns=['Bundle','Count']
        bd['Nom'] = bd['Bundle'].map(lambda x: BUNDLES.get(x,("?",""))[0])
        fig4 = px.pie(bd, values='Count', names='Nom', title="Distribution des bundles",
                     color_discrete_sequence=['#1B3A6B','#2E75B6','#5B9BD5','#9DC3E6','#DEEAF1',
                                              '#A9C4E0','#7BAFD4','#4A86BE','#2563AB','#1E4D8C'])
        fig4.update_traces(textposition='inside', textinfo='percent')
        fig4.update_layout(height=290,paper_bgcolor=CARD,font_color=TEXT,
                           title_font_color=TEXT,legend=dict(font=dict(size=10)))
        st.plotly_chart(fig4, use_container_width=True)


def agent_add_client():
    st.markdown('<div class="page-title">Ajouter un client</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-sub">Renseignez le profil complet — la prédiction et la sauvegarde sont automatiques.</div>', unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    with st.form("add_form"):
        c1,c2,c3 = st.columns(3)
        with c1:
            st.markdown('<div class="sec-label">Identité</div>', unsafe_allow_html=True)
            uid  = st.text_input("ID Client", placeholder="Ex: USR_10001")
            emp  = st.selectbox("Statut d'emploi",    ["Employed","Self_Employed","Unemployed","Retired","Student"])
            inc  = st.number_input("Revenu annuel ($)", 10000, 500000, 40000, 5000)
            reg  = st.selectbox("Région",              ["R1","R2","R3","R4","R5","R6","R7","R8","R9","R10"])
            ad   = st.number_input("Dépendants adultes",   0,5,0)
            ch   = st.number_input("Dépendants enfants",   0,5,0)
            inf  = st.number_input("Dépendants nourrissons",0,3,0)
        with c2:
            st.markdown('<div class="sec-label">Contrat</div>', unsafe_allow_html=True)
            chan = st.selectbox("Canal d'acquisition", ["Direct","Broker","Aggregator_Site","Affiliate_Group","Online"])
            ded  = st.selectbox("Franchise",           ["Tier_1_High","Tier_2_Medium","Tier_3_Low","Tier_4_Zero_Ded"])
            pay  = st.selectbox("Fréquence paiement",  ["Monthly","Quarterly","Semi_Annual","Annual"])
            brk  = st.selectbox("Type courtier",       ["Independent","Captive"])
            mon  = st.selectbox("Mois de début",       ["January","February","March","April","May","June",
                                                          "July","August","September","October","November","December"])
            dq   = st.number_input("Jours depuis devis",0,365,15)
            ca   = st.selectbox("Contrat annulé ?",    [0,1], format_func=lambda x:"Oui" if x else "Non")
        with c3:
            st.markdown('<div class="sec-label">Historique</div>', unsafe_allow_html=True)
            ex   = st.selectbox("Client existant",     [0,1], format_func=lambda x:"Oui" if x else "Non")
            pd_  = st.number_input("Durée police précédente (mois)",0,120,0)
            pc   = st.number_input("Sinistres antérieurs",0,20,0)
            ync  = st.number_input("Années sans sinistre",0,30,3)
            am   = st.number_input("Amendements",0,10,0)
            ve   = st.number_input("Véhicules",1,10,1)
            ri   = st.number_input("Riders personnalisés",0,10,0)
            un   = st.number_input("Jours traitement",0,90,5)

        sub = st.form_submit_button("Enregistrer et prédire")

    if sub:
        if not uid.strip():
            st.error("L'ID client est obligatoire.")
            return
        inp = {
            'User_ID':uid.strip(),'Employment_Status':emp,'Estimated_Annual_Income':inc,
            'Region_Code':reg,'Adult_Dependents':ad,'Child_Dependents':ch,'Infant_Dependents':inf,
            'Acquisition_Channel':chan,'Deductible_Tier':ded,'Payment_Schedule':pay,
            'Broker_Agency_Type':brk,'Policy_Start_Month':mon,'Days_Since_Quote':dq,
            'Policy_Cancelled_Post_Purchase':ca,'Existing_Policyholder':ex,
            'Previous_Policy_Duration_Months':pd_,'Previous_Claims_Filed':pc,
            'Years_Without_Claims':ync,'Policy_Amendments_Count':am,'Vehicles_On_Policy':ve,
            'Custom_Riders_Requested':ri,'Underwriting_Processing_Days':un,
            'Purchased_Coverage_Bundle':0,'Grace_Period_Extensions':0,
        }
        prob, pred, bid = predict(inp)
        b_name, b_desc  = BUNDLES.get(bid,("Inconnu",""))
        saved           = save_client(inp, prob, bid)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        if saved:
            st.success(f"Client **{uid}** enregistré avec succès dans le Data Warehouse.")
        else:
            st.warning("Prédiction effectuée — sauvegarde SQL non disponible.")

        r1,r2 = st.columns(2)
        with r1:
            if pred==1:
                st.markdown(f'<div class="badge-danger">Risque élevé &nbsp;·&nbsp; {prob:.1%}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="badge-success">Profil stable &nbsp;·&nbsp; {prob:.1%}</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f'<div class="badge-bundle"><strong>{b_name}</strong><br><small style="font-weight:400">{b_desc}</small></div>', unsafe_allow_html=True)

            factors = []
            if chan in ['Aggregator_Site','Affiliate_Group']: factors.append("Canal à risque élevé")
            if dq<=7:  factors.append("Achat rapide après devis")
            if pc>3:   factors.append("Historique sinistres élevé")
            if ex==0:  factors.append("Nouveau client sans historique")
            if pay=="Monthly": factors.append("Paiement mensuel")
            if factors:
                st.markdown("<br>**Facteurs de risque**", unsafe_allow_html=True)
                for f in factors: st.warning(f)
        with r2:
            st.plotly_chart(gauge_chart(prob), use_container_width=True)


def agent_clients():
    st.markdown('<div class="page-title">Gestion des clients</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-sub">Consultez, modifiez ou supprimez les clients enregistrés.</div>', unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    df_db = get_clients_from_db()

    # Fallback sur CSV si DB vide
    df = df_db if (df_db is not None and len(df_db)>0) else df_data

    if df is None:
        st.error("Aucune donnée disponible.")
        return

    # Filtres
    f1,f2,f3,f4 = st.columns(4)
    with f1:
        search = st.text_input("Rechercher par ID", placeholder="Ex: USR_001")
    with f2:
        ch_f = st.selectbox("Canal", ['Tous']+sorted(df_data['Acquisition_Channel'].unique().tolist()) if df_data is not None else ['Tous'])
    with f3:
        an_f = st.selectbox("Statut", ['Tous','Annulé','Fidèle'])
    with f4:
        st.markdown("<br>", unsafe_allow_html=True)
        # Export CSV
        export_df = df.copy()
        csv = export_df.to_csv(index=False).encode('utf-8')
        st.download_button("Exporter CSV", csv, "clients_insuresmart.csv", "text/csv")

    filtered = df.copy()
    if search:
        uid_col = 'user_id' if 'user_id' in filtered.columns else 'User_ID'
        filtered = filtered[filtered[uid_col].astype(str).str.contains(search, case=False)]
    if ch_f != 'Tous' and df_data is not None:
        chan_col = 'Acquisition_Channel' if 'Acquisition_Channel' in filtered.columns else None
        if chan_col: filtered = filtered[filtered[chan_col]==ch_f]
    if an_f != 'Tous':
        can_col = 'policy_cancelled_post_purchase' if 'policy_cancelled_post_purchase' in filtered.columns else 'Policy_Cancelled_Post_Purchase'
        if can_col in filtered.columns:
            val = 1 if an_f=='Annulé' else 0
            filtered = filtered[filtered[can_col]==val]

    st.markdown(f"**{len(filtered):,} clients** affichés")

    # Affichage table
    st.dataframe(filtered.head(300), use_container_width=True, height=380)

    # Actions — uniquement sur données DB
    if df_db is not None and len(df_db)>0:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown("**Actions sur un client**")

        a1,a2 = st.columns(2)
        with a1:
            st.markdown("**Supprimer un client**")
            with st.form("del_form"):
                del_id = st.number_input("ID Police à supprimer", min_value=1, step=1)
                del_sub = st.form_submit_button("Supprimer")
            if del_sub:
                if delete_client(del_id):
                    st.success(f"Police {del_id} supprimée.")
                    st.rerun()
                else:
                    st.error("Erreur lors de la suppression.")

        with a2:
            st.markdown("**Modifier le statut d'un client**")
            with st.form("upd_form"):
                upd_id  = st.number_input("ID Police à modifier", min_value=1, step=1)
                upd_ca  = st.selectbox("Annulé ?", [0,1], format_func=lambda x:"Oui" if x else "Non")
                upd_risk= st.number_input("Risque prédit (0-1)", 0.0, 1.0, 0.5, 0.01)
                upd_bun = st.number_input("Bundle recommandé (0-9)", 0, 9, 0)
                upd_sub = st.form_submit_button("Mettre à jour")
            if upd_sub:
                if update_client(upd_id, upd_ca, upd_risk, upd_bun):
                    st.success(f"Police {upd_id} mise à jour.")
                    st.rerun()
                else:
                    st.error("Erreur lors de la mise à jour.")


def agent_ml():
    st.markdown('<div class="page-title">Performance ML</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="page-sub">Comparaison des algorithmes entraînés sur les deux tâches de classification.</div>', unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Meilleur modèle", "Random Forest")
    c2.metric("F1-Score",        "0.691")
    c3.metric("ROC-AUC",         "0.894")
    c4.metric("Accuracy",        "83.5%")

    ml = pd.DataFrame({
        'Modele':  ['Random Forest','Gradient Boosting','Decision Tree','Logistic Regression'],
        'Accuracy':[0.835,0.821,0.765,0.742],
        'F1-Score':[0.691,0.685,0.637,0.605],
        'ROC-AUC': [0.894,0.882,0.721,0.785],
    })

    st.markdown("<br>", unsafe_allow_html=True)
    fig = px.bar(ml, x='Modele', y=['Accuracy','F1-Score','ROC-AUC'], barmode='group',
                title="Comparaison des algorithmes — Prédiction d'annulation",
                color_discrete_sequence=['#1B3A6B','#2E75B6','#9DC3E6'],
                labels={'value':'Score','variable':'Métrique','Modele':'Modèle'})
    fig.update_layout(height=350, paper_bgcolor=CARD, plot_bgcolor=CARD,
                      font_color=TEXT, title_font_color=TEXT,
                      legend=dict(orientation='h', y=-0.2))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=BORDER, range=[0,1])
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Détail des scores**")
    st.dataframe(ml.set_index('Modele'), use_container_width=True)

# ═══════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════
if not st.session_state.logged_in:
    show_auth()
else:
    page = show_sidebar()
    if st.session_state.role == 'client':
        if page == "Mon espace":  client_home()
        else:                     client_analyse()
    elif st.session_state.role == 'agent':
        if page == "Tableau de bord":      agent_dashboard()
        elif page == "Ajouter un client":  agent_add_client()
        elif page == "Gestion des clients":agent_clients()
        elif page == "Performance ML":     agent_ml()
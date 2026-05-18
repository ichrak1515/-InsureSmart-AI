"""
InsureSmart AI — Agent Routes (dashboard, add client, manage clients, ML perf)
"""

from flask import (Blueprint, render_template, request, session,
                   redirect, url_for, flash, Response)
import io

agent_bp = Blueprint('agent', __name__, url_prefix='/agent')


@agent_bp.before_request
def require_agent():
    if not session.get('logged_in'):
        return redirect(url_for('auth.login'))
    if session.get('role') != 'agent':
        return redirect(url_for('auth.login'))


# ─────────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────────
@agent_bp.route('/dashboard')
def dashboard():
    from utils import df_data, BUNDLES, get_dashboard_kpis

    kpis = get_dashboard_kpis()

    if df_data is None:
        flash("Données introuvables — vérifiez data/train.csv", "error")
        return render_template('agent/dashboard.html', stats=None, charts=None, kpis=kpis)

    df = df_data.copy()
    total = len(df)
    cancelled = int(df['Policy_Cancelled_Post_Purchase'].sum())
    taux = cancelled / total * 100 if total else 0
    avg_income = float(df['Estimated_Annual_Income'].mean())

    stats = {
        'total': total,
        'cancelled': cancelled,
        'taux': taux,
        'avg_income': avg_income,
    }

    # Chart data
    # 1) By channel
    g = df.groupby('Acquisition_Channel')['Policy_Cancelled_Post_Purchase'].agg(['sum', 'count']).reset_index()
    g['taux'] = g['sum'] / g['count'] * 100
    g = g.sort_values('taux', ascending=False)
    channel_data = [{'label': r['Acquisition_Channel'], 'value': round(r['taux'], 1)} for _, r in g.iterrows()]

    # 2) By employment
    g2 = df.groupby('Employment_Status')['Policy_Cancelled_Post_Purchase'].agg(['sum', 'count']).reset_index()
    g2['taux'] = g2['sum'] / g2['count'] * 100
    g2 = g2.sort_values('taux', ascending=False)
    emp_data = [{'label': r['Employment_Status'], 'value': round(r['taux'], 1)} for _, r in g2.iterrows()]

    # 3) Monthly trend
    months_order = ['January', 'February', 'March', 'April', 'May', 'June',
                    'July', 'August', 'September', 'October', 'November', 'December']
    month_map = {m: i for i, m in enumerate(months_order)}
    g3 = df.groupby('Policy_Start_Month')['Policy_Cancelled_Post_Purchase'].agg(['sum', 'count']).reset_index()
    g3['taux'] = g3['sum'] / g3['count'] * 100
    g3['order'] = g3['Policy_Start_Month'].map(month_map)
    g3 = g3.sort_values('order')
    monthly_data = [{'label': r['Policy_Start_Month'][:3], 'value': round(r['taux'], 1)} for _, r in g3.iterrows()]

    # 4) Bundle distribution
    bd = df['Purchased_Coverage_Bundle'].value_counts().reset_index()
    bd.columns = ['Bundle', 'Count']
    bundle_data = [{'label': BUNDLES.get(int(r['Bundle']), ("?", ""))[0], 'value': int(r['Count'])} for _, r in bd.iterrows()]

    charts = {
        'channel': channel_data,
        'employment': emp_data,
        'monthly': monthly_data,
        'bundles': bundle_data,
    }

    return render_template('agent/dashboard.html', stats=stats, charts=charts, kpis=kpis)


@agent_bp.route('/claims', methods=['GET', 'POST'])
def claims():
    from utils import get_all_claims, update_claim_status
    if request.method == 'POST':
        cid = request.form.get('claim_id')
        cstatus = request.form.get('status')
        from utils import update_claim_status, add_notification, engine
        if update_claim_status(cid, cstatus):
            # Send Professional Notifications (Email & SMS)
            try:
                from sqlalchemy import text
                with engine.connect() as c:
                    res_row = c.execute(text("SELECT user_id FROM claims WHERE claim_id=:i"), {"i": cid}).fetchone()
                    if res_row:
                        uid = res_row[0]
                        subject = f"Mise à jour Sinistre #{cid}"
                        body = f"Votre sinistre #{cid} est maintenant : {cstatus}."
                        add_notification(uid, body, title=subject)
            except Exception as e:
                print(f"Error notifying: {e}")
            flash(f"Sinistre #{cid} mis à jour.", "success")
        else:
            flash("Erreur lors de la mise à jour du sinistre.", "error")
        return redirect(url_for('agent.claims'))
    
    all_claims = get_all_claims()
    return render_template('agent/claims.html', claims=all_claims)
# ─────────────────────────────────────────────
# ADD CLIENT
# ─────────────────────────────────────────────
@agent_bp.route('/add-client', methods=['GET', 'POST'])
def add_client():
    result = None

    if request.method == 'POST':
        from utils import predict, save_client, BUNDLES

        uid = request.form.get('uid', '').strip()
        if not uid:
            flash("L'ID client est obligatoire.", "error")
            return render_template('agent/add_client.html', result=None)

        chan = request.form.get('chan', 'Direct')
        dq = int(request.form.get('dq', 15))
        pc = int(request.form.get('pc', 0))
        ex = int(request.form.get('ex', 0))
        pay = request.form.get('pay', 'Monthly')

        inp = {
            'User_ID': uid,
            'Employment_Status': request.form.get('emp', 'Employed'),
            'Estimated_Annual_Income': int(request.form.get('inc', 40000)),
            'Region_Code': request.form.get('reg', 'R1'),
            'Adult_Dependents': int(request.form.get('ad', 0)),
            'Child_Dependents': int(request.form.get('ch_dep', 0)),
            'Infant_Dependents': int(request.form.get('inf', 0)),
            'Acquisition_Channel': chan,
            'Deductible_Tier': request.form.get('ded', 'Tier_1_High'),
            'Payment_Schedule': pay,
            'Broker_Agency_Type': request.form.get('brk', 'Independent'),
            'Policy_Start_Month': request.form.get('mon', 'January'),
            'Days_Since_Quote': dq,
            'Policy_Cancelled_Post_Purchase': int(request.form.get('ca', 0)),
            'Existing_Policyholder': ex,
            'Previous_Policy_Duration_Months': int(request.form.get('pd', 0)),
            'Previous_Claims_Filed': pc,
            'Years_Without_Claims': int(request.form.get('ync', 3)),
            'Policy_Amendments_Count': int(request.form.get('am', 0)),
            'Vehicles_On_Policy': int(request.form.get('ve', 1)),
            'Custom_Riders_Requested': int(request.form.get('ri', 0)),
            'Underwriting_Processing_Days': int(request.form.get('un', 5)),
            'Purchased_Coverage_Bundle': 0,
            'Grace_Period_Extensions': 0,
        }

        prob, pred, bid = predict(inp)
        b_name, b_desc = BUNDLES.get(bid, ("Inconnu", ""))
        
        password = request.form.get('password', 'InsureSmart123')
        phone = request.form.get('phone', '')
        email = request.form.get('email', '').strip()
        saved = save_client(inp, prob, bid, password, phone, email)

        # Risk factors
        factors = []
        if chan in ['Aggregator_Site', 'Affiliate_Group']:
            factors.append("Canal à risque élevé")
        if dq <= 7:
            factors.append("Achat rapide après devis")
        if pc > 3:
            factors.append("Historique sinistres élevé")
        if ex == 0:
            factors.append("Nouveau client sans historique")
        if pay == "Monthly":
            factors.append("Paiement mensuel")

        result = {
            'uid': uid,
            'prob': prob,
            'pred': pred,
            'bundle_name': b_name,
            'bundle_desc': b_desc,
            'saved': saved,
            'factors': factors,
        }

    return render_template('agent/add_client.html', result=result)


# ─────────────────────────────────────────────
# MANAGE CLIENTS
# ─────────────────────────────────────────────
@agent_bp.route('/clients')
def clients():
    from utils import get_clients_from_db, df_data

    search = request.args.get('search', '').strip()
    channel = request.args.get('channel', '').strip()
    status = request.args.get('status', '').strip()

    df_db = get_clients_from_db()
    has_db_data = df_db is not None and len(df_db) > 0

    if has_db_data:
        df = df_db
    elif df_data is not None:
        df = df_data
    else:
        return render_template('agent/clients.html', clients=[], has_db_data=False,
                               channels=[], search=search, channel=channel, status=status)

    # Apply filters
    filtered = df.copy()

    if search:
        uid_col = 'user_id' if 'user_id' in filtered.columns else 'User_ID'
        if uid_col in filtered.columns:
            filtered = filtered[filtered[uid_col].astype(str).str.contains(search, case=False)]

    if channel:
        chan_col = 'Acquisition_Channel' if 'Acquisition_Channel' in filtered.columns else None
        if chan_col and chan_col in filtered.columns:
            filtered = filtered[filtered[chan_col] == channel]

    if status:
        can_col = 'policy_cancelled_post_purchase' if 'policy_cancelled_post_purchase' in filtered.columns else 'Policy_Cancelled_Post_Purchase'
        if can_col in filtered.columns:
            val = 1 if status == 'cancelled' else 0
            filtered = filtered[filtered[can_col] == val]

    # Get channel list for filter dropdown
    if df_data is not None and 'Acquisition_Channel' in df_data.columns:
        channels = sorted([str(c) for c in df_data['Acquisition_Channel'].dropna().unique().tolist()])
    else:
        channels = []

    # Convert to list of dicts for template
    clients_list = filtered.head(300).to_dict('records')

    from utils import get_clients_from_db, df_data, REGIONS_TN

    return render_template('agent/clients.html',
                           clients=clients_list, has_db_data=has_db_data,
                           channels=channels, search=search, channel=channel, status=status,
                           regions_tn=REGIONS_TN)


@agent_bp.route('/clients/delete', methods=['POST'])
def delete_client_route():
    from utils import delete_client
    police_id = int(request.form.get('police_id', 0))
    if delete_client(police_id):
        flash(f"Police {police_id} supprimée.", "success")
    else:
        flash("Erreur lors de la suppression.", "error")
    return redirect(url_for('agent.clients'))


@agent_bp.route('/clients/update', methods=['POST'])
def update_client_route():
    from utils import update_client
    police_id = int(request.form.get('police_id', 0))
    cancelled = int(request.form.get('cancelled', 0))
    risk = float(request.form.get('risk', 0.5))
    bundle = int(request.form.get('bundle', 0))
    if update_client(police_id, cancelled, risk, bundle):
        flash(f"Police {police_id} mise à jour.", "success")
    else:
        flash("Erreur lors de la mise à jour.", "error")
    return redirect(url_for('agent.clients'))


@agent_bp.route('/clients/export')
def export_csv():
    from utils import get_clients_from_db, df_data

    df_db = get_clients_from_db()
    df = df_db if (df_db is not None and len(df_db) > 0) else df_data

    if df is None:
        flash("Aucune donnée disponible.", "error")
        return redirect(url_for('agent.clients'))

    csv_data = df.to_csv(index=False)
    return Response(
        csv_data,
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=clients_insuresmart.csv'}
    )


# ─────────────────────────────────────────────
# ML PERFORMANCE
# ─────────────────────────────────────────────
@agent_bp.route('/ml/retrain', methods=['POST'])
def retrain_model_route():
    from utils import retrain_model
    success, message = retrain_model()
    if success:
        flash(message, "success")
    else:
        flash(message, "error")
    return redirect(url_for('agent.ml_page'))

@agent_bp.route('/check-expirations', methods=['POST'])
def check_expirations():
    from utils import check_contract_expirations
    count, message = check_contract_expirations()
    if count > 0:
        flash(message, "success")
    else:
        flash("Aucun contrat n'expire dans les 2 prochains mois pour le moment.", "info")
    return redirect(url_for('agent.dashboard'))

@agent_bp.route('/ml')
def ml_performance():
    ml_data = [
        {'name': 'Random Forest',       'accuracy': 0.835, 'f1': 0.691, 'roc_auc': 0.894},
        {'name': 'Gradient Boosting',   'accuracy': 0.821, 'f1': 0.685, 'roc_auc': 0.882},
        {'name': 'Decision Tree',       'accuracy': 0.765, 'f1': 0.637, 'roc_auc': 0.721},
        {'name': 'Logistic Regression', 'accuracy': 0.742, 'f1': 0.605, 'roc_auc': 0.785},
    ]
    return render_template('agent/ml.html', ml_data=ml_data)
@agent_bp.route('/client/<user_id>')
def client_detail(user_id):
    from utils import get_client_profile, get_client_contracts, get_client_claims, get_client_bills, BUNDLES
    
    profile = get_client_profile(user_id)
    if not profile:
        flash(f"Client {user_id} introuvable.", "error")
        return redirect(url_for('agent.clients'))
    
    contracts = get_client_contracts(user_id)
    # Enrich contracts
    for c in contracts:
        bname, _ = BUNDLES.get(c['bundle'], ("Inconnu", ""))
        c['bundle_name'] = bname

    claims_list = get_client_claims(user_id)
    bills = get_client_bills(user_id)
    
    return render_template('agent/client_detail.html', 
                           profile=profile, 
                           contracts=contracts, 
                           claims=claims_list, 
                           bills=bills)

@agent_bp.route('/api/stats')
def api_stats():
    from utils import engine
    from sqlalchemy import text
    try:
        with engine.connect() as c:
            total_clients = c.execute(text("SELECT COUNT(*) FROM dim_client")).scalar() or 0
            active_claims = c.execute(text("SELECT COUNT(*) FROM claims WHERE status NOT LIKE '%Rembours%'")).scalar() or 0
            avg_risk = c.execute(text("SELECT AVG(predicted_cancellation_risk) FROM fact_polices")).scalar() or 0
            
            bundle_res = c.execute(text("SELECT recommended_bundle, COUNT(*) FROM fact_polices GROUP BY recommended_bundle")).fetchall()
            bundle_counts = [0, 0, 0]
            for r in bundle_res:
                try:
                    idx = int(r[0])
                    if 0 <= idx < 3: bundle_counts[idx] = r[1]
                except: continue
                
        return {
            "total_clients": total_clients,
            "active_claims": active_claims,
            "avg_risk": float(avg_risk),
            "bundle_counts": bundle_counts,
            "churn_labels": ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
            "churn_data": [0.22, 0.19, 0.25, 0.21, 0.18, float(avg_risk)]
        }
    except Exception as e:
        return {"error": str(e)}, 500

@agent_bp.route('/api/new_claims_count')
def new_claims_count():
    from utils import engine
    from sqlalchemy import text
    try:
        with engine.connect() as c:
            count = c.execute(text("SELECT COUNT(*) FROM claims WHERE status = 'En cours d''analyse'")).scalar() or 0
        return {"count": count}
    except:
        return {"count": 0}

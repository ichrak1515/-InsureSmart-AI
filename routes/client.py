"""
InsureSmart AI — Client Routes (dashboard, analyse)
"""

from flask import Blueprint, render_template, request, session, redirect, url_for

client_bp = Blueprint('client', __name__, url_prefix='/client')


@client_bp.before_request
def require_client():
    if not session.get('logged_in'):
        return redirect(url_for('auth.login'))
    if session.get('role') != 'client':
        return redirect(url_for('auth.login'))


@client_bp.route('/dashboard')
def dashboard():
    return render_template('client/dashboard.html')


@client_bp.route('/notifications')
def notifications():
    if 'cin' not in session: return redirect(url_for('auth.login'))
    from utils import get_notifications, mark_notifications_as_read
    uid = session['cin']
    notifs = get_notifications(uid)
    mark_notifications_as_read(uid)
    return render_template('client/notifications.html', notifications=notifs)

@client_bp.route('/analyse', methods=['GET', 'POST'])
def analyse():
    result = None

    if request.method == 'POST':
        from utils import predict, BUNDLES

        inp = {
            'Employment_Status': request.form.get('emp', 'Employed'),
            'Estimated_Annual_Income': int(request.form.get('inc', 40000)),
            'Region_Code': request.form.get('reg', 'R1'),
            'Adult_Dependents': int(request.form.get('ad', 0)),
            'Child_Dependents': int(request.form.get('ch', 0)),
            'Infant_Dependents': int(request.form.get('inf', 0)),
            'Acquisition_Channel': 'Online',
            'Deductible_Tier': request.form.get('ded', 'Tier_1_High'),
            'Payment_Schedule': request.form.get('pay', 'Monthly'),
            'Broker_Agency_Type': 'Independent',
            'Policy_Start_Month': 'January',
            'Days_Since_Quote': int(request.form.get('dq', 15)),
            'Existing_Policyholder': int(request.form.get('ex', 0)),
            'Previous_Policy_Duration_Months': int(request.form.get('pd', 0)),
            'Previous_Claims_Filed': int(request.form.get('pc', 0)),
            'Years_Without_Claims': 3,
            'Policy_Amendments_Count': 0,
            'Vehicles_On_Policy': int(request.form.get('ve', 1)),
            'Custom_Riders_Requested': 0,
            'Underwriting_Processing_Days': 5,
            'Purchased_Coverage_Bundle': 0,
            'Grace_Period_Extensions': 0,
            'User_ID': session.get('cin', ''),
            'Policy_Cancelled_Post_Purchase': 0,
        }

        prob, pred, bid = predict(inp)
        b_name, b_desc = BUNDLES.get(bid, ("Inconnu", ""))

        result = {
            'prob': prob,
            'pred': pred,
            'bundle_name': b_name,
            'bundle_desc': b_desc,
        }

    return render_template('client/analyse.html', result=result)

@client_bp.route('/subscribe', methods=['POST'])
def subscribe():
    from utils import predict, save_client
    # Recreate inp from the hidden fields or form
    inp = {
        'Employment_Status': request.form.get('emp', 'Employed'),
        'Estimated_Annual_Income': int(request.form.get('inc', 40000)),
        'Region_Code': request.form.get('reg', 'R1'),
        'Adult_Dependents': int(request.form.get('ad', 0)),
        'Child_Dependents': int(request.form.get('ch', 0)),
        'Infant_Dependents': int(request.form.get('inf', 0)),
        'Acquisition_Channel': 'Online',
        'Deductible_Tier': request.form.get('ded', 'Tier_1_High'),
        'Payment_Schedule': request.form.get('pay', 'Monthly'),
        'Broker_Agency_Type': 'Independent',
        'Policy_Start_Month': 'January',
        'Days_Since_Quote': int(request.form.get('dq', 15)),
        'Existing_Policyholder': int(request.form.get('ex', 0)),
        'Previous_Policy_Duration_Months': int(request.form.get('pd', 0)),
        'Previous_Claims_Filed': int(request.form.get('pc', 0)),
        'Years_Without_Claims': 3,
        'Policy_Amendments_Count': 0,
        'Vehicles_On_Policy': int(request.form.get('ve', 1)),
        'Custom_Riders_Requested': 0,
        'Underwriting_Processing_Days': 5,
        'Purchased_Coverage_Bundle': 0,
        'Grace_Period_Extensions': 0,
        'User_ID': session.get('cin', ''),
        'Policy_Cancelled_Post_Purchase': 0,
    }
    prob, pred, bid = predict(inp)
    if save_client(inp, prob, bid):
        from flask import flash
        from utils import get_agent_ids, add_notification
        
        # ── Notification Agent si risque élevé ──
        if prob > 0.6:
            agent_ids = get_agent_ids()
            for aid in agent_ids:
                add_notification(
                    aid, 
                    f"Nouveau client {session.get('cin')} présente un risque de résiliation élevé ({round(prob*100)}%).",
                    "Alerte Risque Churn"
                )
        
        flash("Félicitations ! Votre souscription a bien été enregistrée.", "success")
    else:
        from flask import flash
        flash("Erreur lors de la souscription.", "error")
    return redirect(url_for('client.contracts'))


@client_bp.route('/contracts')
def contracts():
    from utils import get_client_contracts, BUNDLES
    cin = session.get('cin')
    contracts_db = get_client_contracts(cin)
    # enrich with bundle info
    enriched = []
    for c in contracts_db:
        bname, bdesc = BUNDLES.get(c['bundle'], ("Inconnu", ""))
        c['bundle_name'] = bname
        c['bundle_desc'] = bdesc
        enriched.append(c)
    return render_template('client/contracts.html', contracts=enriched)


@client_bp.route('/claims', methods=['GET', 'POST'])
def claims():
    from flask import flash
    from utils import submit_claim, get_client_claims
    cin = session.get('cin')
    
    if request.method == 'POST':
        ctype = request.form.get('type')
        cdate = request.form.get('date')
        cdesc = request.form.get('desc')
        photos = request.files.getlist('photos')
        
        print(f"DEBUG: Claim submit - Type: {ctype}, Files received: {len(photos)}")
        for p in photos:
            print(f"  - File: {p.filename}")

        dl_result = None
        photo_path = None
        fraud_score = 0.0
        fraud_reason = ""
        image_hash = None

        try:
            if ctype == 'auto_accident' and photos and photos[0].filename != '':
                from werkzeug.utils import secure_filename
                import os
                import hashlib
                
                upload_folder = os.path.join('static', 'uploads', 'claims')
                os.makedirs(upload_folder, exist_ok=True)
                filename = secure_filename(photos[0].filename)
                full_path = os.path.join(upload_folder, filename)
                photos[0].save(full_path)
                photo_path = f"static/uploads/claims/{filename}"
                
                # ── Calcul du Hash de l'image (Détection de doublons) ──
                with open(full_path, "rb") as f:
                    image_hash = hashlib.sha256(f.read()).hexdigest()
                
                from utils import check_image_duplicate
                existing_claim_id = check_image_duplicate(image_hash)
                
                if existing_claim_id:
                    fraud_score = 1.0
                    fraud_reason = f"ALERTE ROUGE : IMAGE DÉJÀ UTILISÉE DANS LE SINISTRE #{existing_claim_id} (TENTATIVE DE DOUBLON)"
                else:
                    # ── Model IA: Analyse de responsabilité ──
                    from utils import analyze_accident_photos
                    dl_result = analyze_accident_photos()
                    if dl_result:
                        cdesc += f"\n\n[IA] : {dl_result['summary']}"

                    # ── Dual-Model Fraud Detection ──
                    try:
                        from ml.fraud_detection import run_fraud_detection
                        fraud_result = run_fraud_detection(cdesc, full_path)
                        fraud_score = fraud_result.get('fraud_score', 0.0)
                        if fraud_result.get('issues'):
                            fraud_reason = " | ".join(fraud_result['issues'])
                    except Exception as fraud_err:
                        print(f"[FRAUD] Erreur détection fraude: {fraud_err}")

        except Exception as e:
            print(f"[CLAIMS] Erreur traitement photo: {e}")
            photo_path = None

        reimb = dl_result['reimbursement'] if dl_result else 0
        if fraud_score >= 1.0: reimb = 0 # No reimbursement for blatant fraud
        
        if submit_claim(cin, ctype, cdate, cdesc, photo_path, reimb, fraud_score, fraud_reason, image_hash):
            if fraud_score >= 1.0:
                flash("⚠️ Votre déclaration a été mise en attente pour vérification de sécurité approfondie.", "warning")
            elif fraud_score > 0.2:
                flash(f"⚠️ Alerte fraude détectée (score: {round(fraud_score*100)}%) — L'agent sera notifié.", "warning")
            elif dl_result:
                flash(f"Analyse IA : {dl_result['summary']} - Remboursement : {reimb} DT", "info")
            
            flash("Déclaration envoyée avec succès.", "success")
        else:
            flash("Erreur lors de l'envoi.", "error")
        return redirect(url_for('client.claims'))
        
    claims_list = get_client_claims(cin)
    return render_template('client/claims.html', claims=claims_list)


@client_bp.route('/billing')
def billing():
    from utils import get_client_bills
    cin = session.get('cin')
    bills = get_client_bills(cin)
    return render_template('client/billing.html', bills=bills)

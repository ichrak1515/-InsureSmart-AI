"""
InsureSmart AI — Flask Application Server
Inscription/Login Client | Interface Agent
"""

from flask import Flask, session, redirect, url_for, request, jsonify, render_template

# ─────────────────────────────────────────────
# APP CONFIG
# ─────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = 'insuresmart-secret-key-2025-flask'
app.config['SESSION_PERMANENT'] = False

app.config['SESSION_PERMANENT'] = False

# ─────────────────────────────────────────────
# REGISTER BLUEPRINTS
# ─────────────────────────────────────────────
from routes.auth import auth_bp
from routes.client import client_bp
from routes.agent import agent_bp

app.register_blueprint(auth_bp)
app.register_blueprint(client_bp)
app.register_blueprint(agent_bp)

# ─────────────────────────────────────────────
# ROOT ROUTE
# ─────────────────────────────────────────────
@app.route('/')
def index():
    if session.get('logged_in'):
        if session.get('role') == 'agent':
            return redirect(url_for('agent.dashboard'))
        return redirect(url_for('client.dashboard'))
    return render_template('landing.html')

# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────
@app.context_processor
def inject_notifications():
    if 'cin' in session:
        from utils import get_notifications
        notifs = get_notifications(session['cin'])
        unread_count = len([n for n in notifs if not n['is_read']])
        return dict(notifications=notifs, unread_count=unread_count)
    return dict(notifications=[], unread_count=0)

@app.route('/api/chatbot', methods=['POST'])
def chatbot():
    data = request.get_json()
    msg = data.get('message', '').lower()
    
    # Simple NLP rules
    if 'sinistre' in msg or 'accident' in msg:
        reply = "Pour déclarer un sinistre, allez dans l'onglet 'Mes Sinistres'. N'oubliez pas d'inclure des photos pour l'analyse IA !"
    elif 'contrat' in msg or 'offre' in msg:
        reply = "Vous pouvez consulter vos contrats dans l'onglet 'Mes Contrats'. Nous proposons des offres Essentiel, Confort et Premium."
    elif 'remboursement' in msg or 'argent' in msg:
        reply = "Le remboursement dépend de l'analyse de responsabilité faite par notre IA de Deep Learning sur vos photos d'accident."
    elif 'bonjour' in msg or 'salut' in msg:
        reply = "Bonjour ! Je suis l'assistant InsureSmart AI. Comment puis-je vous aider ?"
    else:
        reply = "Je suis encore en apprentissage, mais je peux vous aider pour vos sinistres, contrats ou remboursements. Posez-moi une question précise !"
        
    return jsonify({"reply": reply})

@app.route('/client/download-contract/<int:id>')
def download_contract(id):
    from fpdf import FPDF
    import io
    from flask import send_file

    # Création du PDF
    pdf = FPDF()
    pdf.add_page()
    
    # Header
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="INSURESMART AI - CONTRAT OFFICIEL", ln=True, align='C')
    pdf.ln(10)
    
    # Contenu
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=f"Numero de Contrat : #{id}", ln=True)
    pdf.cell(200, 10, txt=f"Client : {session.get('full_name', 'Client InsureSmart')}", ln=True)
    pdf.cell(200, 10, txt=f"Date de generation : 10/05/2026", ln=True)
    pdf.ln(10)
    
    pdf.multi_cell(0, 10, txt="Ce document certifie que vous êtes couvert par les services de InsureSmart AI.\nCe contrat est généré automatiquement par notre intelligence artificielle après analyse de votre profil de risque.")
    
    pdf.ln(20)
    pdf.set_font("Arial", 'I', 10)
    pdf.cell(200, 10, txt="Document certifie conforme - InsureSmart AI 2026", ln=True, align='C')

    # Sortie du PDF
    # fpdf's output('S') returns a string in latin-1, so we encode it.
    pdf_content = pdf.output(dest='S').encode('latin-1')
    
    return send_file(
        io.BytesIO(pdf_content),
        mimetype='application/pdf',
        as_attachment=True,
        download_name=f"Contrat_InsureSmart_{id}.pdf"
    )

if __name__ == '__main__':
    app.run(debug=True, port=5001, use_reloader=False)
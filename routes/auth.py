"""
InsureSmart AI — Auth Routes (login, register, logout)
"""

from flask import Blueprint, render_template, request, redirect, url_for, session, flash

auth_bp = Blueprint('auth', __name__)


@auth_bp.route('/notifications/clear')
def clear_notifications():
    if 'cin' in session:
        from utils import mark_notifications_as_read
        mark_notifications_as_read(session['cin'])
    return redirect(request.referrer or url_for('auth.login'))

@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if session.get('logged_in'):
        if session.get('role') == 'agent':
            return redirect(url_for('agent.dashboard'))
        return redirect(url_for('client.dashboard'))

    if request.method == 'POST':
        cin = request.form.get('cin', '').strip()
        pw = request.form.get('password', '')

        if not cin or not pw:
            flash('Veuillez remplir tous les champs.', 'error')
            return render_template('login.html')

        from utils import db_login
        user = db_login(cin, pw)
        if user:
            session['logged_in'] = True
            session['cin'] = user['cin']
            session['role'] = user['role']
            session['full_name'] = user['full_name'] or cin
            if user['role'] == 'agent':
                return redirect(url_for('agent.dashboard'))
            return redirect(url_for('client.dashboard'))
        else:
            flash('CIN ou mot de passe incorrect.', 'error')

    return render_template('login.html')


@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    if session.get('logged_in'):
        return redirect(url_for('client.dashboard'))

    if request.method == 'POST':
        cin = request.form.get('cin', '').strip()
        name = request.form.get('full_name', '').strip()
        pw = request.form.get('password', '')
        pw2 = request.form.get('password2', '')

        if not cin or not name or not pw or not pw2:
            flash('Veuillez remplir tous les champs.', 'error')
        elif len(pw) < 6:
            flash('Le mot de passe doit contenir au moins 6 caractères.', 'error')
        elif pw != pw2:
            flash('Les mots de passe ne correspondent pas.', 'error')
        else:
            from utils import db_register
            if db_register(cin, name, pw):
                flash('Compte créé avec succès ! Connectez-vous.', 'success')
                return redirect(url_for('auth.login'))
            else:
                flash('Ce CIN est déjà enregistré.', 'error')

    return render_template('register.html')

@auth_bp.route('/change-password', methods=['GET', 'POST'])
def change_password():
    if not session.get('logged_in'):
        return redirect(url_for('auth.login'))

    if request.method == 'POST':
        pw = request.form.get('password', '')
        pw2 = request.form.get('password2', '')

        if not pw or not pw2:
            flash('Veuillez remplir tous les champs.', 'error')
        elif len(pw) < 6:
            flash('Le mot de passe doit contenir au moins 6 caractères.', 'error')
        elif pw != pw2:
            flash('Les mots de passe ne correspondent pas.', 'error')
        else:
            from utils import update_password
            if update_password(session['cin'], pw):
                flash('Mot de passe mis à jour avec succès !', 'success')
                return redirect(url_for('client.dashboard' if session['role'] == 'client' else 'agent.dashboard'))
            else:
                flash('Erreur lors de la mise à jour.', 'error')

    return render_template('change_password.html')


@auth_bp.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('auth.login'))

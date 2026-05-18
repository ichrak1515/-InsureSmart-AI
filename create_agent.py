import utils
from sqlalchemy import text

utils.db_register('agent123', 'agent123', 'Agent Test')
with utils.engine.begin() as c:
    c.execute(text("UPDATE users SET role='agent' WHERE cin='agent123'"))
print("Compte agent créé avec succès: CIN=agent123, MDP=agent123")

# 🛡️ InsureSmart AI

> Système intelligent de prédiction d'annulation et de recommandation de contrats d'assurance

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?logo=scikit-learn)
![Power BI](https://img.shields.io/badge/Dashboard-Power%20BI-yellow?logo=powerbi)
![Status](https://img.shields.io/badge/Status-En%20développement-green)

---

## 📌 Problématique

Les compagnies d'assurance subissent des pertes importantes lorsqu'un client annule son contrat après achat. Ce projet propose un **système IA à deux axes** pour anticiper ces annulations et recommander le contrat le plus adapté à chaque profil client.

---

## 🎯 Objectifs

| Modèle | Tâche | Type |
|--------|-------|------|
| **Modèle 1** | Prédire si un client va annuler son contrat | Classification binaire |
| **Modèle 2** | Recommander le bundle de couverture optimal | Classification multi-classe |

---

## 🏗️ Architecture du Projet

```
insuresmart-ai/
│
├── 📁 data/
│   ├── train.csv                   # Données d'entraînement (60 868 clients)
│   ├── test.csv                    # Données de test (15 218 clients)
│   └── processed/                  # Données après ETL
│
├── 📁 etl/
│   └── etl_pipeline.py             # Pipeline complet: nettoyage + feature engineering
│
├── 📁 ml/
│   ├── train_models.py             # Entraînement + comparaison des modèles
│   ├── models/                     # Modèles sauvegardés (.pkl)
│   └── results/                    # Métriques + graphiques comparatifs
│
├── 📁 sql/
│   └── data_warehouse.sql          # Schéma DW + vues analytiques Power BI
│
├── 📁 dashboard/
│   └── powerbi_guide.md            # Guide de connexion Power BI
│
├── 📁 notebooks/
│   └── EDA.ipynb                   # Analyse exploratoire des données
│
└── README.md
```

---

## 📊 Dataset

- **Source:** Données internes de compagnie d'assurance
- **Volume:** 60 868 entrées (train) + 15 218 (test)
- **Features:** 27 variables (démographiques, contractuelles, comportementales)
- **Target 1:** `Policy_Cancelled_Post_Purchase` (27.7% de taux d'annulation)
- **Target 2:** `Purchased_Coverage_Bundle` (10 types de contrats)

### Variables clés

| Feature | Description |
|---------|-------------|
| `Acquisition_Channel` | Canal d'acquisition (Aggregator, Broker, Direct...) |
| `Deductible_Tier` | Niveau de franchise (Tier 1 à Tier 4) |
| `Employment_Status` | Statut d'emploi du client |
| `Estimated_Annual_Income` | Revenu annuel estimé |
| `Previous_Claims_Filed` | Nombre de sinistres précédents |
| `Days_Since_Quote` | Délai entre devis et souscription |

---

## 🤖 Modèles IA

### Modèle 1 — Prédiction d'Annulation

Algorithmes comparés:
- Logistic Regression (baseline)
- Decision Tree
- **Random Forest** ✅ *(meilleur modèle)*
- Gradient Boosting

Traitement du déséquilibre: **SMOTE** (27% vs 73%)

Métriques d'évaluation: Accuracy, Precision, Recall, **F1-Score**, ROC-AUC

### Modèle 2 — Recommandation de Contrat

Algorithmes comparés:
- Logistic Regression (multinomial)
- Decision Tree
- **Random Forest** ✅
- Gradient Boosting

---

## 🔍 Insights Business Clés

- 📌 Les clients via **Aggregator_Site** annulent à **35%** vs **12%** via Corporate_Partner
- 📌 La franchise **Tier_4_Zero_Ded** présente le plus haut taux d'annulation (35%)
- 📌 Les clients **Employed_FullTime** annulent plus (30%) que les Unemployed (8%)
- 📌 Un achat rapide (< 7 jours après devis) est corrélé à un risque d'annulation plus faible

---

## 🚀 Installation & Lancement

```bash
# 1. Cloner le repo
git clone https://github.com/votre-username/insuresmart-ai.git
cd insuresmart-ai

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer le pipeline ETL
python etl/etl_pipeline.py

# 4. Entraîner les modèles
python ml/train_models.py
```

---

## 📦 Dépendances

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
imbalanced-learn>=0.11
matplotlib>=3.7
seaborn>=0.12
joblib>=1.3
```

---

## 👥 Équipe

| Membre | Rôle |
|--------|------|
| [Prénom NOM] | ETL + Data Engineering |
| [Prénom NOM] | Machine Learning + Modélisation |
| [Prénom NOM] | Dashboard Power BI + Visualisation |
| [Prénom NOM] | SQL + Data Warehouse |

---

## 📅 Avancement

- [x] Analyse exploratoire (EDA)
- [x] Pipeline ETL
- [x] Feature Engineering
- [x] Modèle 1: Prédiction d'annulation
- [x] Modèle 2: Recommandation de contrat
- [x] Scripts SQL / Data Warehouse
- [ ] Dashboard Power BI *(en cours)*
- [ ] API de prédiction *(à venir)*

---

*Projet réalisé dans le cadre du module Projet — Intelligence Artificielle & Business Intelligence*

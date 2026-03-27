# 🏦 Banking Customer Churn Analysis & Retention Intelligence

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-yellow?style=for-the-badge&logo=scikit-learn)](https://scikit-learn.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?style=for-the-badge&logo=jupyter)](https://jupyter.org)
[![Status](https://img.shields.io/badge/Status-Complete-success?style=for-the-badge)](#)

---

## 📋 Problem Statement

Customer churn is one of the most costly challenges in the banking industry. Acquiring a new customer costs **5-7x more** than retaining an existing one. This project builds a complete ML pipeline to:

- Identify **which customers are most likely to churn** and why
- Quantify the **revenue at risk** from churning customers
- Generate **actionable retention strategies** for different customer segments

---

## 📁 Dataset Description

| Property | Detail |
|----------|--------|
| **Records** | 10,000 bank customers |
| **Features** | 14 columns |
| **Target** | `Exited` (0 = Retained, 1 = Churned) |
| **Churn Rate** | ~10.9% |

**Key Features:**
- **Demographics:** Age, Gender, Geography
- **Financial:** Balance, EstimatedSalary, CreditScore
- **Behavioral:** IsActiveMember, MonthsInactive, NumComplaints
- **Product:** NumOfProducts, HasCrCard, Tenure

---

## 🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| Python 3.8+ | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Matplotlib + Seaborn | Data visualization (10+ charts) |
| scikit-learn | ML modeling and evaluation |
| Jupyter Notebook | Interactive development |

---

## 📂 Project Structure

```
Banking-Churn-Analysis/
│
├── data/
│   └── bank_churn.csv               # Dataset (10,000 customers)
│
├── churn_analysis.ipynb             # Main analysis notebook (11 sections)
├── requirements.txt                  # Python dependencies
├── README.md                         # Project overview (this file)
└── PROJECT_DOCUMENTATION.md         # Detailed technical documentation
```

---

## 🔍 Key Findings

✅ **Inactivity Drives Churn:** Inactive members churn at nearly **2× the rate** of active members — the single strongest behavioral signal.

✅ **Complaints are Red Flags:** Even a single complaint filed dramatically increases churn probability. Customers with 2+ complaints show critically elevated risk.

✅ **Early Tenure is Vulnerable:** Customers in their first 12 months are most at risk. Onboarding experience is a critical retention window.

✅ **Product Overload Paradox:** Customers with 3-4 products churn more than those with 1-2 — suggesting mismatched or unwanted product bundles.

✅ **Model Performance:** Gradient Boosting achieves **~0.86 ROC-AUC**, enabling proactive identification of at-risk customers 60-90 days before expected churn.

---

## 📊 Model Performance

| Model | ROC-AUC | Precision (Churn) | Recall (Churn) |
|-------|---------|-------------------|----------------|
| Logistic Regression | ~0.78 | ~58% | ~68% |
| Random Forest | ~0.85 | ~62% | ~63% |
| **Gradient Boosting** ⭐ | **~0.86** | **~64%** | **~61%** |

### High-Risk Customer Segments

| Segment | Churn Rate | Risk Level |
|---------|-----------|------------|
| Inactive members | ~19% | 🔴 Critical |
| 1+ Complaints filed | ~21% | 🔴 Critical |
| 3+ Months inactive | ~17% | 🟠 High |
| 0–12 month tenure | ~15% | 🟠 High |
| 3+ Products | ~14% | 🟠 High |

### Top Churn Predictors (Feature Importance)

| Rank | Feature | Business Meaning |
|------|---------|-----------------|
| 1 | **RiskScore** | Composite behavioral risk |
| 2 | **MonthsInactive** | Engagement level |
| 3 | **NumComplaints** | Service satisfaction |
| 4 | **Age** | Customer life stage |
| 5 | **Balance** | Financial relationship depth |

---

## 💰 Business Impact

| Metric | Value |
|--------|-------|
| Revenue at Risk (Annual) | ₹35L+ |
| Critical Risk Customers | ~1,200 |
| Revenue Saveable (Model) | ₹8L–₹12L |
| Projected ROI (Year 1) | ~280–350% |
| Projected Churn Reduction | 10.9% → 6–8% |

---

## 🚀 How to Run

### Step 1: Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/Banking-Churn-Analysis.git
cd Banking-Churn-Analysis
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Launch Notebook
```bash
jupyter notebook churn_analysis.ipynb
```

### Step 5: Run All Cells
Execute cells sequentially (`Shift + Enter`) or use **Kernel → Restart & Run All**.

---

## 💡 Strategic Recommendations

| Priority | Strategy | Target | Expected Impact |
|----------|-----------|--------|----------------|
| 🔴 P0 | Complaint Fast-Track (24h resolution) | 1+ complaints | −35% complaint churn |
| 🔴 P0 | Re-engagement Campaign | 3+ months inactive | −28% inactivity churn |
| 🟠 P1 | Tenure Loyalty Milestones | 0–24 month customers | −22% early churn |
| 🟠 P1 | Product Bundle Audit | 3–4 product customers | −18% overload churn |
| 🟡 P2 | VIP Tier for High Balance | Balance > ₹1L | Protect premium revenue |
| 🟡 P2 | Monthly ML Risk Scoring | All customers | Proactive 60–90 day intervention |

---

## 🎯 Skills Demonstrated

- ✅ Data Generation, Cleaning & Preprocessing
- ✅ Exploratory Data Analysis (10+ professional visualizations)
- ✅ Feature Engineering (5 new features including RiskScore)
- ✅ Multi-Model Training & Cross-Validation
- ✅ Model Evaluation (ROC-AUC, Confusion Matrix, Classification Report)
- ✅ Customer Risk Segmentation (4-tier system)
- ✅ Business Impact Quantification & ROI Analysis
- ✅ Actionable Retention Strategy Development

---

## 📬 Contact

**Author:** Jalluri Venkata Satya Charan  
**Degree:** B.Tech CSE (Artificial Intelligence) — Parul University, 2026  
**Certification:** Microsoft Azure AI (Edunet Foundation / AICTE)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0077B5?style=for-the-badge&logo=linkedin)](https://linkedin.com)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-100000?style=for-the-badge&logo=github)](https://github.com)

---

## 📄 License

Open-source — available for educational and portfolio purposes.

---

**Last Updated:** March 2026 | **Status:** ✅ Complete

> ⭐ If this project helped you, consider giving it a star!

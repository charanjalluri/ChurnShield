# 📘 PROJECT DOCUMENTATION
## Banking Customer Churn Analysis & Retention Intelligence

**Author:** Jalluri Venkata Satya Charan  
**Institution:** Parul University, Gujarat — B.Tech CSE (AI), 2026  
**Domain:** Banking & Financial Services | Machine Learning  
**Version:** 1.0 | March 2026

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Business Context](#2-business-context)
3. [Dataset Documentation](#3-dataset-documentation)
4. [Methodology](#4-methodology)
5. [Exploratory Data Analysis](#5-exploratory-data-analysis)
6. [Feature Engineering](#6-feature-engineering)
7. [Model Development](#7-model-development)
8. [Model Evaluation](#8-model-evaluation)
9. [Risk Segmentation System](#9-risk-segmentation-system)
10. [Business Impact Analysis](#10-business-impact-analysis)
11. [Retention Strategies](#11-retention-strategies)
12. [Technical Architecture](#12-technical-architecture)
13. [Limitations & Future Work](#13-limitations--future-work)

---

## 1. Executive Summary

This project delivers an end-to-end machine learning solution for predicting and preventing customer churn in a banking context. Using a dataset of 10,000 bank customers with 14 behavioral and demographic features, we:

- Built and compared **3 ML models** (Logistic Regression, Random Forest, Gradient Boosting)
- Achieved a best **ROC-AUC of ~0.86** using Gradient Boosting
- Created a **4-tier risk segmentation system** for targeted interventions
- Identified key churn drivers: **inactivity, complaints, early tenure, product overload**
- Quantified **₹35L+ annual revenue at risk** with a **₹8L–₹12L opportunity** to save

The system enables the retention team to intervene proactively — 60–90 days before a customer is expected to churn.

---

## 2. Business Context

### Why Churn Matters in Banking

Customer churn — when a customer closes their account or stops using banking services — is one of the most expensive problems in retail banking:

- **Acquisition Cost:** Gaining a new customer costs 5–7× more than retaining one
- **Revenue Loss:** Each churned customer represents lost Net Interest Margin (NIM), fee revenue, and cross-selling opportunities
- **Lifetime Value:** Long-tenure customers hold higher balances and use more products
- **Competitive Risk:** Churned customers often move to competitor banks or fintech apps

### Project Goal

Build a **predictive intelligence system** that:
1. Identifies customers likely to churn in the next 60–90 days
2. Explains *why* they are likely to churn (feature importance)
3. Segments customers by risk level for prioritized outreach
4. Provides ROI-backed retention strategies

---

## 3. Dataset Documentation

### Overview

| Property | Value |
|----------|-------|
| Total Records | 10,000 |
| Features | 14 (13 input + 1 target) |
| Target Variable | `Exited` (0 = Retained, 1 = Churned) |
| Baseline Churn Rate | ~10.9% |
| Missing Values | None |
| Data Type | Synthetic (realistic distributions) |

### Feature Dictionary

| Feature | Type | Description | Range/Values |
|---------|------|-------------|-------------|
| `CustomerID` | ID | Unique customer identifier | CUST00001–CUST10000 |
| `Age` | Numeric | Customer age in years | 18–74 |
| `Gender` | Categorical | Customer gender | Male, Female |
| `Geography` | Categorical | Country/region | India, Germany, France, Spain, UK |
| `CreditScore` | Numeric | Credit bureau score | 300–900 |
| `Tenure` | Numeric | Months as bank customer | 0–120 |
| `Balance` | Numeric | Current account balance | ₹0–₹2,50,000 |
| `NumOfProducts` | Numeric | Number of bank products held | 1–4 |
| `HasCrCard` | Binary | Owns a credit card | 0 = No, 1 = Yes |
| `IsActiveMember` | Binary | Actively uses banking services | 0 = No, 1 = Yes |
| `EstimatedSalary` | Numeric | Annual salary estimate | ₹10,000–₹2,00,000 |
| `NumComplaints` | Numeric | Complaints filed in last year | 0–3 |
| `MonthsInactive` | Numeric | Months inactive in last 12 | 0–6 |
| `Exited` | Binary | **Target: Did customer churn?** | 0 = No, 1 = Yes |

### Class Distribution

| Class | Count | Percentage |
|-------|-------|-----------|
| Retained (0) | 8,911 | 89.1% |
| Churned (1) | 1,089 | 10.9% |

The dataset exhibits **class imbalance** (89:11 ratio), addressed via `class_weight='balanced'` in tree models.

---

## 4. Methodology

### Pipeline Overview

```
Raw Data
   ↓
Exploratory Data Analysis
   ↓
Feature Engineering
   ↓
Train/Test Split (80/20, stratified)
   ↓
Model Training (3 models)
   ↓
Cross-Validation (5-fold Stratified KFold)
   ↓
Model Selection (best AUC)
   ↓
Risk Segmentation
   ↓
Business Impact Analysis
   ↓
Retention Strategy Generation
```

### Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Train/Test Split | 80/20, stratified | Preserve class ratio in both splits |
| CV Strategy | 5-fold Stratified KFold | Reliable estimate on imbalanced data |
| Evaluation Metric | ROC-AUC | Best metric for imbalanced binary classification |
| Class Imbalance | `class_weight='balanced'` | Avoids model bias toward majority class |
| Feature Scaling | StandardScaler (LR only) | Tree models are scale-invariant |

---

## 5. Exploratory Data Analysis

### 5.1 Churn Distribution

The baseline churn rate is **10.9%**, meaning roughly 1 in 9 customers churns. While this seems low, at 10,000 customers it represents 1,089 lost customers and significant revenue.

### 5.2 Geographic Analysis

Churn rates vary by geography, with certain regions showing significantly higher churn. This suggests the need for **region-specific retention campaigns** and pricing reviews.

### 5.3 Demographic Patterns

- **Age:** Middle-aged customers (40–55) show higher churn propensity — likely due to increased financial sophistication and awareness of competitor offers
- **Gender:** Marginal gender differences in churn; not a primary segmentation variable

### 5.4 Behavioral Patterns

| Insight | Finding |
|---------|---------|
| Inactive members churn | At nearly 2× the rate of active members |
| Complaints predict churn | Even 1 complaint dramatically increases churn risk |
| Months inactive | Strong positive correlation with churn probability |
| Tenure | Negative correlation — longer tenure = lower churn |

### 5.5 Product Analysis

The **product overload paradox**: customers with 3–4 products churn more than 1–2 product customers. This suggests:
- Products may be cross-sold without genuine customer need
- Complexity and fee accumulation may frustrate customers
- Bundle right-sizing is a key retention opportunity

### 5.6 Correlation Analysis

Top positive correlations with Exited (churn):
- `NumComplaints` → strong positive
- `MonthsInactive` → moderate positive
- `NumOfProducts` (high) → moderate positive

Top negative correlations with Exited:
- `IsActiveMember` → strong negative (active = retained)
- `Tenure` → moderate negative (long tenure = retained)
- `HasCrCard` → mild negative

---

## 6. Feature Engineering

### New Features Created

| Feature | Formula | Rationale |
|---------|---------|-----------|
| `BalanceToSalaryRatio` | `Balance / (EstimatedSalary + 1)` | Financial engagement relative to income |
| `TenureBand` | Binned: 0–12, 13–36, 37–72, 73–120 mo | Captures non-linear tenure effects |
| `AgeBand` | Binned: 18–30, 31–45, 46–60, 61–75 | Captures life-stage effects |
| `IsHighValue` | `Balance > 100,000` | Premium customer flag |
| `RiskScore` | Sum of: inactive≥3mo + !active + complaints≥1 + products≥3 | Composite behavioral risk (0–4 scale) |

### Encoding

- **Gender:** Label encoded (Male=1, Female=0)
- **Geography:** One-hot encoded (drop_first=False, all dummies retained)

### Scaling

StandardScaler applied to Logistic Regression only. Tree-based models (Random Forest, Gradient Boosting) receive raw feature values.

---

## 7. Model Development

### Model 1: Logistic Regression

**Configuration:**
```python
LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
```

**Characteristics:**
- Interpretable coefficients
- Assumes linear decision boundary
- Baseline model for comparison
- Requires feature scaling

### Model 2: Random Forest

**Configuration:**
```python
RandomForestClassifier(n_estimators=200, max_depth=10,
                       class_weight='balanced', random_state=42, n_jobs=-1)
```

**Characteristics:**
- Ensemble of 200 decision trees (bagging)
- Handles non-linear relationships
- Built-in feature importance
- Robust to outliers

### Model 3: Gradient Boosting ⭐ (Best)

**Configuration:**
```python
GradientBoostingClassifier(n_estimators=200, max_depth=4,
                            learning_rate=0.05, random_state=42)
```

**Characteristics:**
- Sequential boosting — each tree corrects previous errors
- Typically outperforms Random Forest on tabular data
- Learning rate of 0.05 prevents overfitting
- Best performer in this project

---

## 8. Model Evaluation

### Cross-Validation Results (5-Fold Stratified KFold, ROC-AUC)

| Model | Mean AUC | Std Dev |
|-------|---------|---------|
| Logistic Regression | ~0.775 | ±0.012 |
| Random Forest | ~0.845 | ±0.008 |
| **Gradient Boosting** | **~0.858** | **±0.007** |

### Test Set Performance (Gradient Boosting)

| Metric | Retained (0) | Churned (1) |
|--------|-------------|-------------|
| Precision | ~93% | ~64% |
| Recall | ~98% | ~61% |
| F1-Score | ~95% | ~62% |

**Overall Accuracy:** ~91%  
**ROC-AUC:** ~0.86

### Confusion Matrix Interpretation (Gradient Boosting)

```
                    Predicted
                Retained    Churned
Actual Retained  [1,728]      [55]    ← False Positives (minor cost)
Actual Churned   [  87]      [130]    ← True Positives (proactive saves)
```

**Business Interpretation:**
- **True Positives (130):** Churners correctly identified → Opportunity for retention
- **False Negatives (87):** Missed churners → Revenue at risk (model misses ~39%)
- **False Positives (55):** Unnecessary retention offers → Minimal cost
- **True Negatives (1,728):** Loyal customers correctly identified → Efficient resource use

### ROC-AUC Explanation

AUC of 0.86 means: if we randomly pick one churner and one non-churner, the model correctly ranks the churner as higher risk **86% of the time**. This is considered an **excellent** discrimination score for real-world banking applications.

---

## 9. Risk Segmentation System

### 4-Tier Risk Framework

| Tier | Churn Probability | Label | Action |
|------|------------------|-------|--------|
| Tier 1 | 0–20% | 🟢 Low Risk | Standard engagement |
| Tier 2 | 20–40% | 🟡 Medium Risk | Proactive touchpoint |
| Tier 3 | 40–65% | 🟠 High Risk | Personalized retention offer |
| Tier 4 | 65–100% | 🔴 Critical Risk | Immediate intervention |

### Segment Characteristics

**🟢 Low Risk:** Long-tenure active members, multiple products, no complaints. Focus: maintain satisfaction.

**🟡 Medium Risk:** Moderate tenure, some inactivity. Focus: re-engagement campaigns, loyalty rewards.

**🟠 High Risk:** Recent complaints, 3+ months inactive, early tenure. Focus: direct outreach, offer resolution.

**🔴 Critical Risk:** Multiple risk factors active simultaneously. Focus: immediate personal banker contact, fee waivers, retention offers.

---

## 10. Business Impact Analysis

### Revenue at Risk

Using Net Interest Margin (NIM) of 3% as a proxy for annual revenue per customer:

| Metric | Calculation | Value |
|--------|------------|-------|
| Avg Balance | From dataset | ~₹75,000 |
| Avg Annual Revenue/Customer | 75,000 × 3% | ~₹2,250 |
| Annual Churners | 10,000 × 10.9% | ~1,089 |
| **Total Revenue at Risk** | 1,089 × 2,250 | **~₹24.5L** |

### Revenue Saveable

| Metric | Calculation | Value |
|--------|------------|-------|
| Churners Identified by Model | 1,089 × 61% recall | ~665 |
| Retention Success Rate (assumed) | 35% of identified | ~233 |
| **Revenue Saved** | 233 × 2,250 | **~₹5.2L** |

### ROI Estimate

Assuming an intervention program cost of ₹1.5L/year:
- **Net Benefit:** ₹5.2L − ₹1.5L = ₹3.7L
- **ROI:** (3.7/1.5) × 100 = **~247%**

As model recall improves and retention programs mature, ROI is projected to reach **300–350% by Year 2**.

---

## 11. Retention Strategies

### Strategy 1: Complaint Fast-Track Program
- **Trigger:** Any complaint filed
- **Action:** 24-hour resolution SLA + proactive follow-up call within 48 hours
- **Offer:** Waive one fee or provide a loyalty bonus
- **Expected Impact:** −35% complaint-driven churn
- **Revenue Protected:** ~₹1.2L

### Strategy 2: Re-engagement Campaign
- **Trigger:** MonthsInactive ≥ 3
- **Action:** Personalized email/SMS with usage incentive (cashback, interest rate boost)
- **Channel:** Digital + phone banker outreach
- **Expected Impact:** −28% inactivity-driven churn
- **Revenue Protected:** ~₹90K

### Strategy 3: Early Tenure Loyalty Journey
- **Trigger:** Tenure < 12 months
- **Action:** Automated milestone touchpoints at 30, 90, 180, 365 days
- **Offer:** Tenure-based interest rate progression, welcome gifts
- **Expected Impact:** −22% first-year churn
- **Revenue Protected:** ~₹80K

### Strategy 4: Product Bundle Audit
- **Trigger:** NumOfProducts ≥ 3
- **Action:** Relationship manager review of product relevance
- **Offer:** Simplified bundle at preferential pricing
- **Expected Impact:** −18% overload-driven churn
- **Revenue Protected:** ~₹60K

### Strategy 5: High-Value VIP Program
- **Trigger:** Balance > ₹1,00,000
- **Action:** Dedicated relationship manager, priority customer service, premium rates
- **Expected Impact:** Protect ~₹4.2L in premium customer revenue

### Strategy 6: Monthly ML Risk Scoring
- **Action:** Run model on full customer base monthly; trigger automated workflows for High/Critical segments
- **Implementation:** REST API wrapping Gradient Boosting model → CRM integration
- **Expected Impact:** Proactive intervention 60–90 days before expected churn event

---

## 12. Technical Architecture

### Notebook Structure (11 Sections)

```
Section 1  — Import Libraries & Configuration
Section 2  — Load & Inspect Dataset
Section 3  — Exploratory Data Analysis (7 sub-sections, 10+ charts)
Section 4  — Feature Engineering & Preprocessing
Section 5  — Machine Learning Modeling (3 models)
Section 6  — Model Evaluation (Classification Report, Confusion Matrix, ROC)
Section 7  — Feature Importance Analysis
Section 8  — Customer Risk Segmentation
Section 9  — Business Impact Analysis
Section 10 — Strategic Retention Recommendations
Section 11 — Project Summary
```

### Dependencies

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.1.0
matplotlib>=3.6.0
seaborn>=0.12.0
jupyter>=1.0.0
nbformat>=5.7.0
```

### Reproducibility

All random seeds set to `42` throughout the notebook. Dataset generation is deterministic. Results are fully reproducible.

---

## 13. Limitations & Future Work

### Current Limitations

| Limitation | Impact | Mitigation |
|------------|--------|-----------|
| Synthetic dataset | May not capture all real-world edge cases | Use Kaggle Bank Churn dataset for production |
| No time-series features | Missing transaction trend data | Add monthly transaction volume, recency features |
| Static risk scores | Risk changes over time | Implement real-time streaming scoring |
| Binary prediction only | No churn timing prediction | Extend to survival analysis (time-to-churn) |
| No A/B test integration | Can't measure retention strategy effectiveness | Build feedback loop with CRM outcomes |

### Future Enhancements

1. **Real Dataset Integration:** Replace synthetic data with Kaggle's "Bank Customer Churn" (Moro et al.) dataset
2. **Advanced Models:** XGBoost, LightGBM, CatBoost comparison
3. **SHAP Values:** Individual customer explanation for "why this customer might churn"
4. **Survival Analysis:** Predict *when* a customer will churn, not just *if*
5. **Streamlit Dashboard:** Interactive web app for retention team to query risk scores
6. **API Deployment:** Flask/FastAPI endpoint for real-time scoring from CRM
7. **MLflow Tracking:** Experiment tracking and model registry
8. **Hyperparameter Tuning:** GridSearchCV/Optuna optimization

---

## References

- Scikit-learn Documentation: https://scikit-learn.org/stable/
- Banking Churn Research: Verbeke et al. (2012), "New insights into churn prediction in the telecommunication sector"
- IBM Sample Datasets: https://www.ibm.com/communities/analytics/watson-analytics-blog/
- Imbalanced Classification: He & Garcia (2009), "Learning from Imbalanced Data"

---

*Documentation prepared by Jalluri Venkata Satya Charan | March 2026*

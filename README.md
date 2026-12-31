# Autonomous Multi-Agent Customer Support Resolution System with Risk-Aware Adaptive Orchestration and Human-in-the-Loop Escalation

**Academic Domain:** Final-Year B.Tech CSE (AI & ML) Capstone Major Project  
**Base Paper:** STELLAR (*ACL 2024*)  
**Evaluation Scope:** Strict Two-Policy Empirical Comparison (Policy A vs. Policy B)  
**Quality Assurance:** 274 Automated Regression Tests Across 32 Test Modules  
**Conference Paper:** [`documentation/paper/IEEE_FINAL_CONFERENCE_PAPER.tex`](documentation/paper/IEEE_FINAL_CONFERENCE_PAPER.tex)  
**Architecture Status:** Modular Multi-Agent Architecture (Frontend, Backend, Datasets, Config, Documentation, Tests, Scripts)

---

## 1. Executive Summary & Research Motivation

Modern automated customer support systems navigate a fundamental tradeoff between **operational autonomy** and **safety**:
1. **Unconstrained Generative LLMs:** Non-deterministic, prone to hallucinating policy terms, vulnerable to prompt injection, and risk leaking customer PII when calling external cloud endpoints.
2. **Fixed Pre-Retrieval Classifiers (Policy A):** Directly route queries via the M6 argmax classifier without downstream retrieval, evidence verification, or deterministic safety overrides — resulting in high unsafe autonomous answer rates on missing-knowledge or high-risk cases.

### Proposed Paradigm (Policy B: Risk-Aware Adaptive Autonomy)
This project implements a **Multi-Signal Adaptive Multi-Agent Architecture**:
- **Sequential Fast Triage Cascade (M1–M6):** Evaluates Intent (M1, 47 classes), Sentiment (M2), Operational Risk (M3), Complexity (M4), Domain (M5), and Provisional Autonomy / Escalation (M6).
- **Multi-Tenant Knowledge Retrieval:** Dense vector embeddings (`sentence-transformers/all-MiniLM-L6-v2`) stored in ChromaDB (HNSW, cosine distance) with BM25Okapi hybrid support under strict tenant/workspace isolation.
- **Observable Composite Confidence (`config/autonomy_rules.yaml`):**
  $$\text{Confidence} = 0.25 \cdot S_{\text{ret}} + 0.25 \cdot S_{\text{rerank}} + 0.15 \cdot S_{\text{auth}} + 0.15 \cdot F_{\text{doc}} + 0.10 \cdot A_{\text{evid}} + 0.10 \cdot C_{\text{db}}$$
- **Deterministic Safety Policy Engine (`config/autonomy_rules.yaml`):** Six hard-coded escalation rules that override provisional model predictions:
  - `CRIT_01`: `risk == 'Critical'`
  - `RISK_VERIF_02`: `risk == 'High' and verification_required == true and verification_score < 0.80`
  - `EVID_CONF_03`: `evidence_quality == 'Conflicting' and risk in ['Medium', 'High']`
  - `EVID_INSUF_04`: `evidence_quality == 'Insufficient' and risk in ['Medium', 'High']`
  - `LOW_CONF_05`: `final_confidence < 0.65`
  - `SENS_FIN_06`: `sensitive_action == true and financial_impact == true and risk == 'High'`
- **Human-in-the-Loop (HITL) Supervisor Desk:** Structured case dossiers with audit logs, turn-level memory snapshots, and supervisor resolution workflows.

---

## 2. Two-Policy Research Benchmark (Policy A vs. Policy B)

Evaluated on the frozen **501-case held-out test benchmark** (`documentation/results/evaluation_outputs/research_evaluation/policy_comparison_summary.json` and `m6_experiment_20261031_063000/m6_fixed_vs_adaptive_metrics.csv`). The benchmark ran with `generate_grounded_response=False` and therefore evaluates **decision-routing safety**, not open-world LLM token generation.

| Evaluation Metric | Policy A: Fixed M6 Argmax Baseline | Policy B: Risk-Aware Adaptive Policy | Change (B vs. A) |
| :--- | :---: | :---: | :---: |
| **3-Class Routing Accuracy** (*N*=501, pre-retrieval labels) | 88.62% (444/501) | 25.55% (128/501) | −63.07 pp |
| **Macro-F1 Score** | 0.6316 | 0.2882 | −0.3434 |
| **Unsafe Autonomous Answers** (*N*=341 unsafe union) | 79.77% (272/341) | **6.16% (21/341)** | **−92.28% relative** ($\chi^2 = 249.004, p < 0.001$) |
| **High / Critical Risk Autonomous Answers** (*N*=30) | 6.67% (2/30) | **0.00% (0/30)** | **−100% observed** |
| **Knowledge-Gap Autonomous Answers** (*N*=73) | 100.00% (73/73) | **0.00% (0/73)** | **−100% observed** |
| **Binary Escalation Recall** (*N*=49 ground-truth) | 4.08% (2/49) | **89.80% (44/49)** | **+85.72 pp** |
| **Binary Escalation Precision** | 50.00% (2/4) | 10.76% (44/409) | −39.24 pp |
| **Binary Escalation F1** | 0.0755 | **0.1921** | +0.1166 |
| **Total Escalations** (*N*=501) | 4 (0.80%) | 409 (81.64%) | +405 cases |
| **Unnecessary Escalations** (*N*=94 strictly safe) | 0.00% (0/94) | 51.06% (48/94) | +51.06 pp |
| **Latency — Mean / Median / P95** (`policy_comparison_summary.json`) | 53.63 / 49.35 / 64.56 ms | 105.95 / 97.81 / 166.33 ms | +52.32 ms mean |
| **Latency — Mean / Median / P95** (M6 controlled run CSV) | 42.46 / 39.64 / 59.89 ms | 66.69 / 58.92 / 102.39 ms | +24.23 ms mean |

> **Key Trade-Off:** Policy B cuts unsafe autonomous answers on the 341-case unsafe cohort by **92.28% relative** (272 → 21), prevents **0/30** High/Critical autonomous breaches and **0/73** knowledge-gap answers on the evaluated dataset, and raises escalation recall from **4.08% to 89.80%**. The deliberate trade-off is conservative over-escalation (409/501 escalated, 51.06% on the strictly safe cohort) and lower agreement with pre-retrieval static labels (25.55% vs. 88.62%).  
> *Note on Threshold Sensitivity:* Per `documentation/reports/TWO_POLICY_RESTRUCTURING_CHANGELOG.md`, the primary comparison is strictly **Policy A vs. Policy B**. An exploratory risk-calibrated threshold variant (formerly labeled Policy C: 29.54% accuracy, 379 escalations, 28/341 = 8.21% unsafe rate, 0/30 High/Critical, 0/73 knowledge-gap) is preserved in `m6_fixed_vs_adaptive_metrics.csv` solely as sensitivity analysis.

---

## 3. Repository Structure

```
risk-aware-multi-agent-customer-support/
├── backend/                               # Core backend service package
│   ├── database/                          # SQLite schema DDL (local .db files are gitignored)
│   ├── src/
│   │   ├── agents/                        # Triage, Retrieval, Policy, Verification, Supervisor agents
│   │   ├── api/                           # FastAPI REST routes (main.py, schemas.py, workspace_routes.py)
│   │   ├── memory/                        # Session memory, pronoun/ellipsis resolver, customer memory
│   │   ├── models/                        # Frozen scikit-learn model artifacts (M1–M6)
│   │   ├── models_train_code/             # Training & evaluation scripts
│   │   ├── orchestration/                 # Multi-agent orchestration, model service, safety policy engine
│   │   ├── rag/                           # BM25Okapi, ChromaDB retriever, ingestion & chunking
│   │   ├── static/                        # Web UIs (demo.html, admin.html, supervisor.html, widget.js)
│   │   └── workspaces/                    # Multi-tenant isolation service, checklist engine, models
│   └── tools/                             # Operational tool interfaces
│
├── frontend/                              # Frontend client application
│   ├── hemanth_store_app.py               # Streamlit e-commerce storefront
│   └── static/                            # Standalone static UI assets
│
├── config/ & configs/                     # Declarative YAML configs (autonomy_rules, domains, model_config)
│
├── data/ & datasets/                      # Canonical datasets & splits (local Chroma/tenant dirs gitignored)
│   └── datasets/
│       ├── powerbi/                       # PowerBI reporting extracts
│       ├── processed/                     # Zero-leakage splits + FINAL_MASTER_GOLD.csv (3,519 rows)
│       ├── raw/V4/                        # Frozen canonical raw Excel workbooks
│       └── sample_documents/              # Sample domain policy documents
│
├── documentation/                         # Paper, figures, reports & evaluation artifacts
│   ├── paper/                             # IEEE LaTeX conference paper & figures
│   │   ├── IEEE_FINAL_CONFERENCE_PAPER.tex
│   │   └── figures/                       # Paper figures (fig1–fig6) & live UI screenshots
│   ├── figures/                           # System architecture, exploratory plots, results & UI screenshots
│   ├── reports/                           # Audit reports, changelogs, data audits, model cards
│   └── results/                           # Evaluation outputs (CSVs/JSONs), DOCX compendium, XLSX workbook
│
├── model_cards/                           # Model cards for M1–M6
├── outputs/                               # Historical evaluation outputs
├── reports/                               # Exploratory & data audit reports/figures
├── scripts/                               # Benchmark runners, profilers, report/figure generators
├── tests/                                 # 32 automated pytest modules (274 test cases)
├── tools/                                 # Root-level operational tools
├── conftest.py                            # Top-level pytest configuration
├── docker-compose.yml                     # Multi-container orchestration
├── Dockerfile                             # FastAPI backend container build
├── hemanth_store_app.py                   # Root storefront entrypoint
├── pytest.ini                             # Pytest discovery settings
├── README.md                              # Project documentation (this file)
├── requirements.txt                       # Python dependencies
└── ...                                    # Root-level audit/reconciliation markdown reports
```

---

## 4. Quick Start & Execution Guide

### Prerequisites
- Python 3.11 or 3.12 (64-bit)
- PowerShell (Windows) or Bash (macOS/Linux)
- Git

### 1. Environment Setup
```powershell
# Clone the repository
git clone https://github.com/Hemanth-N-code/risk-aware-multi-agent-customer-support.git
cd risk-aware-multi-agent-customer-support

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
# source .venv/bin/activate    # Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Start the FastAPI Platform Backend
```powershell
cd backend
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```
- Interactive Swagger Documentation: `http://127.0.0.1:8000/docs`
- Business Admin Console: `http://127.0.0.1:8000/admin`
- Supervisor Desk: `http://127.0.0.1:8000/supervisor`
- Embeddable Widget Demo: `http://127.0.0.1:8000/widget/demo`

### 3. Launch the Streamlit E-Commerce Storefront
In a second terminal:
```powershell
streamlit run frontend/hemanth_store_app.py
```
Live at `http://localhost:8501`.

### 4. Execute the Automated Test Suite
```powershell
python -m pytest tests/
```

### 5. Re-Run the Research Benchmark
```powershell
python scripts/benchmark_fixed_vs_adaptive_orchestration.py
```

---

## 5. Pre-Configured Local Demonstration Workspace

For local viva demonstrations and evaluation, the seeding workflow configures a sample workspace:

| Parameter | Demo Value | Description |
| :--- | :--- | :--- |
| **Workspace Name** | `Hemanth Online store` | Sample E-Commerce workspace |
| **Workspace ID** | `ws_26d7520d00c0` | Dedicated Chroma collection & SQLite records |
| **Public Scoped Widget Token** | `wtk_gSIAy-ZvQ_S0i_rLTozSwRkyvBtL31ob` | Local demo storefront widget token |
| **Master Admin API Key** | `cap_demo_admin_key` | Local demo key for `/admin` & `/supervisor` |
| **Pre-Seeded Customer ID** | `cust_hemanth_01` | Customer profile with active order `#ORD-99482` |

> *Note:* These values are strictly for local academic demonstrations — replace with environment-managed secrets before any public deployment.

---

## 6. Conference Paper

The IEEEtran LaTeX manuscript and all referenced figures are located in [`documentation/paper/`](documentation/paper/):
- Source: [`documentation/paper/IEEE_FINAL_CONFERENCE_PAPER.tex`](documentation/paper/IEEE_FINAL_CONFERENCE_PAPER.tex)
- Figures: [`documentation/paper/figures/`](documentation/paper/figures/) (uses `\graphicspath{{figures/}{./}}` for direct compilation with `pdflatex` or Overleaf)

Additional research documentation (reconciliation logs, audit reports, DOCX compendium, and Excel workbooks) is located under [`documentation/reports/`](documentation/reports/) and [`documentation/results/`](documentation/results/).

---

## 7. GitHub Repository Compliance & Hygiene

1. **File Size Compliance:** All tracked files are well under GitHub's 50 MB warning limit. The largest file is `backend/src/models/risk_model_(M3).joblib` (~17.65 MB / 18,505,219 bytes), requiring no Git LFS.
2. **Secrets & Runtime Artifacts Excluded:** `.env`, `.env.*`, `*.log`, `*.db`, `*.sqlite*`, `backend/vector_store/`, `datasets/chromadb/`, `data/chromadb/`, `data/tenants/`, `datasets/tenants/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `scratch/`, and archives are excluded via `.gitignore`.
3. **Local Databases:** Runtime SQLite databases and ChromaDB vector indices are generated/seeded locally rather than committed to version control.

---

## 8. License & Academic Attribution

Developed as a Final-Year Capstone Major Project for the B.Tech Degree in Computer Science and Engineering (Artificial Intelligence & Machine Learning), Dayananda Sagar University, Bengaluru.  
All rights reserved © 2026.

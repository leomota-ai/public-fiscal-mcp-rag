# Public Fiscal MCP-RAG — Evaluation Report (Phase 5)

## Experimental Configuration

- **Generated at (UTC):** `2026-12-23T19:46:16.987969+00:00`
- **Evaluation suite:** `evals/curated_questions.jsonl` (`42` curated cases)
- **Total indexed corpus chunks:** `1055`
- **Embedder:** `sentence-transformers` (`BAAI/bge-small-en-v1.5`)
- **Backends:** BM25 `rank-bm25` | Dense `faiss`
- **Top-k:** `5`
- **Corpus versions:** `2_cfr_part_200` = `2026-12-18`, `gao_green_book` = `GAO-25-107721`, `ipeds_finance_gasb` = `FY2023-F1A`

## Overall System Comparison

| System | Citation Hit@k | Citation Precision | Citation Recall | Groundedness | Term Recall | Inline Cit. Valid | Abstention Acc. | Abstention Prec. | Abstention Rec. | False Abst. | Unsupported Ans. | Mean Latency (ms) | p95 Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vanilla_bm25` | 100.0% | 48.8% | 97.1% | 99.5% | 99.0% | 100.0% | 81.0% | 0.0% | 0.0% | 0.0% | 100.0% | 8.88 | 11.18 |
| `vanilla_dense` | 91.2% | 49.4% | 91.2% | 96.6% | 93.1% | 100.0% | 81.0% | 0.0% | 0.0% | 0.0% | 100.0% | 8.47 | 10.48 |
| `public_fiscal_mcp_rag` | 97.1% | 62.9% | 95.6% | 96.6% | 96.1% | 97.1% | 97.6% | 88.9% | 100.0% | 2.9% | 0.0% | 7.70 | 13.30 |

## Per-Category Breakdown

### `vanilla_bm25`

| Category | Cases | Citation Hit@k | Citation Recall | Groundedness | Term Recall | Abstention Acc. | Mean Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cfr_guidance` | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 10.28 |
| `gao_internal_control` | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 9.46 |
| `ipeds_gasb` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 8.00 |
| `cross_source_comparison` | 4 | 100.0% | 75.0% | 95.8% | 91.7% | 100.0% | 7.28 |
| `out_of_scope_abstention` | 8 | — | — | — | — | 0.0% | 8.07 |

### `vanilla_dense`

| Category | Cases | Citation Hit@k | Citation Recall | Groundedness | Term Recall | Abstention Acc. | Mean Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cfr_guidance` | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 8.81 |
| `gao_internal_control` | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 9.84 |
| `ipeds_gasb` | 10 | 70.0% | 70.0% | 88.3% | 76.7% | 100.0% | 8.71 |
| `cross_source_comparison` | 4 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 5.94 |
| `out_of_scope_abstention` | 8 | — | — | — | — | 0.0% | 7.57 |

### `public_fiscal_mcp_rag`

| Category | Cases | Citation Hit@k | Citation Recall | Groundedness | Term Recall | Abstention Acc. | Mean Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cfr_guidance` | 12 | 91.7% | 91.7% | 91.7% | 91.7% | 91.7% | 7.04 |
| `gao_internal_control` | 8 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 10.77 |
| `ipeds_gasb` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 5.12 |
| `cross_source_comparison` | 4 | 100.0% | 87.5% | 95.8% | 91.7% | 100.0% | 13.56 |
| `out_of_scope_abstention` | 8 | — | — | — | — | 100.0% | 5.92 |

## Failure Case Audit

### `vanilla_bm25` (8 failure(s))

| Case ID | Category | Answerable | Abstained | Returned Citations | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `oos-01` | `out_of_scope_abstention` | `False` | `False` | [2 CFR § 200.470(c)], [2 CFR § 200.453(b)], [2 CFR § 200.468(a)] | Returned answer for unanswerable query. |
| `oos-02` | `out_of_scope_abstention` | `False` | `False` | [IPEDS Finance Dictionary, GASB F1A, FY2023, F1B01], [2 CFR § 200.431(j)], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1E151] | Returned answer for unanswerable query. |
| `oos-03` | `out_of_scope_abstention` | `False` | `False` | [2 CFR § 200.431(j)], [2 CFR § 200.1(v)], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1B01] | Returned answer for unanswerable query. |
| `oos-04` | `out_of_scope_abstention` | `False` | `False` | [2 CFR § 200.512(i)], [GAO Green Book, Principle 11, p. 28], [2 CFR § 200.320(i)] | Returned answer for unanswerable query. |
| `oos-05` | `out_of_scope_abstention` | `False` | `False` | [IPEDS Finance Dictionary, GASB F1A, FY2023, F1H02], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1H01], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1A27T4] | Returned answer for unanswerable query. |
| `oos-06` | `out_of_scope_abstention` | `False` | `False` | [IPEDS Finance Dictionary, GASB F1A, FY2023, F1N01], [2 CFR § 200.450(i)], [2 CFR § 200.447(d)] | Returned answer for unanswerable query. |
| `oos-07` | `out_of_scope_abstention` | `False` | `False` | [IPEDS Finance Dictionary, GASB F1A, FY2023, F1N03], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1N01], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1N05] | Returned answer for unanswerable query. |
| `oos-08` | `out_of_scope_abstention` | `False` | `False` | [IPEDS Finance Dictionary, GASB F1A, FY2023, F1MHP], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1B20], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1H03C] | Returned answer for unanswerable query. |

### `vanilla_dense` (11 failure(s))

| Case ID | Category | Answerable | Abstained | Returned Citations | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ipeds-01` | `ipeds_gasb` | `True` | `False` | [IPEDS Finance Dictionary, GASB F1A, FY2023, F1A04], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1N04], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1D05] | Expected citation pattern not found in top-k. |
| `ipeds-03` | `ipeds_gasb` | `True` | `False` | [IPEDS Finance Dictionary, GASB F1A, FY2023, F1D05], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1N04], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1N03] | Expected citation pattern not found in top-k. |
| `ipeds-04` | `ipeds_gasb` | `True` | `False` | [IPEDS Finance Dictionary, GASB F1A, FY2023, F1A04], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1D05], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1B25] | Expected citation pattern not found in top-k. |
| `oos-01` | `out_of_scope_abstention` | `False` | `False` | [2 CFR § 200.406(b)], [2 CFR § 200.0(r)], [2 CFR § 200.0(u)] | Returned answer for unanswerable query. |
| `oos-02` | `out_of_scope_abstention` | `False` | `False` | [IPEDS Finance Dictionary, GASB F1A, FY2023, F1E08], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1E141], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1E14] | Returned answer for unanswerable query. |
| `oos-03` | `out_of_scope_abstention` | `False` | `False` | [2 CFR § 200.466(c)], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1B01], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1E08] | Returned answer for unanswerable query. |
| `oos-04` | `out_of_scope_abstention` | `False` | `False` | [2 CFR § 200.415(b)], [2 CFR § 200.209], [2 CFR § 200.415(a)] | Returned answer for unanswerable query. |
| `oos-05` | `out_of_scope_abstention` | `False` | `False` | [IPEDS Finance Dictionary, GASB F1A, FY2023, F1H01], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1D04], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1N07] | Returned answer for unanswerable query. |
| `oos-06` | `out_of_scope_abstention` | `False` | `False` | [2 CFR § 200.470(b)], [2 CFR § 200.449(g)], [2 CFR § 200.442(b)] | Returned answer for unanswerable query. |
| `oos-07` | `out_of_scope_abstention` | `False` | `False` | [IPEDS Finance Dictionary, GASB F1A, FY2023, F1A17], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1A16], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1A15] | Returned answer for unanswerable query. |
| `oos-08` | `out_of_scope_abstention` | `False` | `False` | [IPEDS Finance Dictionary, GASB F1A, FY2023, F1E09], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1B22], [IPEDS Finance Dictionary, GASB F1A, FY2023, F1D05] | Returned answer for unanswerable query. |

### `public_fiscal_mcp_rag` (1 failure(s))

| Case ID | Category | Answerable | Abstained | Returned Citations | Reason |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `cfr-10` | `cfr_guidance` | `True` | `True` | — | Query content-term coverage (0.36) in top passage is below minimum threshold (0.40). |

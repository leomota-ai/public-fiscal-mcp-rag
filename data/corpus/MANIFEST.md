# Official Federal Corpus Manifest

This manifest records every U.S. federal public-domain document collected by the
`public-fiscal-mcp-rag` corpus pipeline. All sources qualify as works of the United States
Government under **`17 U.S.C. § 105`** (no proprietary or copyrighted third-party materials).

- **Manifest schema version:** `1.0.0`
- **Generated at (UTC):** `2026-12-22T22:06:40.564559+00:00`
- **Source count:** `3`
- **Total indexed chunks:** `1055`

| Source ID | Module | Title | Issuing Agency | Legal Basis | Version / Effective Date | Retrieved | Chunks | SHA-256 | Official URL |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| `2_cfr_part_200` | `compliance` | 2 CFR Part 200 — Uniform Administrative Requirements, Cost Principles, and Audit Requirements for Federal Awards | Office of Management and Budget (OMB) / eCFR | 17 U.S.C. § 105 | 2026-12-18 | 2026-12-22 | 779 | `8d8c6e6557ce...` | [Link](https://www.ecfr.gov/api/versioner/v1/full/2026-12-18/title-2.xml?part=200) |
| `gao_green_book` | `compliance` | Standards for Internal Control in the Federal Government (Green Book, 2025 Revision) | U.S. Government Accountability Office (GAO) | 17 U.S.C. § 105 | GAO-25-107721 (2025-05-01) | 2026-12-22 | 131 | `0bdd20ea2c52...` | [Link](https://www.gao.gov/assets/gao-25-107721.pdf) |
| `ipeds_finance_gasb` | `higher_ed` | NCES IPEDS Finance Data Dictionary — F1A Public Institutions Using GASB (FY2023) | National Center for Education Statistics (NCES) | 17 U.S.C. § 105 | FY2023-F1A | 2026-12-22 | 145 | `c2d052827b48...` | [Link](https://nces.ed.gov/ipeds/datacenter/data/F2223_F1A_Dict.zip) |

## Notes & Methodology Scope

- **`2_cfr_part_200`:** Fetched via eCFR Versioner API XML preserving Subpart -> Section -> Subsection hierarchy.
- **`gao_green_book`:** Official GAO Green Book PDF (GAO-25-107721), parsed with page-level hierarchy.
- **`ipeds_finance_gasb`:** Official NCES IPEDS F1A data dictionary workbook (XLSX in ZIP) containing variable codes and GASB reporting definitions for public degree-granting institutions.

## Full SHA-256 Checksums

| Source ID | Local Filename | Byte Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `2_cfr_part_200` | `2_cfr_part_200_2026-12-18.xml` | 710427 | `8d8c6e6557cec215425c6f5aaa0b5ed6823080d19e7ce1acb2804c84d9c3ee7d` |
| `gao_green_book` | `gao_green_book_2025_gao-25-107721.pdf` | 3835751 | `0bdd20ea2c528a372b6b0a4f6550256baff2b003a9417d60d23a923317d4aa86` |
| `ipeds_finance_gasb` | `ipeds_finance_gasb_f1a_fy2023_dict.zip` | 50453 | `c2d052827b48075fce820dd6dd6141055f9dd7be76f1c93d6ec1613214be576e` |

## Reproduction & Verification

Raw federal artifacts are stored locally under `data/corpus/raw/` (git-ignored).
Re-fetch and verify integrity at any time with:

```powershell
public-fiscal-corpus fetch --data-dir data
public-fiscal-corpus verify --data-dir data
```

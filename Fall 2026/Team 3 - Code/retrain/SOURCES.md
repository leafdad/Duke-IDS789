# Sources, timing and implementation

The [file manifest](source_manifest.csv) identifies the original sources, the derived tables actually required by the runner, their sizes and SHA-256 hashes. The [feature dictionary](feature_dictionary.csv) defines the score input units. The course report records model settings, group sizes and the evidence for each comparison.

| Source | How it enters the project |
|---|---|
| [CRSP US stock data via WRDS](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/center-for-research-in-security-prices-crsp/) | Stock and XBI total returns, trading dates, security identifiers, and historical XBI holdings. PERMCO identifies an issuer; PERMNO identifies its dated security. Use the latest full mapped holding snapshot known under the availability proxy. |
| [Compustat via WRDS](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/compustat/) | Quarterly cash plus short-term investments divided by positive total assets; dated CCM links and RDQ strictly before cutoff. The export vintage can contain restatements. |
| [CTTI AACT](https://aact.ctti-clinicaltrials.org/) | Mark’s November 30, 2026 snapshot provides candidate trials, sponsor roles and dates. The original archive hash is recorded in the local manifest. |
| [ClinicalTrials.gov record NCT06131983, version one](https://clinicaltrials.gov/study/NCT06131983?tab=history&a=1) | Arrowhead was the original lead for the November 2023 posting. The more recent record names Sarepta. |
| [ClinicalTrials.gov record NCT04696393, version one](https://clinicaltrials.gov/study/NCT04696393?tab=history&a=1) | Worked Agios issuer-week. The first-public record supports a positive 90-day count at the January 15, 2021 cutoff. |

## Public disclosures inside the two largest-error windows

- [uniQure, September 24, 2025](https://uniqure.gcs-web.com/node/12261). The company announced topline AMT-130 results during the September 22 to October 20 holding window.
- [Scholar Rock, October 7, 2024](https://www.sec.gov/Archives/edgar/data/1727196/000110465924106461/tm2425688d7_ex99-1.htm). The SAPPHIRE announcement fell on the final session of the September 9 to October 7 window.

## Portfolio accounting

The cash illustration credits merger cash and liquidates a distributed, listed spin-off at its first regular-session close. Contingent value rights are assigned zero. The two price-only observations use comparable entry and exit closes and receive no dividend credit. The frozen stress scenarios remain available beside the reconciliation.

| Issuer | Basis |
|---|---|
| Chinook and Verve | [Chinook closing 8-K](https://www.sec.gov/Archives/edgar/data/1435049/000119312523210803/d103891d8k.htm) · [Verve tender terms](https://investor.lilly.com/node/52626) |
| Mirati, 89bio, Metsera and Akero | [BMS closing terms](https://www.bms.com/investors/shareholder-services/mirati-faqs.html) · [89bio closing filing](https://www.sec.gov/Archives/edgar/data/1785173/000119312525257616/d48446d8k.htm) · [Pfizer filing](https://www.sec.gov/Archives/edgar/data/78003/000007800325000159/pfe-20251113.htm) · [Novo Nordisk closing notice](https://www.novonordisk.com/content/nncorp/global/en/news-and-media/news-and-ir-materials/news-details.html?id=916467) |
| Inhibrx | [Issuer filing](https://www.sec.gov/Archives/edgar/data/2007919/000200791925000081/inhibrx-20250630.htm) · [Nasdaq corporate action](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2024-246). The holder received $30, a contingent right and one successor share per four original shares. The successor has a different PERMNO. |
| Alnylam and CRISPR Therapeutics | [Alnylam annual filing](https://www.sec.gov/Archives/edgar/data/1178670/000117867024000008/alny-20231231.htm) · [CRISPR Therapeutics annual filing](https://www.sec.gov/Archives/edgar/data/1674416/000095017024017571/crsp-20231231.htm) |

# Nissho Boki 2nd Grade curriculum — full build-out

Follows the approved scaffold from PR #1057 (`accounting/01-basic/terminology.md`, now merged).
Builds out the rest of the Nissho Boki 2nd Grade (日商簿記2級) syllabus as one-topic-per-file
markdown, each 100-300 words of prose with 3-5 `##` headings, furigana on Japanese terms,
balanced journal entries as tables, and IFRS/US GAAP mapping notes where applicable.

Each category directory gets a short `README.md` index plus its topic files.

## Commercial bookkeeping (商業簿記)

- [x] `01-basic/` — terminology.md, ledger-and-journal-flow.md, trial-balance.md, closing-entries-overview.md
- [x] `02-cash-and-receivables/` — petty-cash-and-bank-reconciliation.md, notes-receivable.md, notes-payable.md, allowance-for-doubtful-accounts.md, bad-debt-write-off.md, electronic-receivables.md
- [x] `03-inventory/` — periodic-vs-perpetual-inventory.md, inventory-valuation-fifo.md, inventory-valuation-average-cost.md, lower-of-cost-or-market.md, inventory-write-down-losses.md
- [x] `04-fixed-assets/` — acquisition-cost.md, straight-line-depreciation.md, declining-balance-depreciation.md, units-of-production-depreciation.md, disposal.md, exchange.md, impairment.md, construction-in-progress.md, leasehold-improvements.md
- [x] `05-intangible-and-deferred-assets/` — intangible-assets-overview.md, goodwill.md, software-capitalization.md, deferred-assets.md
- [x] `06-investments-and-securities/` — trading-securities.md, held-to-maturity-securities.md, available-for-sale-securities.md, subsidiary-and-affiliate-shares.md, securities-impairment.md
- [x] `07-liabilities-and-provisions/` — accrued-liabilities.md, provisions-overview.md, allowance-for-bonuses.md, retirement-benefit-obligations.md, asset-retirement-obligations.md
- [x] `08-bonds-payable/` — issuance-at-par.md, issuance-at-discount.md, issuance-at-premium.md, effective-interest-amortization.md, straight-line-amortization.md, redemption.md, convertible-bonds.md
- [x] `09-shareholders-equity/` — capital-stock-issuance.md, capital-surplus.md, retained-earnings-appropriation.md, treasury-stock-acquisition.md, treasury-stock-retirement-and-reissuance.md, dividends.md, stock-split.md
- [x] `10-tax-accounting/` — corporate-income-tax.md, consumption-tax.md, deferred-tax-overview.md, temporary-differences.md, deferred-tax-assets-and-liabilities.md
- [x] `11-foreign-currency/` — transactions.md, year-end-translation.md, forward-exchange-contracts.md
- [x] `12-leases/` — finance-vs-operating-lease.md, finance-lease-accounting-lessee.md, operating-lease-accounting.md
- [x] `13-consolidated-accounting/` — scope-and-control.md, capital-consolidation.md, intercompany-elimination.md, non-controlling-interests.md, consolidated-balance-sheet.md, consolidated-income-statement.md, equity-method.md
- [x] `14-branch-accounting/` — head-office-branch-accounts.md, inter-branch-transactions.md, branch-statement-combination.md
- [x] `15-cash-flow-statement/` — overview.md, operating-direct-method.md, operating-indirect-method.md, investing-activities.md, financing-activities.md
- [x] `16-financial-statements/` — balance-sheet-format.md, income-statement-format.md, statement-of-changes-in-equity.md, notes-to-financial-statements.md
- [x] `17-correcting-entries/` — error-correction.md, prior-period-adjustments.md
- [x] `18-revenue-recognition/` — five-step-model.md, installment-sales.md, long-term-construction-contracts.md

All 18 commercial-bookkeeping (商業簿記) categories complete as of PR #1060.

## Industrial bookkeeping / cost accounting (工業簿記・原価計算)

- [x] `20-cost-accounting-basics/` — purpose-and-flow.md, classification-by-tracing.md, classification-by-behavior.md, cost-accounting-cycle.md
- [x] `21-material-costs/` — accounting.md, purchase-and-issue.md, variance.md
- [x] `22-labor-costs/` — accounting.md, direct-vs-indirect.md, variance.md
- [x] `23-overhead-costs/` — accounting.md, allocation-rates.md, application-and-variance.md
- [x] `24-job-order-costing/` — overview.md, job-cost-sheet.md, worked-example.md
- [x] `25-process-costing/` — overview.md, equivalent-units.md, weighted-average-method.md, fifo-method.md, normal-and-abnormal-loss.md
- [x] `26-departmental-costing/` — overview.md, direct-allocation-method.md, step-down-allocation-method.md, reciprocal-allocation-method.md
- [x] `27-joint-and-by-products/` — joint-products.md, by-products.md
- [x] `28-standard-costing/` — overview.md, overhead-spending-variance.md, overhead-volume-variance.md (material/labor variances already covered in 21/22, not duplicated here)
- [x] `29-direct-costing-and-cvp/` — direct-vs-full-costing.md, cvp-analysis.md, break-even-point.md, contribution-margin.md, segment-profit-reporting.md
- [x] `30-budgeting/` — master-budget.md, flexible-budget.md, budget-variance-analysis.md

All 11 cost-accounting categories complete as of this branch.

## Per-category README

- [x] One short `README.md` per numbered category directory (index + scope) — done for every category, 01 through 30.

## Delivery

- [x] Commit per category directory, `make test` after each batch.
- [x] Open a PR once a logical group of categories is complete — PR #1060 (01-18, merged), this branch (20-30, cost accounting).
- [x] Spot-check DoD compliance via live `dod-understanding-accounting-*` Agents on several files (see PR #1060 discussion); self-checked every file against the same rubric while writing it.

**Curriculum complete**: all 29 categories (01, 02-18 commercial bookkeeping; 20-30 cost accounting), ~130 content files + 29 category READMEs.

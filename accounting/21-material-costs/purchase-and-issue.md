# Meta Information

- LICENSE: N/A (general bookkeeping knowledge; not quoted from a single copyrighted source)
- Scope: Nissho Boki (日商簿記(にっしょうぼき)) 2nd Grade, run by the Japan Chamber of Commerce and Industry.
- Source status: Unverified / general knowledge. Written from general background knowledge of the Nissho Boki curriculum; no official syllabus or textbook was fetched or checked in this session.

# Nissho Boki 2nd Grade: Material Purchase and Issue (Perpetual Tracking)

**Key term:** 継続記録法(けいぞくきろくほう) — Perpetual Inventory Method (a tracking method, not an account).

## Core Concept

Under the perpetual inventory method (継続記録法(けいぞくきろくほう)), the Materials account's balance is updated continuously with every purchase and every issue, so the quantity and cost on hand is always current — the same FIFO or average-cost cost-flow assumptions covered in `03-inventory/` apply here to valuing which specific purchase batch's cost is issued to production. This continuous tracking is what makes it possible to compute a materials usage/quantity variance (covered in `variance.md`) by comparing what was actually issued against what should have been issued, since the actual issue quantity is always known.

## Example Entry (Purchase)

| Account | Debit | Credit |
|---|---|---|
| 材料(ざいりょう) Materials | 500,000 | |
| 買掛金(かいかけきん) Accounts Payable | | 500,000 |

## Applicability

Applies to manufacturers maintaining continuous materials records; Nissho Boki 2nd Grade problems commonly give a sequence of purchases at different unit costs and a quantity issued, requiring FIFO or average-cost valuation of the issue (the same mechanics as `03-inventory/inventory-valuation-fifo.md` and `inventory-valuation-average-cost.md`, applied to production materials instead of merchandise for resale).

## References

- General knowledge of material purchase/issue tracking as taught across Nissho Boki levels; not verified against a specific textbook or the official syllabus in this session.

# Meta Information

- LICENSE: N/A (general bookkeeping knowledge; not quoted from a single copyrighted source)
- Scope: Nissho Boki (日商簿記(にっしょうぼき)) 2nd Grade, run by the Japan Chamber of Commerce and Industry.
- Source status: Unverified / general knowledge. Written from general background knowledge of the Nissho Boki curriculum; no official syllabus or textbook was fetched or checked in this session.

# Nissho Boki 2nd Grade: Finance Lease Accounting (Lessee)

**Key terms:** リース資産(リースしさん) — Lease Asset (Balance Sheet, Asset); リース債務(リースさいむ) — Lease Liability (Balance Sheet, Liability).

## Core Concept

Once a lease is classified as a finance lease (per `finance-vs-operating-lease.md`), the lessee records a Lease Asset and Lease Liability at inception, then each period depreciates the lease asset like any other fixed asset and splits each lease payment between reducing the Lease Liability (principal) and Interest Expense — exactly like repaying an installment loan. This dual treatment (depreciation on the asset side, principal/interest split on the liability side) is the core computational skill this topic tests, and mirrors how IFRS/US GAAP account for a capitalized lease liability and right-of-use asset.

## Example Entry (Lease Payment, Principal/Interest Split)

Lease payment of 60,000; interest portion 10,000, principal portion 50,000.

| Account | Debit | Credit |
|---|---|---|
| リース債務(リースさいむ) Lease Liability | 50,000 | |
| 支払利息(しはらいりそく) Interest Expense | 10,000 | |
| 現金(げんきん) Cash | | 60,000 |

## Example Entry (Depreciation of the Lease Asset)

| Account | Debit | Credit |
|---|---|---|
| 減価償却費(げんかしょうきゃくひ) Depreciation Expense | 100,000 | |
| リース資産減価償却累計額(リースしさんげんかしょうきゃくるいけいがく) Accumulated Depreciation (Lease Asset) | | 100,000 |

## Applicability

Applies to a lessee holding a finance-classified lease; Nissho Boki 2nd Grade problems typically give a lease payment schedule with the interest/principal split already computed, or ask for it to be computed using the effective-interest approach.

## References

- General knowledge of finance-lease lessee mechanics as taught across Nissho Boki levels; not verified against a specific textbook or the official syllabus in this session.

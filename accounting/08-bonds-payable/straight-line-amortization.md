# Meta Information

- LICENSE: N/A (general bookkeeping knowledge; not quoted from a single copyrighted source)
- Scope: Nissho Boki (日商簿記(にっしょうぼき)) 2nd Grade, run by the Japan Chamber of Commerce and Industry.
- Source status: Unverified / general knowledge. Written from general background knowledge of the Nissho Boki curriculum; no official syllabus or textbook was fetched or checked in this session.

# Nissho Boki 2nd Grade: Straight-Line Amortization of Bonds

**Key term:** 社債利息(しゃさいりそく) — Bond Interest Expense (Income Statement, Expense).

## Core Concept

The straight-line method amortizes a bond's discount or premium in equal installments over the bond's remaining life, regardless of the changing carrying amount — simpler to compute than the effective-interest method, but producing a constant total interest expense each period rather than one that grows or shrinks as the carrying amount moves toward face value. Nissho Boki 2nd Grade problems default to straight-line amortization unless effective-interest is explicitly specified, since it is the more commonly tested variant at this level. IFRS and US GAAP permit straight-line amortization only as an acceptable approximation when it does not differ materially from the effective-interest result; it is not the conceptually preferred method under either standard.

## Worked Example

Discount 50,000 on a bond with a 5-year remaining life → annual amortization = 50,000 ÷ 5 = 10,000, added to the carrying amount each year regardless of the balance's size.

## Example Entry

Stated coupon cash payment 50,000; straight-line discount amortization 10,000.

| Account | Debit | Credit |
|---|---|---|
| 社債利息(しゃさいりそく) Bond Interest Expense | 60,000 | |
| 現金(げんきん) Cash | | 50,000 |
| 社債(しゃさい) Bonds Payable | | 10,000 |

## Applicability

Applies to discount- or premium-issued bonds when straight-line amortization is specified (or when no method is stated, as the Nissho Boki default); compare directly against `effective-interest-amortization.md` in this directory to see how the same discount produces a flat 10,000/year here versus a changing amount under effective-interest.

## References

- General knowledge of straight-line bond amortization mechanics as taught across Nissho Boki levels; not verified against a specific textbook or the official syllabus in this session.

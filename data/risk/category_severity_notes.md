# Category severity table — rationale and open questions

`category_severity.json` scores each of the 40 CUAD categories 0–3. It is **one score per
clause type, the same for every contract**: it says how much a clause of this type matters
when it is present, not how bad this particular instance is. The per-contract part comes
from the other signals (model confidence, accumulation, missing-clause).

| score | meaning |
|---|---|
| 0 | metadata — carries no risk signal |
| 1 | Low — routine, or protective of the reviewing party |
| 2 | Medium — worth reading, usually negotiable |
| 3 | High — unbounded, structural, or hard to reverse |

Counts: 5 at 0, 9 at 1, 16 at 2, 10 at 3.

## Why the 3s

`Uncapped Liability`, `Liquidated Damages`, `Minimum Commitment` — direct, open-ended
financial exposure. `Ip Ownership Assignment`, `Irrevocable Or Perpetual License`,
`Unlimited/All-You-Can-Eat-License` — give away an asset permanently. `Non-Compete`,
`Exclusivity`, `Most Favored Nation` — constrain the business outside this contract.
`Change Of Control` — can block or tax an acquisition.

## Why some obvious-sounding clauses are 1

`Cap On Liability`, `Insurance`, `Audit Rights`, `Warranty Duration`, `Source Code Escrow`
are **protective**. Finding one is good news, so their severity-when-present is low. Their
risk shows up in the missing-clause signal instead (`30_missing_clause_signal.ipynb`),
which scores their *absence*. Scoring them high in both places would double-count.

`Competitive Restriction Exception` is a carve-out — it reduces the reach of Non-Compete,
Exclusivity and No-Solicit, so its presence lowers risk rather than raising it.

## Open questions for the Challenge Advisor

These are legal-importance judgements, not statistical ones. The table is usable as-is;
these are the rows most likely to be wrong.

1. **Whose side are we on?** The table assumes a single reviewing party reading an inbound
   contract. Several scores flip with direction — `Exclusivity` and `Most Favored Nation`
   are severe if we grant them, mild if we receive them. If there is no fixed perspective,
   these rows should probably all drop to 2.
2. **`Termination For Convenience` (2)** — the counterparty's right to walk is a risk; our
   own right to walk is protection. Same clause, opposite sign.
3. **`Renewal Term` (2) and `Notice Period To Terminate Renewal` (2)** — scored as traps
   (auto-renewal with a short notice window). Too high if auto-renewal is normal here.
4. **`Change Of Control` (3)** — severe for a company expecting to be acquired, routine
   otherwise. Possibly client-specific rather than clause-specific.
5. **Is a 0–3 scale the right granularity**, or does Accenture already have a clause
   severity rubric we should adopt instead of inventing one?

## Provenance

Authored by the team from `data/cuad/category_descriptions.csv`, not from an existing
Accenture rubric and not reviewed by a lawyer. Any result that depends on it should say so.

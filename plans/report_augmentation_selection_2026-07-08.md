# Augmentation selection — cascade_ladder_rf_v2 (Phase 4, 2026-07-08)

Target ~13/animal. Good low-res = largest comp ≥97 % + manifold + no CGAL self-intersection. Fragmented/self-intersecting SKIPPED (no alpha-wrap).

| animal | current | need | candidates | good | selected |
|---|---|---|---|---|---|
| cat | 10 | 3 | 0 | 0 | 0 (—) |
| centaur | 6 | 7 | 0 | 0 | 0 (—) |
| david | 8 | 5 | 7 | 0 | 0 (—) |
| dog | 9 | 4 | 2 | 0 | 0 (—) |
| gorilla | 4 | 9 | 17 | 0 | 0 (—) |
| lioness | 0 | 13 | 15 | 0 | 0 (—) |
| seahorse | 0 | 13 | 6 | 0 | 0 (—) |
| shark | 1 | 12 | 0 | 0 | 0 (—) |
| wolf | 3 | 10 | 0 | 0 | 0 (—) |

**Total selected: 0 new shapes.**

## Rejected candidates (why)

| shape | largest_frac | comps | nm_edges | self_intersect |
|---|---|---|---|---|
| david14 | 0.999 | 3 | 2 | None |
| david2 | 0.999 | 3 | 2 | None |
| david4 | 0.999 | 3 | 2 | None |
| david5 | 0.999 | 4 | 3 | None |
| david7 | 1.000 | 2 | 1 | None |
| david8 | 0.999 | 2 | 1 | None |
| david9 | 0.999 | 2 | 1 | None |
| dog4 | 0.999 | 3 | 2 | None |
| dog9 | 0.999 | 3 | 2 | None |
| gorilla0 | 0.934 | 24 | 0 | None |
| gorilla10 | 0.934 | 23 | 0 | None |
| gorilla11 | 0.942 | 20 | 1 | None |
| gorilla12 | 0.938 | 23 | 1 | None |
| gorilla13 | 0.941 | 20 | 1 | None |
| gorilla15 | 0.949 | 15 | 0 | None |
| gorilla16 | 0.938 | 21 | 0 | None |
| gorilla17 | 0.935 | 25 | 0 | None |
| gorilla18 | 0.940 | 21 | 0 | None |
| gorilla19 | 0.940 | 21 | 0 | None |
| gorilla2 | 0.941 | 19 | 0 | None |
| gorilla20 | 0.946 | 17 | 0 | None |
| gorilla3 | 0.933 | 24 | 0 | None |
| gorilla4 | 0.935 | 25 | 2 | None |
| gorilla6 | 0.938 | 22 | 2 | None |
| gorilla7 | 0.949 | 15 | 0 | None |
| gorilla9 | 0.939 | 20 | 0 | None |
| lioness0 | 0.781 | 63 | 168 | None |
| lioness1 | 0.781 | 68 | 174 | None |
| lioness10 | 0.785 | 63 | 166 | None |
| lioness12 | 0.785 | 64 | 161 | None |
| lioness13 | 0.790 | 64 | 176 | None |
| lioness14 | 0.791 | 63 | 164 | None |
| lioness15 | 0.786 | 66 | 175 | None |
| lioness16 | 0.786 | 63 | 165 | None |
| lioness2 | 0.797 | 67 | 168 | None |
| lioness3 | 0.786 | 63 | 169 | None |
| lioness4 | 0.789 | 61 | 173 | None |
| lioness5 | 0.791 | 63 | 162 | None |
| lioness6 | 0.785 | 68 | 180 | None |
| lioness7 | 0.792 | 65 | 167 | None |
| lioness8 | 0.783 | 68 | 173 | None |
| seahorse0 | 0.968 | 3 | 0 | None |
| seahorse1 | 0.973 | 3 | 0 | True |
| seahorse2 | 0.972 | 3 | 0 | True |
| seahorse3 | 0.974 | 3 | 0 | True |
| seahorse4 | 0.974 | 4 | 1 | None |
| seahorse5 | 0.975 | 3 | 0 | True |
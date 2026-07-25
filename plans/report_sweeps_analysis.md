# Phase-1 sweep quality analysis (TOSCA ncc_3d NEW sweeps)
_generated: 2026-06-24 16:30:23_  
_soft bars: PSNR≥36.0, Chamfer≤0.13 (strong≤0.08), MSD≤0.2; topology(CC+holes) vs GT = soft score penalty only_  
_scope: NEW handoff poses only — shapes referenced (active OR commented) in tosca_all_ncc_3d.txt and gorilla are excluded._  
_tiers: **SAVE**=passes soft bars → _sdf list · **FALLBACK**=best-of-shape but borderline (review) · **DROP** · **⚠ATTENTION**=shape with no SAVE-able sweep._  

**119 sweeps / 61 shapes · pass-soft: 62 · SAVE: 62 (41 shapes) · FALLBACK: 17 · attention: 3**

## Per-animal breakdown

| animal | shapes | SAVE sweeps (shapes) | FALLBACK | ⚠attention | note |
|---|---|---|---|---|---|
| cat | 9 | 12 (7) | 2 | 0 |  |
| centaur | 3 | 0 (0) | 3 | 0 | all borderline (chamfer just >0.10) |
| david | 6 | 6 (6) | 0 | 0 |  |
| dog | 8 | 9 (6) | 2 | 0 |  |
| horse | 6 | 0 (0) | 5 | 1 | all borderline (chamfer just >0.10) |
| michael | 17 | 26 (13) | 4 | 0 |  |
| victoria | 10 | 7 (7) | 1 | 2 |  |
| wolf | 2 | 2 (2) | 0 | 0 |  |

## Full metrics table

| shape | sweep | int | PSNR | Chamf | MSD | g2s_max | rCC | rHoles | gtCC | gtHoles | score | tier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cat1 | sweep_u17 | • | 36.72 | 0.102 | 0.085 | 4.63 | 1 | 0 | 1 | 2 | 0.775 | **SAVE** |
| cat1 | sweep_u20 | • | 36.57 | 0.085 | 0.246 | 6.12 | 2 | 0 | 1 | 2 | 1.289 |  |
| cat1 | sweep_u16 | • | 35.41 | 0.144 | 0.098 | 3.47 | 1 | 1 | 1 | 2 | 1.317 |  |
| cat10 | sweep_u17 | • | 38.74 | 0.099 | 0.148 | 4.27 | 27 | 34 | 1 | 2 | 1.241 | **SAVE** |
| cat10 | sweep_u16 | • | 38.67 | 0.100 | 0.153 | 4.93 | 30 | 42 | 1 | 2 | 1.253 | **SAVE** |
| cat10 | sweep_u20 | • | 38.85 | 0.094 | 0.262 | 7.49 | 14 | 8 | 1 | 2 | 1.485 |  |
| cat3 | sweep_u17 | • | 37.19 | 0.095 | 0.112 | 3.44 | 5 | 8 | 1 | 2 | 1.188 | **SAVE** |
| cat3 | sweep_u16 | • | 37.80 | 0.103 | 0.110 | 3.18 | 5 | 4 | 1 | 2 | 1.290 | **SAVE** |
| cat3 | sweep_u20 | • | 37.55 | 0.087 | 0.285 | 6.63 | 2 | 0 | 1 | 2 | 1.509 |  |
| cat4 | sweep_u17 | • | 37.65 | 0.107 | 0.103 | 2.75 | 1 | 0 | 1 | 2 | 0.836 | **SAVE** |
| cat4 | sweep_u16 | • | 37.63 | 0.112 | 0.106 | 3.30 | 1 | 0 | 1 | 2 | 0.905 | **SAVE** |
| cat4 | sweep_u20 | • | 37.31 | 0.095 | 0.287 | 7.11 | 4 | 0 | 1 | 2 | 1.623 |  |
| cat5 | sweep_u17 | • | 38.37 | 0.085 | 0.129 | 3.70 | 8 | 17 | 1 | 2 | 1.062 | **SAVE** |
| cat5 | sweep_u16 | • | 38.45 | 0.089 | 0.123 | 3.21 | 17 | 16 | 1 | 2 | 1.108 | **SAVE** |
| cat5 | sweep_u20 | • | 38.54 | 0.084 | 0.246 | 7.68 | 4 | 0 | 1 | 2 | 1.281 |  |
| cat6 | sweep_u20 | • | 34.77 | 0.143 | 0.219 | 7.33 | 1 | 0 | 1 | 2 | 1.414 | _FALLBACK_ |
| cat6 | sweep_u17 | • | 30.14 | 0.311 | 0.148 | 7.73 | 4 | 12 | 1 | 2 | 4.046 |  |
| cat6 | sweep_u16 | • | 22.34 | 0.536 | 0.454 | 9.39 | 6 | 69 | 1 | 2 | 8.345 |  |
| cat7 | sweep_u20 | • | 36.64 | 0.125 | 0.172 | 8.91 | 5 | 3 | 1 | 2 | 1.562 | **SAVE** |
| cat7 | sweep_u17 | • | 30.70 | 0.260 | 0.069 | 4.69 | 24 | 34 | 1 | 2 | 3.392 |  |
| cat7 | sweep_u16 | • | 19.03 | 1.046 | 2.749 | 16.21 | 25 | 44 | 1 | 2 | 26.286 |  |
| cat8 | sweep_u17 | • | 38.88 | 0.090 | 0.132 | 3.42 | 20 | 45 | 1 | 2 | 1.121 | **SAVE** |
| cat8 | sweep_u16 | • | 38.84 | 0.095 | 0.134 | 3.06 | 28 | 31 | 1 | 2 | 1.186 | **SAVE** |
| cat8 | sweep_u20 | • | 38.61 | 0.090 | 0.250 | 6.88 | 13 | 12 | 1 | 2 | 1.371 |  |
| cat9 | sweep_u20 | • | 36.33 | 0.075 | 0.221 | 9.45 | 6 | 1 | 1 | 2 | 1.106 | _FALLBACK_ |
| cat9 | sweep_u17 | • | 32.66 | 0.123 | 0.113 | 7.58 | 10 | 31 | 1 | 2 | 1.632 |  |
| cat9 | sweep_u16 | • | 26.35 | 0.312 | 0.350 | 9.35 | 3 | 26 | 1 | 2 | 4.911 |  |
| centaur2 | sweep_u8 | • | 34.95 | 0.101 | 0.125 | 3.60 | 3 | 0 | 1 | 0 | 0.797 | _FALLBACK_ |
| centaur2 | sweep_u14 | • | 34.97 | 0.102 | 0.125 | 4.10 | 2 | 0 | 1 | 0 | 0.806 |  |
| centaur2 | sweep_u17 | • | 31.63 | 0.225 | 0.223 | 12.36 | 2 | 8 | 1 | 0 | 3.043 |  |
| centaur2 | sweep_u19 | • | 19.82 | 0.938 | 3.141 | 23.82 | 9 | 90 | 1 | 0 | 26.880 |  |
| centaur3 | sweep_u17 | • | 36.19 | 0.103 | 0.212 | 4.56 | 1 | 1 | 1 | 1 | 0.354 | _FALLBACK_ |
| centaur3 | sweep_u8 | • | 36.15 | 0.094 | 0.211 | 6.00 | 1 | 0 | 1 | 1 | 0.734 |  |
| centaur3 | sweep_u14 | • | 36.12 | 0.094 | 0.224 | 8.08 | 1 | 0 | 1 | 1 | 0.789 |  |
| centaur3 | sweep_u19 | • | 33.14 | 0.165 | 0.248 | 5.73 | 1 | 4 | 1 | 1 | 1.883 |  |
| centaur4 | sweep_u17 | • | 35.73 | 0.086 | 0.173 | 4.26 | 1 | 1 | 1 | 1 | 0.083 | _FALLBACK_ |
| centaur4 | sweep_u14 | • | 35.84 | 0.079 | 0.168 | 4.62 | 1 | 0 | 1 | 1 | 0.505 |  |
| centaur4 | sweep_u8 | • | 35.76 | 0.078 | 0.171 | 6.25 | 1 | 0 | 1 | 1 | 0.507 |  |
| centaur4 | sweep_u19 | • | 31.06 | 0.140 | 0.201 | 7.23 | 1 | 4 | 1 | 1 | 1.398 |  |
| david1 | sweep_u17 | • | 36.88 | 0.114 | 0.096 | 2.74 | 1 | 0 | 1 | 4 | 0.924 | **SAVE** |
| david10 | sweep_u17 | • | 36.85 | 0.071 | 0.117 | 3.44 | 1 | 0 | 1 | 3 | 0.500 | **SAVE** |
| david11 | sweep_u17 | • | 36.35 | 0.114 | 0.072 | 2.62 | 2 | 1 | 1 | 3 | 1.421 | **SAVE** |
| david12 | sweep_u17 | • | 37.42 | 0.065 | 0.088 | 3.32 | 1 | 0 | 1 | 4 | 0.500 | **SAVE** |
| david13 | sweep_u17 | • | 37.87 | 0.085 | 0.113 | 2.92 | 1 | 1 | 1 | 4 | 0.563 | **SAVE** |
| david6 | sweep_u17 | • | 37.34 | 0.088 | 0.171 | 6.08 | 1 | 0 | 1 | 4 | 0.600 | **SAVE** |
| dog1 | sweep_u17 | • | 36.73 | 0.121 | 0.083 | 2.65 | 17 | 13 | 1 | 2 | 1.513 | **SAVE** |
| dog1 | sweep_u15 | • | 36.90 | 0.131 | 0.081 | 2.90 | 11 | 8 | 1 | 2 | 1.640 |  |
| dog10 | sweep_u17 | • | 33.38 | 0.154 | 0.065 | 5.33 | 1 | 0 | 1 | 2 | 1.500 | _FALLBACK_ |
| dog10 | sweep_u15 | • | 27.06 | 0.321 | 0.199 | 5.38 | 4 | 12 | 1 | 2 | 4.259 |  |
| dog2 | sweep_u15 | • | 36.69 | 0.119 | 0.096 | 2.86 | 6 | 2 | 1 | 2 | 0.982 | **SAVE** |
| dog2 | sweep_u17 | • | 37.26 | 0.116 | 0.102 | 2.51 | 20 | 5 | 1 | 2 | 1.449 | **SAVE** |
| dog3 | sweep_u17 | • | 37.52 | 0.129 | 0.093 | 2.47 | 21 | 15 | 1 | 2 | 1.617 | **SAVE** |
| dog3 | sweep_u15 | • | 37.46 | 0.130 | 0.086 | 2.71 | 29 | 13 | 1 | 2 | 1.626 |  |
| dog5 | sweep_u17 | • | 36.90 | 0.112 | 0.096 | 2.79 | 20 | 10 | 1 | 2 | 1.399 | **SAVE** |
| dog5 | sweep_u15 | • | 37.10 | 0.120 | 0.092 | 2.53 | 20 | 11 | 1 | 2 | 1.495 | **SAVE** |
| dog6 | sweep_u17 | • | 36.87 | 0.113 | 0.101 | 2.76 | 27 | 11 | 1 | 2 | 1.415 | **SAVE** |
| dog6 | sweep_u15 | • | 37.04 | 0.115 | 0.095 | 2.54 | 29 | 15 | 1 | 2 | 1.437 | **SAVE** |
| dog7 | sweep_u17 | • | 36.14 | 0.120 | 0.061 | 2.47 | 2 | 0 | 1 | 2 | 1.502 | **SAVE** |
| dog7 | sweep_u15 | • | 31.82 | 0.229 | 0.107 | 5.69 | 3 | 14 | 1 | 2 | 2.973 |  |
| dog8 | sweep_u17 | • | 35.34 | 0.165 | 0.060 | 2.98 | 8 | 8 | 1 | 2 | 2.087 | _FALLBACK_ |
| dog8 | sweep_u15 | • | 30.88 | 0.258 | 0.087 | 5.24 | 4 | 12 | 1 | 2 | 3.370 |  |
| horse14 | sweep_u14 | • | 36.79 | 0.149 | 0.299 | 5.69 | 1 | 0 | 1 | 0 | 1.354 | _FALLBACK_ |
| horse14 | sweep_u8 | • | 37.02 | 0.150 | 0.296 | 5.65 | 1 | 0 | 1 | 0 | 1.356 |  |
| horse15 | sweep_u8 | • | 37.46 | 0.156 | 0.377 | 6.64 | 1 | 0 | 1 | 0 | 1.842 | _FALLBACK_ |
| horse15 | sweep_u14 | • | 37.54 | 0.155 | 0.390 | 7.17 | 1 | 0 | 1 | 0 | 1.889 |  |
| horse17 | sweep_u8 | • | 36.72 | 0.162 | 0.317 | 6.20 | 1 | 0 | 1 | 0 | 1.612 | _FALLBACK_ |
| horse17 | sweep_u14 | • | 36.56 | 0.163 | 0.319 | 6.01 | 1 | 0 | 1 | 0 | 1.626 |  |
| horse5 | sweep_u14 | • | 34.44 | 0.257 | 0.349 | 16.48 | 1 | 1 | 1 | 1 | 3.005 |  |
| horse5 | sweep_u8 | • | 34.43 | 0.251 | 0.331 | 12.27 | 1 | 7 | 1 | 1 | 3.337 |  |
| horse6 | sweep_u14 | • | 36.22 | 0.148 | 0.305 | 7.05 | 1 | 0 | 1 | 1 | 1.879 | _FALLBACK_ |
| horse6 | sweep_u8 | • | 36.31 | 0.149 | 0.309 | 5.66 | 1 | 0 | 1 | 1 | 1.913 |  |
| horse7 | sweep_u8 | • | 36.79 | 0.152 | 0.319 | 6.71 | 1 | 0 | 1 | 0 | 1.489 | _FALLBACK_ |
| horse7 | sweep_u14 | • | 36.73 | 0.151 | 0.323 | 6.81 | 1 | 0 | 1 | 0 | 1.503 |  |
| michael1 | sweep_u14 | • | 37.12 | 0.078 | 0.125 | 5.96 | 9 | 1 | 1 | 4 | 1.000 | **SAVE** |
| michael1 | sweep_u17 | • | 37.53 | 0.081 | 0.131 | 3.85 | 5 | 0 | 1 | 4 | 1.011 | **SAVE** |
| michael10 | sweep_u17 | • | 37.41 | 0.106 | 0.155 | 3.73 | 1 | 0 | 1 | 3 | 0.824 | **SAVE** |
| michael10 | sweep_u14 | • | 37.41 | 0.105 | 0.150 | 6.78 | 2 | 0 | 1 | 3 | 1.311 | **SAVE** |
| michael11 | sweep_u14 | • | 35.07 | 0.091 | 0.047 | 2.65 | 4 | 2 | 1 | 3 | 1.158 | _FALLBACK_ |
| michael11 | sweep_u17 | • | 29.85 | 0.199 | 0.072 | 4.77 | 5 | 24 | 1 | 3 | 2.660 |  |
| michael12 | sweep_u17 | • | 37.26 | 0.084 | 0.131 | 4.59 | 1 | 0 | 1 | 3 | 0.544 | **SAVE** |
| michael12 | sweep_u14 | • | 37.38 | 0.080 | 0.132 | 6.55 | 2 | 0 | 1 | 3 | 1.000 | **SAVE** |
| michael13 | sweep_u17 | • | 36.75 | 0.083 | 0.129 | 3.93 | 1 | 0 | 1 | 4 | 0.537 | **SAVE** |
| michael13 | sweep_u14 | • | 36.90 | 0.080 | 0.125 | 4.55 | 2 | 0 | 1 | 4 | 1.005 | **SAVE** |
| michael14 | sweep_u14 | • | 35.86 | 0.076 | 0.063 | 3.46 | 4 | 0 | 1 | 4 | 1.004 | _FALLBACK_ |
| michael14 | sweep_u17 | • | 32.91 | 0.170 | 0.073 | 9.50 | 1 | 2 | 1 | 4 | 1.715 |  |
| michael15 | sweep_u14 | • | 37.63 | 0.073 | 0.108 | 5.17 | 1 | 0 | 1 | 4 | 0.500 | **SAVE** |
| michael15 | sweep_u17 | • | 37.53 | 0.076 | 0.114 | 4.00 | 1 | 0 | 1 | 4 | 0.500 | **SAVE** |
| michael17 | sweep_u14 | • | 35.34 | 0.062 | 0.060 | 2.84 | 1 | 4 | 1 | 3 | 0.518 | _FALLBACK_ |
| michael17 | sweep_u17 | • | 31.55 | 0.126 | 0.088 | 6.27 | 10 | 17 | 1 | 3 | 1.703 |  |
| michael18 | sweep_u14 | • | 36.54 | 0.099 | 0.136 | 3.57 | 2 | 0 | 1 | 3 | 1.237 | **SAVE** |
| michael18 | sweep_u17 | • | 36.37 | 0.101 | 0.142 | 3.51 | 2 | 0 | 1 | 3 | 1.261 | **SAVE** |
| michael19 | sweep_u17 | • | 36.19 | 0.075 | 0.125 | 3.38 | 1 | 0 | 1 | 4 | 0.500 | **SAVE** |
| michael19 | sweep_u14 | • | 36.27 | 0.072 | 0.121 | 4.43 | 2 | 0 | 1 | 4 | 1.000 | **SAVE** |
| michael3 | sweep_u14 | • | 37.24 | 0.066 | 0.099 | 4.53 | 6 | 1 | 1 | 3 | 1.000 | **SAVE** |
| michael3 | sweep_u17 | • | 37.02 | 0.070 | 0.104 | 2.78 | 2 | 0 | 1 | 3 | 1.000 | **SAVE** |
| michael4 | sweep_u14 | • | 36.93 | 0.077 | 0.134 | 5.43 | 1 | 0 | 1 | 4 | 0.500 | **SAVE** |
| michael4 | sweep_u17 | • | 36.85 | 0.078 | 0.139 | 4.00 | 1 | 0 | 1 | 4 | 0.500 | **SAVE** |
| michael5 | sweep_u17 | • | 37.77 | 0.092 | 0.179 | 3.75 | 1 | 0 | 1 | 4 | 0.652 | **SAVE** |
| michael5 | sweep_u14 | • | 38.04 | 0.088 | 0.160 | 5.15 | 5 | 0 | 1 | 4 | 1.099 | **SAVE** |
| michael6 | sweep_u17 | • | 36.74 | 0.071 | 0.123 | 3.52 | 1 | 0 | 1 | 4 | 0.500 | **SAVE** |
| michael6 | sweep_u14 | • | 37.00 | 0.071 | 0.119 | 4.62 | 2 | 0 | 1 | 4 | 1.000 | **SAVE** |
| michael7 | sweep_u14 | • | 36.89 | 0.107 | 0.130 | 3.96 | 2 | 1 | 1 | 3 | 1.332 | **SAVE** |
| michael7 | sweep_u17 | • | 37.02 | 0.110 | 0.137 | 2.92 | 3 | 0 | 1 | 3 | 1.372 | **SAVE** |
| michael8 | sweep_u17 | • | 35.78 | 0.072 | 0.071 | 2.94 | 1 | 0 | 1 | 4 | 0.506 | _FALLBACK_ |
| michael8 | sweep_u14 | • | 35.66 | 0.067 | 0.081 | 2.46 | 2 | 0 | 1 | 4 | 1.009 |  |
| michael9 | sweep_u14 | • | 37.10 | 0.125 | 0.163 | 6.84 | 5 | 1 | 1 | 3 | 1.566 | **SAVE** |
| michael9 | sweep_u17 | • | 36.98 | 0.127 | 0.194 | 3.80 | 3 | 0 | 1 | 3 | 1.587 | **SAVE** |
| victoria1 | sweep_u15 | • | 37.27 | 0.088 | 0.112 | 3.17 | 4 | 9 | 1 | 3 | 1.095 | **SAVE** |
| victoria10 | sweep_u15 | • | 37.12 | 0.063 | 0.123 | 4.31 | 1 | 0 | 1 | 3 | 0.500 | **SAVE** |
| victoria12 | sweep_u15 | • | 37.87 | 0.081 | 0.163 | 5.38 | 2 | 0 | 1 | 3 | 1.015 | **SAVE** |
| victoria17 | sweep_u15 | • | 37.86 | 0.104 | 0.095 | 2.73 | 3 | 0 | 1 | 3 | 1.304 | **SAVE** |
| victoria21 | sweep_u15 | • | 28.18 | 0.479 | 0.162 | 7.22 | 6 | 12 | 1 | 3 | 6.207 |  |
| victoria23 | sweep_u15 | • | 28.64 | 0.292 | 0.136 | 8.28 | 2 | 8 | 1 | 3 | 3.858 |  |
| victoria24 | sweep_u15 | • | 36.54 | 0.089 | 0.109 | 3.09 | 2 | 2 | 1 | 3 | 1.112 | **SAVE** |
| victoria25 | sweep_u15 | • | 37.62 | 0.068 | 0.137 | 3.58 | 7 | 5 | 1 | 3 | 1.000 | **SAVE** |
| victoria4 | sweep_u15 | • | 37.54 | 0.077 | 0.118 | 3.21 | 2 | 0 | 1 | 3 | 1.000 | **SAVE** |
| victoria7 | sweep_u15 | • | 32.74 | 0.137 | 0.080 | 4.22 | 4 | 1 | 1 | 3 | 1.802 | _FALLBACK_ |
| wolf1 | sweep_u8 | • | 37.17 | 0.065 | 0.095 | 3.18 | 1 | 0 | 1 | 0 | 0.000 | **SAVE** |
| wolf2 | sweep_u8 | • | 36.72 | 0.068 | 0.102 | 3.50 | 1 | 0 | 1 | 0 | 0.000 | **SAVE** |

## SAVE — sweeps to write to per-animal `_sdf` lists

### cat  →  `tosca_cat_ncc_3d_sdf.txt`  (12)
- cat1/sweep_u17  (PSNR 36.7, Chamf 0.102, MSD 0.085, score 0.775)
- cat10/sweep_u17  (PSNR 38.7, Chamf 0.099, MSD 0.148, score 1.241)
- cat10/sweep_u16  (PSNR 38.7, Chamf 0.100, MSD 0.153, score 1.253)
- cat3/sweep_u17  (PSNR 37.2, Chamf 0.095, MSD 0.112, score 1.188)
- cat3/sweep_u16  (PSNR 37.8, Chamf 0.103, MSD 0.110, score 1.290)
- cat4/sweep_u17  (PSNR 37.7, Chamf 0.107, MSD 0.103, score 0.836)
- cat4/sweep_u16  (PSNR 37.6, Chamf 0.112, MSD 0.106, score 0.905)
- cat5/sweep_u17  (PSNR 38.4, Chamf 0.085, MSD 0.129, score 1.062)
- cat5/sweep_u16  (PSNR 38.4, Chamf 0.089, MSD 0.123, score 1.108)
- cat7/sweep_u20  (PSNR 36.6, Chamf 0.125, MSD 0.172, score 1.562)
- cat8/sweep_u17  (PSNR 38.9, Chamf 0.090, MSD 0.132, score 1.121)
- cat8/sweep_u16  (PSNR 38.8, Chamf 0.095, MSD 0.134, score 1.186)

### david  →  `tosca_david_ncc_3d_sdf.txt`  (6)
- david1/sweep_u17  (PSNR 36.9, Chamf 0.114, MSD 0.096, score 0.924)
- david10/sweep_u17  (PSNR 36.9, Chamf 0.071, MSD 0.117, score 0.500)
- david11/sweep_u17  (PSNR 36.4, Chamf 0.114, MSD 0.072, score 1.421)
- david12/sweep_u17  (PSNR 37.4, Chamf 0.065, MSD 0.088, score 0.500)
- david13/sweep_u17  (PSNR 37.9, Chamf 0.085, MSD 0.113, score 0.563)
- david6/sweep_u17  (PSNR 37.3, Chamf 0.088, MSD 0.171, score 0.600)

### dog  →  `tosca_dog_ncc_3d_sdf.txt`  (9)
- dog1/sweep_u17  (PSNR 36.7, Chamf 0.121, MSD 0.083, score 1.513)
- dog2/sweep_u15  (PSNR 36.7, Chamf 0.119, MSD 0.096, score 0.982)
- dog2/sweep_u17  (PSNR 37.3, Chamf 0.116, MSD 0.102, score 1.449)
- dog3/sweep_u17  (PSNR 37.5, Chamf 0.129, MSD 0.093, score 1.617)
- dog5/sweep_u17  (PSNR 36.9, Chamf 0.112, MSD 0.096, score 1.399)
- dog5/sweep_u15  (PSNR 37.1, Chamf 0.120, MSD 0.092, score 1.495)
- dog6/sweep_u17  (PSNR 36.9, Chamf 0.113, MSD 0.101, score 1.415)
- dog6/sweep_u15  (PSNR 37.0, Chamf 0.115, MSD 0.095, score 1.437)
- dog7/sweep_u17  (PSNR 36.1, Chamf 0.120, MSD 0.061, score 1.502)

### michael  →  `tosca_michael_ncc_3d_sdf.txt`  (26)
- michael1/sweep_u14  (PSNR 37.1, Chamf 0.078, MSD 0.125, score 1.000)
- michael1/sweep_u17  (PSNR 37.5, Chamf 0.081, MSD 0.131, score 1.011)
- michael10/sweep_u17  (PSNR 37.4, Chamf 0.106, MSD 0.155, score 0.824)
- michael10/sweep_u14  (PSNR 37.4, Chamf 0.105, MSD 0.150, score 1.311)
- michael12/sweep_u17  (PSNR 37.3, Chamf 0.084, MSD 0.131, score 0.544)
- michael12/sweep_u14  (PSNR 37.4, Chamf 0.080, MSD 0.132, score 1.000)
- michael13/sweep_u17  (PSNR 36.7, Chamf 0.083, MSD 0.129, score 0.537)
- michael13/sweep_u14  (PSNR 36.9, Chamf 0.080, MSD 0.125, score 1.005)
- michael15/sweep_u14  (PSNR 37.6, Chamf 0.073, MSD 0.108, score 0.500)
- michael15/sweep_u17  (PSNR 37.5, Chamf 0.076, MSD 0.114, score 0.500)
- michael18/sweep_u14  (PSNR 36.5, Chamf 0.099, MSD 0.136, score 1.237)
- michael18/sweep_u17  (PSNR 36.4, Chamf 0.101, MSD 0.142, score 1.261)
- michael19/sweep_u17  (PSNR 36.2, Chamf 0.075, MSD 0.125, score 0.500)
- michael19/sweep_u14  (PSNR 36.3, Chamf 0.072, MSD 0.121, score 1.000)
- michael3/sweep_u14  (PSNR 37.2, Chamf 0.066, MSD 0.099, score 1.000)
- michael3/sweep_u17  (PSNR 37.0, Chamf 0.070, MSD 0.104, score 1.000)
- michael4/sweep_u14  (PSNR 36.9, Chamf 0.077, MSD 0.134, score 0.500)
- michael4/sweep_u17  (PSNR 36.9, Chamf 0.078, MSD 0.139, score 0.500)
- michael5/sweep_u17  (PSNR 37.8, Chamf 0.092, MSD 0.179, score 0.652)
- michael5/sweep_u14  (PSNR 38.0, Chamf 0.088, MSD 0.160, score 1.099)
- michael6/sweep_u17  (PSNR 36.7, Chamf 0.071, MSD 0.123, score 0.500)
- michael6/sweep_u14  (PSNR 37.0, Chamf 0.071, MSD 0.119, score 1.000)
- michael7/sweep_u14  (PSNR 36.9, Chamf 0.107, MSD 0.130, score 1.332)
- michael7/sweep_u17  (PSNR 37.0, Chamf 0.110, MSD 0.137, score 1.372)
- michael9/sweep_u14  (PSNR 37.1, Chamf 0.125, MSD 0.163, score 1.566)
- michael9/sweep_u17  (PSNR 37.0, Chamf 0.127, MSD 0.194, score 1.587)

### victoria  →  `tosca_victoria_ncc_3d_sdf.txt`  (7)
- victoria1/sweep_u15  (PSNR 37.3, Chamf 0.088, MSD 0.112, score 1.095)
- victoria10/sweep_u15  (PSNR 37.1, Chamf 0.063, MSD 0.123, score 0.500)
- victoria12/sweep_u15  (PSNR 37.9, Chamf 0.081, MSD 0.163, score 1.015)
- victoria17/sweep_u15  (PSNR 37.9, Chamf 0.104, MSD 0.095, score 1.304)
- victoria24/sweep_u15  (PSNR 36.5, Chamf 0.089, MSD 0.109, score 1.112)
- victoria25/sweep_u15  (PSNR 37.6, Chamf 0.068, MSD 0.137, score 1.000)
- victoria4/sweep_u15  (PSNR 37.5, Chamf 0.077, MSD 0.118, score 1.000)

### wolf  →  `tosca_wolf_ncc_3d_sdf.txt`  (2)
- wolf1/sweep_u8  (PSNR 37.2, Chamf 0.065, MSD 0.095, score 0.000)
- wolf2/sweep_u8  (PSNR 36.7, Chamf 0.068, MSD 0.102, score 0.000)


## FALLBACK — best-of-shape but borderline (review; included only with --include_fallback)

### cat  →  `tosca_cat_ncc_3d_sdf.txt`  (2)
- cat6/sweep_u20 [FALLBACK]  (PSNR 34.8, Chamf 0.143, MSD 0.219, score 1.414)
- cat9/sweep_u20 [FALLBACK]  (PSNR 36.3, Chamf 0.075, MSD 0.221, score 1.106)

### centaur  →  `tosca_centaur_ncc_3d_sdf.txt`  (3)
- centaur2/sweep_u8 [FALLBACK]  (PSNR 34.9, Chamf 0.101, MSD 0.125, score 0.797)
- centaur3/sweep_u17 [FALLBACK]  (PSNR 36.2, Chamf 0.103, MSD 0.212, score 0.354)
- centaur4/sweep_u17 [FALLBACK]  (PSNR 35.7, Chamf 0.086, MSD 0.173, score 0.083)

### dog  →  `tosca_dog_ncc_3d_sdf.txt`  (2)
- dog10/sweep_u17 [FALLBACK]  (PSNR 33.4, Chamf 0.154, MSD 0.065, score 1.500)
- dog8/sweep_u17 [FALLBACK]  (PSNR 35.3, Chamf 0.165, MSD 0.060, score 2.087)

### horse  →  `tosca_horse_ncc_3d_sdf.txt`  (5)
- horse14/sweep_u14 [FALLBACK]  (PSNR 36.8, Chamf 0.149, MSD 0.299, score 1.354)
- horse15/sweep_u8 [FALLBACK]  (PSNR 37.5, Chamf 0.156, MSD 0.377, score 1.842)
- horse17/sweep_u8 [FALLBACK]  (PSNR 36.7, Chamf 0.162, MSD 0.317, score 1.612)
- horse6/sweep_u14 [FALLBACK]  (PSNR 36.2, Chamf 0.148, MSD 0.305, score 1.879)
- horse7/sweep_u8 [FALLBACK]  (PSNR 36.8, Chamf 0.152, MSD 0.319, score 1.489)

### michael  →  `tosca_michael_ncc_3d_sdf.txt`  (4)
- michael11/sweep_u14 [FALLBACK]  (PSNR 35.1, Chamf 0.091, MSD 0.047, score 1.158)
- michael14/sweep_u14 [FALLBACK]  (PSNR 35.9, Chamf 0.076, MSD 0.063, score 1.004)
- michael17/sweep_u14 [FALLBACK]  (PSNR 35.3, Chamf 0.062, MSD 0.060, score 0.518)
- michael8/sweep_u17 [FALLBACK]  (PSNR 35.8, Chamf 0.072, MSD 0.071, score 0.506)

### victoria  →  `tosca_victoria_ncc_3d_sdf.txt`  (1)
- victoria7/sweep_u15 [FALLBACK]  (PSNR 32.7, Chamf 0.137, MSD 0.080, score 1.802)


## ⚠ ATTENTION — shapes with NO SAVE-able sweep (suspicious-data policy)

- **horse5**: best=sweep_u14 PSNR 34.4, Chamf 0.257, MSD 0.349 → likely poor training/pose; recommend re-train or exclude.
- **victoria21**: best=sweep_u15 PSNR 28.2, Chamf 0.479, MSD 0.162 → likely poor training/pose; recommend re-train or exclude.
- **victoria23**: best=sweep_u15 PSNR 28.6, Chamf 0.292, MSD 0.136 → likely poor training/pose; recommend re-train or exclude.
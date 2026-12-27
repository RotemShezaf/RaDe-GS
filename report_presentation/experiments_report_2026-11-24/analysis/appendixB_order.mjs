// Attainable order from the Appendix-B error model of the article, fitted to both ladders.
//
//   E(h) = alpha_c h^{p_c} + beta h^{-s}          (article, Eq. error-model; s = 1 or 1/2)
//   p_obs(hmin,hmax) = p - [ln(1+rho(hmin)) - ln(1+rho(hmax))] / ln(hmax/hmin)   (Prop. "Observed order")
//   rho(h) = beta / (alpha h^{p+s})
//   corollary (rho(hmax) << 1 << rho(hmin)):  ln(alpha hmax^p hmin^s / beta) / ln(hmax/hmin)
//
// alpha_c, p_c are fitted per ladder, beta is shared by the two ladders (joint least squares on ln E).
// Data: per-level MAE of our V^4 models, copied from
//   generated/tables/tab_sphere_mae_full.tex       (log ladder, row "Ours ($V^4$)")
//   generated/tables/tab_sphere_doubling_mae.tex   (doubling ladder, row "Ours ($V^4$, float64 pipeline)")
// (three significant digits, as printed there).
//
// Run:  node experiments_report/analysis/appendixB_order.mjs
// Writes numbers_pl_appB.tex and tab_pl_appB.tex next to this file.
import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const NSHAPES = 20;

const LADDERS = [
  {
    key: 'Log', name: 'log ladder', first: 1,
    h: [0.0465, 0.0572, 0.0703, 0.0863, 0.106, 0.13, 0.16, 0.197, 0.242, 0.297, 0.364, 0.446, 0.548, 0.666, 0.817, 0.985],
    E: [1.41e-5, 2.07e-5, 4.35e-5, 10.5e-5, 21.2e-5, 45.7e-5, 8.99e-4, 17.4e-4, 35.2e-4, 84.7e-4, 190e-4, 404e-4, 1952e-4, 2190e-4, 2266e-4, 2314e-4],
    sd: [0.19e-5, 0.24e-5, 0.48e-5, 0.79e-5, 1.34e-5, 3.89e-5, 0.61e-4, 1.10e-4, 2.71e-4, 9.21e-4, 21.0e-4, 67.8e-4, 58.5e-4, 34.2e-4, 50.8e-4, 51.6e-4],
    fitLevels: [1, 12],   // fine side of the collapse (asymptotic range of the report, App. B)
  },
  {
    key: 'Dbl', name: 'doubling ladder', first: 2,
    h: [0.00822, 0.0116, 0.0164, 0.0233, 0.0329, 0.0465, 0.0658, 0.093, 0.131, 0.186, 0.263, 0.368, 0.517, 0.724, 0.985],
    E: [11.2e-6, 1.04e-5, 1.26e-5, 2.73e-5, 6.10e-5, 1.40e-4, 3.08e-4, 7.60e-4, 1.94e-3, 5.25e-3, 14.5e-3, 3.12e-2, 5.27e-2, 4.46e-2, 5.71e-2],
    sd: [1.07e-6, 0.15e-5, 0.14e-5, 0.37e-5, 0.57e-5, 0.13e-4, 0.34e-4, 1.77e-4, 0.88e-3, 1.66e-3, 3.94e-3, 0.59e-2, 1.96e-2, 1.75e-2, 2.19e-2],
    fitLevels: [2, 14],
  },
];
const idx = (L, level) => level - L.first;
const levelsIn = (L, [a, b]) => { const out = []; for (let l = a; l <= b; l++) out.push(idx(L, l)); return out; };

// ---------- small linear algebra ----------
function solve(A, b) {            // Gaussian elimination with partial pivoting
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
  return x;
}
function inverse(A) {
  const n = A.length, cols = [];
  for (let j = 0; j < n; j++) cols.push(solve(A, A.map((_, i) => (i === j ? 1 : 0))));
  return A.map((_, i) => cols.map(c => c[i]));
}
function linfit(x, y) {
  const n = x.length, mx = x.reduce((a, b) => a + b) / n, my = y.reduce((a, b) => a + b) / n;
  let sxx = 0, sxy = 0; for (let i = 0; i < n; i++) { sxx += (x[i] - mx) ** 2; sxy += (x[i] - mx) * (y[i] - my); }
  const slope = sxy / sxx, icpt = my - slope * mx;
  let rss = 0; for (let i = 0; i < n; i++) rss += (y[i] - icpt - slope * x[i]) ** 2;
  return { slope, icpt, se: n > 2 ? Math.sqrt(rss / ((n - 2) * sxx)) : NaN };
}

// ---------- model ----------
// theta = [ln alpha_1, p_1, ln alpha_2, p_2, ln beta]
const lnE = (th, c, h, s) => Math.log(Math.exp(th[2 * c] + th[2 * c + 1] * Math.log(h)) + Math.exp(th[4] - s * Math.log(h)));
function points() {
  const P = [];
  LADDERS.forEach((L, c) => levelsIn(L, L.fitLevels).forEach(i => P.push({ c, h: L.h[i], y: Math.log(L.E[i]) })));
  return P;
}
const residuals = (th, s, P) => P.map(q => q.y - lnE(th, q.c, q.h, s));
function jacobian(f, th) {
  const f0 = f(th), J = f0.map(() => new Array(th.length).fill(0));
  th.forEach((_, j) => {
    const d = 1e-6 * Math.max(1, Math.abs(th[j])), a = [...th], b = [...th]; a[j] += d; b[j] -= d;
    const fa = f(a), fb = f(b); f0.forEach((_, i) => { J[i][j] = (fa[i] - fb[i]) / (2 * d); });
  });
  return J;
}
function fit(s) {
  const P = points();
  const init = [];
  LADDERS.forEach(L => { const I = levelsIn(L, L.fitLevels); const r = linfit(I.map(i => Math.log(L.h[i])), I.map(i => Math.log(L.E[i]))); init.push(r.icpt, r.slope); });
  let best = null;
  for (const lb0 of [-20, -18, -16, -14, -12]) {           // several starts for ln beta
    let th = [...init, lb0], lam = 1e-3;
    const f = t => residuals(t, s, P);
    let rss = f(th).reduce((a, r) => a + r * r, 0);
    for (let it = 0; it < 2000; it++) {
      const r = f(th), J = jacobian(f, th), n = th.length;
      const A = Array.from({ length: n }, (_, a) => Array.from({ length: n }, (_, b) => J.reduce((acc, row) => acc + row[a] * row[b], 0)));
      const g = Array.from({ length: n }, (_, a) => -J.reduce((acc, row, i) => acc + row[a] * r[i], 0));
      const Ad = A.map((row, a) => row.map((v, b) => (a === b ? v * (1 + lam) : v)));
      const step = solve(Ad, g), cand = th.map((v, k) => v + step[k]);
      const rssC = f(cand).reduce((a, x) => a + x * x, 0);
      if (rssC < rss) { const done = rss - rssC < 1e-15; th = cand; rss = rssC; lam = Math.max(lam / 3, 1e-12); if (done) break; }
      else { lam *= 4; if (lam > 1e12) break; }
    }
    if (!best || rss < best.rss) best = { th, rss };
  }
  const f = t => residuals(t, s, P), J = jacobian(f, best.th), n = best.th.length, m = P.length;
  const JTJ = Array.from({ length: n }, (_, a) => Array.from({ length: n }, (_, b) => J.reduce((acc, row) => acc + row[a] * row[b], 0)));
  const sigma2 = best.rss / (m - n);
  const cov = inverse(JTJ).map(row => row.map(v => v * sigma2));
  return { s, th: best.th, rss: best.rss, m, cov, misfit: Math.exp(Math.sqrt(best.rss / m)) };
}

// ---------- observed order ----------
const rho = (th, c, h, s) => Math.exp(th[4] - th[2 * c] - (th[2 * c + 1] + s) * Math.log(h));
const pObs = (th, c, hmin, hmax, s) => th[2 * c + 1] - (Math.log1p(rho(th, c, hmin, s)) - Math.log1p(rho(th, c, hmax, s))) / Math.log(hmax / hmin);
const pCor = (th, c, hmin, hmax, s) => (th[2 * c] + th[2 * c + 1] * Math.log(hmax) + s * Math.log(hmin) - th[4]) / Math.log(hmax / hmin);
const pSimple = (hmin, hmax, eps) => Math.log(hmax * hmax * hmin / eps) / Math.log(hmax / hmin);
function withSE(F, fitRes) {                               // delta method on the fitted parameters
  const th = fitRes.th, v = F(th), g = th.map((_, j) => {
    const d = 1e-6 * Math.max(1, Math.abs(th[j])), a = [...th], b = [...th]; a[j] += d; b[j] -= d; return (F(a) - F(b)) / (2 * d);
  });
  let var_ = 0; for (let a = 0; a < g.length; a++) for (let b = 0; b < g.length; b++) var_ += g[a] * fitRes.cov[a][b] * g[b];
  return { v, se: Math.sqrt(var_) };
}

// ---------- run ----------
const fits = { one: fit(1), half: fit(0.5) };
const rows = [];
LADDERS.forEach((L, c) => {
  const last = L.first + L.h.length - 1;
  for (const [tag, rng] of [['Fit', L.fitLevels], ['Full', [L.first, last]]]) {
    const i0 = idx(L, rng[0]), i1 = idx(L, rng[1]), hmin = L.h[i0], hmax = L.h[i1], Lr = Math.log(hmax / hmin);
    const two = Math.log(L.E[i1] / L.E[i0]) / Lr;
    const twoSE = Math.hypot(L.sd[i0] / L.E[i0], L.sd[i1] / L.E[i1]) / Math.sqrt(NSHAPES) / Lr;
    const I = levelsIn(L, rng), lx = I.map(i => Math.log(L.h[i]));
    const ls = linfit(lx, I.map(i => Math.log(L.E[i])));
    const r = { L, c, tag, rng, hmin, hmax, two, twoSE, ls };
    for (const [k, F] of Object.entries(fits)) {
      r[k] = {
        pobs: withSE(th => pObs(th, c, hmin, hmax, F.s), F),
        pcor: pCor(F.th, c, hmin, hmax, F.s),
        rmin: rho(F.th, c, hmin, F.s), rmax: rho(F.th, c, hmax, F.s),
        lsModel: linfit(lx, I.map(i => lnE(F.th, c, L.h[i], F.s))).slope,
      };
    }
    r.simple = pSimple(hmin, hmax, 1e-6);
    rows.push(r);
  }
});

// ---------- output ----------
const f2 = x => x.toFixed(2);
const sci = (x, d = 1) => { const e = Math.floor(Math.log10(Math.abs(x))); let m = x / 10 ** e; let ms = m.toFixed(d); let ee = e; if (parseFloat(ms) >= 10) { ms = (m / 10).toFixed(d); ee = e + 1; } return `\\ensuremath{${ms}\\times10^{${ee}}}`; };
const rhoFmt = x => (x >= 0.01 && x < 100 ? (x >= 10 ? x.toFixed(0) : x >= 1 ? x.toFixed(1) : x.toFixed(2)) : sci(x, 0));
const macros = {};
const M = (k, v) => { macros[k] = v; };

for (const [k, F] of Object.entries(fits)) {
  const K = k === 'one' ? 'One' : 'Half';
  M(`PLBbeta${K}`, sci(Math.exp(F.th[4])));
  M(`PLBmisfit${K}`, f2(F.misfit));
  LADDERS.forEach((L, c) => {
    const p = F.th[2 * c + 1], a = Math.exp(F.th[2 * c]), hs = Math.exp((F.th[4] - F.th[2 * c]) / (p + F.s));
    M(`PLB${L.key}P${K}`, f2(p)); M(`PLB${L.key}PErr${K}`, f2(Math.sqrt(F.cov[2 * c + 1][2 * c + 1])));
    M(`PLB${L.key}Alpha${K}`, f2(a)); M(`PLB${L.key}Hstar${K}`, hs.toFixed(3));
  });
}
for (const r of rows) {
  const b = `PLB${r.L.key}${r.tag}`;
  M(`${b}Hmin`, r.hmin.toFixed(4)); M(`${b}Hmax`, r.hmax.toFixed(3));
  M(`${b}Levels`, `${r.rng[0]}--${r.rng[1]}`);
  M(`${b}TwoPt`, f2(r.two)); M(`${b}TwoPtErr`, f2(r.twoSE));
  M(`${b}LS`, f2(r.ls.slope)); M(`${b}LSErr`, f2(r.ls.se));
  for (const k of ['one', 'half']) {
    const K = k === 'one' ? 'One' : 'Half';
    M(`${b}Pobs${K}`, f2(r[k].pobs.v)); M(`${b}PobsErr${K}`, f2(r[k].pobs.se));
    M(`${b}Pcor${K}`, f2(r[k].pcor)); M(`${b}LSModel${K}`, f2(r[k].lsModel));
    M(`${b}RhoMin${K}`, rhoFmt(r[k].rmin)); M(`${b}RhoMax${K}`, rhoFmt(r[k].rmax));
  }
  M(`${b}Simple`, f2(r.simple));
}
const fitRows = rows.filter(r => r.tag === 'Fit');
M('PLBmaxDevFit', f2(Math.max(...fitRows.map(r => Math.abs(r.one.pobs.v - r.two)))));
M('PLBmaxDevFitSimple', f2(Math.max(...fitRows.map(r => Math.abs(r.simple - r.two)))));

const HEAD = '% AUTO-GENERATED by experiments_report/analysis/appendixB_order.mjs - do not edit.\n';
writeFileSync(join(HERE, 'numbers_pl_appB.tex'), HEAD + Object.keys(macros).sort().map(k => `\\providecommand{\\${k}}{}\\renewcommand{\\${k}}{${macros[k]}}`).join('\n') + '\n');

const F1 = fits.one;
const body = rows.map(r => {
  const label = `${r.L.key === 'Log' ? 'Log ladder' : 'Doubling ladder'}, ${r.tag === 'Fit' ? 'fitted range' : 'full range$^\\ast$'} (levels ${r.rng[0]}--${r.rng[1]})`;
  const hm = r.hmin.toFixed(4);
  return `${label} & ${hm} & ${r.hmax.toFixed(3)} & ${rhoFmt(r.one.rmin).replace(/\\ensuremath\{(.*)\}/, '$$$1$$')} & ${rhoFmt(r.one.rmax).replace(/\\ensuremath\{(.*)\}/, '$$$1$$')} & ${f2(r.two)}{\\tiny$\\pm$${f2(r.twoSE)}} & ${f2(r.one.pobs.v)}{\\tiny$\\pm$${f2(r.one.pobs.se)}} & ${f2(r.half.pobs.v)}{\\tiny$\\pm$${f2(r.half.pobs.se)}} & ${f2(r.one.pcor)} & ${f2(r.simple)} \\\\`;
});
body.splice(2, 0, '\\addlinespace[2pt]');
const A = c => f2(Math.exp(F1.th[2 * c])), P = c => f2(F1.th[2 * c + 1]), HS = c => Math.exp((F1.th[4] - F1.th[2 * c]) / (F1.th[2 * c + 1] + 1)).toFixed(3);
const table = `${HEAD}\\begin{table*}[t]
\\centering
\\caption{Attainable order from the Appendix-B formula of the article, $p_{\\mathrm{obs}}=p-\\big[\\ln(1+\\rho(h_{\\min}))-\\ln(1+\\rho(h_{\\max}))\\big]/\\ln(h_{\\max}/h_{\\min})$ with $\\rho(h)=\\beta/(\\alpha h^{p+s})$, against the measured order between the two end levels of the range (\\emph{2-pt}, the quantity the formula describes; $\\pm$ from the spread over the 20 spheres). The parameters come from one least-squares fit of $E(h)=\\alpha h^{p}+\\beta h^{-s}$ to both ladders: $s=1$: $\\alpha=${A(0)}$, $p=${P(0)}$, $h_\\ast=${HS(0)}$ (log ladder), $\\alpha=${A(1)}$, $p=${P(1)}$, $h_\\ast=${HS(1)}$ (doubling ladder), shared $\\beta=${sci(Math.exp(F1.th[4])).replace(/\\ensuremath\{(.*)\}/, '$1')}$. $\\pm$ on $p_{\\mathrm{obs}}$: standard error propagated from the fit. \\emph{Corollary}: the two-regime limit $\\ln(\\alpha h_{\\max}^{p}h_{\\min}/\\beta)/\\ln(h_{\\max}/h_{\\min})$, valid only when $\\rho(h_{\\max})\\ll1\\ll\\rho(h_{\\min})$. \\emph{Simple}: the Appendix-A formula with $\\epsilon=10^{-6}$, for comparison. $^\\ast$The full range includes the collapsed coarse levels, which the model does not describe; these rows are an extrapolation of the fit.}
\\label{tab:pl_appB}
\\begin{small}
\\setlength{\\tabcolsep}{4pt}
\\resizebox{\\textwidth}{!}{%
\\begin{tabular}{lccccccccc}
\\toprule
Range & $h_{\\min}$ & $h_{\\max}$ & $\\rho(h_{\\min})$ & $\\rho(h_{\\max})$ & Measured (2-pt) & $p_{\\mathrm{obs}}$, $s=1$ & $p_{\\mathrm{obs}}$, $s=\\tfrac12$ & Corollary & Simple \\\\
\\midrule
${body.join('\n')}
\\bottomrule
\\end{tabular}}
\\end{small}
\\end{table*}
`;
writeFileSync(join(HERE, 'tab_pl_appB.tex'), table);

// console summary
for (const [k, F] of Object.entries(fits)) {
  console.log(`s=${F.s}: beta=${Math.exp(F.th[4]).toExponential(2)} misfit=${F.misfit.toFixed(3)} ` + LADDERS.map((L, c) => `${L.key}: alpha=${Math.exp(F.th[2 * c]).toFixed(3)} p=${F.th[2 * c + 1].toFixed(3)}+-${Math.sqrt(F.cov[2 * c + 1][2 * c + 1]).toFixed(3)}`).join(' | '));
}
for (const r of rows) console.log(`${r.L.key} ${r.tag} ${r.rng}: h=[${r.hmin},${r.hmax}] 2pt=${f2(r.two)}+-${f2(r.twoSE)} LS=${f2(r.ls.slope)}+-${f2(r.ls.se)} | pobs s1=${f2(r.one.pobs.v)}+-${f2(r.one.pobs.se)} s.5=${f2(r.half.pobs.v)}+-${f2(r.half.pobs.se)} | cor=${f2(r.one.pcor)} LSmodel=${f2(r.one.lsModel)} | rho=${r.one.rmin.toExponential(1)},${r.one.rmax.toExponential(1)} | simple=${f2(r.simple)}`);

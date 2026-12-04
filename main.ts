// Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits
// within 30 days of the snapshot.
//
// Method: a k-nearest-neighbour forecaster. Each eligible game is described by
// 15 robust features (recent level, sustained growth from 3-day block medians,
// favourites share, session length, spike/momentum guards, a physics projection
// of its next 30 days, and week-level platform drift). Its breakout probability
// is the share of breakouts among the 25 closest games in the 12 public
// practice snapshots (2,325 eligible games, 68 breakouts), standardised with
// the training mean/sd shipped in train.json. Games are ranked by that
// probability; the list length follows the expected number of breakouts in the
// week (round of the summed probabilities, clamped to 2..10). A week whose
// established games are shrinking on both the median and the share growing
// (a no-breakout week) gets an empty list, which is the only passing answer
// there. Deterministic: no randomness, ties broken by projection then id.
//
// Run: node main.ts   (reads $MAKEFUN_INPUT_DIR/<id>.in, writes
// $MAKEFUN_OUTPUT_DIR/<id>.out; defaults /input and /output). Also accepts
// explicit paths: node main.ts <input> [output].

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, basename } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const K = 25;

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function median(a: number[]): number {
  if (a.length === 0) return 0;
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function mean(a: number[]): number {
  return a.length === 0 ? 0 : a.reduce((s, v) => s + v, 0) / a.length;
}

function pstdev(a: number[]): number {
  if (a.length < 2) return 0;
  const m = mean(a);
  return Math.sqrt(a.reduce((s, v) => s + (v - m) * (v - m), 0) / a.length);
}

function log1(x: number): number {
  return Math.log(Math.max(1, x));
}

// Sustained daily growth rate from 3-day block medians (robust to one-day spikes).
function blockGrowth(d: number[]): number {
  const blocks = [d.slice(0, 3), d.slice(3, 6), d.slice(6, 10), d.slice(10, 14)];
  const pts: [number, number][] = [];
  for (let j = 0; j < blocks.length; j++) {
    const nz = blocks[j].filter((v) => v > 0);
    const bm = nz.length ? median(nz) : 0;
    if (bm > 0) pts.push([j, Math.log(bm)]);
  }
  if (pts.length < 2) return 0;
  const mx = mean(pts.map((p) => p[0]));
  const my = mean(pts.map((p) => p[1]));
  let num = 0;
  let den = 0;
  for (const [x, y] of pts) {
    num += (x - mx) * (y - my);
    den += (x - mx) * (x - mx);
  }
  return den === 0 ? 0 : num / den / 3.5;
}

// Robust recent level: median of the nonzero counts of the last 5 days.
function recentLevel(d: number[]): number {
  const nz = d.slice(-5).filter((v) => v > 0);
  return nz.length ? median(nz) : 0;
}

// Physics projection: exponential growth at the sustained rate (capped,
// decaying 2% a day) for 30 days, as a ratio to the visits still needed.
function projectRatio(g: Game, level: number, ggRaw: number): number {
  const d = g.daily_visits;
  const nz = d.filter((v) => v > 0).length;
  let gg = nz <= 3 ? 0.03 : ggRaw;
  gg = Math.max(0, Math.min(gg, 0.12));
  const need = Math.max(1, 100000 - g.visits);
  let tot = 0;
  let levelNow = level;
  for (let t = 1; t <= 30; t++) {
    const gt = gg * Math.pow(0.98, t - 1);
    levelNow *= Math.exp(gt);
    tot += levelNow;
  }
  return tot / need;
}

function weekFeatures(games: Game[]): {
  medEstGr: number;
  shareEstGrow: number;
  medEligGr: number;
  shareEligGrow: number;
} {
  const gr = (g: Game): number => {
    const d = g.daily_visits;
    const last7 = d.slice(-7).reduce((s, v) => s + v, 0);
    const first7 = d.slice(0, 7).reduce((s, v) => s + v, 0);
    return last7 / Math.max(1, first7);
  };
  const est = games.filter((g) => g.visits >= 25000);
  const elig = games.filter((g) => g.visits < 25000);
  const eg = est.map(gr);
  const lg = elig.map(gr);
  return {
    medEstGr: eg.length ? median(eg) : 1,
    shareEstGrow: eg.length ? eg.filter((x) => x > 1).length / eg.length : 0.5,
    medEligGr: lg.length ? median(lg) : 1,
    shareEligGrow: lg.length ? lg.filter((x) => x > 1).length / lg.length : 0.5,
  };
}

// The 15 features, in the order train.json stores them:
// [logL, gg, logL*gg, fav, sess, spike, mom, logProj, last3dir, peakAge,
//  logMaxL, medEstGr, shareEstGrow, medEligGr, shareEligGrow]
function features(g: Game, wk: ReturnType<typeof weekFeatures>): number[] {
  const d = g.daily_visits;
  const nzList = d.filter((v) => v > 0);
  const nnz = nzList.length;
  const level = recentLevel(d);
  const logL = log1(level);
  const gg = blockGrowth(d);
  let spike = 0;
  let mom = 0;
  let noise = 0;
  if (nnz >= 4) {
    const prev6 = d.slice(-7, -1).filter((v) => v > 0);
    const p6 = prev6.length ? median(prev6) : 1;
    spike = Math.log(Math.max(1, d[d.length - 1]) / Math.max(1, p6));
    const prev4 = d.slice(-7, -3).filter((v) => v > 0);
    const p4 = prev4.length ? median(prev4) : 1;
    const l3nz = d.slice(-3).filter((v) => v > 0);
    const l3 = l3nz.length ? median(l3nz) : 0;
    mom = Math.log(Math.max(1, l3) / Math.max(1, p4));
    const lg = d.slice(-7).filter((v) => v > 0).map((v) => Math.log(v));
    noise = pstdev(lg);
  }
  void noise;
  const fav = g.favorites / Math.max(1, g.visits);
  const sess = g.avg_session_min;
  const pr = projectRatio(g, level, gg);
  const logProj = Math.log(Math.max(0.01, pr));
  const last3dir = nnz >= 3 ? Math.log(Math.max(1, d[d.length - 1]) / Math.max(1, d[d.length - 3])) : 0;
  const peakAge = d.length ? 13 - d.indexOf(Math.max(...d)) : 13;
  const maxL = level > 0 ? Math.max(...d) / Math.max(1, level) : 0;
  const logMaxL = Math.log(Math.max(1, maxL));
  return [
    logL, gg, logL * gg, fav, sess, spike, mom, logProj, last3dir,
    peakAge / 13, logMaxL, wk.medEstGr, wk.shareEstGrow, wk.medEligGr,
    wk.shareEligGrow,
  ];
}

function main(): void {
  // Locate the one case file.
  let inPath: string;
  let outPath: string;
  if (process.argv[2]) {
    inPath = process.argv[2];
    const id = basename(inPath).replace(/\.in$/, '');
    outPath = process.argv[3] ?? join(OUTPUT_DIR, `${id}.out`);
  } else {
    const names = readdirSync(INPUT_DIR).filter((n) => n.endsWith('.in')).sort();
    if (names.length === 0) {
      process.stderr.write('no .in file in input dir\n');
      process.exitCode = 1;
      return;
    }
    inPath = join(INPUT_DIR, names[0]);
    outPath = join(OUTPUT_DIR, names[0].replace(/\.in$/, '.out'));
  }

  const snap = JSON.parse(readFileSync(inPath, 'utf8')) as { games: Game[] };
  const games = snap.games ?? [];

  const wk = weekFeatures(games);
  // A week where nothing broke out: the established games shrink on both the
  // median growth and the share growing. Only an empty list passes there.
  const noBreakoutWeek = wk.medEstGr < 0.88 && wk.shareEstGrow < 0.22;

  const train = JSON.parse(
    readFileSync(new URL('./train.json', import.meta.url), 'utf8'),
  ) as { mu: number[]; sd: number[]; x: number[][]; y: number[] };
  const { mu, sd, x: tx, y: ty } = train;
  const nFeat = mu.length;
  // Standardise the training rows once.
  const tz: number[][] = tx.map((row) => row.map((v, j) => (v - mu[j]) / sd[j]));

  const elig = games.filter((g) => g.visits < 25000);
  type Scored = { id: string; p: number; logProj: number };
  const scored: Scored[] = [];
  let expectedBreakouts = 0;
  for (const g of elig) {
    const f = features(g, wk);
    const z = f.map((v, j) => (v - mu[j]) / sd[j]);
    // Squared distances to every training game; keep the 25 nearest.
    const dists: number[] = new Array(tz.length);
    for (let i = 0; i < tz.length; i++) {
      let s = 0;
      const row = tz[i];
      for (let j = 0; j < nFeat; j++) {
        const diff = z[j] - row[j];
        s += diff * diff;
      }
      dists[i] = s;
    }
    const order = dists.map((_, i) => i).sort((a, b) => dists[a] - dists[b] || a - b);
    // Distance-weighted share of breakouts among the 25 nearest training
    // games: nearer neighbours count more, which also breaks most ties.
    let wSum = 0;
    let wHits = 0;
    for (let t = 0; t < K; t++) {
      const w = 1 / (Math.sqrt(dists[order[t]]) + 1e-9);
      wSum += w;
      wHits += w * ty[order[t]];
    }
    const p = wSum === 0 ? 0 : wHits / wSum;
    expectedBreakouts += p;
    scored.push({ id: String(g.id), p, logProj: f[7] });
  }

  scored.sort((a, b) => b.p - a.p || b.logProj - a.logProj || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  let k = 0;
  if (!noBreakoutWeek) {
    k = Math.max(2, Math.min(10, Math.round(expectedBreakouts)));
    k = Math.min(k, scored.length);
  }
  const ranked = scored.slice(0, k).map((s) => s.id);

  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(outPath, JSON.stringify({ ranked }) + '\n', 'utf8');
}

main();

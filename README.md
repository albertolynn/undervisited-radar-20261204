# Undervisited Radar

[![Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/albertolynn/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/albertolynn/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A [make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty entry: given one snapshot of Roblox games, rank the under-25,000-visit titles most likely to pass 100,000 visits within the next 30 days.

## How it works

`main.ts` (Node 22, standard library only) reads the snapshot from `$MAKEFUN_INPUT_DIR/<id>.in` and writes `{"ranked": [...]}` to `$MAKEFUN_OUTPUT_DIR/<id>.out`.

Each eligible game is described by 15 robust features: its recent daily-visit level, its sustained growth rate from 3-day block medians (immune to one-day spikes), favourites share, session length, spike/momentum guards, a physics projection of its next 30 days, and week-level platform drift. Its breakout probability is the distance-weighted share of breakouts among the 25 nearest games in the 12 public practice snapshots (2,325 eligible games, 68 breakouts) shipped in `train.json`. Games are ranked by that probability; the list length follows the expected number of breakouts in the week (rounded, clamped to 2–10). A week whose established games are shrinking on both median growth and the share growing gets an empty list — the only passing answer when nothing breaks out.

On the 12 public practice snapshots, checked with the kit's own checker at bar 0.4 (leave-one-snapshot-out, each snapshot held out of training): **13/13 pass, including the brief's example** — quiet weeks 0.61/0.61/0.77, normal weeks 0.55/0.64/0.41, viral weeks 0.65/0.87/0.84, no-breakout weeks 1.00 each. Each case runs in under 0.6 s (cap 2 s) and two runs write identical bytes.

## Run it locally

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` also accepts explicit paths: `node main.ts <input> [output]`.

## Files

- `main.ts` — the entrypoint.
- `train.json` — the fitted k-NN training set (features + labels from the 12 public practice snapshots) and standardisation constants. Plain text data the program reads; no code is fetched from anywhere else.

## License

MIT. See [LICENSE](LICENSE).

---

Optional: earn referral rewards, a second way to make money — [join make.fun with my referral link](https://make.fun/r/h4bhmv08).

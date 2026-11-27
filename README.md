# png-squeeze — smallest lossless PNG for 1280×720 screenshots

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![Node.js 22](https://img.shields.io/badge/node-22-green)](https://nodejs.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Entry for make.fun's ["Squeeze screenshots into the smallest PNG, 27 November 2026"](https://make.fun/bounty/png-squeeze-01-run-20261127) bounty — $100 in USDC.

Play on make.fun with my referral link: https://make.fun/r/gfeqjfrp

## What it does

`main.ts` (Node 22, standard library only, fully deterministic) rewrites each
1280×720 RGBA screenshot as the smallest lossless PNG it can find:

1. **Decodes the input PNG itself** (inflate + unfilter, all colour types).
2. **Analyses the pixels** — opaque? grey? how many distinct colours (cap 256)?
3. **Reduces the colour form** — palette (two entry orders: by count and by
   luminance, transparent entries first so `tRNS` stays short), grey / grey+alpha,
   RGB / RGBA, and a single transparent value written as a `tRNS` key instead of
   an alpha channel. A palette image is never tried as RGB/RGBA.
4. **Screens the filters** — one fixed filter per row, the minimum-sum pick per
   row, the fewest-distinct-pairs pick per row, and brute force (every filter
   weighed by a small deflate run over the 32 KiB of filtered data before it).
   Every candidate is weighed with zlib level 6 plus its PLTE/tRNS overhead.
5. **Final deflate** — the two best candidates are re-compressed at level 9,
   with the filtered strategy and with block splits (sync flush mid-image, at
   the quarters, and every 90 rows); the smallest stream wins.

No clock, no randomness, no network — the same input always produces the same
bytes. The whole set of 8 answers in well under the 60-second wall.

## Run

```sh
MAKEFUN_INPUT_DIR=<input> MAKEFUN_OUTPUT_DIR=<output> node main.ts
```

## License

MIT — see [LICENSE](LICENSE).

# How many tables did MinerU parse badly? (2026-12-23, no model calls)

The library has 571 tables in 75 papers. I checked each table's stored HTML with simple rules and looked at the hits by hand.
Bad: **27 tables (4.7%) in 11 papers.**

| problem | tables | which |
|---|---|---|
| garbled characters (bracket glyphs, doubled digits) | 2 | 1512.03385:tab1 (ResNet Table 1), 2103.00020:tab18 |
| merged cells: several rows' numbers in one cell (`232.8 469.2 667.2 893.7`) | 19 | 2301.10343:tab10, tab11; 2307.09288:tab11, tab23, tab25, tab45-49; 2307.10422:tab3-6, tab9; 2402.03216:tab1, tab14, tab15; 2404.10024:tab2 |
| truncated HTML (flagged at ingest) | 6 | 2005.14165:tab:p62b1, 2106.09685:tab9, PMC7427556:tab:p13b4, PMC7723407:tab2, tab:p23b3, tab:p27b2 |
| empty HTML | 0 | |

## Severity

- Only the 2 garbled tables are unreadable as text.
- In the 19 merged-cell tables the numbers are all there. A model can often re-align them by position, but row alignment is easy to get wrong.
- In the 6 truncated tables, the rows past the cut are missing.

## What the rules miss

The rules do not catch wrong values or shifted columns, so 4.7% is a lower bound. They also missed split header words such as "North-Am | erica"; I spotted one of those by eye.

## What this means for building it

Letting the analysis step see table images would help about 1 table in 20. Most of those are already readable from the rows.

The figure test showed the model reads table images exactly, even ResNet Table 1, which is garbled. A narrower option is cheaper: attach the image only for tables that are garbled, have merged cells or are truncated. Those can be flagged at ingest with these same rules.

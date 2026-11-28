# xpurt_memctn board table (median of runs per node)

### Ad (declared rates)

| arm | runs | loco miss+drop % | loco p99 ms | vipl miss+drop % | vipl p99 ms | clip miss+drop % | clip p99 ms | path age p99 ms | util X/A % |
|---|---|---|---|---|---|---|---|---|---|
| W-mc shed FIFO (new) | 3 | 0.0 | 16.4 | 0.0 | 131.7 | 0.0 | 387.3 | 314.4 | 61/77 |
| W-int shed FIFO (rerun) | 3 | 21.5 | 21.9 | 0.0 | 177.0 | 0.0 | 299.1 | 360.0 | 47/50 |
| c1 hand (rerun) | 3 | 5.2 | 34.4 | 0.0 | 127.4 | 0.0 | 483.9 | 320.1 | 88/77 |
| W-int shed FIFO (k3_mmkopt) | 3 | 1.8 | 20.1 | 0.0 | 173.1 | 0.0 | 291.6 | 360.0 | 48/49 |
| c1 hand (k3_mmkopt) | 3 | 5.5 | 32.3 | 0.0 | 125.2 | 1.7 | 460.4 | 320.1 | 87/77 |

### Bd (declared rates)

| arm | runs | loco miss+drop % | loco p99 ms | vipl miss+drop % | vipl p99 ms | svla miss+drop % | svla p99 ms | path age p99 ms | util X/A % |
|---|---|---|---|---|---|---|---|---|---|
| W-mc shed FIFO (new) | 3 | 0.0 | 13.7 | 0.0 | 166.3 | 0.0 | 302.5 | 354.4 | 69/39 |
| W-int shed FIFO (rerun) | 3 | 11.0 | 25.6 | 0.0 | 172.6 | 0.0 | 470.6 | 360.0 | 46/39 |
| c1 hand (rerun) | 3 | 0.5 | 17.9 | 0.0 | 123.8 | 0.0 | 874.5 | 320.1 | 69/76 |
| W-int shed FIFO (k3_mmkopt) | 3 | 4.4 | 23.6 | 0.0 | 162.9 | 0.0 | 460.9 | 360.0 | 46/38 |
| c1 hand (k3_mmkopt) | 3 | 9.8 | 415.6 | 0.0 | 126.4 | 0.0 | 939.9 | 320.1 | 70/77 |

### C2d (declared rates)

| arm | runs | loco miss+drop % | loco p99 ms | vipl miss+drop % | vipl p99 ms | clip miss+drop % | clip p99 ms | da2 miss+drop % | da2 p99 ms | path age p99 ms | util X/A % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| W-mc shed FIFO (new) | 3 | 5.7 | 20.9 | 40.0 | 199.1 | 0.0 | 332.9 | 100.0 | None | 760.0 | 39/44 |
| W-int shed FIFO (rerun) | 3 | 40.0 | 13.1 | 60.0 | 114.7 | 100.0 | None | 100.0 | None | 900.0 | 23/29 |
| W-int shed FIFO (k3_mmkopt) | 3 | 40.0 | 12.2 | 60.0 | 111.5 | 100.0 | None | 100.0 | None | 900.0 | 23/26 |

### Ar (reduced rates)

| arm | runs | loco miss+drop % | loco p99 ms | vipl miss+drop % | vipl p99 ms | clip miss+drop % | clip p99 ms | path age p99 ms | util X/A % |
|---|---|---|---|---|---|---|---|---|---|
| W-mc shed FIFO (new) | 3 | 0.0 | 17.1 | 0.0 | 351.0 | 0.0 | 166.6 | 671.6 | 33/29 |
| W-int shed FIFO (rerun) | 3 | 0.0 | 14.1 | 0.0 | 351.0 | 0.0 | 185.3 | 653.7 | 44/30 |
| c1 hand (rerun) | 3 | 1.7 | 23.4 | 0.0 | 129.7 | 0.0 | 413.9 | 620.1 | 83/43 |
| W-int shed FIFO (k3_mmkopt) | 3 | 0.0 | 13.7 | 0.0 | 348.9 | 0.0 | 183.3 | 653.7 | 48/30 |
| c1 hand (k3_mmkopt) | 3 | 1.6 | 23.6 | 0.0 | 123.5 | 0.0 | 434.2 | 620.1 | 82/43 |

### Br (reduced rates)

| arm | runs | loco miss+drop % | loco p99 ms | vipl miss+drop % | vipl p99 ms | svla miss+drop % | svla p99 ms | path age p99 ms | util X/A % |
|---|---|---|---|---|---|---|---|---|---|
| W-mc shed FIFO (new) | 3 | 0.0 | 14.5 | 0.0 | 170.7 | 0.0 | 271.2 | 654.4 | 50/28 |
| W-int shed FIFO (rerun) | 3 | 0.0 | 17.9 | 0.0 | 210.1 | 0.0 | 369.7 | 700.0 | 30/23 |
| c1 hand (rerun) | 3 | 0.2 | 17.5 | 0.0 | 124.7 | 0.0 | 753.6 | 620.0 | 64/42 |
| W-int shed FIFO (k3_mmkopt) | 3 | 0.0 | 16.9 | 0.0 | 204.7 | 0.0 | 364.7 | 700.0 | 29/22 |
| c1 hand (k3_mmkopt) | 3 | 0.2 | 16.6 | 0.0 | 120.6 | 0.0 | 742.3 | 600.1 | 64/41 |

### C2r (reduced rates)

| arm | runs | loco miss+drop % | loco p99 ms | vipl miss+drop % | vipl p99 ms | clip miss+drop % | clip p99 ms | da2 miss+drop % | da2 p99 ms | path age p99 ms | util X/A % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| W-mc shed FIFO (new) | 3 | 0.0 | 14.4 | 0.0 | 270.5 | 0.0 | 160.4 | 0.0 | 858.3 | 612.7 | 51/81 |
| W-int shed FIFO (rerun) | 3 | 4.0 | 21.3 | 0.0 | 425.6 | 0.0 | 238.3 | 0.0 | 571.4 | 686.1 | 54/30 |
| W-int shed FIFO (k3_mmkopt) | 3 | 2.3 | 20.4 | 0.0 | 422.3 | 0.0 | 232.8 | 0.0 | 560.7 | 666.1 | 54/30 |

Pre-declared decision (PLAN.md):

- Ad: W-mc vs W-int shed FIFO (rerun): WIN
- Ad: W-mc vs c1 hand (rerun): WIN
- Bd: W-mc vs W-int shed FIFO (rerun): WIN
- Bd: W-mc vs c1 hand (rerun): WIN
- C2d: W-mc vs W-int shed FIFO (rerun): TIE
- Ar: W-mc vs W-int shed FIFO (rerun): TIE
- Ar: W-mc vs c1 hand (rerun): WIN
- Br: W-mc vs W-int shed FIFO (rerun): TIE
- Br: W-mc vs c1 hand (rerun): TIE
- C2r: W-mc vs W-int shed FIFO (rerun): WIN

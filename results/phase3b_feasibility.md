# Phase 3b.1 feasibility

Date: 26 Nov 2026. Comment IDs: E1, E2, R1-Gate, R1-Test. This pass checked whether continuous HHZ can be fetched and how many catalogue events each station would see. No day-long waveform was downloaded, and no 3b model was trained.

## Download cap and what came back

Cap for this pass: 60 seconds of HHZ per station, seven stations, written only to `D:\SEEPS\continuous\feasibility_probe\`. The manifest is `results/phase3b_dataselect_probe.csv`.

ObsPy `Client("IRIS")` now redirects to EarthScope, and service discovery at `https://service.earthscope.org` failed on this machine. A direct request to `https://service.iris.edu/fdsnws/dataselect/1/query` returned miniSEED for every station, including KR.BAET. Each reply has 6,001 samples at 100 Hz (about 4.6–8.2 KB). The availability service at both `service.iris.edu` and `service.earthscope.org` returned HTTP 404 for the same stations, including stations that dataselect had just served, so that 404 is a property of the availability endpoint rather than evidence that the archive is empty.

A day of one of these streams is about 10.5 MB in the compression of the probe (7,680 bytes per 60 s at QZ.TLG). Seven stations are about 74 MB per calendar day.

## Catalogue counts

Source: cached EMSC file `results/phase0_emsc_m15_wide.txt`, box 38–48°N, 68–86°E, magnitudes 1.6–7.0, 1,845 catalogue ids. An 800 km disk around these stations extends outside that box, so the 800 km rows are censored at the box edge. Counts are in `results/phase3b_event_counts.csv`. An independent event is a catalogue id; merging origins within 60 s and 100 km changes the totals by only a few events. Station coordinates are the IRIS metadata in `results/phase0_station_metadata.csv`.

The 17 future clusters occupy 8 calendar days, 2024-02-15, 18, 21, 23, 25, 26, 27 and 28 (96 clips). On those days the largest total, at magnitude ≥ 2 and 400 km, is 31 events. That window does not reach 100 events at any floor and cap that was counted.

Extending the window from 2024-02-15 through the end of the T2 clips (2024-12-28), events within the cap of at least one station:

| Magnitude floor | 200 km | 400 km |
|---:|---:|---:|
| ≥ 3 | 271 | 449 |
| ≥ 4 | 94 | 171 |

Per station over that same span, magnitude ≥ 3:

| Station | 200 km | 400 km |
|---|---:|---:|
| QZ.TLG | 24 | 230 |
| QZ.BTLS | 0 | 35 |
| QZ.SHLS | 34 | 231 |
| KC.TARG | 178 | 278 |
| KR.JNKS | 94 | 360 |
| KR.ARLS | 46 | 376 |
| KR.BAET | 89 | 378 |

At magnitude ≥ 4 and 400 km, BTLS has 14 events and the other stations have 89–124. The 449 magnitude ≥ 3 events within 400 km fall on 229 calendar days. Pulling every station on all 229 days would be on the order of 17 GB at the probe's compression. This pass did not do that.

## What this means for the next step

Continuous HHZ for these seven stations is on the IRIS dataselect service, at 100 Hz, at times where the local snippets also exist. The eight days of the 17 future clusters hold at most 31 catalogue events in the cached EMSC file. A window through 2024-12-28 clears 100 events in total at magnitude ≥ 3 within 200 km (271) and at magnitude ≥ 4 within 400 km (171). BTLS remains the sparse station: no magnitude ≥ 3 event within 200 km in that span, and 35 within 400 km. The station-matched experiment itself was not started.

# Conformance: bno055 via `twin` driver

Model: Bosch BNO055. Run: 2026-10-05T14:03:49+00:00. Overall: **PASS**.

| Test | Dimension | Result | Detail |
|---|---|---|---|
| lifecycle is idempotent | protocol | pass | state running |
| caps() describes the device | protocol | pass | Bosch BNO055 |
| returns ImuSample with provenance | protocol | pass | 200 samples, source=twin |
| accel magnitude is 1 g at rest (m/s^2, not mg) | units | pass | |a| = 9.84 m/s^2 |
| magnetic field magnitude 20-70 uT | units | pass | |B| = 41.9 uT |
| temperature plausible | units | pass | 15.0 C |
| quaternion has unit norm | units | pass | 200 fused samples |
| gyro noise at rest is sensor-like (< 0.5 dps) | statistics | pass | sigma [0.131, 0.131, 0.131] dps (std [0.111, 0.11, 0.102]) |
| values are not frozen | statistics | pass | 79 distinct |
| timestamps never go backwards | timing | pass | span 2.34 s |
| sequence numbers strictly increase | timing | pass | 0..199 |
| bad-quality samples <= 2 % in a clean run | faults | pass | 0 of 200 bad |
| health counters are readable | faults | pass | {"state": "running", "bus_errors": 0, "retries": 0, "dropped": 0, "duplicates": 0, "out_of_order": 0, "flagged": 0, "last_good_t": 2.398394499992719, "last_error": "", "resets": 0} |
| gravity direction matches the fused attitude | physics | pass | |g_body(q) - a| = 0.05 m/s^2 |
| stop is idempotent | protocol | pass | ok |

| Dimension | Score |
|---|---|
| protocol | 100 |
| units | 100 |
| statistics | 100 |
| timing | 100 |
| faults | 100 |
| physics | 100 |

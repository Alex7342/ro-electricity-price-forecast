# Decision log

| Date | Decision | Why |
|------|----------|-----|
| 2026-12-12 | Forecast the market day (01:00–01:00 Romanian time) | The 00:00–01:00 hour is already known each morning |
| 2026-12-12 | Test on the last 3 months | Closest to live conditions, quick to run |
| 2026-12-12 | Client: a battery operator | Uses both the cheapest and the most expensive hours |
| 2026-12-12 | Main metric: share of the best possible profit | The client cares about picking the right hours |
| 2026-12-12 | Battery: 1 MW / 2 MWh, one cycle a day, 85% efficiency | Just an example setup to measure profit |
| 2026-12-12 | History from 2023 | Covers every season several times |
| 2026-12-12 | Weather at 6 places (4 big cities, Craiova, Dobrogea): temperature, wind, sun, clouds | Cities for demand, Craiova for solar, Dobrogea for wind |
| 2026-12-12 | Battery charges in one 2-hour block, then discharges in a later 2-hour block | More realistic |
| 2026-12-12 | LightGBM: tried predicting the price and the change since yesterday, kept the better one | I didn't know which would work better |
| 2026-12-12 | Run Chronos-2 on GitHub Actions | It needs PyTorch, which my Mac can't install |
| 2026-12-12 | In the daily forecast, fill up to 2 missing load hours with the hour before | The load forecast for the last hour of the day comes out a day later |
| 2026-12-13 | Live page shows tomorrow and the last 7 days | Display  a week of results |
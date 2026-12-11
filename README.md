# Regional Sales & Logistics Profitability for a Drywall Producer

Drywall is heavy and cheap: a full 20-tonne truck of board sells for only about $6,500, so freight can eat most of the margin on distant sales. This project answers the questions a sales and logistics team at a Central Asian drywall plant would ask:

1. **Which regions actually make money once freight is counted?**
2. **Where should trucks go to earn the most per day on the road?**
3. **How price-sensitive is each market, and what would a regional price increase do?**
4. **Would a warehouse in the south pay for itself?**

> **Data note:** the dataset is **synthetic**: 2 years of dealer × month × product orders across 8 Kyrgyz regions and 2 Kazakh export markets, generated from the assumptions in `config/assumptions.yaml`. No company data is used. Because the data is simulated, the true price elasticity is known, so the estimation method can be checked against it.

## Key findings

- **Freight decides profitability.** Every region pays almost the same production cost (about $1.93 per m²), but freight ranges from $0.01/m² in Bishkek to $1.05/m² in Batken. Contribution margin falls from 38% near the plant to 3% in Batken.
- **A truck-day in Bishkek earns 31 times more than one to Osh.** Contribution per truck-day is $4,301 in Bishkek, $2,936 in Chui and about $1,000 in Talas and Naryn, against $137 in Osh and $29 in Batken. When trucks are limited, the northern routes should be served first.
- **Southern and export markets are more price-sensitive.** Estimated elasticity is -2.0 in the north, -2.5 in the south and -2.8 for exports. All four estimates' 95% confidence intervals contain the true values planted in the data.
- **A 5% price increase would raise profit most where margins are thinnest.** Volume would fall 9-13%, but contribution would rise by 35% in Osh and 166% in Batken, against 2.5% in Bishkek. Thin-margin regions are where volume is worth least.
- **A southern hub doesn't pay off yet.** Sending full trucks to an Osh warehouse saves $101k a year in freight, but the warehouse is assumed to cost $120k. It breaks even if its fixed cost is below $101k, or once southern volume grows by about 19%.

| Region | km | Contribution /m² | Margin | Contribution per truck-day |
|---|---:|---:|---:|---:|
| Bishkek | 15 | $1.19 | 38% | $4,301 |
| Chui | 70 | $1.13 | 36% | $2,936 |
| Talas | 300 | $0.98 | 31% | $1,049 |
| Naryn | 330 | $1.03 | 31% | $1,022 |
| Almaty (KZ) | 240 | $0.75 | 25% | $935 |
| Issyk-Kul | 400 | $0.96 | 29% | $825 |
| Jalal-Abad | 580 | $0.45 | 15% | $247 |
| Osh | 680 | $0.29 | 10% | $137 |
| Shymkent (KZ) | 600 | $0.21 | 7% | $112 |
| Batken | 900 | $0.08 | 3% | $29 |

Full tables: [`results/summary.md`](results/summary.md)

## Charts

![Region map](results/01_region_map.png)
![Price breakdown](results/02_price_breakdown.png)
![Truck-day](results/03_contribution_per_truck_day.png)
![Elasticity](results/04_price_elasticity.png)
![Price scenario](results/05_price_increase_scenario.png)
![Warehouse](results/06_warehouse_scenario.png)

## Method

**Data generation** (`src/generate_data.py`). For each dealer, month and product, volume follows a constant-elasticity demand curve, with dealer size, seasonality (the construction season peaks in summer) and random noise. Each dealer-month gets a random promotional discount (0-10%), which is the price variation used to estimate elasticity. Freight is charged per truck for the round trip, with lower truck utilisation for remote dealers who order part-loads, plus a border fee for exports.

**Data-quality checks** (`src/analysis.py`): duplicate keys, missing values, non-positive volumes, revenue = volume × price reconciliation, and prices above list. The pipeline stops if any check fails.

**Profitability:** contribution = revenue − production cost − freight, per region, per m² and per truck-day. Truck-days include the return trip and 5 hours of loading and unloading at 50 km/h and 10 driving hours a day.

**Price elasticity:** log-log regression of volume on net price, with dealer, product and calendar-month fixed effects and standard errors clustered by dealer.

```
log(m²) = β · log(net price) + dealer + product + month + ε
```

Fixed effects remove differences between dealers, products and months, so β is identified only from the random promotional discounts.

**Scenarios:** a 5% regional price increase evaluated with the estimated elasticity, and a hub-and-spoke model (full trucks to Osh, then local delivery) compared with direct part-load deliveries.

## Limitations

- **The data is simulated,** so the results show the method, not real market facts. With real data, the same code works on an order export with the same columns.
- **Elasticity is estimated from short-term promotions.** Dealers may stock up during discounts, which makes promotional elasticity larger than the response to a permanent price change. Competitors' reactions are not modelled.
- **Contribution is before fixed costs** such as plant overheads and the sales team.
- **Freight is a simple per-km rate** with empty returns. Backhauls (loads on the return trip) would lower the cost of distant regions.

## Run it

```bash
pip install -r requirements.txt
python run.py          # generates data/orders.csv, then writes charts and tables to results/
python -m pytest -q    # 9 tests: reproducibility, data quality, P&L arithmetic, elasticity recovery
```

## Project structure

```
config/assumptions.yaml   regions, distances, products, demand and freight assumptions
src/generate_data.py      synthetic order generator
src/analysis.py           quality checks, regional P&L, elasticity, scenarios
run.py                    pipeline, charts, summary
tests/                    unit tests
results/                  charts and tables
```

**Tools:** Python, pandas, statsmodels, Matplotlib, pytest

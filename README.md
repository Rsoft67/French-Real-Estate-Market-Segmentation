# Segments of the French housing market

Groups the homes sold in France in 2024 into market segments, then finds the sales whose price does not fit their
segment. Source: the public register of property sales (DVF), 921,191 homes after cleaning.

| Segment | Median price per m² | Average size | Houses | Homes |
|---|---|---|---|---|
| Paris and close suburbs | 9,757 € | 57 m² | 5% | 35,975 |
| Expensive cities | 5,592 € | 55 m² | 14% | 119,488 |
| Large houses | 3,640 € | 123 m² | 95% | 107,723 |
| Mid-price flats | 2,750 € | 55 m² | 14% | 221,830 |
| Mixed, lower price | 2,203 € | 85 m² | 68% | 149,305 |
| Rural houses | 1,607 € | 102 m² | 96% | 286,870 |

**Main lesson:** the strongest "bargains" found, such as Paris flats at 300 € per m², are not bargains. They are most
likely special sales (life annuity, sale within a family) or input errors. The method is a good data quality filter, not
a list of investments.

**Skills shown:** Python, pandas, PCA, K-Means, Isolation Forest, UMAP, work on a large public data set.

## How it works

1. Cleaning and filtering of the raw sales (`01`, `02`)
2. 17 variables: price per m², size, rooms, land, local price levels (`03`)
3. PCA, then MiniBatch K-Means on the first three components (`04`, `05`)
4. Profile of each segment (`06`)
5. Isolation Forest inside each segment, 3% of homes flagged (`07`, `08`)

The silhouette score is 0.33: the segments are useful, but they overlap. The segment names in the table are ours.

Full report, in French: [`RapportProjet.pdf`](RapportProjet.pdf).

Team project at CY Tech: Nathan Wohl, Robin Khatib, Alexandru Nitescu.

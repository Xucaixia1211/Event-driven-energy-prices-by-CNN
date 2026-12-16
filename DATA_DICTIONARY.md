# Data dictionary

## Energy-price data

`data/price.csv` contains one observation date and the six daily
energy-price series used in the paper. The series were downloaded from FRED,
and missing values retain the source encoding.

| Field | Meaning |
|---|---|
| `observation_date` | Calendar date of the observation. |
| Remaining fields | FRED series identifiers; each value is the reported price for that date and series. |

## Curated event data

`data/events.xlsx` has one row for each
commodity and historical event pairing. The same historical episode associated
with different commodities is therefore represented by separate rows.

| Field | Meaning |
|---|---|
| `event_id` | Event identifier used during curation. |
| `commodity` | FRED series associated with the event. |
| `category` | Event family used by the hierarchical classifier: weather and natural hazard, geopolitical and security, or the combined supply, policy, macroeconomic and financial family. |
| `causal_category` | Causal grouping recorded during event-table preparation. |
| `subcategory` | More detailed event description. |
| `start_date`, `end_date` | Inclusive event interval used for window labelling. |
| `event_date` | Principal date associated with the event. |
| `region`, `intensity`, `description` | Curated event characteristics. |
| `source`, `source_url` | Source name and available public URL. |
| `confidence` | Curated confidence assessment. |
| `event_structure_*` | Alternative event-structure labels and their rule-based metadata retained from data preparation. |

## Application results

The [empirical CSVs](results/application/) store classification metrics as
fractions, except for the row percentages in `multiclass_confusion_percent.csv`.
Blank cells mean the metric does not apply. The [table index](README.md#results-by-table)
links the files to the manuscript.

- Table 3 reports the practical CNN by commodity. Table 4 compares eight neural
  architectures using a common input transformation fitted separately to each
  commodity's training windows. The components file has one row per commodity,
  model and seed. `positive_ratio` and the confusion counts refer to the test set.
  Average the six commodities equally within each seed, then take the mean and
  sample SD across seeds 40–42. Deterministic methods have one row per commodity,
  a blank seed and no entry in the SD file.
- Tables S.3 and S.4 use raw Stage 1 prices for the general CNN and the same
  three-seed aggregation. `q_min` is the price-impact cutoff (zero disables
  filtering), and `tau` is the window-overlap cutoff. Candidate, excluded and
  retained counts refer to commodity–event records before window labelling.
- Tables 5–6 and S.5–S.6 use the original joint test set, raw Stage 1 prices
  and per-window standardisation at Stage 2. In `hierarchical_metrics.csv`,
  `eval_n` counts routed windows in scope and `routed_n` counts all routed
  windows. Purity and effective accuracy divide the in-scope count and the
  correct in-scope count, respectively, by the routed count. Metrics and counts
  are averaged across seeds 40–42. The final classifier's F1 is macro F1.
  Each confusion matrix is row-normalised before averaging. The three-class
  evaluation merges geopolitical and supply-financial labels on both axes.
- Tables S.7–S.10 hold out entire historical events across commodities.
  `stage1_binary` averages commodities equally. `weather_vs_other` uses all
  true event windows, and `three_class` uses the full joint test set.
  `stage1_event` weights each event equally. Majority detection requires recall
  above one half in a run. The 95% limits come from 2,000 bootstrap draws of
  whole event groups, keeping the trained models fixed. SDs are across seeds.
- In `sample_composition.csv` the three family columns count distinct
  commodity–event records before downsampling. The holdout composition counts
  historical episodes and their labelled windows.
- Case-study predictions use seed 40. The original model codes non-event,
  weather, geopolitical and supply-financial as 0, 1, 2 and 3. Both holdout
  models use 2 for the merged other-event category. Prices are in original units.

## Simulation results

[Representation checks](results/simulation/representation/) report absolute
errors and classification agreement over all sampled windows.
`outside_margin_disagreement` concerns only windows outside the threshold margin.

The [simulation CSVs](results/simulation/theorem9_oracle/T40_R500_D9/) store
errors and AUCs as fractions. Each raw row identifies a scenario, replication
and training size. The summary reports means and sample SDs over 500 paired
replications. Divide the AUC SD by the square root of 500 for its Monte Carlo
standard error.

- Table 1 uses the test AUC columns for `oracle_comparator`, `common_head`
  (joint affine), `practical_cnn` and `general_cnn`. The oracle selects the
  fixed comparator with the smallest test error, not the largest AUC. The
  frequency file counts that choice once per replication across training sizes.
- Figure 3 uses test errors for the two CNNs, the joint affine classifier and
  the `*_exact` statistical rules. The older `selector_*` fields describe
  selection by fitting error and are separate from the oracle.
- `theorem9_ar_phi_sensitivity.csv` is a first-release diagnostic and does
  not enter the revised simulation tables.

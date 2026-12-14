# Manuscript outputs

Source: `C:\Users\RA001\Works\SDN_Audit\outputs\results\full`. Paper metric: macro-F1 over the classes supported (>= 100 test flows, present in training) in every run of a protocol; mean ± 95% t-interval over runs.

- **tables/table1_dataset_audit.csv / .tex** — dataset sizes, duplicates/conflicts, best identifier vs best flow feature alone, RF ladder (Table 1 of the paper)
- **tables/table2_protocols.csv / .tex** — THE MAIN RESULT: score under random vs strict splits for every dataset
- **tables/table3_models.csv / .tex** — model comparison (random vs strict), significance vs RF
- **tables/table4_crossdataset.csv / .tex** — cross-dataset transfer InSDN <-> ASEADOS (binary and 5-class)
- **tables/tableA3_crossdataset_adaptation.csv / .tex** — cross-dataset with simple adaptation controls; appendix
- **tables/table5_timing.csv / .tex** — latency / throughput / size per model, against InSDN's peak flow rate
- **tables/tableA1_sdnflow_aggregates.csv / .tex** — SDNFlow shortcut through per-host totals
- **tables/tableA2_per_class_support.csv** — per-class train/val/test counts and test clusters for every split (seed 0); appendix
- **figures/fig1_protocols.pdf** — random-forest macro-F1 under each protocol, per dataset (the paper's central figure)
- **figures/fig2_probes.pdf** — one column alone: best identifier vs best behavioural feature per dataset
- **figures/fig3_ladder.pdf** — how the score falls as identifiers, duplicates and random splitting are removed
- **figures/fig4_models.pdf** — all ten models, random vs strict split, every dataset (heatmap)
- **figures/fig5_lan_topologies.pdf** — LAN-SDN-NIDS: score on each topology never seen in training
- **figures/fig6_crossdata.pdf** — random-forest macro-F1 within and across InSDN / ASEADOS (diagonal = same dataset)

## What to send the supervisor first
1. figures/fig1_protocols + tables/table2_protocols (the central result)
2. figures/fig2_probes + figures/fig3_ladder + tables/table1_dataset_audit (why the scores are inflated)
3. figures/fig4_models + tables/table3_models (no model escapes the drop; hybrids are not better than RF)
4. figures/fig6_crossdata + tables/table4_crossdataset, tables/table5_timing, figures/fig5_lan_topologies, appendix tables
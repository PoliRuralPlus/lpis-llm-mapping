# Previous-campaign results

Original service URLs and bounding boxes were retained.
Configured previous sources request up to 500 features. No models were run.

| Source | Previous layer / selection | Year | Works? | Notes |
|---|---|---|---|---|
| cz | Not verified | Unverified | Request failed | No dated layer advertised. Historical validTo query returned HTTP 403, including retry. |
| es | Not verified | 2024 probed | Request failed | No older collection or year field found. datetime query on cultivo_declarado returned HTTP 500. |
| nl | brpgewaspercelen:BrpGewas; jaar = 2024 | 2024 | No | 0 features; same-area 2025 control succeeded. |
| fr | RPG.2024:parcelles_graphiques | 2024 | Yes | 145 features; current RPG.LATEST identified as 2025. |
| at | i009501:invekos_schlaege_2025_1_polygon | 2025 | Yes | 36 features; current configured layer is 2026_1. |
| ee | inspire_gsaa:LU.GSAA.AGRICULTURAL_PARCELS_2025 | 2025 | Yes | 40 features; saved years verified as 2025; current sample is 2026. |
| se | inspire:arslager_block; arslager = 2024 | 2024 | Yes | 6 features; saved years verified as 2024; current sample is 2025. |
| be_vlg | Not found in inspected interface | Unverified | Not configured | Only Lbgebrperc advertised; no campaign-year queryable or temporal extent. |

Added optional WFS year_filter support for Sweden and the Netherlands.
It combines the year condition and bbox in one FES filter, using geom.

No speculative entries were added for Czechia, Spain, or Belgium.
The Netherlands entry preserves the unsuccessful test; fetching it
returns failure status because it contains zero features.

Denmark's existing previous source was retested: 59 features.
Austria and France also passed after the shared script change.

Failures and missing selectors do not prove historical data is unavailable
elsewhere. Spain documents previous-campaign access through a separate
MVT service; compatibility with this task remains unverified:
https://sigpac-hubcloud.es/html/mvt/descServicio.html

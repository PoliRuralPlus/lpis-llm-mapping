"""Task 1 sources: national parcel services and their test bounding boxes.

Endpoints and layers are those used by the authors' hand-written adapters
(verified August–October 2026). Bounding boxes are small test areas.

The ground truth lives in ``task1_ground_truth.json`` so it can be edited and
reviewed without touching code.
"""

from __future__ import annotations

# bbox = (south, west, north, east) in WGS-84
SOURCES: list[dict] = [
    {
        "key": "cz", "country": "Czechia", "protocol": "wfs",
        "url": "https://gis.cenia.cz/geoserver/mze_lpis/wfs",
        "layer": "mze_lpis:agriculturalarea",
        "bbox": (48.98, 14.72, 48.995, 14.75),
    },
    {
        "key": "es", "country": "Spain", "protocol": "ogcapi",
        "url": "https://sigpac-hubcloud.es/ogcapi/collections",
        "layer": "cultivo_declarado",
        "bbox": (41.950, -4.960, 41.953, -4.955),
    },
    {
        "key": "nl", "country": "Netherlands", "protocol": "wfs",
        "url": "https://service.pdok.nl/rvo/brpgewaspercelen/wfs/v1_0",
        "layer": "brpgewaspercelen:BrpGewas",
        "bbox": (51.96, 5.64, 51.975, 5.67),
    },
    {
        "key": "fr", "country": "France", "protocol": "wfs",
        "url": "https://data.geopf.fr/wfs/ows",
        "layer": "RPG.LATEST:parcelles_graphiques",
        "bbox": (44.00, 1.50, 44.015, 1.53),
    },
    {
        "key": "dk", "country": "Denmark", "protocol": "wfs",
        "url": "https://geodata.fvm.dk/geoserver/ows",
        "layer": "Jordbrugsanalyser:Marker24",
        "bbox": (55.80, 9.50, 55.815, 9.53),
    },
    {
        "key": "at", "country": "Austria", "protocol": "ogcapi",
        "url": "https://gis.lfrz.gv.at/api/geodata/i009501/ogc/features/v1/collections",
        "layer": "i009501:invekos_schlaege_2026_1_polygon",
        "bbox": (47.80, 13.00, 47.815, 13.03),
    },
    {
        "key": "ee", "country": "Estonia", "protocol": "wfs",
        "url": "https://kls.pria.ee/geoserver/ows",
        "layer": "inspire_gsaa:LU.GSAA.AGRICULTURAL_PARCELS",
        "bbox": (58.30, 25.50, 58.315, 25.53),
    },
    {
        "key": "se", "country": "Sweden", "protocol": "wfs",
        "url": "https://epub.sjv.se/inspire/inspire/wfs",
        "layer": "inspire:senaste_arslager_block",
        "bbox": (59.84, 17.62, 59.855, 17.65),
    },
    {
        "key": "be_vlg", "country": "Belgium (Flanders)", "protocol": "ogcapi",
        "url": "https://geo.api.vlaanderen.be/Landbgebrperc/ogc/features/v1/collections",
        "layer": "Lbgebrperc",
        "bbox": (50.80, 5.16, 50.815, 5.19),
    },
    # ── Previous campaigns (evidence for the identifier-persistence check of
    # method agent2; never scored). Key = "<key>_prev"; same url and bbox as the
    # source, only the layer changes. "count" is larger so that the previous
    # sample covers the whole bbox and the current parcels can be matched.
    {
        "key": "dk_prev", "country": "Denmark", "protocol": "wfs",
        "url": "https://geodata.fvm.dk/geoserver/ows",
        "layer": "Jordbrugsanalyser:Marker23",  # UNVERIFIED: check GetCapabilities
        "bbox": (55.80, 9.50, 55.815, 9.53),
        "prev_of": "dk", "count": 500,
    },

    {
        "key": "at_prev", "country": "Austria", "protocol": "ogcapi",
        "url": "https://gis.lfrz.gv.at/api/geodata/i009501/ogc/features/v1/collections",
        "layer": "i009501:invekos_schlaege_2025_1_polygon",
        "bbox": (47.80, 13.00, 47.815, 13.03),
        "prev_of": "at", "count": 500,
    },

        {
        "key": "fr_prev", "country": "France", "protocol": "wfs",
        "url": "https://data.geopf.fr/wfs/ows",
        "layer": "RPG.2024:parcelles_graphiques",
        "bbox": (44.00, 1.50, 44.015, 1.53),
        "prev_of": "fr", "count": 500,
    },

    {
        "key": "se_prev", "country": "Sweden", "protocol": "wfs",
        "url": "https://epub.sjv.se/inspire/inspire/wfs",
        "layer": "inspire:arslager_block",
        "bbox": (59.84, 17.62, 59.855, 17.65),
        "prev_of": "se", "count": 500,
        "year_filter": {"field": "arslager", "value": 2024},
    },

    {
        "key": "nl_prev", "country": "Netherlands", "protocol": "wfs",
        "url": "https://service.pdok.nl/rvo/brpgewaspercelen/wfs/v1_0",
        "layer": "brpgewaspercelen:BrpGewas",
        "bbox": (51.96, 5.64, 51.975, 5.67),
        "prev_of": "nl", "count": 500,
        "year_filter": {"field": "jaar", "value": 2024},
    },

    {
        "key": "ee_prev", "country": "Estonia", "protocol": "wfs",
        "url": "https://kls.pria.ee/geoserver/ows",
        "layer": "inspire_gsaa:LU.GSAA.AGRICULTURAL_PARCELS_2025",
        "bbox": (58.30, 25.50, 58.315, 25.53),
        "prev_of": "ee", "count": 500,
    },



    # ── Held-out sources: no adapter yet. Choose the layer, then write the
    # ground truth by hand BEFORE running any model on them.
    {
        "key": "de_nw", "country": "Germany (North Rhine-Westphalia)", "protocol": "wfs",
        "url": "https://www.wfs.nrw.de/umwelt/lwk_eufoerderung",
        "layer": "TODO",
        "bbox": (51.90, 7.60, 51.915, 7.63),
        "held_out": True,
    },
    {
        "key": "be_wal", "country": "Belgium (Wallonia)", "protocol": "wfs",
        "url": "https://geoservices.wallonie.be/arcgis/services/WFS/SIGEC_PARC_AGRI_ANON/MapServer/WFSServer",
        "layer": "TODO",
        "bbox": (50.40, 4.80, 50.415, 4.83),
        "held_out": True,
    },
]


def get_sources(keys: str | None = None, *, include_held_out: bool = False) -> list[dict]:
    selected = [
        s for s in SOURCES
        if (include_held_out or not s.get("held_out"))
        and s["layer"] != "TODO"
    ]
    if keys and keys != "all":
        wanted = {k.strip() for k in keys.split(",")}
        selected = [s for s in SOURCES if s["key"] in wanted]
    return selected

# RoadGuard AI — map and geographic coverage methodology

## Why the current source needs two map modes

The selected Zenodo CSV contains a chainage value and roadside classification, but it does not contain latitude/longitude or a per-row highway/corridor identifier. Chainage is measured along a particular road reference; a value such as 120 km is not a unique geographic position unless the road and its chainage calibration are known.

RoadGuard therefore does not convert chainage into fabricated GPS points.

## Mode A — published study-area coverage

The Zenodo record describes four study areas and gives a source-level record total for each:

| Study area | Published source records | Chainage description |
|---|---:|---|
| Pune–Solapur | 2,804 | NH-9 in the study, km 144.400–249.000 |
| Barwa Adda–Panagarh | 3,710 | NH-2 in the study, km 398.240–521.120 |
| Chengapally–Walayar | 422 | km 102.035–144.680 and 170.880–183.010 |
| Nagpur region | 1,180 | Regional study area; no route extent stated |
| **Total** | **8,116** | |

This mode is enabled only when the local CSV's MD5 checksum matches the original file checksum published in the Zenodo record (d56fc2265d1a5819ab7638cc50613592). The map places locality/city reference anchors for the named study areas. Dashed connectors are schematic links between those anchors, not surveyed road alignments. The published area totals are not joined to individual CSV rows because the CSV does not contain a corridor key.

For that reason, this mode reports **zero incident rows mapped**. It does not claim that the reference markers are crash locations, and it cannot show severity-by-corridor from this CSV.

The approximate locality/city reference anchors are:
- Pune: 18.5204, 73.8567
- Solapur: 17.6800, 75.9200
- Barwa Adda: 23.85326, 86.42086
- Panagarh: 23.45606, 87.44718
- Chengapally: 11.198789, 77.422768
- Walayar: 10.8428, 76.8388
- Nagpur: 21.1500, 79.0900

These coordinates are place-reference anchors sourced from public geographic references; they are not present in the accident CSV and are not precise project endpoints.

## Mode B — record-level coordinate clusters

When a dataset includes a recognized latitude and longitude pair (latitude/lat and longitude/lon/lng/long), RoadGuard:
1. Converts both coordinate columns to numeric values.
2. Excludes missing or out-of-range coordinate pairs (latitude outside −90..90 or longitude outside −180..180).
3. Uses the deduplicated analysis view so exact repeated rows do not overweight the map.
4. Applies the supported severity, location-type and roadside filters to that analysis view.
5. Groups coordinates rounded to 0.001 degrees and draws one marker per coordinate cell. Marker popups show the grouped record count and severity breakdown.

A coordinate cell is an approximate visual aggregation, not a claim that every event occurred at the cell centre. Marker radius scales with the number of records in the cell; marker fill uses the most frequent severity class in that cell, with the legend showing the class colours. The API reports how many filtered rows had valid and invalid coordinates. The application does not reverse-geocode chainage or infer missing coordinates.

## Mode selection and fallback

The API selects a mode in this order:
1. Valid latitude/longitude columns: incident_coordinates.
2. Exact checksum match to the original Zenodo CSV: study_area_coverage.
3. A road-segment identifier without coordinates: no map layer is drawn; route geometry is still required.
4. No verified spatial fields: the map remains unavailable and explains the missing fields.

A modified or replacement CSV does not inherit the original publication's study-area markers merely because it has the same column names.

## Source references

- Dataset and published study-area counts: [Zenodo record 10.5281/zenodo.16946653](https://zenodo.org/records/16946653)
- Research article describing the four study areas: [A methodological framework for road accident severity prediction for Indian highways using machine learning models](https://pmc.ncbi.nlm.nih.gov/articles/PMC12686657/)
- Pune city reference coordinate: [Maharashtra Pollution Control Board report](https://mpcb.gov.in/sites/default/files/Establishment%20of%20MPCB/Seniority%20list/2014/Pune_Final_EI_%26_SA_Report_July_2024.pdf)
- Solapur city reference coordinate: [Solapur City Action Plan](https://www.mpcb.gov.in/sites/default/files/pollution-index/severly-report/Solapur_City_Action_Plan07112019.pdf)
- Barwa Adda locality reference: [Mapcarta](https://mapcarta.com/30491318)
- Panagarh locality reference: [GeoNames](https://www.geonames.org/1260611/panagarh.html)
- Chengapally locality reference: [Chengapalli](https://en.wikipedia.org/wiki/Chengapalli)
- Walayar locality reference: [Walayar](https://en.wikipedia.org/wiki/Walayar)
- Nagpur city reference coordinate: [District Nagpur, Government of Maharashtra](https://nagpur.gov.in/profile/)

## Interpretation warning

The map is a historical research visualization. It is not a live traffic map, a crash-occurrence model, a road-safety certification, or an emergency-response tool. An individual accident's location must not be inferred from the study-area anchor, the schematic connector, or chainage alone.

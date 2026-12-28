# Dataset data dictionary and modelling notes

## Source

**Dataset:** Accident Data of Selected Indian Highways for Accident Severity Prediction Using Machine Learning Models  
**DOI:** https://doi.org/10.5281/zenodo.16946653  
**Publisher:** Zenodo  
**Published:** 26 August 2025  
**Licence displayed by Zenodo:** Creative Commons Attribution 4.0 International (CC BY 4.0)

The dataset description reports 8,116 records from four selected highway projects: Pune–Solapur (2,804), Barwa-Adda–Panagarh (3,710), Chengapally–Walayar (422), and the Nagpur region (1,180). Cite the Zenodo record when using the data.

## Observed CSV columns

| CSV column | Meaning / handling in RoadGuard AI |
|---|---|
| Date | Date of reported accident. Used to derive the standardized weekday feature; the prediction form asks for the weekday rather than the full date. |
| Day_of_Week | The raw source code is not consistent across all source periods. RoadGuard retains this original field but derives an ISO weekday from Date (1 Monday through 7 Sunday) for analytics and model features. |
| Time_of_Accident | Time in 24-hour format. Converted into hour and minute. Used. |
| Accident_Location_A | Location type: 1 urban, 2 rural, 3 unallocated. Used. |
| Accident_Location_A_Chainage_km | Chainage position in kilometres. Used as a numeric field. |
| Accident_Location_A_Chainage_km_RoadSide | 1 left-hand side, 2 right-hand side. Used. |
| Accident_Severity_C | Target: 1 fatal, 2 grievous injury, 3 minor injury, 4 no injury. Used as target only. |
| Causes_D | Reported accident cause code. Excluded from the baseline model because causes may be established after the accident and may not be available at prediction time. |
| Road_Feature_E | Road configuration: 1 single lane; 2 two lanes; 3 three or more lanes without central divider; 4 four or more lanes with central divider. Used. |
| Road_Condition_F | Road geometry/condition code: 1 straight; 2 slight curve; 3 sharp curve; 4 flat; 5 gentle incline; 6 steep incline; 7 hump; 8 dip. Used. |
| Weather_Conditions_H | 1 fine; 2 mist/fog; 3 cloud; 4 light rain; 5 heavy rain; 6 hail/sleet; 7 snow; 8 strong wind; 9 dust storm; 10 very hot; 11 very cold; 12 other extraordinary conditions. Used. |
| Vehicle_Type_Involved_J_V1 | Primary recorded vehicle code: 1 car/jeep/van; 2 SUV; 3 bus; 4 mini bus; 5 truck; 6 two-wheeler; 7 three-wheeler; 8 cycle; 9 pedestrian; 10 tractor; 11 unknown; 12 animal; 13 objects; 14 LCV; 15 MAV. Used for retrospective severity classification. |
| Vehicle_Type_Involved_J_V2 | Second recorded vehicle. 6,154 of 8,116 rows in the checked public copy are blank (about 75.8%); excluded from the baseline model. |

The code meanings are based on published Indian-highway accident-severity research and the dataset documentation. Verify any mapping against the original source if the dataset version changes.

## Checked structure and data-quality findings

A public copy of the CSV in the dataset authors' GitHub repository was inspected for this project. It contained **8,116 raw data rows and 13 columns**. Exact row comparison found **4,063 repeated row occurrences** (50.06% of raw rows). Keeping one copy of each exact row results in **4,053 unique rows**. The source does not provide a unique accident/event ID, so an exact match cannot conclusively prove that two reports describe the same underlying event. RoadGuard AI preserves the original CSV, reports the number of exact repeats, and uses a deduplicated analysis view for charts and the baseline train/test experiment to reduce the risk of identical records appearing on both sides of the evaluation split. This assumption must be disclosed in the research paper.

The target distributions observed in the checked public CSV copy are:

| Severity code | Meaning | Raw rows | Unique analysis rows |
|---:|---|---:|---:|
| 1 | Fatal | 708 | 352 |
| 2 | Grievous injury | 2,904 | 1,450 |
| 3 | Minor injury | 3,088 | 1,542 |
| 4 | No injury | 1,416 | 709 |

The second-vehicle field was populated in 1,962 raw rows and blank in 6,154 raw rows; after exact-row deduplication, it is blank in 3,075 of 4,053 unique rows. The inspected CSV does not include latitude/longitude or a per-row highway-segment identifier; consequently, RoadGuard cannot plot event-level accident locations. For the byte-identical Zenodo source file, the map displays the four study areas reported in the publication as locality-reference anchors only (not accident pins). It does not assign individual records to a corridor. See [MAP_METHODOLOGY.md](MAP_METHODOLOGY.md) for provenance, checksum gating and the future coordinate-data mode.

A separate consistency check parsed all 8,116 Date values as day/month/year and compared them with ISO weekdays. **1,614 raw rows (19.89%) have a recorded Day_of_Week code that does not agree with the calendar date**; the same check finds 807 mismatches among the 4,053 unique rows. The observed source coding is not uniform: the 2013–2017 rows follow Monday-first numbering, most 2022–2023 rows follow Sunday-first numbering, and a small number of additional rows disagree with either convention. RoadGuard therefore derives the standardized weekday directly from Date (Monday = 1 through Sunday = 7) for analytics and model inputs. It does not overwrite the original CSV column. Rows with unparseable dates fall back to their recorded weekday code and are reported in the audit.

These counts describe the specific public CSV copy inspected. The app recalculates the counts for the file actually downloaded or uploaded, because a later source revision may differ.

## Feature-selection cautions

- This is a dataset of reported accidents. A model trained on it estimates severity category conditional on an accident record; it does not estimate crash occurrence or road-segment crash probability.
- The baseline excludes Causes_D, as this variable may be derived after an incident and risks using information unavailable before the event.
- The baseline excludes Vehicle_Type_Involved_J_V2 because it is mostly missing.
- Vehicle type is an attribute of a recorded accident, not necessarily known before a crash; its use makes this retrospective classification, not a pre-event warning model.
- Do not describe the chainage field as GPS coordinates or use it for a map without a verified road-segment reference.
- The checked public copy has a high exact-repeat rate (4,063 of 8,116 raw rows). The project collapses exact repeated rows for the analysis and model split, but the lack of an event ID means this is a defensible data-quality rule rather than verified provenance.
- The raw weekday code is inconsistent with calendar dates in 1,614 rows. Use the Date-derived ISO weekday, not the raw numeric code, when interpreting the model input.
- Report class-wise precision, recall and F1, and compare the Random Forest with a most-frequent-class baseline rather than reporting accuracy alone.
- The random stratified holdout is drawn from the pooled dataset. Since no highway-segment ID is available, it is not a leave-one-highway-out test and does not establish performance on an unseen corridor.

## References for code mappings and context

1. Khanum, H., Garg, A., Faheem, M. I., and Kulkarni, R., Accident Data of Selected Indian Highways for Accident Severity Prediction Using Machine Learning Models, Zenodo, 2025. https://doi.org/10.5281/zenodo.16946653
2. A methodological framework for road accident severity prediction for Indian highways using machine learning models, PubMed Central. https://pmc.ncbi.nlm.nih.gov/articles/PMC12686657/
3. National Highways Authority of India, Template for Collection and Analysis of Road Accident Data to Identify the Blackspots/Accident Prone Locations. https://nhai.gov.in/nhai/sites/default/files/2020/Final%20Online%20Empanelment%20RFP-safety%20consultant%2020.10.2020-merged.pdf

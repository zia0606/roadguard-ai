from datetime import date, timedelta

import pandas as pd


def synthetic_accidents(rows_per_class=12):
    rows = []
    for severity in (1, 2, 3, 4):
        for index in range(rows_per_class):
            event_date = date(2021, 9, 1) + timedelta(days=index)
            rows.append({
                "Date": event_date.strftime("%d/%m/%Y"),
                "Day_of_Week": event_date.isoweekday(),
                "Time_of_Accident": f"{(index * 2) % 24:02d}:{(index * 5) % 60:02d}",
                "Accident_Location_A": 1 + (index % 2),
                "Accident_Location_A_Chainage_km": 100 + index * 0.5 + severity,
                "Accident_Location_A_Chainage_km_RoadSide": 1 + (index % 2),
                "Accident_Severity_C": severity,
                "Causes_D": 1 + (index % 5),
                "Road_Feature_E": 1 + (index % 4),
                "Road_Condition_F": 1 + (index % 8),
                "Weather_Conditions_H": 1 + (index % 6),
                "Vehicle_Type_Involved_J_V1": 1 + (index % 10),
                "Vehicle_Type_Involved_J_V2": None if index % 4 else 6,
            })
    return pd.DataFrame(rows)


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")

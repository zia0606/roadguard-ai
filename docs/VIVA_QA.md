# RoadGuard AI – Viva questions and answers

1. **What is RoadGuard AI?**  
   A multi-page web application that explores historical accident records and classifies the recorded accident-severity category using a Random Forest model.

2. **What is the main objective?**  
   To integrate dataset inspection, accident analytics, machine-learning severity classification and model evaluation into one application.

3. **Does the model predict whether an accident will occur?**  
   No. It classifies severity conditional on a reported accident record. Crash-occurrence prediction needs non-accident observations and traffic-exposure information.

4. **Which dataset is used?**  
   The Indian highway accident dataset published on Zenodo under DOI 10.5281/zenodo.16946653.

5. **What is the target variable?**  
   Accident_Severity_C, coded as 1 fatal, 2 grievous injury, 3 minor injury and 4 no injury.

6. **Why Random Forest?**  
   It is an ensemble of decision trees, supports non-linear relationships and works well as a baseline for structured tabular classification.

7. **What is one-hot encoding?**  
   A method of converting categorical values into binary indicator columns so a model can process them without inventing ordinal meaning.

8. **Why is a train/test split required?**  
   To estimate performance on data not used to fit the model and reduce the risk of reporting training performance as generalisation.

9. **What is macro F1?**  
   It calculates F1 separately for each class and averages the class scores equally, helping show performance beyond the majority class.

10. **Why exclude Causes_D?**  
    Cause may be established after the incident. Including it could create information leakage if the goal is to use features available before an event.

11. **Why exclude Vehicle_Type_Involved_J_V2?**  
    It is blank in most rows of the checked CSV, so including it would introduce extensive missingness.

12. **Why is there no geographic heatmap yet?**  
    The selected CSV has chainage but no latitude/longitude or highway-segment identifier. Chainage alone cannot be safely converted into map coordinates.

13. **What is a confusion matrix?**  
    A table comparing actual classes with predicted classes, showing where the model makes correct and incorrect classifications.

14. **What are the limitations?**  
    Limited highway coverage, reported-accident-only records, no exposure denominator, possible feature availability issues, and no verified coordinates.

15. **Can the result be used for real-time driving decisions?**  
    No. It is an academic prototype, not a certified safety or warning system.

16. **What is future scope?**  
    Add geocoded data, highway-segment IDs, exposure-based crash-occurrence datasets, temporal validation, model comparisons and external validation.

17. **Why did you handle exact duplicate rows?**  
    The checked public CSV copy contains many exact repeated rows. To avoid allowing identical records to be split between training and testing, the project reports the raw and unique row counts and collapses exact repeats before charts and the baseline model. The original CSV is kept unchanged. Since there is no unique incident ID, this is a stated data-quality assumption rather than proof that each repeat is an erroneous record.

18. **Why does the hotspot page not display a map?**  
    The selected dataset has chainage values but no latitude/longitude and no highway-segment identifier. Chainage positions from different roads cannot safely be combined into geographic coordinates without a verified route mapping.

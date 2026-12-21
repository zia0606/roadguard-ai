# RoadGuard AI test plan

## Functional tests

| ID | Test | Expected result |
|---|---|---|
| T01 | Open / | Overview renders successfully |
| T02 | Open all six other pages | Each page renders successfully |
| T03 | Check /api/health without dataset | Running status; dataset false; model false |
| T04 | Upload valid selected CSV | File is validated, saved and summarised |
| T05 | Upload unrelated CSV | Rejected with missing-column explanation |
| T06 | Upload non-CSV file | Rejected |
| T07 | Upload empty file | Read error returned; existing dataset preserved |
| T08 | Open dataset preview | Column headers and first records shown |
| T09 | Open analytics without dataset | Clear empty-state message |
| T10 | Open hotspots without coordinates | Map readiness limitation explained |
| T11 | Train without dataset | User-friendly error |
| T12 | Train with valid dataset | Pipeline and metrics saved |
| T13 | Predict before training | Model-not-trained message |
| T14 | Predict after training with complete inputs | Severity class and class-score distribution returned |
| T15 | Submit missing prediction field | Validation message |
| T16 | Upload over 12 MB | Upload rejected |

## Model evaluation protocol

1. Record the exact dataset source, filename, checksum and version.
2. Inspect and preserve the raw source file; perform transformations in the pipeline.
3. Keep the test split separate from training and model tuning.
4. Use a stratified split and fixed seed for the initial reproducible experiment.
5. Report accuracy, balanced accuracy, macro precision, macro recall, macro F1 and confusion matrix.
6. Review class-specific false negatives and false positives.
7. State that the target represents severity conditional on a reported accident.
8. Do not claim causality or generalisation beyond the selected highway sample.

## Manual browser checklist

- [ ] Sidebar navigation works on desktop and mobile.
- [ ] Dataset upload displays validation errors clearly.
- [ ] Dataset schema and preview tables are readable.
- [ ] Charts use the actual uploaded dataset.
- [ ] Model training shows progress and errors.
- [ ] Metrics and confusion matrix match the generated JSON report.
- [ ] Prediction form rejects incomplete inputs.
- [ ] No real-looking statistics are shown when the dataset is absent.

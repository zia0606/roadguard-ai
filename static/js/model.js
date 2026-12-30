const trainingMessage = document.getElementById('trainingMessage');
const trainButton = document.getElementById('trainModelButton');

function setMetric(id, value) {
  const element = document.getElementById(id);
  if (element) element.textContent = value == null ? '—' : (Number(value) * 100).toFixed(1) + '%';
}

function renderMatrix(metrics) {
  const root = document.getElementById('confusionMatrix');
  root.replaceChildren();
  const table = document.createElement('table');
  table.className = 'matrix-table';
  const header = document.createElement('tr');
  const blank = document.createElement('th');
  blank.textContent = 'Actual ↓ / Predicted →';
  header.appendChild(blank);
  metrics.class_labels.forEach(label => {
    const th = document.createElement('th');
    th.textContent = label;
    header.appendChild(th);
  });
  table.appendChild(header);
  metrics.confusion_matrix.forEach((values, rowIndex) => {
    const row = document.createElement('tr');
    const label = document.createElement('th');
    label.textContent = metrics.class_labels[rowIndex];
    row.appendChild(label);
    values.forEach(value => {
      const td = document.createElement('td');
      td.textContent = value;
      row.appendChild(td);
    });
    table.appendChild(row);
  });
  root.appendChild(table);
  document.getElementById('matrixStatus').textContent = metrics.testing_rows + ' held-out rows';
}


function renderClassReport(metrics) {
  const root = document.getElementById('classReportBody');
  if (!root) return;
  root.replaceChildren();

  const report = metrics.classification_report || {};
  const labels = Array.isArray(metrics.class_labels) ? metrics.class_labels : [];
  let rowCount = 0;

  labels.forEach(label => {
    const values = report[label];
    if (!values || typeof values !== 'object') return;

    const row = document.createElement('tr');
    const name = document.createElement('td');
    name.className = 'class-name-cell';
    name.textContent = label;
    row.appendChild(name);

    [
      values.precision,
      values.recall,
      values['f1-score']
    ].forEach(value => {
      const cell = document.createElement('td');
      cell.textContent = Number.isFinite(Number(value)) ? (Number(value) * 100).toFixed(1) + '%' : '—';
      row.appendChild(cell);
    });

    const support = document.createElement('td');
    support.textContent = Number(values.support || 0).toLocaleString('en-IN');
    row.appendChild(support);
    root.appendChild(row);
    rowCount += 1;
  });

  if (rowCount === 0) {
    const row = document.createElement('tr');
    const cell = document.createElement('td');
    cell.colSpan = 5;
    cell.className = 'empty-cell';
    cell.textContent = 'Class-level results are not present in the saved model report.';
    row.appendChild(cell);
    root.appendChild(row);
  }
}

function renderMetrics(metrics) {
  setMetric('metricAccuracy', metrics.accuracy);
  setMetric('metricPrecision', metrics.macro_precision);
  setMetric('metricRecall', metrics.macro_recall);
  setMetric('metricF1', metrics.macro_f1);

  const baselineAccuracy = document.getElementById('majorityBaselineAccuracy');
  const baselineDelta = document.getElementById('majorityBaselineDelta');
  if (baselineAccuracy && metrics.majority_baseline) {
    baselineAccuracy.textContent = (Number(metrics.majority_baseline.accuracy) * 100).toFixed(1) + '%';
    if (baselineDelta) {
      const delta = Number(metrics.accuracy_delta_vs_majority || 0) * 100;
      const sign = delta > 0 ? '+' : '';
      baselineDelta.textContent = 'Random Forest accuracy difference: ' + sign + delta.toFixed(1)
        + ' percentage points versus the most-frequent-class reference.';
    }
  } else if (baselineAccuracy) {
    baselineAccuracy.textContent = 'Not recorded';
    if (baselineDelta) baselineDelta.textContent = 'Retrain the model to generate the reference comparison.';
  }

  renderMatrix(metrics);
  renderClassReport(metrics);
}

async function loadModelStatus() {
  const response = await fetch('/api/model/status');
  const result = await response.json();
  if (result.trained && result.metrics) {
    renderMetrics(result.metrics);
    showNotice(trainingMessage, 'Model trained using ' + Number(result.metrics.rows_used).toLocaleString('en-IN') + ' unique, labelled records; ' + Number(result.metrics.duplicate_rows_removed).toLocaleString('en-IN') + ' exact repeated rows were excluded.', 'success');
  } else if (result.model_file_present) {
    const why = result.freshness && result.freshness.message ? result.freshness.message : 'It does not match the current dataset or feature mapping.';
    showNotice(trainingMessage, 'The saved model cannot be used for prediction. ' + why + ' Run the training experiment again to rebuild it.', 'warning');
  } else {
    showNotice(trainingMessage, 'No trained model yet. Upload and inspect the CSV, then train the model here.', 'info');
  }
}

if (trainButton) {
  trainButton.addEventListener('click', async () => {
    trainButton.disabled = true;
    trainButton.textContent = 'Training model…';
    showNotice(trainingMessage, 'Training the Random Forest model and evaluating on the held-out test split. This may take a short while.', 'info');
    try {
      const response = await fetch('/api/model/train', { method: 'POST' });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'Training failed.');
      renderMetrics(result.metrics);
      showNotice(trainingMessage, 'Training complete. Macro F1: ' + (result.metrics.macro_f1 * 100).toFixed(1) + '%. Review the class-wise metrics before interpreting the result.', 'success');
    } catch (error) {
      showNotice(trainingMessage, error.message, 'error');
    } finally {
      trainButton.disabled = false;
      trainButton.innerHTML = 'Train & evaluate model <span>→</span>';
    }
  });
}
loadModelStatus().catch(() => showNotice(trainingMessage, 'Could not read model status.', 'error'));

const uploadForm = document.getElementById('datasetUploadForm');
const uploadMessage = document.getElementById('uploadMessage');
const fileInput = document.getElementById('datasetFile');

function addCell(row, value, className = '') {
  const cell = document.createElement('td');
  cell.textContent = value == null ? '' : String(value);
  if (className) cell.className = className;
  row.appendChild(cell);
}


function renderMissingColumns(summary) {
  const body = document.getElementById('missingColumnsBody');
  if (!body) return;
  body.replaceChildren();

  const columns = Array.isArray(summary.missing_columns) ? [...summary.missing_columns] : [];
  columns.sort((left, right) => Number(right.missing) - Number(left.missing));

  if (columns.length === 0) {
    const row = document.createElement('tr');
    addCell(row, 'No missing values were reported in this dataset.', 'empty-cell');
    row.firstChild.colSpan = 3;
    body.appendChild(row);
    return;
  }

  columns.forEach(column => {
    const row = document.createElement('tr');
    addCell(row, column.column);
    addCell(row, Number(column.missing).toLocaleString('en-IN'));
    addCell(row, Number(column.percent).toFixed(2) + '%');
    body.appendChild(row);
  });
}

function renderWeekdayAudit(summary) {
  const message = document.getElementById('weekdayAuditMessage');
  if (!message) return;

  const audit = summary.weekday_audit;
  if (!audit || !audit.available) {
    message.textContent = audit?.message || 'Weekday consistency information is unavailable.';
    return;
  }

  const invalidCount = Number(audit.invalid_date_rows || 0);
  message.textContent = audit.message
    + ' Standard convention: ' + audit.standardized_convention + '.'
    + (invalidCount ? ' Unparsed dates: ' + invalidCount.toLocaleString('en-IN') + '.' : '');
}

function describeIssues(result) {
  const issues = Array.isArray(result.issues) ? result.issues : [];
  const lines = issues.slice(0, 4).map(issue => {
    const where = issue.column ? issue.column + ': ' : '';
    const examples = issue.examples && issue.examples.length ? ', e.g. ' + issue.examples.join(', ') : '';
    const count = issue.count ? ' (' + Number(issue.count).toLocaleString('en-IN') + ' rows' + examples + ')' : '';
    return where + issue.message + count;
  });
  const more = issues.length > 4 ? ' …and ' + (issues.length - 4) + ' more problems.' : '';
  return lines.length ? ' ' + lines.join(' ') + more : '';
}

function renderSummary(summary) {
  document.getElementById('datasetRows').textContent = Number(summary.rows).toLocaleString('en-IN');
  document.getElementById('datasetColumns').textContent = summary.column_count;
  document.getElementById('datasetDuplicates').textContent = Number(summary.duplicate_rows).toLocaleString('en-IN');
  document.getElementById('datasetMissing').textContent = Number(summary.missing_cell_count).toLocaleString('en-IN');
  const source = summary.active_dataset;
  document.getElementById('datasetStateTag').textContent = source && source.kind === 'upload' ? 'Uploaded dataset active' : 'Dataset connected';
  const body = document.getElementById('columnTable');
  body.replaceChildren();
  summary.columns.forEach(column => {
    const row = document.createElement('tr');
    addCell(row, column.name);
    addCell(row, column.dtype);
    addCell(row, Number(column.unique).toLocaleString('en-IN'));
    body.appendChild(row);
  });
  renderMissingColumns(summary);
  renderWeekdayAudit(summary);
}

async function loadPreview() {
  const response = await fetch('/api/dataset/preview');
  if (!response.ok) return;
  const preview = await response.json();
  const head = document.getElementById('previewHead');
  const body = document.getElementById('previewBody');
  head.replaceChildren();
  body.replaceChildren();
  const headerRow = document.createElement('tr');
  preview.columns.forEach(column => addCell(headerRow, column));
  head.appendChild(headerRow);
  preview.rows.forEach(record => {
    const row = document.createElement('tr');
    preview.columns.forEach(column => addCell(row, record[column]));
    body.appendChild(row);
  });
}

async function refreshDataset() {
  const response = await fetch('/api/dataset/summary');
  const summary = await response.json();
  if (summary.loaded) {
    renderSummary(summary);
    await loadPreview();
    const source = summary.active_dataset;
    if (source && source.warning) {
      showNotice(uploadMessage, source.warning, 'warning');
    } else if (source && source.kind === 'upload') {
      showNotice(uploadMessage, 'Using your uploaded file (' + source.label + '). The original dataset file is unchanged.', 'success');
    } else {
      showNotice(uploadMessage, 'Dataset is available locally. You can inspect it or train the model.', 'success');
    }
  }
}

if (uploadForm) {
  uploadForm.addEventListener('submit', async event => {
    event.preventDefault();
    const file = fileInput.files[0];
    if (!file) return showNotice(uploadMessage, 'Choose a CSV file first.', 'error');
    const formData = new FormData();
    formData.append('dataset', file);
    const button = document.getElementById('uploadButton');
    button.disabled = true;
    button.textContent = 'Uploading and checking…';
    try {
      const response = await fetch('/api/dataset/upload', { method: 'POST', body: formData });
      const result = await response.json();
      if (!response.ok) {
        const details = describeIssues(result)
          || (result.missing_columns?.length ? ' Missing columns: ' + result.missing_columns.join(', ') : '');
        throw new Error((result.error || 'Upload failed.') + details + ' Nothing was changed.');
      }
      renderSummary(result.summary);
      await loadPreview();
      showNotice(uploadMessage, 'Success: ' + Number(result.summary.rows).toLocaleString('en-IN') + ' raw rows loaded; ' + Number(result.summary.analysis_rows).toLocaleString('en-IN') + ' unique rows available for analysis.'
        + (result.warnings?.length ? ' ' + result.warnings.length + ' data-quality note(s): ' + result.warnings[0].column + ' ' + result.warnings[0].message : '')
        + (result.training && !result.training.eligible ? ' Not yet usable for training: ' + result.training.message : '')
        + (result.model_note ? ' ' + result.model_note : ''), 'success');
      fileInput.value = '';
    } catch (error) {
      showNotice(uploadMessage, error.message, 'error');
    } finally {
      button.disabled = false;
      button.innerHTML = 'Upload and inspect CSV <span>→</span>';
    }
  });
}
refreshDataset().catch(() => showNotice(uploadMessage, 'Dataset status could not be loaded.', 'error'));

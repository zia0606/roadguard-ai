(async function loadOverview() {
  const ids = {
    total: document.getElementById('totalRecords'),
    dataset: document.getElementById('datasetStatus'),
    model: document.getElementById('modelStatus'),
    score: document.getElementById('testScore'),
    classes: document.getElementById('severityClasses'),
  };
  try {
    const responses = await Promise.all([fetch('/api/dataset/summary'), fetch('/api/model/status')]);
    const dataset = await responses[0].json();
    const model = await responses[1].json();
    if (dataset.loaded) {
      ids.total.textContent = Number(dataset.analysis_rows ?? dataset.rows).toLocaleString('en-IN');
      ids.dataset.textContent = Number(dataset.rows).toLocaleString('en-IN') + ' raw · ' + Number(dataset.duplicate_rows).toLocaleString('en-IN') + ' exact repeats';
      ids.classes.textContent = dataset.severity_classes || '—';
    } else {
      ids.total.textContent = '—';
      ids.dataset.textContent = 'Upload the CSV in Dataset Explorer';
      ids.classes.textContent = '—';
    }
    if (model.trained && model.metrics) {
      ids.model.textContent = 'Trained';
      ids.score.textContent = (model.metrics.macro_f1 * 100).toFixed(1) + '%';
    } else {
      ids.model.textContent = 'Not trained';
      ids.score.textContent = '—';
    }
  } catch (_error) {
    ids.dataset.textContent = 'Could not load project status';
  }
})();

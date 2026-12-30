const scenarioForm = document.getElementById('scenarioForm');
const predictionMessage = document.getElementById('predictionMessage');
const predictionResult = document.getElementById('predictionResult');

async function checkPredictionReadiness() {
  const response = await fetch('/api/model/status');
  const result = await response.json();
  const status = document.getElementById('predictionModelStatus');
  if (result.trained) {
    status.textContent = 'Model trained';
    status.classList.add('tag-success');
    showNotice(predictionMessage, 'Model is ready. Complete all fields to classify the recorded-severity category.', 'success');
  } else {
    status.textContent = 'Model not trained';
    if (result.model_file_present && result.freshness) {
      showNotice(predictionMessage, 'The saved model cannot be used: ' + result.freshness.message + ' Retrain it from Model Evaluation.', 'warning');
    } else {
      showNotice(predictionMessage, 'Train the model from Model Evaluation after uploading the dataset.', 'info');
    }
  }
}

if (scenarioForm) {
  scenarioForm.addEventListener('submit', async event => {
    event.preventDefault();
    predictionResult.classList.add('hidden');
    const values = Object.fromEntries(new FormData(scenarioForm).entries());
    values.chainage_km = Number(values.chainage_km);
    const button = document.getElementById('predictButton');
    button.disabled = true;
    button.textContent = 'Analysing scenario…';
    try {
      const response = await fetch('/api/predict', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(values)
      });
      const result = await response.json();
      if (!response.ok) {
        const fieldProblems = Array.isArray(result.errors)
          ? result.errors.map(item => (item.field ? item.field.replace(/_/g, ' ') + ': ' : '') + item.message).join(' ')
          : '';
        throw new Error(fieldProblems || result.error || 'Prediction could not be generated.');
      }
      predictionResult.replaceChildren();
      const title = document.createElement('h2');
      title.textContent = 'Predicted recorded severity: ' + result.predicted_label;
      const text = document.createElement('p');
      text.textContent = result.interpretation;
      const distributionTitle = document.createElement('h3');
      distributionTitle.textContent = 'Model class-score distribution';
      const list = document.createElement('div');
      list.className = 'probability-list';
      Object.entries(result.class_probabilities).forEach(([label, value]) => {
        const row = document.createElement('div');
        row.className = 'probability-row';
        const name = document.createElement('span');
        name.textContent = label;
        const bar = document.createElement('div');
        bar.className = 'probability-track';
        const fill = document.createElement('div');
        fill.className = 'probability-fill';
        fill.style.width = Math.max(0, Math.min(100, value * 100)) + '%';
        bar.appendChild(fill);
        const percent = document.createElement('b');
        percent.textContent = (value * 100).toFixed(1) + '%';
        row.append(name, bar, percent);
        list.appendChild(row);
      });
      predictionResult.append(title, text, distributionTitle, list);
      predictionResult.classList.remove('hidden');
      showNotice(predictionMessage, 'Prediction completed. This is an educational classification result, not a crash-risk warning.', 'success');
    } catch (error) {
      showNotice(predictionMessage, error.message, 'error');
    } finally {
      button.disabled = false;
      button.innerHTML = 'Predict recorded severity <span>→</span>';
    }
  });
}
checkPredictionReadiness().catch(() => showNotice(predictionMessage, 'Could not check model readiness.', 'error'));

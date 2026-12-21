const menuToggle = document.getElementById('menuToggle');
const sidebar = document.getElementById('sidebar');
if (menuToggle && sidebar) {
  menuToggle.addEventListener('click', () => sidebar.classList.toggle('open'));
}

async function refreshSystemStatus() {
  const label = document.getElementById('systemStatus');
  if (!label) return;
  try {
    const response = await fetch('/api/health');
    const data = await response.json();
    label.textContent = data.dataset_loaded ? 'Dataset connected' : 'Application running';
    label.title = data.model_loaded ? 'Model trained' : 'Model not trained yet';
  } catch (_error) {
    label.textContent = 'Status unavailable';
  }
}
refreshSystemStatus();

function formatNumber(value) {
  return Number(value || 0).toLocaleString('en-IN');
}

function showNotice(element, message, type = 'info') {
  if (!element) return;
  element.textContent = message;
  element.className = 'form-feedback ' + type;
}

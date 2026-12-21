function makeBarChart(canvasId, data, title, horizontal = false) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !window.Chart || !data?.length) return;
  return new Chart(canvas, {
    type: 'bar',
    data: {
      labels: data.map(item => item.label),
      datasets: [{ label: title, data: data.map(item => item.count), borderWidth: 0, borderRadius: 6, backgroundColor: '#4f78df' }]
    },
    options: {
      indexAxis: horizontal ? 'y' : 'x',
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, grid: { color: '#edf0f6' } }, x: { grid: { display: false } } }
    }
  });
}

(async function loadAnalytics() {
  const notice = document.getElementById('analyticsNotice');
  try {
    const response = await fetch('/api/analytics');
    const result = await response.json();
    if (!result.loaded) {
      showNotice(notice, 'Upload the accident CSV in Dataset Explorer to enable charts.', 'info');
      return;
    }
    if (!window.Chart) {
      showNotice(notice, 'Chart library did not load. Check your internet connection and refresh.', 'error');
      return;
    }
    makeBarChart('severityChart', result.summary.severity, 'Accident records');
    makeBarChart('weatherChart', result.summary.weather.slice(0, 8), 'Records by weather', true);
    makeBarChart('timeChart', result.summary.time_of_day, 'Records by time of day');
    makeBarChart('vehicleChart', result.summary.vehicles.slice(0, 10), 'Primary vehicle', true);
    showNotice(notice, 'Charts use ' + Number(result.summary.analysis_rows).toLocaleString('en-IN') + ' unique rows; ' + Number(result.summary.duplicate_rows).toLocaleString('en-IN') + ' exact repeated rows were excluded. These are historical records, not current road conditions.', 'success');
  } catch (_error) {
    showNotice(notice, 'Could not load analytics. Check that the Flask server is running.', 'error');
  }
})();

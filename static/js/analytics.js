function makeBarChart(canvasId, data, title, horizontal = false) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !window.Chart || !Array.isArray(data) || data.length === 0) return null;

  const palettes = {
    severityChart: ['#bd6747', '#8d795f', '#a8a17e', '#657a6c', '#c8a36d'],
    weatherChart: ['#84936f', '#a9a17b', '#62776c', '#b88a69', '#9a9b87'],
    timeChart: ['#35443d', '#69776b', '#9a8d77', '#c57b58'],
    vehicleChart: ['#687c70', '#a28f74', '#bd805d', '#8f9982', '#5b6c63'],
    weekdaysChart: ['#35443d', '#657a6c', '#8d795f', '#a8a17e', '#bd805d', '#9a9b87', '#c8a36d']
  };
  const palette = palettes[canvasId] || ['#778675', '#b77a58', '#8d8a72'];
  const values = data.map(item => Number(item.count) || 0);
  const labels = data.map(item => item.label);

  return new Chart(canvas, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: title,
        data: values,
        backgroundColor: values.map((_, index) => palette[index % palette.length]),
        borderColor: 'transparent',
        borderWidth: 0,
        borderRadius: 1,
        maxBarThickness: 25,
        categoryPercentage: 0.72,
        barPercentage: 0.82
      }]
    },
    options: {
      indexAxis: horizontal ? 'y' : 'x',
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 450 },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: '#27332d',
          titleColor: '#f6f2e8',
          bodyColor: '#f6f2e8',
          padding: 10,
          displayColors: false,
          callbacks: {
            label: context => Number(context.parsed[horizontal ? 'x' : 'y']).toLocaleString('en-IN') + ' records'
          }
        }
      },
      scales: {
        x: {
          beginAtZero: true,
          grid: { display: horizontal, color: '#ebe8de', drawBorder: false },
          border: { display: false },
          ticks: { color: '#858b80', font: { size: 9 }, precision: 0 }
        },
        y: {
          beginAtZero: true,
          grid: { display: !horizontal, color: '#ebe8de', drawBorder: false },
          border: { display: false },
          ticks: { color: '#737c72', font: { size: 9 }, precision: 0 }
        }
      }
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
    makeBarChart('severityChart', result.summary.severity, 'Accident records', true);
    makeBarChart('weatherChart', result.summary.weather.slice(0, 8), 'Records by weather', true);
    makeBarChart('timeChart', result.summary.time_of_day, 'Records by time of day');
    makeBarChart('vehicleChart', result.summary.vehicles.slice(0, 10), 'Primary vehicle', true);
    makeBarChart('weekdaysChart', result.summary.weekdays, 'Records by weekday', true);
    showNotice(notice, 'Charts use ' + Number(result.summary.analysis_rows).toLocaleString('en-IN') + ' unique rows; ' + Number(result.summary.duplicate_rows).toLocaleString('en-IN') + ' exact repeated rows were excluded. These are historical records, not current road conditions.', 'success');
  } catch (_error) {
    showNotice(notice, 'Could not load analytics. Check that the Flask server is running.', 'error');
  }
})();

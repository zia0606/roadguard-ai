(async function loadHotspotReadiness() {
  const panel = document.getElementById('hotspotState');
  if (!panel) return;
  try {
    const response = await fetch('/api/hotspots');
    const result = await response.json();
    panel.replaceChildren();
    const icon = document.createElement('div');
    icon.className = 'map-readiness-icon';
    icon.textContent = result.available ? '✓' : '◎';
    const copy = document.createElement('div');
    const heading = document.createElement('h2');
    const paragraph = document.createElement('p');
    heading.textContent = result.available ? 'Location fields detected' : (result.loaded ? 'Geographic map not supported by this dataset' : 'Dataset not loaded');
    paragraph.textContent = result.message || 'Upload the accident dataset to inspect location readiness.';
    copy.append(heading, paragraph);
    panel.append(icon, copy);
  } catch (_error) {
    panel.textContent = 'Unable to check location fields.';
  }
})();

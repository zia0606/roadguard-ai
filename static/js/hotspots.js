(function () {
  const mapElement = document.getElementById('accidentCoverageMap');
  if (!mapElement) return;

  const elements = {
    scope: document.getElementById('mapScopeMessage'),
    raw: document.getElementById('mapRawRecords'),
    analysis: document.getElementById('mapAnalysisRecords'),
    coverage: document.getElementById('mapCoverageCount'),
    coverageLabel: document.getElementById('mapCoverageLabel'),
    coverageNote: document.getElementById('mapCoverageNote'),
    incidentRows: document.getElementById('mapIncidentRows'),
    incidentNote: document.getElementById('mapIncidentNote'),
    title: document.getElementById('mapViewTitle'),
    subtitle: document.getElementById('mapViewSubtitle'),
    mode: document.getElementById('mapModeLabel'),
    listTitle: document.getElementById('coverageRailTitle'),
    listCount: document.getElementById('coverageRailCount'),
    list: document.getElementById('studyAreaList'),
    railNote: document.getElementById('coverageRailNote'),
    areaFocus: document.getElementById('mapAreaFocus'),
    fit: document.getElementById('fitMapButton'),
    filters: document.getElementById('coordinateFilters'),
    severity: document.getElementById('mapSeverityFilter'),
    location: document.getElementById('mapLocationFilter'),
    roadside: document.getElementById('mapRoadsideFilter'),
    clearFilters: document.getElementById('clearMapFilters'),
    filterResult: document.getElementById('mapFilterResult'),
    loading: document.getElementById('mapLoading'),
    legend: document.getElementById('mapLegend'),
  };

  if (!window.L) {
    mapElement.textContent = 'The map library could not load. Check your internet connection and refresh this page.';
    return;
  }

  const areaColors = {
    'pune-solapur': '#b96343',
    'barwa-adda-panagarh': '#617e72',
    'chengapally-walayar': '#b08a4d',
    'nagpur-region': '#58758b',
  };
  const severityColors = {
    1: '#a94737',
    2: '#bd8050',
    3: '#71877b',
    4: '#7d8a90',
  };

  const map = L.map(mapElement, {
    zoomControl: false,
    scrollWheelZoom: false,
    minZoom: 4,
    maxZoom: 18,
  }).setView([22.8, 79.0], 5);

  const lightTiles = L.tileLayer(
    'https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png',
    {
      subdomains: 'abcd',
      maxZoom: 19,
      attribution: '&copy; OpenStreetMap contributors &copy; CARTO',
    }
  );
  const streetTiles = L.tileLayer(
    'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
    {
      maxZoom: 19,
      attribution: '&copy; OpenStreetMap contributors',
    }
  );
  lightTiles.addTo(map);
  L.control.zoom({ position: 'topright' }).addTo(map);
  L.control.scale({ imperial: false, position: 'bottomleft' }).addTo(map);

  const coverageLayer = L.featureGroup().addTo(map);
  const incidentLayer = L.featureGroup();
  L.control.layers(
    { 'Light map': lightTiles, 'Street map': streetTiles },
    { 'Study-area references': coverageLayer, 'Accident coordinate clusters': incidentLayer },
    { collapsed: true, position: 'topright' }
  ).addTo(map);

  let currentPayload = null;
  let currentMode = 'loading';
  let requestNumber = 0;

  const number = (value) => Number(value || 0).toLocaleString('en-IN');
  const textNode = (tag, value, className) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    node.textContent = value == null ? '' : String(value);
    return node;
  };

  function makePopup(title, rows, note) {
    const wrapper = document.createElement('div');
    wrapper.className = 'roadguard-map-popup';
    wrapper.append(textNode('strong', title, 'roadguard-map-popup-title'));
    rows.forEach((row) => {
      const line = document.createElement('div');
      line.className = 'roadguard-map-popup-row';
      line.append(textNode('span', row[0]), textNode('b', row[1]));
      wrapper.append(line);
    });
    if (note) wrapper.append(textNode('p', note, 'roadguard-map-popup-note'));
    return wrapper;
  }

  function fitCurrentView() {
    const activeLayer = currentMode === 'incident_coordinates' || currentMode === 'invalid_coordinates'
      ? incidentLayer
      : coverageLayer;
    if (activeLayer.getLayers().length && activeLayer.getBounds().isValid()) {
      const bounds = activeLayer.getBounds();
      if (bounds.getNorthEast().equals(bounds.getSouthWest())) {
        map.setView(bounds.getCenter(), 10);
      } else {
        const maxZoom = currentMode === 'incident_coordinates'
          ? 11
          : (elements.areaFocus.value && elements.areaFocus.value !== 'all' ? 10 : 6);
        map.fitBounds(bounds, { padding: [32, 32], maxZoom });
      }
    } else {
      map.setView([22.8, 79.0], 5);
    }
    window.setTimeout(() => map.invalidateSize(), 80);
  }

  function focusArea(area) {
    const points = (area.anchors || []).map((anchor) => [anchor.latitude, anchor.longitude]);
    if (!points.length) return;
    if (points.length === 1) {
      map.setView(points[0], 10);
    } else {
      map.fitBounds(L.latLngBounds(points), { padding: [52, 52], maxZoom: 9 });
    }
  }

  function renderCoverageAreas(areas) {
    coverageLayer.clearLayers();
    incidentLayer.clearLayers();
    coverageLayer.addTo(map);
    incidentLayer.remove();

    const selected = elements.areaFocus ? elements.areaFocus.value : 'all';
    const visibleAreas = selected === 'all' ? areas : areas.filter((area) => area.id === selected);
    const allCoordinates = [];

    visibleAreas.forEach((area) => {
      const anchors = area.anchors || [];
      const color = areaColors[area.id] || '#687b73';
      const coordinates = anchors.map((anchor) => [anchor.latitude, anchor.longitude]);
      coordinates.forEach((coordinate) => allCoordinates.push(coordinate));

      if (coordinates.length > 1) {
        const connector = L.polyline(coordinates, {
          color,
          weight: 3,
          opacity: 0.88,
          dashArray: '6 8',
          lineCap: 'round',
        }).addTo(coverageLayer);

        const chainage = (area.chainage_ranges || []).join(' · ') || 'Not specified in source';
        connector.bindPopup(makePopup(
          area.name,
          [
            ['Study-area records', number(area.source_records)],
            ['Road reference', area.road_reference || 'Not specified'],
            ['Chainage', chainage],
          ],
          'Schematic connector between locality anchors. It is not the surveyed highway alignment and does not locate individual accidents.'
        ));
      }

      anchors.forEach((anchor) => {
        const marker = L.circleMarker([anchor.latitude, anchor.longitude], {
          radius: 7,
          color: '#fffdf7',
          weight: 2,
          fillColor: color,
          fillOpacity: 1,
        }).addTo(coverageLayer);
        marker.bindTooltip(anchor.name, { direction: 'top', offset: [0, -8] });
        marker.bindPopup(makePopup(
          anchor.name,
          [
            ['Study area', area.name],
            ['Study-area records', number(area.source_records)],
            ['Reference type', anchor.role || 'Locality reference'],
          ],
          'This is a locality reference only. The count belongs to the whole study area and is not assigned to this point.'
        ));
      });
    });

    if (visibleAreas.length && allCoordinates.length) {
      if (allCoordinates.length === 1) map.setView(allCoordinates[0], 9);
      else map.fitBounds(L.latLngBounds(allCoordinates), {
        padding: [35, 35],
        maxZoom: selected === 'all' ? 6 : 10,
      });
    } else {
      map.setView([22.8, 79.0], 5);
    }
    window.setTimeout(() => map.invalidateSize(), 80);
  }

  function severityColor(breakdown) {
    const values = (breakdown || []).map((item) => ({
      code: Number(item.code),
      count: Number(item.count),
    }));
    if (!values.length) return '#71877b';
    values.sort((a, b) => b.count - a.count);
    return severityColors[values[0].code] || '#71877b';
  }

  function renderCoordinateFeatures(featureCollection) {
    coverageLayer.clearLayers();
    coverageLayer.remove();
    incidentLayer.clearLayers();
    incidentLayer.addTo(map);
    const features = (featureCollection && featureCollection.features) || [];

    features.forEach((feature) => {
      const properties = feature.properties || {};
      const coordinates = feature.geometry && feature.geometry.coordinates;
      if (!Array.isArray(coordinates) || coordinates.length < 2) return;
      const longitude = Number(coordinates[0]);
      const latitude = Number(coordinates[1]);
      if (!Number.isFinite(latitude) || !Number.isFinite(longitude)) return;

      const count = Number(properties.count || 0);
      const radius = Math.min(17, 5 + Math.log2(Math.max(count, 1)) * 2.1);
      const marker = L.circleMarker([latitude, longitude], {
        radius,
        color: '#fffdf7',
        weight: 1.5,
        fillColor: severityColor(properties.severity_breakdown),
        fillOpacity: 0.82,
      }).addTo(incidentLayer);

      const rows = [['Records in cell', number(count)]];
      (properties.severity_breakdown || []).forEach((item) => {
        rows.push([item.label, number(item.count)]);
      });
      marker.bindPopup(makePopup(
        'Aggregated accident location',
        rows,
        'Coordinates are grouped to 0.001° cells for a readable map. A marker represents a cell, not an individual event.'
      ));
    });

    if (features.length && incidentLayer.getBounds().isValid()) {
      map.fitBounds(incidentLayer.getBounds(), { padding: [34, 34], maxZoom: 11 });
    } else {
      map.setView([22.8, 79.0], 5);
    }
    window.setTimeout(() => map.invalidateSize(), 80);
  }

  function renderAreaList(areas) {
    elements.list.replaceChildren();
    elements.listTitle.textContent = 'Study areas';
    elements.listCount.textContent = number(areas.length) + ' AREAS';

    if (!areas.length) {
      elements.list.append(textNode('p', 'No study-area metadata is attached to this file.', 'map-empty-state'));
      return;
    }

    areas.forEach((area) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'study-area-item';
      button.dataset.areaId = area.id;
      button.style.setProperty('--area-accent', areaColors[area.id] || '#687b73');

      const top = document.createElement('span');
      top.className = 'study-area-item-top';
      top.append(
        textNode('strong', area.name),
        textNode('b', number(area.source_records) + ' rows', 'study-area-count')
      );
      const region = textNode('span', area.region, 'study-area-region');
      const road = textNode('span', area.road_reference || 'Road reference not specified', 'study-area-road');
      const chainage = (area.chainage_ranges || []).length
        ? area.chainage_ranges.join(' · ')
        : 'Regional extent not specified';
      button.append(top, region, road, textNode('span', chainage, 'study-area-chainage'));
      button.addEventListener('click', () => {
        if (elements.areaFocus) elements.areaFocus.value = area.id;
        renderCoverageAreas(currentPayload.coverage_areas || []);
        focusArea(area);
        markActiveArea(area.id);
      });
      elements.list.append(button);
    });
    markActiveArea(elements.areaFocus ? elements.areaFocus.value : 'all');
  }

  function markActiveArea(selectedId) {
    document.querySelectorAll('.study-area-item').forEach((item) => {
      item.classList.toggle('active', item.dataset.areaId === selectedId);
    });
  }

  function populateAreaFocus(areas) {
    if (!elements.areaFocus) return;
    const previous = elements.areaFocus.value || 'all';
    elements.areaFocus.replaceChildren();
    const allOption = document.createElement('option');
    allOption.value = 'all';
    allOption.textContent = 'All study areas';
    elements.areaFocus.append(allOption);
    areas.forEach((area) => {
      const option = document.createElement('option');
      option.value = area.id;
      option.textContent = area.name;
      elements.areaFocus.append(option);
    });
    elements.areaFocus.value = areas.some((area) => area.id === previous) ? previous : 'all';
  }

  function updateMetrics(payload) {
    const summary = payload.summary || {};

    if (payload.mode === 'dataset_missing') {
      elements.raw.textContent = '—';
      elements.analysis.textContent = '—';
      elements.coverageLabel.textContent = 'Map clusters';
      elements.coverage.textContent = '—';
      elements.coverageNote.textContent = 'Dataset not loaded';
      elements.incidentRows.textContent = '—';
      elements.incidentNote.textContent = 'Load a CSV to inspect map readiness';
      return;
    }

    elements.raw.textContent = number(summary.raw_records);
    elements.analysis.textContent = number(summary.analysis_records);

    if (payload.mode === 'study_area_coverage') {
      elements.coverageLabel.textContent = 'Study areas';
      elements.coverage.textContent = number(summary.study_areas);
      elements.coverageNote.textContent = 'Named in the published study';
      elements.incidentRows.textContent = '0';
      elements.incidentNote.textContent = 'No incident GPS in source CSV';
    } else if (payload.mode === 'incident_coordinates' || payload.mode === 'invalid_coordinates') {
      elements.coverageLabel.textContent = 'Map clusters';
      elements.coverage.textContent = number(summary.map_clusters);
      elements.coverageNote.textContent = 'Aggregated coordinate cells';
      elements.incidentRows.textContent = number(summary.mappable_incident_rows);
      elements.incidentNote.textContent = number(summary.invalid_coordinate_rows) + ' invalid or missing coordinate rows';
    } else {
      elements.coverageLabel.textContent = 'Map clusters';
      elements.coverage.textContent = '0';
      elements.coverageNote.textContent = 'No validated coordinate cells';
      elements.incidentRows.textContent = '0';
      elements.incidentNote.textContent = 'No incident locations can be placed from this file';
    }
  }

  function updateFilterControls(payload) {
    const enabled = Boolean(payload.filters_supported);
    elements.filters.hidden = !enabled;
    if (enabled) {
      elements.filterResult.textContent =
        number(payload.summary.filtered_records) + ' unique analysis records match the active filters; ' +
        number(payload.summary.mappable_incident_rows) + ' have valid coordinates.';
    }
  }

  function renderPayload(payload) {
    currentPayload = payload;
    currentMode = payload.mode || 'not_available';
    updateMetrics(payload);

    const note = [payload.message, payload.scope_note].filter(Boolean).join(' ');
    elements.scope.textContent = note || 'No geographic map data is available.';
    elements.mode.textContent = currentMode.replaceAll('_', ' ').toUpperCase();

    if (currentMode === 'study_area_coverage') {
      elements.title.textContent = 'Study-area footprint';
      elements.subtitle.textContent = 'The four source-described highway study areas and their published record totals.';
      elements.railNote.textContent = 'Area counts come from the dataset publication. The CSV has no row-level corridor key, so these totals cannot be split by accident severity on this map.';
      elements.legend.querySelectorAll('.legend-anchor, .legend-line').forEach((node) => {
        node.closest('span').hidden = false;
      });
      elements.legend.querySelectorAll('.legend-incident, .legend-severity').forEach((node) => {
        node.closest('span').hidden = true;
      });
      elements.list.hidden = false;
      elements.areaFocus.disabled = false;
      populateAreaFocus(payload.coverage_areas || []);
      renderAreaList(payload.coverage_areas || []);
      renderCoverageAreas(payload.coverage_areas || []);
    } else if (currentMode === 'incident_coordinates' || currentMode === 'invalid_coordinates') {
      elements.title.textContent = 'Accident-coordinate clusters';
      elements.subtitle.textContent = 'Validated coordinates from the uploaded CSV, grouped into approximate 0.001° cells.';
      elements.railNote.textContent = 'Filters apply to the deduplicated analysis view. Clusters aggregate records that share a rounded coordinate cell.';
      elements.listTitle.textContent = 'Mapped clusters';
      elements.listCount.textContent = number((payload.feature_collection.features || []).length);
      elements.list.replaceChildren(
        textNode('p', 'Select a marker to inspect its record count and severity breakdown. The map clusters close coordinates for readability.', 'map-empty-state')
      );
      elements.areaFocus.replaceChildren(new Option('All coordinate clusters', 'all'));
      elements.areaFocus.disabled = true;
      elements.legend.querySelectorAll('.legend-anchor, .legend-line').forEach((node) => {
        node.closest('span').hidden = true;
      });
      elements.legend.querySelectorAll('.legend-incident, .legend-severity').forEach((node) => {
        node.closest('span').hidden = false;
      });
      renderCoordinateFeatures(payload.feature_collection);
    } else {
      elements.title.textContent = 'Geographic layer unavailable';
      elements.subtitle.textContent = 'This file does not contain enough verified location information to place records.';
      elements.railNote.textContent = payload.scope_note || 'No route geometry is available.';
      elements.list.replaceChildren(
        textNode('p', 'No verified study-area footprint or valid coordinate pair was found in this dataset.', 'map-empty-state')
      );
      elements.listCount.textContent = '0 AREAS';
      elements.areaFocus.replaceChildren(new Option('No geographic areas', 'all'));
      elements.areaFocus.disabled = true;
      elements.legend.querySelectorAll('span').forEach((node) => { node.hidden = true; });
      coverageLayer.clearLayers();
      incidentLayer.clearLayers();
      coverageLayer.remove();
      incidentLayer.remove();
      map.setView([22.8, 79.0], 5);
    }

    updateFilterControls(payload);
    window.setTimeout(() => map.invalidateSize(), 100);
  }

  async function loadPayload() {
    const thisRequest = ++requestNumber;
    const params = new URLSearchParams();
    if (elements.severity.value) params.set('severity', elements.severity.value);
    if (elements.location.value) params.set('location_type', elements.location.value);
    if (elements.roadside.value) params.set('roadside', elements.roadside.value);

    const query = params.toString();
    const url = query ? '/api/hotspots?' + query : '/api/hotspots';

    try {
      const response = await fetch(url, { cache: 'no-store' });
      const payload = await response.json();
      if (thisRequest !== requestNumber) return;
      if (!response.ok && response.status !== 404) {
        throw new Error(payload.error || 'The map data could not be loaded.');
      }
      renderPayload(payload);
    } catch (error) {
      elements.scope.textContent = error.message || 'Unable to load the geographic data.';
      elements.mode.textContent = 'LOAD ERROR';
      elements.list.replaceChildren(
        textNode('p', 'Check the Flask server and try refreshing the page.', 'map-empty-state')
      );
    } finally {
      if (elements.loading) elements.loading.remove();
    }
  }

  elements.fit.addEventListener('click', fitCurrentView);
  elements.areaFocus.addEventListener('change', () => {
    if (currentMode === 'study_area_coverage' && currentPayload) {
      renderCoverageAreas(currentPayload.coverage_areas || []);
      markActiveArea(elements.areaFocus.value);
    }
  });

  [elements.severity, elements.location, elements.roadside].forEach((select) => {
    select.addEventListener('change', loadPayload);
  });
  elements.clearFilters.addEventListener('click', () => {
    elements.severity.value = '';
    elements.location.value = '';
    elements.roadside.value = '';
    loadPayload();
  });

  loadPayload();
})();
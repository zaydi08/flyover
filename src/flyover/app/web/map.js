// The map: street map when online, bundled state outlines otherwise, with the belief drawn on top.
import * as maplibregl from './vendor/maplibre-gl.mjs';
import { call, h } from './bridge.js';

maplibregl.setWorkerUrl(new URL('./vendor/maplibre-gl-worker.mjs', import.meta.url).href);
const dark = matchMedia('(prefers-color-scheme: dark)');
const M_PER_DEG = 111195;
const collection = (features) => ({ type: 'FeatureCollection', features });
const polygon = (coordinates, properties = {}) => ({ type: 'Feature', properties, geometry: { type: 'Polygon', coordinates } });

let shapes;
const allShapes = () => (shapes ??= call('state_shapes', null).then((r) => r.shapes));

async function streetStyle() {
  const url = `https://tiles.openfreemap.org/styles/${dark.matches ? 'dark' : 'positron'}`;
  const r = await fetch(url, { signal: AbortSignal.timeout(6000) });
  if (!r.ok) throw new Error(`map ${r.status}`);
  const style = await r.json(), [sea, land] = dark.matches ? ['#0b2338', '#142838'] : ['#c5dcec', '#f6f8f3'];
  for (const layer of style.layers) { // the street map in the app's own colors
    if (layer.type === 'background') layer.paint = { ...layer.paint, 'background-color': land };
    if (layer.type === 'fill' && layer['source-layer'] === 'water') layer.paint = { ...layer.paint, 'fill-color': sea };
  }
  return style;
}

async function outlineStyle() {
  const states = Object.values(await allShapes()).flat().map((p) => polygon(p));
  const [sea, land, line] = dark.matches ? ['#0b2338', '#1a2f40', '#47637a'] : ['#c5dcec', '#f6f8f3', '#93aabd'];
  return {
    version: 8,
    sources: { states: { type: 'geojson', data: collection(states), attribution: 'State outlines: US Census Bureau' } },
    layers: [
      { id: 'sea', type: 'background', paint: { 'background-color': sea } },
      { id: 'land', type: 'fill', source: 'states', paint: { 'fill-color': land } },
      { id: 'borders', type: 'line', source: 'states', paint: { 'line-color': line } },
    ],
  };
}

export function circle(lat, lon, km) {
  const ring = [];
  for (let i = 0; i <= 96; i++) {
    const a = (i / 96) * 2 * Math.PI, y = (km * 1000 * Math.sin(a)) / M_PER_DEG;
    ring.push([lon + (km * 1000 * Math.cos(a)) / (M_PER_DEG * Math.cos(((lat + y) * Math.PI) / 180)), lat + y]);
  }
  return [ring];
}

function boundsOf(points) {
  const b = new maplibregl.LngLatBounds();
  for (const p of points) b.extend(p);
  return b;
}

/** Heat strength at each zoom, so the hottest place on screen always reaches full color. */
function heatStrength(cells, radius) {
  const stops = [];
  for (let z = 3; z <= 13; z++) {
    const bin = (0.836 * radius) / (512 * 2 ** z), bins = new Map();
    let most = 0;
    for (const [lat, lon, p] of cells) {
      const y = Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / (2 * Math.PI);
      const key = `${Math.floor(lon / 360 / bin)},${Math.floor(y / bin)}`, sum = (bins.get(key) ?? 0) + p;
      bins.set(key, sum);
      if (sum > most) most = sum;
    }
    stops.push(z, 1 / (0.399 * most));
  }
  return stops;
}

export class FlyoverMap {
  constructor(element) {
    this.element = element;
    this.markers = [];
    this.ready = this.build();
  }

  async build() {
    let style;
    this.street = true;
    try { style = await streetStyle(); } catch { this.street = false; style = await outlineStyle(); }
    this.map = new maplibregl.Map({
      container: this.element, style, bounds: [[-125, 24.5], [-66.5, 49.5]], fitBoundsOptions: { padding: 20 },
      dragRotate: false, pitchWithRotate: false, attributionControl: { compact: false }, maxZoom: 17,
    });
    this.errors = [];
    this.map.on('error', (e) => { this.errors.push(e.error?.message ?? String(e)); console.warn('map:', e.error); });
    this.map.touchZoomRotate.disableRotation();
    this.map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');
    this.map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }), 'bottom-right');
    await new Promise((resolve) => (this.map.isStyleLoaded() ? resolve() : this.map.once('load', resolve)));
    const accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();
    this.map.addSource('area', { type: 'geojson', data: collection([]) });
    this.map.addLayer({ id: 'area-fill', type: 'fill', source: 'area', paint: { 'fill-color': accent, 'fill-opacity': 0.07 } });
    this.map.addLayer({ id: 'area-line', type: 'line', source: 'area', paint: { 'line-color': accent, 'line-width': 1.5, 'line-dasharray': [3, 2] } });
  }

  /** Changes run one after another, so a slow one cannot overwrite a newer one. */
  run(work) {
    this.ready = this.ready.then(work);
    return this.ready;
  }

  /** The search area: framed and shaded on the form, only outlined behind a result. */
  setArea(area, fit = true) {
    return this.run(async () => {
      let rings = [];
      if (area?.kind === 'circle') rings = [circle(area.lat, area.lon, area.radius_km)];
      if (area?.kind === 'states') {
        const known = await allShapes();
        rings = area.states.flatMap((c) => known[c]);
      }
      this.map.getSource('area').setData(collection(rings.map((r) => polygon(r))));
      this.map.setLayoutProperty('area-fill', 'visibility', fit ? 'visible' : 'none');
      this.map.resize();
      if (!fit) return;
      // Alaska's islands cross the date line, so leave those points out of the frame.
      const points = rings.flatMap((r) => r[0]).filter(([lon]) => lon < 0 || area.kind === 'circle');
      if (points.length) this.map.fitBounds(boundsOf(points), { padding: 36, duration: 0 });
      else this.map.jumpTo({ center: [0, 25], zoom: 0.6 });
    });
  }

  setResult(result, onPick) {
    return this.run(() => {
      const { map } = this;
      for (const m of this.markers) m.remove();
      for (const id of ['heat', 'cells']) if (map.getLayer(id)) map.removeLayer(id);
      for (const id of ['heat', 'cells']) if (map.getSource(id)) map.removeSource(id);
      map.resize();

      const cells = result.cells ?? [], dy = result.cell_m / M_PER_DEG / 2;
      if (cells.length) {
        const squares = cells.map(([lat, lon, p, level]) => {
          const dx = dy / Math.cos((lat * Math.PI) / 180);
          return polygon([[[lon - dx, lat - dy], [lon + dx, lat - dy], [lon + dx, lat + dy], [lon - dx, lat + dy], [lon - dx, lat - dy]]], { p, level });
        });
        const points = cells.map(([lat, lon, p, level]) => ({ type: 'Feature', properties: { p, level }, geometry: { type: 'Point', coordinates: [lon, lat] } }));
        const ramp = dark.matches ? ['#6b2650', '#b5447f', '#f08cc4', '#ffe6f3'] : ['#f2c3dc', '#d668a4', '#a0236f', '#560a39'];
        const clear = dark.matches ? 'rgba(107,38,80,0)' : 'rgba(242,195,220,0)', radius = 22;
        map.addSource('heat', { type: 'geojson', data: collection(points) });
        map.addSource('cells', { type: 'geojson', data: collection(squares) });
        // Zoomed out, single cells are too small to see, so belief is drawn as a smooth glow.
        map.addLayer({
          id: 'heat', type: 'heatmap', source: 'heat', maxzoom: 12.5,
          paint: {
            'heatmap-weight': ['get', 'p'], 'heatmap-radius': radius,
            'heatmap-intensity': ['interpolate', ['exponential', 2], ['zoom'], ...heatStrength(cells, radius)],
            'heatmap-color': ['interpolate', ['linear'], ['heatmap-density'], 0, clear, 0.08, ramp[0], 0.4, ramp[1], 0.72, ramp[2], 1, ramp[3]],
            'heatmap-opacity': ['interpolate', ['linear'], ['zoom'], 11, 0.85, 12.5, 0],
          },
        });
        map.addLayer({
          id: 'cells', type: 'fill', source: 'cells', minzoom: 11,
          paint: {
            'fill-color': ['interpolate', ['linear'], ['get', 'level'], 0, ramp[3], 0.3, ramp[2], 0.65, ramp[1], 0.95, ramp[0]],
            'fill-opacity': ['interpolate', ['linear'], ['zoom'], 11, 0, 12.5, 0.72], 'fill-antialias': false,
          },
        });
      }

      const pin = (element, at) => this.markers.push(new maplibregl.Marker({ element }).setLngLat([at.lon, at.lat]).addTo(map));
      this.markers = [];
      result.spots.map((spot, i) => [spot, i]).reverse().forEach(([spot, i]) => pin(
        h('button', { type: 'button', className: i ? 'pin' : 'pin first', onclick: () => onPick(i), 'aria-label': `Spot ${i + 1}` }, String(i + 1)), spot));
      if (result.true_spot) pin(h('div', { title: 'True spot in this simulation' }, h('div', { className: 'truth' })), result.true_spot);

      const inside = cells.filter((c) => c[3] < 0.9).map(([lat, lon]) => [lon, lat]);
      const frame = [...result.spots, result.true_spot].filter(Boolean).map((p) => [p.lon, p.lat]).concat(inside);
      if (frame.length) map.fitBounds(boundsOf(frame), { padding: 70, maxZoom: 13, duration: 0 });
    });
  }

  /** Show only cells inside the 50% or 90% region; 1 shows everything. */
  filter(level) {
    return this.run(() => {
      for (const id of ['heat', 'cells']) if (this.map.getLayer(id)) this.map.setFilter(id, level < 1 ? ['<', ['get', 'level'], level] : null);
    });
  }

  /** What is really on the canvas: used by the self-test, since layers can exist and still draw nothing. */
  async inspect() {
    await this.ready;
    const { map } = this, gl = map.getCanvas().getContext('webgl2') ?? map.getCanvas().getContext('webgl');
    const info = gl.getExtension('WEBGL_debug_renderer_info');
    let frames = 0, going = true;
    const count = () => { frames++; if (going) requestAnimationFrame(count); };
    requestAnimationFrame(count);
    let picture = null;
    const colors = await new Promise((resolve) => {
      const read = () => {
        const w = gl.drawingBufferWidth, height = gl.drawingBufferHeight, px = new Uint8Array(w * height * 4), seen = new Set();
        gl.readPixels(0, 0, w, height, gl.RGBA, gl.UNSIGNED_BYTE, px);
        for (let i = 0; i < px.length; i += 4 * 97) seen.add((px[i] << 24) | (px[i + 1] << 16) | (px[i + 2] << 8) | px[i + 3]);
        picture = map.getCanvas().toDataURL('image/jpeg', 0.6); // must be read in the same frame it was drawn
        resolve(seen.size);
      };
      map.once('render', read); map.triggerRepaint();
      setTimeout(() => resolve(-1), 5000);
    });
    await new Promise((r) => setTimeout(r, 500));
    going = false;
    return {
      picture, colors, frames, errors: this.errors.slice(0, 5), loaded: map.loaded(), tiles: map.areTilesLoaded(), styled: !!map.isStyleLoaded(),
      sources: Object.fromEntries(Object.keys(map.getStyle().sources).map((k) => [k, map.isSourceLoaded(k)])),
      renderer: gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER), lost: gl.isContextLost(), glError: gl.getError(),
      size: [gl.drawingBufferWidth, gl.drawingBufferHeight], visible: document.visibilityState,
    };
  }

  go(spot) {
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.map.flyTo({ center: [spot.lon, spot.lat], zoom: 13.5, duration: calm ? 0 : 900 });
  }
}

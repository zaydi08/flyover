import { $, call, clock, h, s } from './bridge.js';
import { LETTERS, Spectrogram } from './spectrogram.js';

const STEPS = ['recording', 'hints', 'flyovers', 'result'];
const state = { recording: null, request: null, estimate: null, result: null, place: null, states: [], stateNames: {}, hasEngine: false };
let maps = {}, FlyoverMap;

const number = (x, digits = 0) => x.toLocaleString('en-US', { maximumFractionDigits: digits });
const rough = (x) => number(x, x < 10 ? 1 : 0);
const percent = (p) => (p > 0 && p < 0.01 ? 'under 1%' : p > 0.99 ? 'over 99%' : `${Math.round(p * 100)}%`);
const chosen = (name) => $(`input[name=${name}]:checked`).value;
const pick = (name, value) => { $(`input[name=${name}][value="${value}"]`).checked = true; };

// ---------------------------------------------------------------- moving between steps

function complain(error) {
  $('#notice span').textContent = error.message ?? String(error);
  $('#notice').hidden = false;
}
const quiet = () => { $('#notice').hidden = true; };
$('#notice button').addEventListener('click', quiet);
/** Run something a button started, and show what went wrong if it fails. */
const attempt = (work) => async (...args) => { quiet(); try { return await work(...args); } catch (e) { complain(e); } };

function allow(step, yes = true) { $(`#rail [data-step=${step}]`).disabled = !yes; }

function go(step) {
  for (const name of STEPS) {
    $(`#${name}`).hidden = name !== step;
    const button = $(`#rail [data-step=${name}]`);
    if (name === step) button.setAttribute('aria-current', 'step'); else button.removeAttribute('aria-current');
  }
  if (step === 'hints') showArea();
}
for (const button of document.querySelectorAll('#rail button')) button.addEventListener('click', () => { quiet(); go(button.dataset.step); });

async function map(id) {
  if (!FlyoverMap) ({ FlyoverMap } = await import('./map.js')); // the map library loads only when a map is needed
  return (maps[id] ??= new FlyoverMap($(`#${id}`)));
}

// ---------------------------------------------------------------- 1. recording

$('#permission').addEventListener('change', (e) => { $('#choose').disabled = !e.target.checked; });
$('#choose').addEventListener('click', attempt(async () => {
  const answer = await call('choose_file', $('#permission').checked);
  if (!answer.cancelled) await openFile(answer.path);
}));
// The app window reports the path of a dropped file here; the page itself never sees paths.
window.flyoverDrop = attempt(async (path) => {
  go('recording');
  await openFile(path);
});
async function openFile(path) {
  const started = Date.now();
  // A video kept in iCloud is fetched by macOS the moment it is read, which can take far longer than reading it.
  const say = () => {
    const s = Math.round((Date.now() - started) / 1000);
    $('#opening').textContent = `Reading the sound of ${path.split(/[\\/]/).pop()}${s ? `, ${s} s` : ''}.${s > 8 ? ' If the file is in iCloud, your Mac is downloading it first.' : ''}`;
  };
  say();
  const timer = setInterval(say, 1000);
  $('#choose').disabled = true;
  try {
    await opened(await call('open_path', path, $('#permission').checked));
  } finally { clearInterval(timer); $('#opening').textContent = ''; $('#choose').disabled = !$('#permission').checked; }
}
for (const kind of ['dragenter', 'dragover', 'dragleave', 'drop']) {
  document.addEventListener(kind, (e) => {
    e.preventDefault();
    $('#drop').classList.toggle('over', kind === 'dragenter' || kind === 'dragover');
  });
}
const openSample = attempt(async (id) => opened(await call('open_sample', id)));

async function opened(answer) {
  const r = answer.recording;
  Object.assign(state, { recording: r, request: null, result: null });
  for (const step of STEPS) allow(step, step === 'recording' || step === 'hints');
  $('#sum-recording').textContent = `${r.name} · ${clock(r.duration_s)}`;
  for (const id of ['hints', 'flyovers', 'result']) $(`#sum-${id}`).textContent = '';
  $('#sample-note').hidden = !r.sample;
  fillHints(answer);
  gram.boxes = (answer.boxes ?? []).map((b) => ({ kind: 'propeller', ...b }));
  gram.cuts = [];
  listFinds(null);
  $('#unedited').value = r.sample ? 'yes' : '';
  gram.hooks.band('propeller');
  $('#band').hidden = !state.recording.jets;
  listBoxes(); listCuts();
  go('hints');
  await check();
  await gram.open();
  await Promise.all(gram.boxes.map(trace));
  if (!r.sample) suggestPlanes(r);
  // Looking for cuts can take a while, so it must not hold up the picture.
  cutCheck = r.sample ? null : lookForCuts(r);
}

// ---------------------------------------------------------------- 2. time and place

function fillHints({ time, place, recording }) {
  pick('time-mode', time?.mode ?? 'rough');
  $('#date').value = time?.date ?? '';
  $('#time').value = time?.time ?? '';
  $('#width').value = String(time?.half_width_min ?? 120);
  $('#oldest').value = '6';
  pick('place-mode', place?.mode ?? 'near');
  state.place = place?.lat != null ? place : null;
  $('#place').value = place?.label ?? '';
  $('#radius').value = String(place?.radius_km ?? 50);
  $('#alaska').checked = $('#hawaii').checked = false;
  state.states = [];
  $('#zone').replaceChildren();
  listStates(); showFields(); suggest(recording);
}

/** Clues stored in the file are offered, never applied on their own. */
function suggest(recording) {
  const cards = [];
  const stamp = /^(\d{4}-\d\d-\d\d)[T ](\d\d:\d\d)(?::[\d.]+)?\s*(Z|[+-]\d\d:?\d\d)?$/.exec(recording.metadata_time ?? '');
  if (stamp) {
    let [, day, minute, zone] = stamp;
    if (zone) [day, minute] = new Date(`${day}T${minute}${zone}`).toISOString().split(/[T.]/).map((p, i) => (i ? p.slice(0, 5) : p));
    cards.push(['time', `The file says it was recorded on ${day} at ${minute}${zone ? ' UTC' : ''}. File times are often wrong, so use this only if it seems right.`, () => {
      pick('time-mode', 'rough');
      $('#date').value = day; $('#time').value = minute;
      if (zone) { offerZones(['UTC']); $('#zone').value = 'UTC'; }
    }]);
  }
  const at = recording.metadata_location;
  if (at) {
    const [lat, lon] = at, label = `${lat.toFixed(4)}, ${lon.toFixed(4)}`;
    cards.push(['place', `The file contains a location: ${label}.`, () => {
      pick('place-mode', 'near');
      state.place = { label, lat, lon };
      $('#place').value = state.place.label;
    }]);
  }
  $('#suggestions').replaceChildren(...cards.map(([what, text, use]) => {
    const card = h('div', {}, text, ' ', h('button', { type: 'button', className: 'plain', onclick: () => { use(); card.remove(); showFields(); check(); } }, `Use this ${what}`));
    return card;
  }));
}

function showFields() {
  const time = chosen('time-mode'), place = chosen('place-mode');
  for (const e of document.querySelectorAll('#hint-form [data-for]')) e.hidden = !e.dataset.for.split(' ').some((m) => m === time || m === place);
  $('#time-label').textContent = { exact: 'Started at', upload: 'Posted at' }[time] ?? 'Around';
}

function hints() {
  const time = { mode: chosen('time-mode'), date: $('#date').value, time: $('#time').value };
  if (time.mode === 'rough') time.half_width_min = Number($('#width').value);
  if (time.mode === 'upload') time.oldest_hours = Number($('#oldest').value);
  if ($('#zone').value) time.zone = $('#zone').value;
  const place = { mode: chosen('place-mode') };
  if (place.mode === 'near') Object.assign(place, state.place, { mode: 'near', radius_km: Number($('#radius').value) });
  if (place.mode === 'state') place.states = state.states;
  if (place.mode === 'country') Object.assign(place, { alaska: $('#alaska').checked, hawaii: $('#hawaii').checked });
  return [time, place];
}

const zoneName = (zone) => {
  if (zone === 'UTC') return 'UTC';
  const part = new Intl.DateTimeFormat('en-US', { timeZone: zone, timeZoneName: 'longGeneric' }).formatToParts(new Date()).find((p) => p.type === 'timeZoneName');
  return `${part.value} (${zone.split('/').pop().replaceAll('_', ' ')})`;
};

/** choices is null when the place gives no hint about the zone at all. */
function offerZones(choices) {
  const select = $('#zone'), before = select.value;
  const list = choices ?? ['America/New_York', 'America/Chicago', 'America/Denver', 'America/Phoenix', 'America/Los_Angeles', 'America/Anchorage', 'Pacific/Honolulu'];
  const option = (value, text) => h('option', { value }, text);
  const extra = choices ? [] : [h('optgroup', { label: 'Other zones' }, Intl.supportedValuesOf('timeZone').filter((z) => !list.includes(z)).map((z) => option(z, z.replaceAll('_', ' '))))];
  select.replaceChildren(
    option('', 'Choose'), ...list.filter((z) => z !== 'UTC').map((z) => option(z, zoneName(z))), option('UTC', 'UTC'),
    ...(choices?.length > 1 ? [option('each', "I don't know. Use each spot's own local time")] : []), ...extra);
  select.value = [...select.options].some((o) => o.value === before) ? before : '';
}

let checking = 0;
async function check() {
  const mine = ++checking, [time, place] = hints();
  for (const e of document.querySelectorAll('.error')) e.textContent = '';
  allow('flyovers', false); allow('result', false);
  $('#to-flyovers').disabled = true;
  state.request = state.result = null;
  $('#sum-hints').textContent = $('#sum-result').textContent = '';
  // Until the basics are filled in there is nothing to complain about.
  const blank = !time.date || (time.mode !== 'day' && !time.time) || (place.mode === 'near' && !state.place) || (place.mode === 'state' && !state.states.length);
  if (blank) { sizes(null); return refreshLocate(); }
  let answer;
  try {
    answer = await call('check_hints', time, place);
  } catch (e) {
    if (mine !== checking) return;
    sizes(null); refreshLocate();
    const slot = e.field && [...document.querySelectorAll('.error')].find((p) => p.dataset.error.split(' ').includes(e.field));
    if (slot) { slot.textContent = e.message; if (e.field === 'zone') $('#zone-row').hidden = false; } else complain(e);
    return;
  }
  if (mine !== checking) return;
  const { request } = answer, several = request.several_zones;
  $('#zone-row').hidden = !(several || time.zone);
  if (!$('#zone-row').hidden) {
    offerZones(time.zone === 'UTC' && request.zone_choices ? [...new Set([...request.zone_choices, 'UTC'])] : request.zone_choices);
    if (time.zone && $('#zone').value !== time.zone) return check(); // the place changed, so that zone no longer applies
    $('#zone-why').textContent = several ? 'This area spans more than one time zone. Which one is your time in?' : 'Which time zone is your time in?';
    if (!request.zone_choices) $('#zone-why').textContent = 'Without a place, the time needs a zone.';
  }
  showArea(request.area);
  if (request.needs_zone) { sizes(null); return refreshLocate(); }
  state.request = request;
  sizes(answer);
  allow('flyovers');
  $('#to-flyovers').disabled = false;
  $('#sum-hints').textContent = `${describeTime(time)} · ${describePlace(place, request)}`;
  refreshLocate();
}

function describeTime(t) {
  const day = new Date(`${t.date}T12:00`).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
  const zone = t.zone === 'UTC' ? ' UTC' : '';
  if (t.mode === 'day') return `${day}${zone}`;
  const at = new Date(`2000-01-01T${t.time}`).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
  if (t.mode === 'exact') return `${day}, ${at}${zone}`;
  if (t.mode === 'upload') return `${day}, up to ${t.oldest_hours} h before ${at}${zone}`;
  return `${day}, ${at}${zone} ± ${t.half_width_min < 60 ? `${t.half_width_min} min` : `${t.half_width_min / 60} h`}`;
}
const describePlace = (p, request) => (p.mode === 'near' ? `${p.radius_km} km around ${p.label}` : request.area.label);

let shownArea = null;
async function showArea(area = state.request?.area) {
  if ($('#hints').hidden) return;
  const view = await map('area-map');
  if (area === undefined) return;
  if (JSON.stringify(area) === shownArea) return;
  shownArea = JSON.stringify(area);
  view.setArea(area);
}

function sizes(answer) {
  const put = (id, value, missing = '–') => {
    const e = $(`#size-${id}`);
    e.textContent = value ?? missing;
    e.classList.toggle('unknown', value == null && missing !== '–');
  };
  state.estimate = answer?.estimate ?? null;
  $('#data-problem').textContent = state.estimate?.problem ?? '';
  if (!answer) { for (const id of ['area', 'hours', 'aircraft', 'run', 'data']) put(id); $('#saving').textContent = ''; return; }
  const { request, estimate, saving } = answer, minutes = request.hours * 60;
  put('area', request.area.area_km2 && `${number(request.area.area_km2)} km²`, 'Everywhere covered');
  put('hours', minutes < 60 ? `${rough(minutes)} min` : `${rough(request.hours)} h`);
  const pending = !state.hasEngine ? 'Known once the search is built' : estimate?.problem ? '–' : 'Known once flights are downloaded';
  put('aircraft', estimate?.n_aircraft != null ? `${number(estimate.n_aircraft)}${estimate.simulated ? ' simulated' : ''}` : null, pending);
  const run = estimate?.run_seconds;
  put('run', state.recording?.sample ? 'Already searched' : run != null ? (run < 90 ? `about ${Math.ceil(run)} s` : `about ${Math.ceil(run / 60)} min`) : null, pending);
  put('data', state.recording?.sample ? 'Included' : !estimate || estimate.problem ? null : download(estimate) ?? 'On this computer');
  const tip = saving && saving.factor >= 3 && (saving.detail === 'time'
    ? `Knowing the exact start time would shrink this search the most, about ${number(saving.factor)} times.`
    : `Knowing the place to within 50 km would shrink this search the most, about ${number(saving.factor)} times.`);
  const loose = !state.recording?.sample && answer.tested === false && 'With these hints, Flyover can only show possible places. To confirm one, it needs a start time known to 5 minutes and an area of 50 km or less.';
  $('#saving').textContent = [...request.warnings, loose || tip].filter(Boolean).join(' ');
}

/** What still has to be fetched, or null when the days are already here. */
function download(estimate) {
  if (!estimate?.download_days?.length) return null;
  return estimate.download_bytes == null ? 'Needs the internet' : `${(estimate.download_bytes / 1e9).toFixed(1)} GB to download`;
}

for (const e of document.querySelectorAll('#time-mode input, #place-mode input')) e.addEventListener('change', () => { showFields(); check(); });
for (const id of ['date', 'time', 'width', 'oldest', 'radius', 'alaska', 'hawaii', 'zone']) $(`#${id}`).addEventListener('change', check);
$('#hint-form').addEventListener('submit', (e) => e.preventDefault());
$('#to-flyovers').addEventListener('click', () => go('flyovers'));

// Place search
let found = [], marked = -1, typing;
function listPlaces(places) {
  found = places; marked = places.length ? 0 : -1;
  $('#place-list').replaceChildren(...places.map((p, i) => h('li', { role: 'option', id: `place-${i}`, 'aria-selected': String(i === 0), onpointerdown: (e) => { e.preventDefault(); takePlace(p); } }, p.label)));
  $('#place-list').hidden = !places.length;
  $('#place').setAttribute('aria-expanded', String(!!places.length));
  mark(marked);
}
function mark(i) {
  marked = i;
  [...$('#place-list').children].forEach((li, k) => li.setAttribute('aria-selected', String(k === i)));
  if (i >= 0) $('#place').setAttribute('aria-activedescendant', `place-${i}`); else $('#place').removeAttribute('aria-activedescendant');
}
function takePlace(p) {
  clearTimeout(typing);
  state.place = { label: p.label, lat: p.lat, lon: p.lon };
  $('#place').value = p.label;
  listPlaces([]);
  check();
}
$('#place').addEventListener('input', (e) => {
  const had = state.place;
  state.place = null;
  if (had) check();
  clearTimeout(typing);
  const query = e.target.value;
  typing = setTimeout(async () => {
    const { places } = await call('search_places', query);
    if ($('#place').value !== query) return;
    listPlaces(places);
    $('[data-error~=place]').textContent = query.trim().length > 2 && !places.length ? 'No match. Try a bigger town nearby, or type latitude, longitude.' : '';
  }, 120);
});
$('#place').addEventListener('keydown', (e) => {
  if (!found.length) return;
  if (e.key === 'ArrowDown') mark((marked + 1) % found.length);
  else if (e.key === 'ArrowUp') mark((marked - 1 + found.length) % found.length);
  else if (e.key === 'Enter') takePlace(found[marked]);
  else if (e.key === 'Escape') listPlaces([]);
  else return;
  e.preventDefault();
});
$('#place').addEventListener('blur', () => { if (found.length && !state.place) takePlace(found[marked]); });

$('#state').addEventListener('change', (e) => {
  if (e.target.value && !state.states.includes(e.target.value)) state.states.push(e.target.value);
  e.target.value = '';
  listStates(); check();
});
function listStates() {
  $('#chosen-states').replaceChildren(...state.states.map((c) => h('li', {}, state.stateNames[c],
    h('button', { type: 'button', className: 'plain', 'aria-label': `Remove ${state.stateNames[c]}`, onclick: () => { state.states = state.states.filter((x) => x !== c); listStates(); check(); } }, '×'))));
}

// ---------------------------------------------------------------- 3. flyovers

const HOW = {
  propeller: 'Drag around a line that slopes down from left to right. That fall in pitch is a plane passing.',
  jet: 'Drag around a line that slopes down, or across a whole U: bands that sink, turn and climb again as a jet passes.',
};
const gram = new Spectrogram($('#gram'), $('#overview'), {
  load: (t0, t1, columns, band) => call('spectrogram', t0, t1, columns, band),
  band: (band) => { pick('band', band); $('#how').textContent = HOW[band]; $('#fmax').value = '0'; $('#fmax-row').hidden = band === 'jet'; },
  sharper: () => !state.recording?.sample,
  changed: attempt(async (box) => { stale(); listBoxes(); await trace(box); }),
  selected: () => listBoxes(),
  removed: () => { stale(); listBoxes(); },
  cut: (t) => { gram.cuts = [...gram.cuts, t].sort((a, b) => a - b); cutMode(false); stale(); listCuts(); },
  readout: (text) => { $('#readout').textContent = text; },
});

/** The result on screen no longer matches what is boxed. Samples are fixed, so theirs stays. */
function stale() {
  if (state.recording?.sample) return;
  state.result = null; allow('result', false); $('#sum-result').textContent = '';
}

async function trace(box) {
  const at = JSON.stringify(box);
  delete gram.traces[box.id];
  const answer = await call('trace', box);
  if (JSON.stringify(box) !== at || !gram.boxes.includes(box)) return; // moved meanwhile
  gram.traces[box.id] = answer.trace;
  gram.draw(); listBoxes();
}

/** Why a box can't be searched with, '' if it can, or null while that is being checked. */
function trouble(box) {
  const t = gram.traces[box.id];
  if (!t) return null;
  if (!t.ok) return t.error;
  const from = t.points[0][0], to = t.points.at(-1)[0];
  return $('#unedited').value !== 'yes' && gram.cuts.some((c) => from < c && c < to) ? "Can't be used: there is a cut inside this box. Box one side of it, or remove the cut if it is not real." : '';
}
const usable = () => gram.boxes.filter((b) => trouble(b) === '');

/** Select a box from the table, and show the band it is in. */
const choose = attempt(async (box) => { gram.select(box.id); await gram.setBand(box.kind); });

let redrawing = false;
function listBoxes() {
  const names = [...new Set(gram.boxes.map((b) => b.flyover))].sort();
  $('#sum-flyovers').textContent = names.length ? `${names.length} boxed` : '';
  refreshLocate();
  if (!gram.boxes.length) {
    return $('#boxes').replaceChildren(h('p', { className: 'empty' }, 'No boxes yet. It takes at least two planes to name a place, and more are better.'));
  }
  // A trace can finish while someone is typing, so a half-typed number survives the redraw.
  const active = document.activeElement?.dataset?.cell, typed = document.activeElement?.value;
  const free = LETTERS.find((c) => !names.includes(c));
  const cell = (box, key, label, digits) => h('input', {
    type: 'number', value: box[key].toFixed(digits), step: digits ? 0.1 : 1, 'aria-label': label, 'data-cell': box.id + key,
    onfocus: () => { if (gram.selected !== box.id) choose(box); },
    onkeydown: (e) => { if (e.key === 'Enter') e.target.blur(); },
    onblur: (e) => {
      const value = e.target.valueAsNumber;
      if (redrawing || !Number.isFinite(value) || value.toFixed(digits) === box[key].toFixed(digits)) return;
      box[key] = value; gram.tidy(box); gram.draw(); gram.hooks.changed(box);
    },
  });
  const rows = [...gram.boxes].sort((a, b) => a.t_start_s - b.t_start_s).map((box) => {
    const bad = trouble(box);
    return h('tr', { className: box.id === gram.selected ? 'selected' : '', onclick: (e) => { if (!e.target.closest('input, select, button')) choose(box); } },
      h('td', {}, h('select', { 'aria-label': 'Plane', onchange: (e) => { box.flyover = e.target.value; gram.hooks.changed(box); } },
        [...names, free].filter(Boolean).map((n) => h('option', { value: n, selected: n === box.flyover }, n)))),
      h('td', {}, cell(box, 't_start_s', 'Start, seconds', 1), ' to ', cell(box, 't_end_s', 'End, seconds', 1)),
      h('td', {}, cell(box, 'f_low_hz', 'Lowest pitch, Hz', 0), ' to ', cell(box, 'f_high_hz', 'Highest pitch, Hz', 0)),
      h('td', { className: bad ? 'bad' : '' }, bad ?? 'Tracing…', bad === '' && (gram.traces[box.id].warnings?.[0] ?? 'Curve found')),
      h('td', {}, h('button', { type: 'button', className: 'plain', onclick: () => gram.remove(box.id) }, 'Remove')));
  });
  redrawing = true;
  $('#boxes').replaceChildren(h('table', {},
    h('thead', {}, h('tr', {}, ...['Plane', 'Seconds', 'Pitch, Hz', 'Curve', ''].map((t) => h('th', { scope: 'col' }, t)))), h('tbody', {}, rows)));
  redrawing = false;
  const again = active && $(`[data-cell="${active}"]`);
  if (again) { again.value = typed; again.focus(); }
}

let cutCheck = null; // settles when the current file has been checked for cuts
async function lookForCuts(recording) {
  $('#cut-check').textContent = 'Checking the recording for cuts. You can box planes meanwhile.';
  try {
    const { cuts, maybe = [] } = await call('cuts');
    if (state.recording !== recording) return;
    gram.cuts = [...new Set([...gram.cuts, ...cuts])].sort((a, b) => a - b);
    listCuts(); listBoxes();
    $('#cut-check').textContent = maybe.length ? `The background changes suddenly at ${maybe.slice(0, 4).map(clock).join(', ')}${maybe.length > 4 ? ` and ${maybe.length - 4} more moments` : ''}. That is often just wind. If the video was edited there, mark a cut.` : '';
  } catch (e) { if (state.recording === recording) $('#cut-check').textContent = ''; throw e; }
}

/** Finds are often wrong, so the person chooses which to add and none is searched on its own. */
async function suggestPlanes(recording) {
  $('#finds').textContent = 'Listening for planes…';
  let finds = [];
  try { ({ finds } = await call('suggest')); } catch { /* boxing by hand still works */ }
  if (state.recording === recording) listFinds(finds);
}
function listFinds(finds, handled = false) {
  if (!finds || (handled && !finds.length)) return $('#finds').replaceChildren();
  if (!finds.length && state.recording.duration_s < 12) return $('#finds').replaceChildren(`This recording is ${Math.round(state.recording.duration_s)} seconds long, which is too short to measure a passing plane. Use one that keeps going while the plane comes and goes.`);
  if (!finds.length) return $('#finds').replaceChildren(h('b', {}, 'No plane tone that can be measured was found. '), 'Planes may still have passed: high or distant ones, and many jets, leave no tone that stands out. Flyover needs a tone that falls as a plane passes, or the ripple of its echo. If you see a line that slopes down, box it.');
  const rest = (f) => listFinds(finds.filter((x) => x !== f), true);
  const likely = finds.filter((f) => f.confidence === 'likely');
  const add = (some, text, className = '') => some.length > 1 && h('button', { type: 'button', className, onclick: () => { listFinds(finds.filter((f) => !some.includes(f)), true); for (const f of some) gram.accept(f.box, f.kind ?? 'propeller', f.confidence); } }, text);
  const all = add(finds, `Add all ${finds.length}`, 'primary'), sure = likely.length < finds.length && add(likely, `Add only the ${likely.length} likely ones`);
  $('#finds').replaceChildren(h('p', {}, 'Add them all for the best search. About half may be wrong, but the search trusts the doubtful ones less, and one of them can settle the place. Leave out any you know is not a plane.'),
    ...(all ? [h('div', { className: 'add' }, all, sure)] : []), h('ul', { className: 'chips' }, finds.map((f) => {
    const { box, kind = 'propeller' } = f, middle = (box.t_start_s + box.t_end_s) / 2, half = Math.max(30, box.t_end_s - box.t_start_s);
    return h('li', {}, `${f.confidence === 'likely' ? 'Likely' : 'Possible'}${kind === 'jet' ? ', probably a jet,' : ''} at ${clock(f.time_s)}`,
      h('button', { type: 'button', className: 'plain', onclick: attempt(async () => { await gram.setBand(kind); gram.show(middle - half, middle + half); }) }, 'Look'),
      h('button', { type: 'button', className: 'plain', onclick: attempt(async () => { rest(f); gram.accept(box, kind, f.confidence); await gram.setBand(kind); gram.show(middle - half, middle + half); }) }, 'Add'),
      h('button', { type: 'button', className: 'plain', 'aria-label': `Dismiss the find at ${clock(f.time_s)}`, onclick: () => rest(f) }, '×'));
  })));
}

function listCuts() {
  $('#cuts').replaceChildren(...gram.cuts.map((t) => h('li', {}, `Cut at ${clock(t)}`,
    h('button', { type: 'button', className: 'plain', 'aria-label': `Remove cut at ${clock(t)}`, onclick: () => { gram.cuts = gram.cuts.filter((c) => c !== t); stale(); listCuts(); } }, '×'))));
  gram.draw(); listBoxes();
}
function cutMode(on) { gram.cutMode = on; $('#add-cut').setAttribute('aria-pressed', String(on)); $('#gram').style.cursor = on ? 'col-resize' : 'crosshair'; }
$('#add-cut').addEventListener('click', () => cutMode(!gram.cutMode));
$('#unedited').addEventListener('change', () => { stale(); listBoxes(); });
$('#zoom-in').addEventListener('click', () => {
  const box = gram.boxes.find((b) => b.id === gram.selected);
  if (!box) return gram.zoom(0.6);
  const middle = (box.t_start_s + box.t_end_s) / 2, half = (gram.t1 - gram.t0) * 0.3;
  gram.show(middle - half, middle + half);
});
$('#zoom-out').addEventListener('click', () => gram.zoom(1 / 0.6));
$('#zoom-fit').addEventListener('click', () => gram.show(0, gram.duration));
for (const r of document.querySelectorAll('input[name=band]')) r.addEventListener('change', attempt(() => gram.setBand(r.value)));
$('#fmax').addEventListener('change', (e) => gram.setTop(Number(e.target.value)));

function refreshLocate() {
  const sample = state.recording?.sample, good = usable().length;
  const fetching = !sample && download(state.estimate);
  const why = sample ? 'This sample was searched in advance with its original boxes, so moving them does not change the result.'
    : !state.hasEngine ? 'The search is still being built, so this recording cannot be located yet.'
      : !state.request ? 'Finish the time and place first.' : state.estimate?.problem ? state.estimate.problem
        : !gram.boxes.length ? 'Box at least one flyover first.'
          : !good ? (gram.boxes.some((b) => trouble(b) === null) ? 'Checking whether the box can be measured.' : 'None of these boxes can be used, so there is nothing to search with. The table says why.')
            : fetching ? `Flights for ${state.estimate.download_days.join(' and ')} come first${state.estimate.download_bytes ? `, a ${(state.estimate.download_bytes / 1e9).toFixed(1)} GB download` : ''}. Up to 0.3 GB per day is kept, so the next search of that day starts at once.` : '';
  $('#locate').disabled = !(state.request && (sample || (state.hasEngine && good && !state.estimate?.problem)));
  $('#locate').textContent = sample ? 'Show the result' : fetching ? 'Get flights and find the spot' : 'Find the spot';
  $('#locate-why').textContent = why;
}

/** ": 12% of 4.0 GB, about 6 min left" */
function pace(share, from, since, size) {
  const seconds = (Date.now() - since) / 1000, gone = share - from;
  const left = seconds > 5 && gone > 0 ? ((1 - share) * seconds) / gone : null;
  const one = state.estimate?.download_days?.length === 1 && size;
  return `: ${Math.floor(share * 100)}%${one ? ` of ${(size / 1e9).toFixed(1)} GB` : ''}${left == null ? '' : left < 90 ? `, about ${Math.ceil(left / 5) * 5} s left` : `, about ${Math.ceil(left / 60)} min left`}`;
}

const pause = (ms) => new Promise((r) => setTimeout(r, ms));
const locate = attempt(async () => {
  const [time, place] = hints();
  const boxes = usable().map((b) => ({ ...b, points: gram.traces[b.id].points }));
  const unedited = { yes: true, no: false }[$('#unedited').value] ?? null;
  const size = state.estimate?.download_bytes, recording = state.recording;
  if (cutCheck && !unedited) { // the search must know the cuts, unless the person says there are none
    $('#stage').textContent = 'Finishing the check for cuts'; $('#busy progress').removeAttribute('value'); $('#busy').hidden = false;
    let stop;
    const cancelled = new Promise((resolve) => { stop = () => resolve(true); $('#cancel').addEventListener('click', stop); });
    const quit = await Promise.race([cutCheck.catch(() => false), cancelled]);
    $('#cancel').removeEventListener('click', stop); $('#busy').hidden = true;
    if (quit || state.recording !== recording) return;
  }
  let job = await call('locate', time, place, boxes, gram.cuts, unedited), since = Date.now(), stage = null, from = 0;
  $('#busy').hidden = job.state !== 'running';
  try {
    while (job.state === 'running') {
      $('#busy progress').value = job.progress;
      if (job.stage !== stage) { stage = job.stage; since = Date.now(); from = job.progress; }
      $('#stage').textContent = `${stage ?? 'Searching past flights'}${stage?.startsWith('Downloading') ? pace(job.progress, from, since, size) : ''}`;
      await pause(250);
      job = await call('progress');
    }
  } finally { $('#busy').hidden = true; }
  if (job.state === 'failed') throw new Error(job.error);
  if (job.state !== 'done') return;
  state.result = job.result;
  allow('result');
  go('result');
  await showResult(job.result);
});
$('#locate').addEventListener('click', locate);
$('#cancel').addEventListener('click', () => call('cancel'));

// ---------------------------------------------------------------- 4. result

async function showResult(r) {
  // On real recordings the percentages have been wrong, so they show only once chance was clearly beaten.
  const maybe = r.verdict === 'possible';
  const trusted = r.simulated || (r.verdict === 'located' && r.chance?.passed === true);
  const located = trusted && r.verdict === 'located', nothing = r.verdict === 'no_flight_data', first = r.spots[0];
  const area = (level) => { const a = r.regions.find((x) => x.level === level)?.area_km2; return a == null ? 'Not reached' : a < 0.1 ? 'Under 0.1 km²' : `${rough(a)} km²`; };
  const beaten = r.chance?.wrong_date_scores?.filter((x) => x < r.chance.score).length, runs = r.chance?.wrong_date_scores?.length;
  $('#sum-result').textContent = located ? `Near ${first.near.label}` : maybe ? 'Possible, not confirmed' : nothing ? 'No flight data here' : 'Not enough evidence';
  pick('region', '1');
  $('#region-filter').hidden = !trusted;

  const verdict = h('div', { className: 'verdict' },
    h('span', { className: 'tag' }, r.simulated ? 'Simulated' : 'Unproven'),
    h('h2', {}, located ? `Within about ${reach(first.near_m)} of a spot near ${first.near.label}` : nothing ? 'No flight data here' : maybe ? 'Possible, not confirmed' : 'Not enough evidence'),
    h('p', {}, located
      ? `${r.planes} planes match there. Spot 1 is ${first.near.km} km from ${first.near.label}, and the area around it is ${percent(first.probability)} likely${r.spots.length > 1 ? `. ${r.spots.length - 1} other place${r.spots.length > 2 ? 's' : ''} also fit` : ''}.`
      : nothing ? `${r.reason} This says nothing about whether the sound could be matched.`
        : !trusted && r.spots.length ? 'The map shows where the sound could fit, not where it was recorded.'
          : `${r.reason ?? ''} The map shows where the sound could fit, not an answer.`));
  const doubt = !trusted && r.spots.length > 0 && h('div', { className: 'warn', id: 'doubt' }, h('b', {}, maybe ? 'Check before you trust this' : 'Do not trust these places'),
    `${maybe ? '' : 'They only show where the sound could fit. '}${r.reason ?? ''}`);
  const warnings = (r.edge_warnings ?? []).map((w) => h('div', { className: 'warn' }, String(w), /at the edge/.test(w) && h('button', { type: 'button', onclick: () => go('hints') }, 'Change time or place')));
  const quiet = r.silence && h('p', { id: 'silence' }, `Silence counted too. In the ${rough(r.silence.minutes)} minutes that could be judged, a place lost ground for each plane that should have been heard there but was not.`);
  const stats = h('dl', { className: 'stats' },
    h('div', {}, h('dt', {}, '50% region'), h('dd', {}, area(0.5))), h('div', {}, h('dt', {}, '90% region'), h('dd', {}, area(0.9))));
  const sections = [verdict, doubt, quiet, ...warnings, !nothing && trusted && h('section', {}, stats,
    r.spread >= 0.05 && h('p', {}, `There is a ${percent(r.spread)} chance it is somewhere else in the area entirely.`),
    h('p', {}, r.simulated ? 'These figures come from a simulation and say nothing about accuracy on real recordings.' : 'Treat the spot as a lead to check, not an answer.'))].filter(Boolean);

  if (r.spots.length) {
    const most = Math.max(...r.spots.map((x) => x.probability));
    sections.push(h('section', {}, h('h3', {}, trusted ? 'Likely spots' : 'Places that could fit'), h('ol', { className: 'spots' }, r.spots.map((spot, i) => {
      const bar = h('span', { className: 'bar' });
      bar.style.width = `${(spot.probability / most) * 100}%`;
      return h('li', {}, h('button', { type: 'button', onclick: async () => (await map('result-map')).go(spot) },
        h('b', {}, String(i + 1)), h('span', {}, `${spot.near.km} km from ${spot.near.label}${spot.near_m ? `, within ${reach(spot.near_m)}` : ''}`), trusted && h('span', {}, percent(spot.probability)), trusted && bar), coordinates(spot));
    })), r.true_spot && h('p', {}, `The diamond on the map is where the simulated listener really was, ${distance(first, r.true_spot)} from spot 1.`)));
  }
  if (runs) {
    sections.push(h('section', { className: 'chance' }, h('h3', {}, 'Could this be chance?'),
      h('p', {}, `The search was repeated ${runs} times with the same sounds at shuffled times, when no real match is possible. This match scored higher than ${beaten} of them.`), chancePlot(r.chance)));
  }
  if (r.evidence?.length) {
    sections.push(h('section', {}, h('h3', {}, trusted ? 'Matched aircraft' : 'Aircraft that could fit'),
      h('p', {}, `What was heard, next to what the ${trusted ? 'matched ' : ''}plane would sound like from spot 1.`), r.evidence.map(planeCard)));
  }
  $('#findings').replaceChildren(...sections);
  $('#findings').scrollTop = 0;
  $('#findings').focus();
  const view = await map('result-map');
  view.setArea(state.request.area, false);
  await view.setResult(r, (i) => view.go(r.spots[i]));
}

/** Latitude and longitude, to about 10 m, in the form that map apps take. */
function coordinates({ lat, lon }) {
  const text = `${lat.toFixed(4)}, ${lon.toFixed(4)}`;
  const copy = h('button', { type: 'button', className: 'plain', 'aria-label': `Copy ${text}`, onclick: async () => {
    copy.textContent = (await toClipboard(text)) ? 'Copied' : 'Select it to copy';
    setTimeout(() => { copy.textContent = 'Copy'; }, 2000);
  } }, 'Copy');
  return h('div', { className: 'coordinates' }, h('span', {}, 'Lat, long'), h('code', {}, text), copy);
}

/** The Mac's web view can refuse the clipboard API, and then the older way still works. */
async function toClipboard(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch { /* try the older way */ }
  const field = h('textarea', { value: text, className: 'offscreen' }), back = document.activeElement;
  document.body.append(field);
  field.select();
  const done = document.execCommand('copy');
  field.remove();
  back?.focus();
  return done;
}

/** A radius, rounded up so that it never claims too much. */
const reach = (m) => (m < 1000 ? `${Math.ceil(m / 100) * 100} m` : `${number(Math.ceil(m / 100) / 10, 1)} km`);

function distance(a, b) {
  const y = (a.lat - b.lat) * 111.195, x = (a.lon - b.lon) * 111.195 * Math.cos((a.lat * Math.PI) / 180), km = Math.hypot(x, y);
  return km < 1 ? `${Math.round(km * 100) * 10} m` : `${km.toFixed(1)} km`;
}

/** Every wrong-date score as a dot, with this recording's score marked on the same scale. */
function chancePlot({ score, wrong_date_scores: wrong }) {
  const all = [...wrong, score], lo = Math.min(...all), hi = Math.max(...all), W = 320, x = (v) => 6 + ((v - lo) / (hi - lo || 1)) * (W - 12);
  const heights = new Map();
  const dots = wrong.map((v) => {
    const k = Math.round(x(v) / 6), n = heights.get(k) ?? 0;
    heights.set(k, n + 1);
    return s('circle', { cx: k * 6, cy: 58 - n * 6, r: 2.5, fill: 'var(--muted)' });
  });
  const X = x(score), end = X > W / 2;
  const top = Math.min(14, 50 - Math.max(...heights.values()) * 6);
  return s('svg', { viewBox: `0 ${top - 14} ${W} ${94 - top}`, role: 'img', 'aria-label': `This match scored ${score}; the chance runs reached at most ${Math.max(...wrong)}.` },
    dots, s('line', { x1: 0, x2: W, y1: 62, y2: 62, stroke: 'var(--line)' }),
    s('line', { x1: X, x2: X, y1: top, y2: 62, stroke: 'var(--found)', 'stroke-width': 2 }),
    s('text', { x: X + (end ? -6 : 6), y: top + 4, 'text-anchor': end ? 'end' : 'start' }, 'This match'),
    s('text', { x: 0, y: 76 }, 'Worse fit'), s('text', { x: W, y: 76, 'text-anchor': 'end' }, 'Better fit'));
}

function planeCard(e) {
  const m = e.measured ?? {}, p = e.predicted;
  const row = (label, key, show) => h('tr', {}, h('th', { scope: 'row' }, label), h('td', {}, m[key] == null ? '–' : show(m[key])), p && h('td', {}, show(p[key])));
  const title = e.matched ? `${e.flyover_id}: ${e.callsign ?? `aircraft ${e.icao}`}` : `${e.flyover_id}: no aircraft in the flight data fits`;
  return h('div', { className: 'plane' },
    h('div', {}, h('b', {}, title), e.matched && h('div', {}, h('small', {}, [e.type, e.altitude_m != null && `${number(e.altitude_m)} m up`].filter(Boolean).join(', ')))),
    e.measured_curve && curvePlot(e.measured_curve, e.predicted_curve),
    e.measured_curve && h('div', { className: 'key' }, h('span', {}, h('i', { className: 'dot' }), 'Heard'), e.predicted_curve && h('span', {}, h('i', { className: 'line' }), 'Expected')),
    h('table', {}, h('thead', {}, h('tr', {}, h('th', {}, ''), h('td', {}, h('small', {}, 'Heard')), p && h('td', {}, h('small', {}, 'Flight data')))),
      h('tbody', {}, row('Speed', 'speed_ms', (v) => `${number(v * 3.6)} km/h`), row('Closest distance', 'distance_m', (v) => `${number(v)} m`), e.echo && row('Distance ÷ speed', 'tau_s', (v) => `${rough(v)} s`), row('Closest at', 'closest_time_s', clock))),
    e.fit_error_hz != null && h('small', {}, `Typical gap between the two curves: ${e.fit_error_hz} Hz`));
}

function curvePlot(measured, predicted) {
  const all = [...measured, ...(predicted ?? [])], W = 320, H = 92, L = 34;
  const [t0, t1] = [Math.min(...all.map((q) => q[0])), Math.max(...all.map((q) => q[0]))], [f0, f1] = [Math.min(...all.map((q) => q[1])), Math.max(...all.map((q) => q[1]))];
  const x = (t) => L + ((t - t0) / (t1 - t0 || 1)) * (W - L - 4), y = (f) => 6 + ((f1 - f) / (f1 - f0 || 1)) * (H - 12);
  const label = (f, at) => s('text', { x: L - 6, y: at, 'text-anchor': 'end' }, Math.round(f));
  const tip = s('title', {}, '');
  const svg = s('svg', { viewBox: `0 0 ${W} ${H + 16}`, role: 'img', 'aria-label': `Pitch falling from ${Math.round(f1)} to ${Math.round(f0)} hertz` },
    s('line', { x1: L, x2: W, y1: H, y2: H, stroke: 'var(--line)' }), label(f1, 11), label(f0, H - 2), s('text', { x: L - 6, y: H / 2 + 4, 'text-anchor': 'end' }, 'Hz'),
    measured.map(([t, f]) => s('circle', { cx: x(t).toFixed(1), cy: y(f).toFixed(1), r: 2.8, fill: 'var(--measured)' })),
    predicted ? s('polyline', { points: predicted.map(([t, f]) => `${x(t).toFixed(1)},${y(f).toFixed(1)}`).join(' '), fill: 'none', stroke: 'var(--found)', 'stroke-width': 1.75, 'stroke-linejoin': 'round' }) : [],
    s('text', { x: L, y: H + 13 }, clock(t0)), s('text', { x: W, y: H + 13, 'text-anchor': 'end' }, clock(t1)), tip);
  svg.addEventListener('pointermove', (e) => {
    const r = svg.getBoundingClientRect(), t = t0 + (((e.clientX - r.left) / r.width) * W - L) / (W - L - 4) * (t1 - t0);
    const near = (c) => c.reduce((a, b) => (Math.abs(b[0] - t) < Math.abs(a[0] - t) ? b : a));
    tip.textContent = `${clock(near(measured)[0])}: heard ${near(measured)[1].toFixed(1)} Hz${predicted ? `, expected ${near(predicted)[1].toFixed(1)} Hz` : ''}`;
  });
  return svg;
}

for (const e of document.querySelectorAll('input[name=region]')) e.addEventListener('change', async () => (await map('result-map')).filter(Number(e.value)));

// ---------------------------------------------------------------- start

const started = call('start').then((info) => {
  state.hasEngine = info.has_engine;
  $('#version').textContent = `Version ${info.version}`;
  state.stateNames = Object.fromEntries(info.states.map((x) => [x.code, x.name]));
  $('#state').append(...info.states.map((x) => h('option', { value: x.code }, x.name)));
  $('#samples').replaceChildren(...info.samples.map((x) => h('li', {}, h('button', { type: 'button', onclick: () => openSample(x.id) }, x.title))));
  return info;
}).catch(complain);

/** Used by the packaged app's self-test: walk a sample to its result and report what is on screen. */
window.flyoverSmoke = async (path) => {
  const at = (step) => { window.flyoverSmokeStep = step; }; // says where a walk that never ends got stuck
  try {
    at('start');
    const info = await started;
    at('sample');
    await openSample(info.samples[0].id);
    at('search');
    await locate();
    const view = maps['result-map'];
    at('map');
    await view.ready;
    at('map tiles');
    await new Promise((resolve) => { if (view.map.loaded()) resolve(); else { view.map.once('idle', resolve); setTimeout(resolve, 15000); } });
    at('map picture');
    const drawn = await view.inspect(), pins = document.querySelectorAll('.pin').length;
    const report = {
      ok: !$('#result').hidden && $('#notice').hidden && pins > 0 && !!gram.whole && drawn.colors > 2, // an answer known to 100 m is one dark square on a plain map
      heading: $('#findings h2')?.textContent, pins, streetMap: view.street, map: drawn,
    };
    if (path) { // then open a real file, which needs the audio tools
      at('file');
      gram.whole = null;
      $('#permission').checked = true;
      await window.flyoverDrop(path);
      report.file = { seconds: gram.whole?.duration_s, notice: $('#notice').hidden ? null : $('#notice span').textContent };
      report.ok &&= !!gram.whole;
      // Many planes measured at once, as "Add all" does. This once ended the app, and only on a Mac.
      at('measuring');
      const { duration_s: end } = gram.whole, box = (i) => ({ id: `smoke${i}`, kind: 'jet', t_start_s: 5 + i / 2, t_end_s: Math.min(end, 50 + i / 2), f_low_hz: 950, f_high_hz: 2000 });
      report.file.measured = (await Promise.all(Array.from({ length: 11 }, (_, i) => call('trace', box(i))))).filter((x) => x.trace).length;
      report.ok &&= report.file.measured === 11;
    }
    return report;
  } catch (e) { return { ok: false, error: String(e) }; }
};

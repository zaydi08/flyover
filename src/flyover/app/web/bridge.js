// Calls into Python: through pywebview in the app, or over HTTP on this computer in --dev mode.
const inApp = new Promise((resolve) => {
  // The api object exists, empty, before its methods do.
  if (window.pywebview?.api?.start) return resolve(true);
  window.addEventListener('pywebviewready', () => resolve(true), { once: true });
  // A plain browser never fires that event, but the dev server answers this call.
  fetch('api/start', { method: 'POST', headers: { 'X-Flyover': '1' }, body: '[]' })
    .then((r) => { if (r.ok) resolve(false); })
    .catch(() => {});
});

/** Resolves to the answer, or throws an Error with `field` set when an input is at fault. */
export async function call(name, ...args) {
  let answer;
  if (await inApp) {
    answer = await window.pywebview.api[name](...args);
  } else {
    const r = await fetch(`api/${name}`, { method: 'POST', headers: { 'X-Flyover': '1' }, body: JSON.stringify(args) });
    answer = await r.json();
  }
  if (!answer.ok) throw Object.assign(new Error(answer.error), { field: answer.field });
  return answer;
}

/** Build an element. Text always goes in as text, never as HTML. */
export function h(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k in e && k !== 'list') e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...children.flat().filter((c) => c != null && c !== false));
  return e;
}
const SVG = 'http://www.w3.org/2000/svg';
export function s(tag, props = {}, ...children) {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(props)) e.setAttribute(k, v);
  e.append(...children.flat());
  return e;
}
export const $ = (selector) => document.querySelector(selector);
export function clock(seconds) {
  const t = Math.max(0, Math.round(seconds));
  const two = (n) => String(n).padStart(2, '0');
  const hours = Math.floor(t / 3600), minutes = Math.floor(t / 60) % 60;
  return hours ? `${hours}:${two(minutes)}:${two(t % 60)}` : `${minutes}:${two(t % 60)}`;
}

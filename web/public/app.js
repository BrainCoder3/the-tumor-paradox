import { loadLab } from './engine/index.js';
import { importSlice, annotateSlice, releaseSlice } from './import.js';
import { MODEL_IDS, summarizeChange } from './comparison.js';
import { renderStudy, testOverview } from './study.js';
import { centralRegion } from './engine/localizer.js';
import { copy, formatError } from './lab-copy.js';
import { caseName, labMarkup } from './lab-view.js';
import { renderPredictions } from './predictions-view.js';
import { createViewer, dragBounds } from './viewer.js';

const $ = (selector, base = document) => base.querySelector(selector);
const view = $('#view');
const params = new URLSearchParams(location.search);
const reportCase = 'case-06';
let lang = params.get('lang') === 'fr' ? 'fr' : 'en';
let t = copy[lang];
let lab;
let selected = reportCase;
let local = null;
let bounds = null;
let automatic = null;
let cropSource = null;
let locating = false;
let mode = 'whole';
let heatModel = 'baseline';
let showOutline = true;
let masked = false;
let drawing = false;
let drag = null;
let pending = false;
let importing = 0;
let uploadSource = 'upload';
let uploadFeedback = null;
let runVersion = 0;
let outcomes = {};
let failure = null;
let notice = null;
const cached = new WeakMap();
const item = () => local ?? lab?.cases.find(c => c.id === selected);
const hasMask = current => Boolean(current?.fullMask && current.roiMask && current.roi);
function page() {
  const route = location.hash.slice(1);
  return route === 'results' || route === 'method' ? route : 'lab';
}

function updateLocale(route) {
  t = copy[lang];
  document.documentElement.lang = lang;
  $('#brand-note').textContent = t.brand;
  $('#report-link').textContent = t.report;
  $('#footer-note').textContent = t.scope;
  $('#footer-code').textContent = t.code + ' ↗';
  $('#footer-data').textContent = t.dataset + ' ↗';
  const languageButton = $('#language');
  languageButton.textContent = lang === 'en' ? 'FR' : 'EN';
  languageButton.lang = lang === 'en' ? 'fr' : 'en';
  languageButton.setAttribute('aria-label', lang === 'en' ? 'Afficher en français' : 'Switch to English');
  document.querySelectorAll('[data-route]').forEach((link, i) => {
    link.textContent = t.nav[i];
    if (link.dataset.route === route) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
}

function render() {
  const route = page();
  updateLocale(route);
  if (!lab) {
    view.innerHTML = `<p class="loading" role="status">${failure ? t.failure : t.init}</p>${failure ?
      `<button class="button" id="retry" type="button">${t.retry}</button>` : ''}`;
    $('#retry')?.addEventListener('click', start);
    return;
  }
  if (route !== 'lab') {
    renderStudy(view, route, lang, lab);
    return;
  }
  view.innerHTML = labMarkup(t, lab.cases, bounds) + testOverview(lab, lang);
  bindLabControls();
  refresh();
}

function setPressed(selector, activeKey, name) {
  view.querySelectorAll(selector).forEach(button =>
    button.setAttribute('aria-pressed', String(button.dataset[name] === activeKey)));
}

function refreshUploadFeedback() {
  if (page() !== 'lab' || !$('#upload-error')) return;
  $('#private-note').hidden = !local;
  for (const source of ['upload', 'new-upload']) {
    const feedback = uploadFeedback?.source === source ? uploadFeedback : null;
    const alert = $(`#${source}-error`);
    $(`#${source}-check`).hidden = !feedback || Boolean(feedback.error);
    alert.hidden = !feedback?.error;
    $('.upload-reason', alert).textContent = feedback?.error ? formatError(feedback.error, lang) : '';
  }
}

function refresh() {
  if (page() !== 'lab' || !$('#mri')) return;
  const current = item();
  const annotated = hasMask(current);
  $('#example').value = local ? '' : selected;
  setPressed('[data-example]', local ? '' : selected, 'example');
  setPressed('[data-view]', mode, 'view');
  setPressed('[data-occlusion]', masked ? 'hidden' : 'visible', 'occlusion');
  $('#clear-image').hidden = !local;
  refreshUploadFeedback();
  $('#analyze-bar').hidden = !local;
  $('#reanalyze-image').setAttribute('aria-disabled', String(locating || pending));
  $('#analyze-note').textContent = locating ? t.locating : pending ? t.loading : '';
  $('#annotation').hidden = !local || locating;
  $('#preview-region').textContent = mode === 'crop' ? t.openWhole : t.openCrop;
  $('#preview-region').disabled = !annotated;
  $('#remove-region').disabled = !automatic || cropSource !== 'custom';
  $('#draw').textContent = drawing ? t.finish : t.draw;
  $('#draw').setAttribute('aria-pressed', String(drawing));
  $('#draw-tip').textContent = drawing ? t.drawTip : cropSource === 'center' ? t.centerTip : cropSource === 'custom' ? t.customTip : t.editTip;
  $('#frame').classList.toggle('drawing', drawing);
  $('#outline').checked = showOutline;
  $('#outline').disabled = !annotated;
  $('[data-view="crop"]').disabled = !annotated;
  $('[data-view="heat"]').disabled = !Object.values(outcomes).some(r => r.visible);
  $('[data-occlusion="hidden"]').disabled = !annotated;
  $('#viewer-title').textContent = local ? t.local : caseName(selected, t);
  $('#viewer-subtitle').textContent = local ? `${local.width} × ${local.height} px` : t.dataset;
  $('#reference').textContent = current?.label == null ? t.unknown : `${t.reference} · ${t.classes[current.label]}`;
  renderPredictions(view, {
    lang, t, slice: current, outcomes, cropSource, annotated, imported: Boolean(local),
    mode, heatModel, masked, locating, pending, notice,
  });
  drawViewer();
}

const viewer = createViewer(view, source => {
  if (page() === 'lab' && item()?.preview === source) drawViewer();
});

function drawViewer() {
  viewer.draw({
    slice: item(), size: lab.size, mode, masked, showOutline, drawing, drag, t,
    heat: outcomes[heatModel]?.[masked ? 'hidden' : 'visible'],
    heatView: lab.models.find(model => model.id === heatModel)?.view,
    heatLabel: t.models[MODEL_IDS.indexOf(heatModel)],
  });
}

function resetRun() {
  runVersion++;
  outcomes = {};
  notice = null;
  pending = drawing = masked = false;
  drag = null;
  mode = 'whole';
}

function setError(id, error) {
  const node = $(id);
  if (!node) return;
  node.textContent = error ? formatError(error, lang) : '';
  node.hidden = !error;
}

function applyBounds(next, source = 'custom') {
  try {
    local = annotateSlice(local, next);
    bounds = next;
    cropSource = source;
    resetRun();
    setError('#region-error', null);
    if (next) $('#coordinates')?.querySelectorAll('input').forEach((input, i) =>
      input.value = (next[i] * 100).toFixed(1));
    run();
    return true;
  } catch (error) {
    setError('#region-error', error);
    drawing = false;
    drag = null;
    refresh();
    return false;
  }
}

function removeLocal() {
  importing++;
  uploadFeedback = null;
  if (local) {
    viewer.forget(local.preview);
    releaseSlice(local);
  }
  local = bounds = null;
  automatic = cropSource = null;
  locating = false;
  resetRun();
}

async function chooseFile(file) {
  if (!file) return;
  const attempt = ++importing;
  const source = uploadSource;
  uploadFeedback = { source };
  refreshUploadFeedback();
  let imported;
  try {
    imported = await importSlice(file);
  } catch (error) {
    if (attempt === importing) {
      uploadFeedback = { source, error };
      refreshUploadFeedback();
      $(`#${source}-error`)?.focus();
    }
    return;
  }
  if (attempt !== importing) {
    releaseSlice(imported);
    return;
  }
  removeLocal();
  local = imported;
  const preparation = analyzeImage(imported);
  $('#viewer-title')?.focus();
  await preparation;
}

async function analyzeImage(imported) {
  locating = true;
  refresh();
  const proposal = await lab.locateInput(imported).catch(() => null);
  if (local !== imported) return;
  locating = false;
  const center = centralRegion(imported.width, imported.height);
  automatic = proposal ? { bounds: proposal, source: 'auto' } : { bounds: center, source: 'center' };
  if (!applyBounds(automatic.bounds, automatic.source)) {
    automatic = { bounds: center, source: 'center' };
    if (!applyBounds(automatic.bounds, automatic.source)) run();
  }
}

function predict(current, id, hidden) {
  if (!cached.has(current)) cached.set(current, new Map());
  const cache = cached.get(current);
  const key = id + (hidden ? '-hidden' : '-visible');
  if (!cache.has(key)) cache.set(key, lab.predictInput(current, id, hidden).catch(error => {
    cache.delete(key);
    throw error;
  }));
  return cache.get(key);
}

async function run() {
  const current = item();
  if (!current || locating) return;
  const version = ++runVersion;
  const maskAvailable = hasMask(current);
  const include = maskAvailable ? MODEL_IDS : ['baseline'];
  const firstTarget = masked && maskAvailable ? 'hidden' : 'visible';
  const targets = [firstTarget];
  if (maskAvailable) targets.push(masked ? 'visible' : 'hidden');
  notice = null;
  pending = true;
  refresh();
  try {
    let failed;
    for (const target of targets) {
      const results = await Promise.allSettled(include.map(async id => {
        const result = await predict(current, id, target === 'hidden');
        if (runVersion === version) {
          const scores = { ...outcomes[id], [target]: result };
          if (scores.visible && scores.hidden) {
            scores.change = summarizeChange(scores.visible, scores.hidden, current.label);
          }
          outcomes[id] = scores;
          refresh();
        }
      }));
      if (runVersion !== version) return;
      failed ??= results.find(result => result.status === 'rejected');
    }
    if (!include.includes(heatModel)) heatModel = include[0];
    notice = failed ? { error: formatError(failed.reason, lang) } : { ready: true };
  } finally {
    if (runVersion === version) {
      pending = false;
      refresh();
    }
  }
}

function bindLabControls() {
  $('#slice-file').onchange = event => {
    const file = event.target.files[0];
    event.target.value = '';
    chooseFile(file);
  };
  $('#outline').onchange = event => {
    showOutline = event.target.checked;
    drawViewer();
  };
  $('#example').onchange = event => chooseExample(event.target.value);
  $('#coordinates').onsubmit = event => {
    event.preventDefault();
    applyBounds(Array.from(event.currentTarget.querySelectorAll('input'), input => Number(input.value) / 100));
  };
  const frame = $('#frame');
  frame.onpointerdown = event => {
    if (!drawing || event.button !== 0) return;
    const point = viewer.sourcePoint(event, local);
    drag = { start: point, end: point };
    frame.setPointerCapture(event.pointerId);
    drawViewer();
  };
  frame.onpointermove = event => {
    if (!drag) return;
    drag.end = viewer.sourcePoint(event, local);
    drawViewer();
  };
  frame.onpointerup = event => {
    if (!drag) return;
    drag.end = viewer.sourcePoint(event, local);
    applyBounds(dragBounds(drag));
  };
  frame.onpointercancel = () => {
    drag = null;
    drawViewer();
  };
}

function chooseExample(id) {
  selected = id;
  removeLocal();
  run();
}

function clickLab(event) {
  const button = event.target.closest('button');
  if (!button || page() !== 'lab') return;
  const { example, view: nextView, occlusion, heat } = button.dataset;
  if (example) {
    chooseExample(example);
    $('#sample-gallery').open = false;
    $('#viewer-title').focus();
    return;
  }
  if (nextView) {
    mode = nextView;
    if (mode === 'heat' && !outcomes[heatModel]) heatModel = Object.keys(outcomes)[0];
    drawing = false;
    refresh();
    return;
  }
  if (occlusion) {
    masked = occlusion === 'hidden';
    drawing = false;
    run();
    return;
  }
  if (heat) {
    heatModel = heat;
    mode = 'heat';
    refresh();
    $(`[data-heat="${heatModel}"]`)?.focus();
    return;
  }

  switch (button.id) {
    case 'run':
      run();
      break;
    case 'reanalyze-image':
      if (local && !locating && !pending) {
        cached.delete(local);
        outcomes = {};
        run();
      }
      break;
    case 'open-upload':
    case 'new-upload':
      uploadSource = button.id === 'new-upload' ? 'new-upload' : 'upload';
      $('#slice-file').click();
      break;
    case 'open-report-case':
      chooseExample(reportCase);
      $('[data-occlusion="hidden"]').focus();
      break;
    case 'jump-predictions':
      $('#analysis-title').focus();
      break;
    case 'clear-image':
      removeLocal();
      $('#example').focus();
      run();
      break;
    case 'remove-region':
      if (automatic) applyBounds(automatic.bounds, automatic.source);
      break;
    case 'preview-region':
      mode = mode === 'crop' ? 'whole' : 'crop';
      drawing = false;
      refresh();
      break;
    case 'draw':
      drawing = !drawing;
      mode = 'whole';
      masked = false;
      run();
      break;
  }
}

async function start() {
  failure = null;
  render();
  try {
    lab = await loadLab();
    render();
    if (page() === 'lab') run();
  } catch (error) {
    failure = error;
    render();
  }
}

view.addEventListener('click', clickLab);
$('#language').onclick = () => {
  lang = lang === 'en' ? 'fr' : 'en';
  render();
};
window.addEventListener('hashchange', () => {
  render();
  if (page() === 'lab' && lab && !pending && !Object.keys(outcomes).length) run();
});
window.addEventListener('pagehide', event => {
  if (!event.persisted) { removeLocal(); lab?.dispose(); }
});
start();

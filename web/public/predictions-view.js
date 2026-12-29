import { MODEL_IDS } from './comparison.js';

function scoresMarkup(result, reference, t, percent) {
  const matches = result.predicted === reference;
  const badge = reference == null ? '' :
    `<span class="outcome ${matches ? '' : 'diff'}">${matches ? t.correct : t.incorrect}</span>`;
  const rows = t.classes.map((label, index) => {
    const score = result.probabilities[index];
    return `<div class="score-row${result.predicted === index ? ' winning' : ''}">
      <span>${label}</span><meter aria-label="${label} · ${t.raw}" min="0" max="1" value="${score}"></meter><span>${percent(score)}</span>
    </div>`;
  }).join('');
  return `<div class="prediction"><strong>${t.classes[result.predicted]}</strong>${badge}</div>${rows}`;
}

function maskingMarkup(data, reference, t, percent, points) {
  if (!data?.change) return '';
  const { visible, hidden, change } = data;
  const target = reference ?? visible.predicted;
  const delta = change.referenceDelta ?? change.originalClassDelta;
  const label = change.referenceDelta == null ? t.deltaClass : t.deltaRef;
  return `<p class="model-comparison"><strong>${t.classes[target]} · ${t.raw}</strong>
    <span>${t.visible} ${percent(visible.probabilities[target])} → ${t.hidden} ${percent(hidden.probabilities[target])}</span>
    <span>${label} ${points(delta * 100)} pp</span></p>`;
}

function cards({ t, reference, outcomes, target, cropSource, imported, annotated, mode, heatModel, locating }, percent, points) {
  return MODEL_IDS.map((id, index) => {
    const data = outcomes[id];
    const result = data?.[target];
    const source = id === 'baseline' ? t.whole : imported ? t[cropSource ?? 'auto'] : t.expert;
    const waiting = locating ? t.locating : id !== 'baseline' && !annotated ? t.disabled : t.empty;
    const scoring = result ? scoresMarkup(result, reference, t, percent) : `<p class="prediction">${waiting}</p>`;
    const actions = result ? `<div class="model-actions">
      <button type="button" data-heat="${id}" aria-pressed="${mode === 'heat' && heatModel === id}">${t.viewHeat}</button>
    </div>${maskingMarkup(data, reference, t, percent, points)}` : '';
    return `<article class="model-card" data-model="${id}">
      <div class="model-top"><h3>${t.models[index]}</h3><small>${source}</small></div>
      ${scoring}${actions}
    </article>`;
  }).join('');
}

export function renderPredictions(root, { lang, t, slice, outcomes, cropSource, annotated, imported, mode, heatModel, masked, locating, pending, notice }) {
  const $ = selector => root.querySelector(selector);
  const percent = new Intl.NumberFormat(lang, {
    style: 'percent', minimumFractionDigits: 2, maximumFractionDigits: 2,
  }).format;
  const points = new Intl.NumberFormat(lang, {
    signDisplay: 'always', minimumFractionDigits: 2, maximumFractionDigits: 2,
  }).format;
  const target = masked ? 'hidden' : 'visible';
  const reference = slice?.label;

  const retry = $('#run');
  retry.hidden = !notice?.error;
  retry.disabled = !slice || pending;
  retry.ariaBusy = String(pending);

  const status = $('#analysis-status');
  status.textContent = locating ? t.locating : pending ? t.loading : notice?.error ?? (notice?.ready ? t.resultState : '');
  status.hidden = !status.textContent;
  status.classList.toggle('error', Boolean(notice?.error));
  status.classList.toggle('status-sr', !pending && Boolean(notice?.ready));
  $('#outcomes').innerHTML = cards({ t, reference, outcomes, target, cropSource, imported, annotated, mode, heatModel, locating }, percent, points);

  const baseline = outcomes.baseline?.[target];
  const example = $('#interpretation-example');
  example.hidden = !baseline;
  example.textContent = baseline ? t.readExample(t.classes[baseline.predicted], percent(baseline.probabilities[baseline.predicted])) : '';
  $('#interpretation-reference').textContent = reference == null ? t.readImported : t.readReference(t.classes[reference]);

  const predictions = MODEL_IDS.map(id => outcomes[id]?.[target]?.predicted);
  const allPredicted = predictions.every(Number.isInteger);
  const state = $('#interpretation-state');
  state.textContent = allPredicted ? (new Set(predictions).size === 1 ? t.readAgree : t.readDisagree) :
    locating ? t.locating : notice?.error ? '' : t.readPending;
  state.hidden = !state.textContent;

  const crop = $('#interpretation-crop');
  crop.textContent = cropSource === 'auto' ? t.readAuto : cropSource === 'center' ? t.readCenter : '';
  crop.hidden = !crop.textContent;
  $('#interpretation-masked').hidden = !masked || !allPredicted;
}

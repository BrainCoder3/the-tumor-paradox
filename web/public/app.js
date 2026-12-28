import { loadLab } from './engine/index.js';
import { importSlice, annotateSlice, releaseSlice } from './import.js';
import { summarizeChange } from './comparison.js';
import { renderStudy } from './study.js';

const copy = {
  en: {
    brand: 'MRI research lab', nav: ['MRI Lab', 'Results', 'Method'], report: 'Report', code: 'Source code',
    title: 'Does the model see the tumor?',
    intro: 'Run three classifiers on the same MRI slice. Then hide the annotated region and see what changes.',
    scope: 'Research demo · Not for diagnosis',
    source: 'Choose a slice', examples: 'Examples', upload: 'Import image', dataset: 'Cheng MRI dataset',
    subset: '9 research slices · CC BY 4.0', case: 'Case', local: 'Imported slice',
    unknown: 'No reference label', reference: 'Reference', whole: 'Whole slice', crop: 'Model crop',
    heat: 'Grad-CAM', overlay: 'Outline', occlusion: 'Occlusion', visible: 'Original', hidden: 'Masked',
    figure: 'MRI image showing the selected input or attribution map',
    originalNote: 'Expert outline shown in green. The viewer displays the selected slice.',
    inputNote: 'The model sees this 128 × 128 input, with pixels set to zero in masked mode.',
    heatNote: 'Color shows positive Grad-CAM for the current prediction. Brighter areas contribute more to its score.',
    localNote: 'Training and test results apply to the Cheng dataset. An imported image has no known reference label here.',
    format: 'Use a de-identified, grayscale MRI slice in PNG or JPEG. Each side must be 128–4096 px, up to 12 MiB.',
    privacy: 'Your image stays in this browser. The lab does not send or save it.',
    chooseFile: 'MRI file', clearImage: 'Remove image', noImage: 'Choose an image to run the baseline.',
    draw: 'Draw an ellipse', finish: 'Cancel drawing', reset: 'Clear ellipse',
    drawTip: 'Drag across the area you want to test. Two crop models and the mask use this same ellipse.',
    editTip: 'To try crop or masking, draw an ellipse around a region. This is a user-defined region.',
    numeric: 'Set region by coordinates', coords: ['Left %', 'Top %', 'Right %', 'Bottom %'], apply: 'Apply region',
    analysis: 'Model comparison', all: 'All three models', run: 'Run models', loading: 'Running inference…',
    init: 'Loading the MRI lab…', failure: 'Could not load the lab.', retry: 'Reload models',
    empty: 'Waiting for a prediction', unavailable: 'Needs a region', disabled: 'Select a region to enable this model.',
    raw: 'Score', correct: 'Matches reference', incorrect: 'Different label',
    resultState: 'Predictions ready.', resultLabel: 'Model prediction', viewHeat: 'View Grad-CAM',
    deltaRef: 'Reference score change', deltaClass: 'Original class change', linked: 'Patient-level results',
    limits: 'Softmax scores reflect the three training classes. There is no “healthy” result. Masking tests a specific intervention.',
    classes: ['Meningioma', 'Glioma', 'Pituitary tumor'],
    models: ['Baseline CNN', 'CNN with crop', 'Fine-tuned MobileNetV3'],
    expert: 'Expert crop', custom: 'User crop', citation: 'MRI images from Jun Cheng, Figshare.',
  },
  fr: {
    brand: 'Laboratoire de recherche IRM', nav: ['Labo IRM', 'Résultats', 'Méthode'], report: 'Rapport', code: 'Code source',
    title: 'Le modèle voit-il la tumeur ?',
    intro: 'Comparez trois modèles sur la même coupe IRM. Masquez ensuite la zone annotée pour voir ce qui change.',
    scope: 'Démo de recherche · Hors diagnostic',
    source: 'Choisir une coupe', examples: 'Exemples', upload: 'Importer', dataset: 'IRM de Cheng',
    subset: '9 coupes de recherche · CC BY 4.0', case: 'Cas', local: 'Coupe importée',
    unknown: 'Sans étiquette de référence', reference: 'Référence', whole: 'Coupe entière', crop: 'Recadrage',
    heat: 'Grad-CAM', overlay: 'Contour', occlusion: 'Masquage', visible: 'Original', hidden: 'Masqué',
    figure: 'Coupe IRM montrant l’entrée sélectionnée ou la carte d’attribution',
    originalNote: 'Le contour expert apparaît en vert. La visionneuse montre la coupe sélectionnée.',
    inputNote: 'Cette entrée mesure 128 × 128 pixels. En mode masqué, les pixels de la zone sont mis à zéro.',
    heatNote: 'La couleur montre les zones associées à la prédiction selon Grad-CAM. Une zone claire contribue davantage à son score.',
    localNote: 'Les scores de l’étude concernent le jeu de Cheng. Une image importée n’a pas d’étiquette de référence ici.',
    format: 'Utilisez une coupe IRM désidentifiée et en niveaux de gris, au format PNG ou JPEG. Chaque côté doit mesurer entre 128 et 4 096 px, pour un maximum de 12 Mio.',
    privacy: 'Votre image reste dans ce navigateur. Elle n’est ni envoyée ni sauvegardée.',
    chooseFile: 'Fichier IRM', clearImage: 'Retirer l’image', noImage: 'Choisissez une image pour tester le CNN de référence.',
    draw: 'Tracer une ellipse', finish: 'Annuler le tracé', reset: 'Effacer l’ellipse',
    drawTip: 'Glissez autour de la zone à tester. Le recadrage et le masquage utilisent cette même ellipse.',
    editTip: 'Tracez une ellipse pour essayer le recadrage ou le masquage. Vous choisissez cette zone.',
    numeric: 'Régler la zone par coordonnées', coords: ['Gauche %', 'Haut %', 'Droite %', 'Bas %'], apply: 'Appliquer la zone',
    analysis: 'Comparer les modèles', all: 'Les trois modèles', run: 'Lancer les modèles', loading: 'Calcul des prédictions…',
    init: 'Chargement du labo IRM…', failure: 'Le labo n’a pas pu démarrer.', retry: 'Recharger les modèles',
    empty: 'En attente d’une prédiction', unavailable: 'Zone nécessaire', disabled: 'Choisissez une zone pour activer ce modèle.',
    raw: 'Score', correct: 'Même étiquette', incorrect: 'Étiquette différente',
    resultState: 'Prédictions disponibles.', resultLabel: 'Prédiction du modèle', viewHeat: 'Voir Grad-CAM',
    deltaRef: 'Écart pour la classe de référence', deltaClass: 'Écart pour la classe prédite avant masquage', linked: 'Résultats par patient',
    limits: 'Les scores softmax concernent les trois classes du jeu. Il n’y a pas de résultat « sain ». Le masquage teste une intervention précise.',
    classes: ['Méningiome', 'Gliome', 'Tumeur hypophysaire'],
    models: ['CNN de référence', 'CNN avec recadrage', 'MobileNetV3 ajusté'],
    expert: 'Recadrage expert', custom: 'Zone choisie', citation: 'Images IRM de Jun Cheng, Figshare.',
  },
};
const errorFr = {
  FORMAT: 'Choisissez une image PNG ou JPEG valide.', SIZE: 'La limite est de 12 Mio.',
  DIMENSIONS: 'Chaque côté doit mesurer de 128 à 4 096 pixels.', DECODE: 'Cette image est illisible ou incomplète.',
  GRAYSCALE: 'L’image doit être opaque et en niveaux de gris.', EMPTY: 'L’image est vide ou son contraste est insuffisant.',
  REGION: 'Choisissez une zone plus grande ou déplacez-la vers l’intérieur de l’image.',
  RELEASED: 'Importez à nouveau votre image pour modifier la zone.',
};
const $ = (selector, base = document) => base.querySelector(selector);
const view = $('#view');
let lang = new URLSearchParams(location.search).get('lang') === 'fr' ? 'fr' : 'en';
let t = copy[lang];
let lab;
let selected = 'case-06';
let source = 'examples';
let local = null;
let bounds = null;
let active = 'all';
let mode = 'whole';
let heatModel = 'baseline';
let showOutline = true;
let masked = false;
let drawing = false;
let drag = null;
let pending = false;
let importing = 0;
let runVersion = 0;
let outcomes = {};
let failure = null;
let notice = null;
const cached = new WeakMap();
const previews = new Map();
const modelIds = ['baseline', 'crop', 'finetuned'];
const perc = (n, digits = 1) => new Intl.NumberFormat(lang, {
  style: 'percent', minimumFractionDigits: digits, maximumFractionDigits: digits,
}).format(n);
const caseName = id => `${t.case} ${id.slice(-2)}`;
const item = () => source === 'local' ? local : lab?.cases.find(c => c.id === selected);
const hasMask = current => Boolean(current?.fullMask && current.roiMask && current.roi);
const modelName = id => t.models[modelIds.indexOf(id)];
const page = () => ['results', 'method'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'lab';
const textError = error => lang === 'fr' && errorFr[error.code] ? errorFr[error.code] : error.message;

function updateLocale() {
  t = copy[lang];
  document.documentElement.lang = lang;
  $('#brand-note').textContent = t.brand;
  $('#report-link').textContent = t.report;
  $('#footer-note').textContent = t.scope;
  $('#footer-code').textContent = t.code + ' ↗';
  $('#footer-data').textContent = t.dataset + ' ↗';
  $('#language').textContent = lang === 'en' ? 'FR' : 'EN';
  $('#language').lang = lang === 'en' ? 'fr' : 'en';
  $('#language').setAttribute('aria-label', lang === 'en' ? 'Afficher en français' : 'Switch to English');
  document.querySelectorAll('[data-route]').forEach((link, i) => {
    link.textContent = t.nav[i];
    if (link.dataset.route === page()) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
}

function segments(label, values, attribute) {
  return `<div class="segments" role="group" aria-label="${label}">${values.map(([key, title]) =>
    `<button type="button" data-${attribute}="${key}" aria-pressed="false">${title}</button>`).join('')}</div>`;
}

function render() {
  updateLocale();
  if (!lab) {
    view.innerHTML = `<p class="loading" role="status">${failure ? t.failure : t.init}</p>${failure ?
      `<button class="button" id="retry" type="button">${t.retry}</button>` : ''}`;
    $('#retry')?.addEventListener('click', start);
    return;
  }
  if (page() !== 'lab') {
    renderStudy(view, page(), lang, lab);
    return;
  }
  const examples = t.classes.map((label, i) => `<p class="source-label">${label}</p>${lab.cases.filter(c => c.label === i).map(c =>
    `<button class="case-button" type="button" data-case="${c.id}" aria-pressed="false" aria-label="${caseName(c.id)} · ${label}">
       <img src="${c.preview}" alt="" width="34" height="34" ${c.id === selected ? '' : 'loading="lazy"'}><span>${caseName(c.id)}<small>${label}</small></span>
     </button>`).join('')}`).join('');
  view.innerHTML = `
    <div class="lab-intro"><div><h1>${t.title}</h1><p>${t.intro}</p></div><span class="scope-link">${t.scope}</span></div>
    <div class="workspace">
      <section class="panel sources" aria-labelledby="source-title">
        <div class="panel-heading"><h2 id="source-title">${t.source}</h2></div>
        <div class="source-tabs" role="group" aria-label="${t.source}">
          <button type="button" data-source="examples" aria-pressed="false">${t.examples}</button>
          <button type="button" data-source="local" aria-pressed="false">${t.upload}</button>
        </div>
        <div class="examples" id="examples">${examples}</div>
        <p class="source-foot" id="source-foot">${t.subset}</p>
        <div class="upload" id="upload" hidden>
          <p>${t.format}</p>
          <label class="file-label" for="slice-file">${t.chooseFile}</label>
          <input id="slice-file" type="file" accept="image/png,image/jpeg,.png,.jpg,.jpeg" aria-describedby="private-note">
          <p id="private-note">${t.privacy}</p>
          <button type="button" class="button outline" id="clear-image" hidden>${t.clearImage}</button>
          <p class="notice error" id="upload-error" role="alert" hidden></p>
        </div>
      </section>
      <section class="panel viewer" aria-labelledby="viewer-title">
        <div class="panel-heading viewer-header">
          <div><h2 id="viewer-title"></h2><p id="viewer-subtitle"></p></div>
          <span class="reference" id="reference"></span>
        </div>
        <div class="viewer-tools">
          ${segments(t.figure, [['whole', t.whole], ['crop', t.crop], ['heat', t.heat]], 'view')}
          <label class="annotation-toggle"><input type="checkbox" id="outline"> ${t.overlay}</label>
        </div>
        <div class="stage">
          <span class="stage-label" id="stage-label" hidden></span>
          <div class="frame" id="frame"><canvas width="512" height="512" id="mri" role="img" aria-label="${t.figure}"></canvas></div>
        </div>
        <p class="viewer-caption" id="caption"></p>
        <div class="annotation-editor" id="annotation" hidden>
          <button class="button outline" id="draw" type="button" aria-pressed="false">${t.draw}</button>
          <button class="button outline" id="remove-region" type="button">${t.reset}</button>
          <p id="draw-tip">${t.editTip}</p>
          <details><summary>${t.numeric}</summary>
            <form id="coordinates">
              <div class="coordinate-fields">${t.coords.map((label, i) => `<label>${label}<input type="number" min="0" max="100" step=".1" required value="${[35, 35, 65, 65][i]}"></label>`).join('')}</div>
              <button class="button outline" type="submit">${t.apply}</button>
            </form>
          </details>
          <p class="notice error" id="region-error" role="alert" hidden></p>
        </div>
      </section>
      <section class="panel analysis-panel" aria-labelledby="analysis-title">
        <div class="controls">
          <h2 id="analysis-title">${t.analysis}</h2>
          ${segments(t.occlusion, [['visible', t.visible], ['hidden', t.hidden]], 'occlusion')}
          <div class="run-row">
            <select id="active" aria-label="${t.analysis}">
              <option value="all">${t.all}</option>${modelIds.map(id => `<option value="${id}">${modelName(id)}</option>`).join('')}
            </select>
            <button class="button" id="run" type="button">${t.run} <span aria-hidden="true">→</span></button>
          </div>
          <p class="notice" id="analysis-status" role="status" aria-live="polite" hidden></p>
        </div>
        <div class="model-results" id="outcomes"></div>
      </section>
    </div>
    <div class="lab-help"><p>${t.limits}</p><a href="#results">${t.linked} →</a></div>`;
  bind();
  refresh();
}

function setPressed(selector, activeKey, name) {
  view.querySelectorAll(selector).forEach(button =>
    button.setAttribute('aria-pressed', String(button.dataset[name] === activeKey)));
}

function modelCards() {
  const current = item();
  const maskAvailable = hasMask(current);
  return (active === 'all' ? modelIds : [active]).map(id => {
    const data = outcomes[id];
    const result = data?.[masked ? 'hidden' : 'visible'];
    const matches = result && current?.label != null && result.predicted === current.label;
    const scoring = result ? `<div class="prediction"><strong>${t.classes[result.predicted]}</strong>${current.label == null ? '' :
      `<span class="outcome ${matches ? '' : 'diff'}">${matches ? t.correct : t.incorrect}</span>`}</div>${t.classes.map((label, k) =>
        `<div class="score-row"><span>${label}</span><meter aria-label="${label} · ${t.raw}" min="0" max="1" value="${result.probabilities[k]}"></meter><span>${perc(result.probabilities[k], 0)}</span></div>`).join('')}` :
      `<p class="prediction">${id !== 'baseline' && !maskAvailable ? t.disabled : t.empty}</p>`;
    const delta = data?.change;
    const value = delta ? (delta.referenceDelta ?? delta.originalClassDelta) * 100 : null;
    const change = value == null ? '' : `${delta.referenceDelta == null ? t.deltaClass : t.deltaRef} ${new Intl.NumberFormat(lang, { signDisplay: 'always', maximumFractionDigits: 1, minimumFractionDigits: 1 }).format(value)} pp`;
    return `<article class="model-card" data-model="${id}">
       <div class="model-top"><h3>${modelName(id)}</h3><small>${id === 'baseline' ? t.whole : source === 'local' ? t.custom : t.expert}</small></div>
       ${scoring}${result ? `<div class="model-actions"><button type="button" data-heat="${id}" aria-pressed="${mode === 'heat' && heatModel === id}">${t.viewHeat}</button><span>${change}</span></div>` : ''}
     </article>`;
  }).join('');
}

function refresh() {
  if (page() !== 'lab' || !$('#mri')) return;
  const current = item();
  const annotated = hasMask(current);
  setPressed('[data-source]', source, 'source');
  setPressed('[data-case]', source === 'examples' ? selected : null, 'case');
  setPressed('[data-view]', mode, 'view');
  setPressed('[data-occlusion]', masked ? 'hidden' : 'visible', 'occlusion');
  $('#examples').hidden = $('#source-foot').hidden = source !== 'examples';
  $('#upload').hidden = source !== 'local';
  $('#clear-image').hidden = !local;
  $('#annotation').hidden = source !== 'local' || !local;
  $('#remove-region').disabled = !bounds;
  $('#draw').textContent = drawing ? t.finish : t.draw;
  $('#draw').setAttribute('aria-pressed', String(drawing));
  $('#draw-tip').textContent = drawing ? t.drawTip : t.editTip;
  $('#frame').classList.toggle('drawing', drawing);
  $('#outline').checked = showOutline;
  $('#outline').disabled = !annotated;
  $('[data-view="crop"]').disabled = !annotated;
  $('[data-view="heat"]').disabled = !Object.values(outcomes).some(r => r.visible);
  $('[data-occlusion="hidden"]').disabled = !annotated;
  $('#viewer-title').textContent = source === 'examples' ? caseName(selected) : t.local;
  $('#viewer-subtitle').textContent = source === 'examples' ? t.dataset : current ? `${current.width} × ${current.height} px` : t.noImage;
  $('#reference').textContent = current?.label == null ? t.unknown : `${t.reference} · ${t.classes[current.label]}`;
  $('#active').value = active;
  $('#active').disabled = !current;
  for (const option of $('#active').options) option.disabled = option.value !== 'baseline' && !annotated;
  $('#run').disabled = !current || pending;
  $('#run').ariaBusy = String(pending);
  const status = $('#analysis-status');
  status.textContent = pending ? t.loading : notice?.error ? notice.error : notice?.ready ? t.resultState : '';
  status.hidden = !status.textContent;
  status.classList.toggle('error', Boolean(notice?.error));
  $('#outcomes').innerHTML = modelCards();
  drawViewer();
}

function paintPixels(ctx, pixels, rectangle, heatmap) {
  const size = lab.size;
  const image = new ImageData(size, size);
  for (let i = 0; i < pixels.length; i++) {
    const p = pixels[i];
    const h = heatmap ? heatmap[i] / 255 : 0;
    const opacity = h * .72;
    image.data[4 * i] = p * (1 - opacity) + 255 * opacity;
    image.data[4 * i + 1] = p * (1 - opacity) + (45 + 170 * h) * opacity;
    image.data[4 * i + 2] = p * (1 - opacity) + 71 * opacity;
    image.data[4 * i + 3] = 255;
  }
  const buffer = document.createElement('canvas');
  buffer.width = buffer.height = size;
  buffer.getContext('2d').putImageData(image, 0, 0);
  ctx.drawImage(buffer, ...rectangle);
}

function drawOutline(ctx, mask, [x, y, w, h]) {
  if (!mask || !showOutline) return;
  const size = lab.size;
  const xStep = w / size;
  const yStep = h / size;
  ctx.beginPath();
  for (let r = 0; r < size; r++) for (let c = 0; c < size; c++) {
    const i = r * size + c;
    if (!mask[i]) continue;
    const l = x + c * xStep, top = y + r * yStep;
    if (!r || !mask[i - size]) { ctx.moveTo(l, top); ctx.lineTo(l + xStep, top); }
    if (r === size - 1 || !mask[i + size]) { ctx.moveTo(l, top + yStep); ctx.lineTo(l + xStep, top + yStep); }
    if (!c || !mask[i - 1]) { ctx.moveTo(l, top); ctx.lineTo(l, top + yStep); }
    if (c === size - 1 || !mask[i + 1]) { ctx.moveTo(l + xStep, top); ctx.lineTo(l + xStep, top + yStep); }
  }
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#49ebbe';
  ctx.stroke();
}

function fitted(current, dimension) {
  const width = current?.width || dimension;
  const height = current?.height || dimension;
  const scale = dimension / Math.max(width, height);
  return [(dimension - width * scale) / 2, (dimension - height * scale) / 2, width * scale, height * scale];
}

function preview(current) {
  if (!previews.has(current.preview)) {
    const image = new Image();
    image.onload = () => {
      if (item()?.preview === current.preview && page() === 'lab') drawViewer();
    };
    image.src = current.preview;
    previews.set(current.preview, image);
  }
  return previews.get(current.preview);
}

function drawViewer() {
  const canvas = $('#mri');
  if (!canvas) return;
  const current = item();
  const ctx = canvas.getContext('2d');
  const d = canvas.width;
  const square = [0, 0, d, d];
  ctx.fillStyle = '#0b131e';
  ctx.fillRect(...square);
  const stageLabel = $('#stage-label');
  const caption = $('#caption');
  stageLabel.hidden = !current;
  if (!current) {
    caption.textContent = t.noImage;
    return;
  }
  const heat = outcomes[heatModel]?.[masked ? 'hidden' : 'visible'];
  const heatView = lab.models.find(m => m.id === heatModel).view;
  const cropped = current.roi && (mode === 'crop' || (mode === 'heat' && heatView === 'roi'));
  const imagePixels = cropped ? current.roi : current.full;
  const mask = cropped ? current.roiMask : current.fullMask;
  stageLabel.textContent = mode === 'heat' ? `${modelName(heatModel)} · ${masked ? t.hidden : t.visible}` :
    `${cropped ? t.crop : t.whole} · ${masked ? t.hidden : t.visible}`;
  if (mode === 'heat' && heat) {
    paintPixels(ctx, heat.pixels, square, heat.heatmap);
    drawOutline(ctx, mask, square);
    caption.textContent = t.heatNote;
  } else if (cropped || masked) {
    const pixels = masked && mask ? imagePixels.map((value, i) => mask[i] ? 0 : value) : imagePixels;
    paintPixels(ctx, pixels, square);
    drawOutline(ctx, mask, square);
    caption.textContent = t.inputNote;
  } else {
    const img = preview(current);
    const rect = fitted(current, d);
    if (img.complete && img.naturalWidth) ctx.drawImage(img, ...rect);
    else paintPixels(ctx, current.full, square, null);
    if (!drawing) drawOutline(ctx, current.fullMask, square);
    if (drawing && drag) {
      const [l, top, r, b] = dragBounds();
      ctx.beginPath();
      ctx.ellipse(rect[0] + (l + r) / 2 * rect[2], rect[1] + (top + b) / 2 * rect[3],
        Math.abs(r - l) * rect[2] / 2, Math.abs(b - top) * rect[3] / 2, 0, 0, 2 * Math.PI);
      ctx.strokeStyle = '#49ebbe';
      ctx.lineWidth = 3;
      ctx.stroke();
    }
    caption.textContent = source === 'local' ? t.localNote : t.originalNote;
  }
}

function dragBounds() {
  return [Math.min(drag.start[0], drag.end[0]), Math.min(drag.start[1], drag.end[1]),
    Math.max(drag.start[0], drag.end[0]), Math.max(drag.start[1], drag.end[1])];
}

function point(event) {
  const rect = $('#mri').getBoundingClientRect();
  const [x, y, w, h] = fitted(local, rect.width);
  const clamp = v => Math.max(0, Math.min(1, v));
  return [clamp((event.clientX - rect.left - x) / w), clamp((event.clientY - rect.top - y) / h)];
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
  node.textContent = error ? textError(error) : '';
  node.hidden = !error;
}

function applyBounds(next) {
  try {
    local = annotateSlice(local, next);
    bounds = next;
    resetRun();
    if (!hasMask(local)) active = 'baseline';
    setError('#region-error', null);
    if (next) $('#coordinates').querySelectorAll('input').forEach((input, i) =>
      input.value = (next[i] * 100).toFixed(1));
    refresh();
  } catch (error) {
    setError('#region-error', error);
    drawing = false;
    drag = null;
    refresh();
  }
}

function removeLocal() {
  importing++;
  if (!local) return;
  previews.delete(local.preview);
  releaseSlice(local);
  local = bounds = null;
  active = 'baseline';
  resetRun();
}

async function chooseFile(file) {
  if (!file) return;
  const attempt = ++importing;
  setError('#upload-error', null);
  try {
    const imported = await importSlice(file);
    if (attempt !== importing) { releaseSlice(imported); return; }
    removeLocal();
    local = imported;
    bounds = null;
    active = 'baseline';
    resetRun();
    setError('#region-error', null);
  } catch (error) {
    if (attempt === importing) setError('#upload-error', error);
  }
  refresh();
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
  if (!current) return;
  const version = ++runVersion;
  const include = active === 'all' ? modelIds : [active];
  const maskAvailable = hasMask(current);
  notice = null;
  pending = true;
  refresh();
  try {
    const results = await Promise.all(include.map(async id => {
      const [visible, hidden] = await Promise.all([
        predict(current, id, false), maskAvailable ? predict(current, id, true) : null,
      ]);
      return [id, { visible, hidden, change: hidden ? summarizeChange(visible, hidden, current.label) : null }];
    }));
    if (runVersion !== version) return;
    outcomes = { ...outcomes, ...Object.fromEntries(results) };
    if (!include.includes(heatModel)) heatModel = include[0];
    notice = { ready: true };
  } catch (error) {
    if (runVersion === version) notice = { error: textError(error) };
  } finally {
    if (runVersion === version) { pending = false; refresh(); }
  }
}

function bind() {
  view.addEventListener('click', clickLab);
  $('#slice-file').onchange = event => {
    const file = event.target.files[0];
    event.target.value = '';
    chooseFile(file);
  };
  $('#outline').onchange = event => { showOutline = event.target.checked; drawViewer(); };
  $('#active').onchange = event => {
    active = event.target.value;
    if (active !== 'all' && heatModel !== active) { heatModel = active; mode = 'whole'; }
    run();
  };
  $('#coordinates').onsubmit = event => {
    event.preventDefault();
    applyBounds(Array.from(event.currentTarget.querySelectorAll('input'), input => Number(input.value) / 100));
  };
  const frame = $('#frame');
  frame.onpointerdown = event => {
    if (!drawing || event.button !== 0) return;
    drag = { start: point(event), end: point(event) };
    frame.setPointerCapture(event.pointerId);
    drawViewer();
  };
  frame.onpointermove = event => {
    if (drag) { drag.end = point(event); drawViewer(); }
  };
  frame.onpointerup = event => {
    if (!drag) return;
    drag.end = point(event);
    applyBounds(dragBounds());
  };
  frame.onpointercancel = () => { drag = null; drawViewer(); };
}

function clickLab(event) {
  const button = event.target.closest('button');
  if (!button || page() !== 'lab') return;
  const action = button.dataset;
  if (action.source) {
    if (source === action.source) return;
    source = action.source;
    active = source === 'examples' || hasMask(local) ? 'all' : 'baseline';
    resetRun();
    refresh();
    if (source === 'examples') run();
  } else if (action.case) {
    selected = action.case;
    source = 'examples';
    resetRun();
    run();
  } else if (action.view) {
    mode = action.view;
    if (mode === 'heat' && !outcomes[heatModel]) heatModel = Object.keys(outcomes)[0];
    drawing = false;
    refresh();
  } else if (action.occlusion) {
    masked = action.occlusion === 'hidden';
    drawing = false;
    refresh();
  } else if (action.heat) {
    heatModel = action.heat;
    mode = 'heat';
    refresh();
    $([ '[data-heat="', heatModel, '"]' ].join(''))?.focus();
  } else if (button.id === 'run') run();
  else if (button.id === 'clear-image') { removeLocal(); setError('#upload-error', null); refresh(); }
  else if (button.id === 'remove-region') applyBounds(null);
  else if (button.id === 'draw') {
    drawing = !drawing;
    mode = 'whole';
    masked = false;
    refresh();
  }
}

function route() {
  view.removeEventListener('click', clickLab);
  render();
}

async function start() {
  failure = null;
  route();
  try {
    lab = await loadLab();
    route();
    if (page() === 'lab') run();
  } catch (error) {
    failure = error;
    route();
  }
}

$('#language').onclick = () => {
  lang = lang === 'en' ? 'fr' : 'en';
  route();
};
window.addEventListener('hashchange', () => {
  route();
  if (page() === 'lab' && lab && source === 'examples' && !pending && !Object.keys(outcomes).length) run();
});
window.addEventListener('pagehide', event => {
  if (!event.persisted) { removeLocal(); lab?.dispose(); }
});
start();

import { loadLab } from './engine/index.js';
import { importSlice, annotateSlice, releaseSlice } from './import.js';
import { summarizeChange } from './comparison.js';
import { renderStudy, testOverview } from './study.js';
import { centralRegion } from './engine/localizer.js';

const copy = {
  en: {
    brand: 'MRI research lab', nav: ['MRI Lab', 'Results', 'Method'], report: 'Report', code: 'Source code',
    title: 'Understanding MRI predictions',
    intro: 'The lab shows how the part of an MRI slice a model receives can change the tumor type it predicts. It produces three predictions for the same slice.',
    introInputs: ['Uses the whole MRI slice.', 'Uses the cropped region.', 'Uses the same crop with a pretrained network adapted to MRI.'],
    scope: 'Not for diagnosis',
    examples: 'Choose an example', upload: 'Import an image', dataset: 'Cheng MRI dataset',
    exampleHint: 'All three models run on annotated examples.', uploadLabel: 'Try your own MRI',
    uploadHint: 'Grayscale brain MRI only · PNG or JPEG', goPredictions: 'See predictions',
    gallery: 'Browse the nine sample scans', galleryHint: 'Choose a scan to run the three models. The groups show the reference class.',
    external: 'Try a scan outside the Cheng dataset', externalHint: 'Open the AFIP atlas JPEG, save it, then choose Import an image.',
    experiment: 'Try the report’s masking experiment', openCase: 'Open Case 06',
    experimentHint: 'Switch from Original to Masked and follow the glioma score.', reportExperiment: 'Report § F.3',
    case: 'Case', local: 'Imported slice', advanced: 'Analysis tools',
    unknown: 'No reference label', reference: 'Reference', whole: 'Whole slice', crop: 'Model crop',
    heat: 'Grad-CAM', overlay: 'Outline', occlusion: 'Occlusion', visible: 'Original', hidden: 'Masked',
    figure: 'MRI image showing the selected input or attribution map',
    originalNote: 'The pale blue outline marks the expert annotation.',
    inputNote: 'The model sees this 128 × 128 input, with pixels set to zero in masked mode.',
    heatNote: 'A stronger blue overlay indicates greater positive Grad-CAM attribution for the current prediction.',
    localNote: 'File format accepted. The lab cannot verify that an imported image is a brain MRI.',
    format: 'Use a de-identified, grayscale MRI slice in PNG or JPEG. Each side must be 128–4096 px, up to 12 MiB.',
    checkingUpload: 'Checking the image file…', rejectedUpload: 'Image rejected',
    privacy: 'Your image stays in this browser. The lab does not send or save it.',
    clearImage: 'Remove imported image', noImage: 'Choose an image to begin.',
    draw: 'Adjust the region', finish: 'Cancel drawing', reset: 'Restore automatic crop',
    drawTip: 'Drag on the image to draw an ellipse.',
    editTip: 'The blue outline shows the model’s proposed region. You can adjust it.',
    centerTip: 'Both models use a central crop as a fallback. You can adjust it.',
    customTip: 'Both crop models use the region you drew. You can restore the automatic crop.',
    locating: 'Preparing an automatic crop…', auto: 'Automatic crop', center: 'Central crop',
    reanalyze: 'Reanalyze MRI',
    openCrop: 'View the crop', openWhole: 'View the whole slice',
    numeric: 'Set region by coordinates', coords: ['Left %', 'Top %', 'Right %', 'Bottom %'], apply: 'Apply region',
    analysis: 'Predictions', scoreGuide: 'Each card shows the model’s predicted class and its score for this slice.', run: 'Try again', loading: 'Running the models…',
    init: 'Loading the MRI lab…', failure: 'Could not load the lab.', retry: 'Reload models',
    empty: 'Waiting for a prediction', disabled: 'Draw a region on the image to run this model.',
    raw: 'Score', correct: 'Matches reference', incorrect: 'Different label',
    resultState: 'Predictions ready.', viewHeat: 'View Grad-CAM',
    deltaRef: 'Reference score change', deltaClass: 'Original class change', linked: 'Patient-level results',
    newUpload: 'Import another image', readResults: 'What these results mean',
    readScore: 'What does the percentage mean?',
    readExample: (label, score) => `On this input, the baseline CNN gives ${label} its highest score (${score}). It displays that class as its prediction.`,
    readScoreGuide: 'Each model distributes its scores across the three tumor types. The three percentages add up to about 100% after rounding. A high score can still accompany an error.',
    readComparison: 'Why might the models disagree?',
    readInputs: 'The two CNNs share an architecture and learn separately from different inputs. Cropping enlarges the region and removes some surrounding context. MobileNet sees the same crop and uses a different architecture and training procedure.',
    readReference: label => `The dataset lists ${label} as the reference for this example. The badge shows whether the model matches that label.`,
    readImported: 'The lab checks the file format. It cannot verify that the image is a brain MRI or that the predicted class is correct.',
    readTools: 'Masking, Grad-CAM and patient results',
    readPoints: 'Masking changes the pixels inside the region. Compare the score for the same class before and after. A score from 40% to 93% rises by 53 percentage points (pp).',
    readHeat: 'Grad-CAM highlights areas that support the model’s current prediction. The highlighted areas may include surrounding tissue.',
    readPatients: 'The Results tab reports performance across patients in the study. The scores above refer to a single image.',
    readPending: 'Results will appear here once the models finish.',
    readAuto: 'The crop models use an automatically estimated region. A correct label can still come from an incorrectly located crop.',
    readCenter: 'The location estimate was unavailable or too weak. The crop models use the center of the image, which may miss the lesion.',
    readAgree: 'All three models favor the same class on this input.',
    readDisagree: 'The models favor different classes on this input.',
    readMasked: 'In Masked mode, the annotated pixels are set to zero. Compare the two scores for the same class to see how this change affected the prediction.',
    limits: 'The models have no healthy class. A score cannot establish that a tumor is present. For research use only.',
    classes: ['Meningioma', 'Glioma', 'Pituitary tumor'],
    models: ['Baseline CNN', 'Our cropped CNN', 'Fine-tuned MobileNetV3-Small'],
    expert: 'Expert crop', custom: 'User crop',
  },
  fr: {
    brand: 'Laboratoire de recherche IRM', nav: ['Labo IRM', 'Résultats', 'Méthode'], report: 'Rapport', code: 'Code source',
    title: 'Comprendre les prédictions sur une IRM',
    intro: 'La plateforme sert à observer comment la zone analysée peut changer le type de tumeur prédit. Elle réalise trois prédictions à partir de la même coupe IRM.',
    introInputs: ['Analyse la coupe entière.', 'Analyse la zone recadrée.', 'Analyse le même recadrage avec un réseau préentraîné puis adapté aux IRM.'],
    scope: 'Hors diagnostic',
    examples: 'Choisir un exemple', upload: 'Importer une image', dataset: 'IRM de Cheng',
    exampleHint: 'Les trois modèles se lancent sur les exemples annotés.', uploadLabel: 'Tester votre IRM',
    uploadHint: 'IRM cérébrale en niveaux de gris · PNG ou JPEG', goPredictions: 'Voir les prédictions',
    gallery: 'Parcourir les neuf IRM d’exemple', galleryHint: 'Choisissez une coupe pour lancer les trois modèles. Les images sont regroupées par classe de référence.',
    external: 'Tester une IRM hors du jeu de Cheng', externalHint: 'Ouvrez le JPEG de l’atlas AFIP, enregistrez-le puis importez-le.',
    experiment: 'Reproduire l’expérience de masquage du rapport', openCase: 'Ouvrir le cas 06',
    experimentHint: 'Passez d’Original à Masqué et suivez le score du gliome.', reportExperiment: 'Rapport § F.3',
    case: 'Cas', local: 'Coupe importée', advanced: 'Outils d’analyse',
    unknown: 'Sans étiquette de référence', reference: 'Référence', whole: 'Coupe entière', crop: 'Recadrage',
    heat: 'Grad-CAM', overlay: 'Contour', occlusion: 'Masquage', visible: 'Original', hidden: 'Masqué',
    figure: 'Coupe IRM montrant l’entrée sélectionnée ou la carte d’attribution',
    originalNote: 'Le contour bleu clair délimite la région annotée par un expert.',
    inputNote: 'Cette entrée mesure 128 × 128 pixels. En mode masqué, les pixels de la zone sont mis à zéro.',
    heatNote: 'Un bleu plus marqué indique une attribution positive plus forte pour la classe prédite selon Grad-CAM.',
    localNote: 'Format accepté. Le site ne peut pas vérifier que l’image importée est une IRM cérébrale.',
    format: 'Utilisez une coupe IRM désidentifiée et en niveaux de gris, au format PNG ou JPEG. Chaque côté doit mesurer entre 128 et 4 096 px, pour un maximum de 12 Mio.',
    checkingUpload: 'Vérification du fichier…', rejectedUpload: 'Image refusée',
    privacy: 'Votre image reste dans ce navigateur. Elle n’est ni envoyée ni sauvegardée.',
    clearImage: 'Retirer l’image importée', noImage: 'Choisissez une image pour commencer.',
    draw: 'Ajuster la zone', finish: 'Annuler le tracé', reset: 'Rétablir le recadrage automatique',
    drawTip: 'Glissez sur l’image pour tracer une ellipse.',
    editTip: 'Le contour bleu indique la zone proposée. Vous pouvez l’ajuster.',
    centerTip: 'Les deux modèles utilisent un recadrage central de secours. Vous pouvez l’ajuster.',
    customTip: 'Les deux modèles utilisent la zone que vous avez tracée. Vous pouvez revenir au recadrage automatique.',
    locating: 'Préparation du recadrage automatique…', auto: 'Recadrage automatique', center: 'Recadrage central',
    reanalyze: 'Ré-analyser l’IRM',
    openCrop: 'Voir le recadrage', openWhole: 'Voir la coupe entière',
    numeric: 'Régler la zone par coordonnées', coords: ['Gauche %', 'Haut %', 'Droite %', 'Bas %'], apply: 'Appliquer la zone',
    analysis: 'Prédictions', scoreGuide: 'Chaque fiche indique la classe prédite par le modèle et son score pour cette coupe.', run: 'Réessayer', loading: 'Calcul des prédictions…',
    init: 'Chargement du labo IRM…', failure: 'Le labo n’a pas pu démarrer.', retry: 'Recharger les modèles',
    empty: 'En attente d’une prédiction', disabled: 'Tracez une zone sur l’image pour lancer ce modèle.',
    raw: 'Score', correct: 'Conforme à la référence', incorrect: 'Diffère de la référence',
    resultState: 'Prédictions disponibles.', viewHeat: 'Voir Grad-CAM',
    deltaRef: 'Écart pour la classe de référence', deltaClass: 'Écart pour la classe prédite avant masquage', linked: 'Résultats par patient',
    newUpload: 'Importer une nouvelle image', readResults: 'Comment lire ces résultats',
    readScore: 'Que signifie le pourcentage ?',
    readExample: (label, score) => `Pour cette image, le CNN de référence donne son score le plus élevé à « ${label} » (${score}). C’est la classe qu’il affiche.`,
    readScoreGuide: 'Chaque modèle répartit ses scores entre les trois types de tumeurs. Les trois pourcentages totalisent environ 100 % après arrondi. Un score élevé peut accompagner une erreur.',
    readComparison: 'Pourquoi les modèles peuvent-ils diverger ?',
    readInputs: 'Les deux CNN partagent la même architecture et ont appris séparément sur des entrées différentes. Le recadrage agrandit la zone et retire une partie du contexte. MobileNet reçoit le même recadrage. Son architecture et son entraînement diffèrent.',
    readReference: label => `La classe de référence de cet exemple est « ${label} ». La mention sur chaque fiche indique si le modèle retrouve cette classe.`,
    readImported: 'Le site vérifie le fichier. Il ne peut pas confirmer qu’il s’agit d’une IRM cérébrale ni que la classe prédite est correcte.',
    readTools: 'Masquage, Grad-CAM et résultats par patient',
    readPoints: 'Le masquage modifie les pixels à l’intérieur du contour. Comparez le score de la même classe avant et après. Passer de 40 % à 93 % représente une hausse de 53 points de pourcentage (pp).',
    readHeat: 'Grad-CAM met en évidence les zones qui appuient la prédiction actuelle du modèle. Ces zones peuvent inclure des tissus autour de la tumeur.',
    readPatients: 'L’onglet Résultats résume les performances sur les patients de l’étude. Les scores ci-dessus concernent une seule coupe.',
    readPending: 'Les résultats s’affichent dès que les modèles ont terminé.',
    readAuto: 'Les deux modèles recadrés utilisent une zone estimée automatiquement. Ils peuvent choisir la bonne classe même si la zone est mal localisée.',
    readCenter: 'La localisation était indisponible ou trop incertaine. Les modèles recadrés utilisent le centre de l’image, qui peut être éloigné de la lésion.',
    readAgree: 'Les trois modèles privilégient la même classe sur cette image.',
    readDisagree: 'Les modèles privilégient des classes différentes sur cette coupe.',
    readMasked: 'En mode Masqué, les pixels de la zone annotée sont mis à zéro. Comparez les deux scores pour une même classe afin de voir l’effet de ce changement.',
    limits: 'Les modèles n’ont pas de classe « sain ». Un score ne permet pas d’établir qu’une tumeur est présente. Cette démo est destinée à la recherche.',
    classes: ['Méningiome', 'Gliome', 'Tumeur hypophysaire'],
    models: ['CNN de référence', 'Notre CNN recadré', 'MobileNetV3-Small fine-tuné'],
    expert: 'Recadrage expert', custom: 'Zone choisie',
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
const previews = new Map();
const modelIds = ['baseline', 'crop', 'finetuned'];
const outlineColor = '#b9d8ff';
const perc = n => new Intl.NumberFormat(lang, {
  style: 'percent', minimumFractionDigits: 2, maximumFractionDigits: 2,
}).format(n);
const caseName = id => `${t.case} ${id.slice(-2)}`;
const item = () => local ?? lab?.cases.find(c => c.id === selected);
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

function uploadMessages(source) {
  return `<p class="upload-check" id="${source}-check" role="status" hidden>${t.checkingUpload}</p>
    <div class="upload-rejection" id="${source}-error" role="alert" tabindex="-1" hidden>
      <strong>${t.rejectedUpload}</strong>
      <p class="upload-reason"></p>
      <p>${t.format}</p>
    </div>`;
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
  const examples = t.classes.map((label, i) => `<optgroup label="${label}">${lab.cases.filter(c => c.label === i)
    .map(c => `<option value="${c.id}">${caseName(c.id)} · ${label}</option>`).join('')}</optgroup>`).join('');
  const gallery = t.classes.map((label, i) => `<section class="sample-group"><h3>${label}</h3><div class="sample-grid">${lab.cases.filter(c => c.label === i)
    .map(({ id }) => `<button type="button" class="sample-card" data-example="${id}" aria-label="${caseName(id)} · ${label}" aria-pressed="false">
      <img src="./engine/${id}.png" width="512" height="512" alt="" loading="lazy" decoding="async">
      <span>${caseName(id)}</span></button>`).join('')}</div></section>`).join('');
  view.innerHTML = `
    <section class="lab-intro" aria-labelledby="lab-title">
      <div class="intro-copy"><h1 id="lab-title">${t.title}</h1><p>${t.intro}</p>
        <dl class="intro-models">${t.models.map((name, i) => `<div><dt>${name}</dt><dd>${t.introInputs[i]}</dd></div>`).join('')}</dl>
        <small>${t.scope}</small>
      </div>
      <figure class="intro-scan">
        <img src="./engine/case-06.png" alt="" width="512" height="512" decoding="async">
        <figcaption>${t.dataset} <span>·</span> ${caseName('case-06')}</figcaption>
      </figure>
    </section>
    <div class="input-bar">
      <div class="input-option example-option">
        <div class="option-copy"><label for="example">${t.examples}</label><p id="example-hint">${t.exampleHint}</p></div>
        <select id="example" aria-describedby="example-hint"><option value="" disabled>${t.examples}</option>${examples}</select>
      </div>
      <div class="input-option upload-option">
        <div class="option-copy"><p class="option-title">${t.uploadLabel}</p><p>${t.uploadHint}</p></div>
        <div class="upload-actions">
          <button type="button" class="button" id="open-upload" aria-describedby="private-note"><span aria-hidden="true" class="upload-icon">↑</span>${t.upload}</button>
          <input id="slice-file" type="file" accept="image/png,image/jpeg,.png,.jpg,.jpeg" hidden>
          <button type="button" class="remove-image" id="clear-image" hidden>${t.clearImage}</button>
        </div>
        <p class="external-scan"><a href="https://upload.wikimedia.org/wikipedia/commons/a/a3/AFIP-00405558-Glioblastoma-Radiology.jpg" target="_blank" rel="noopener">${t.external} ↗</a><span>${t.externalHint}</span></p>
      </div>
      <details class="sample-gallery" id="sample-gallery"><summary>${t.gallery}</summary>
        <p>${t.galleryHint}</p><div class="sample-groups">${gallery}</div>
      </details>
      <p id="private-note" hidden>${t.format} ${t.privacy}</p>
      ${uploadMessages('upload')}
    </div>
    <div class="experiment-bar">
      <div><strong>${t.experiment}</strong><p>${t.experimentHint} <a href="./report.pdf#page=76" target="_blank" rel="noopener">${t.reportExperiment} ↗</a></p></div>
      <button type="button" class="button outline" id="open-report-case">${t.openCase}</button>
    </div>
    <div class="workspace">
      <section class="panel viewer" aria-labelledby="viewer-title">
        <div class="panel-heading viewer-header">
          <div><h2 id="viewer-title" tabindex="-1"></h2><p id="viewer-subtitle"></p></div>
          <div class="viewer-header-actions"><span class="reference" id="reference"></span>
            <button class="jump-predictions" type="button" id="jump-predictions">${t.goPredictions} <span aria-hidden="true">↓</span></button>
          </div>
        </div>
        <div class="analyze-bar" id="analyze-bar" hidden>
          <button class="button analyze-button" id="reanalyze-image" type="button">${t.reanalyze}</button>
          <p id="analyze-note" role="status"></p>
        </div>
        <div class="annotation-editor" id="annotation" hidden>
          <button class="button outline" id="preview-region" type="button">${t.openCrop}</button>
          <button class="button outline" id="draw" type="button" aria-pressed="false">${t.draw}</button>
          <button class="button outline" id="remove-region" type="button">${t.reset}</button>
          <p id="draw-tip">${t.editTip}</p>
          <details><summary>${t.numeric}</summary>
            <form id="coordinates">
              <div class="coordinate-fields">${t.coords.map((label, i) => `<label>${label}<input type="number" min="0" max="100" step=".1" required value="${bounds ? (bounds[i] * 100).toFixed(1) : [35, 35, 65, 65][i]}"></label>`).join('')}</div>
              <button class="button outline" type="submit">${t.apply}</button>
            </form>
          </details>
          <p class="notice error" id="region-error" role="alert" hidden></p>
        </div>
        <section class="viewer-analysis" aria-labelledby="analysis-tools-title">
          <h3 id="analysis-tools-title">${t.advanced}</h3>
          <div class="viewer-tools">
            ${segments(t.figure, [['whole', t.whole], ['crop', t.crop], ['heat', t.heat]], 'view')}
            <label class="annotation-toggle"><input type="checkbox" id="outline"> ${t.overlay}</label>
            ${segments(t.occlusion, [['visible', t.visible], ['hidden', t.hidden]], 'occlusion')}
          </div>
        </section>
        <div class="stage">
          <span class="stage-label" id="stage-label" hidden></span>
          <div class="frame" id="frame"><canvas width="512" height="512" id="mri" role="img" aria-label="${t.figure}"></canvas></div>
        </div>
        <p class="viewer-caption" id="caption"></p>
      </section>
      <section class="panel analysis-panel" aria-labelledby="analysis-title">
        <div class="controls">
          <h2 id="analysis-title" tabindex="-1">${t.analysis}</h2>
          <p class="score-guide">${t.scoreGuide}</p>
          <p class="notice" id="analysis-status" role="status" aria-live="polite" hidden></p>
          <button class="button outline" id="run" type="button" hidden>${t.run}</button>
        </div>
        <div class="model-results" id="outcomes"></div>
        <section class="interpretation" aria-labelledby="interpretation-title">
          <h3 id="interpretation-title">${t.readResults}</h3>
          <div class="read-step">
            <h4>${t.readScore}</h4>
            <p id="interpretation-example" hidden></p>
            <p>${t.readScoreGuide}</p>
            <p class="interpretation-limit">${t.limits}</p>
          </div>
          <div class="read-step">
            <h4>${t.readComparison}</h4>
            <p id="interpretation-state"></p>
            <p>${t.readInputs}</p>
            <p id="interpretation-crop" hidden></p>
            <p id="interpretation-reference"></p>
            <p id="interpretation-masked" hidden>${t.readMasked}</p>
          </div>
          <details class="interpretation-tools">
            <summary>${t.readTools}</summary>
            <p>${t.readPoints}</p><p>${t.readHeat}</p><p>${t.readPatients}</p>
          </details>
          <div class="interpretation-actions">
            <button type="button" class="button" id="new-upload" aria-describedby="private-note">${t.newUpload}</button>
            <a href="#results">${t.linked} →</a>
          </div>
          ${uploadMessages('new-upload')}
        </section>
      </section>
    </div>${testOverview(lab, lang)}`;
  bind();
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
    $('.upload-reason', alert).textContent = feedback?.error ? textError(feedback.error) : '';
  }
}

function modelCards() {
  const current = item();
  const maskAvailable = hasMask(current);
  return modelIds.map(id => {
    const data = outcomes[id];
    const result = data?.[masked ? 'hidden' : 'visible'];
    const matches = result && current?.label != null && result.predicted === current.label;
    const scoring = result ? `<div class="prediction"><strong>${t.classes[result.predicted]}</strong>${current.label == null ? '' :
      `<span class="outcome ${matches ? '' : 'diff'}">${matches ? t.correct : t.incorrect}</span>`}</div>${t.classes.map((label, k) =>
        `<div class="score-row${result.predicted === k ? ' winning' : ''}"><span>${label}</span><meter aria-label="${label} · ${t.raw}" min="0" max="1" value="${result.probabilities[k]}"></meter><span>${perc(result.probabilities[k])}</span></div>`).join('')}` :
      `<p class="prediction">${locating ? t.locating : id !== 'baseline' && !maskAvailable ? t.disabled : t.empty}</p>`;
    const delta = data?.change;
    const value = delta ? (delta.referenceDelta ?? delta.originalClassDelta) * 100 : null;
    const target = current?.label ?? data?.visible?.predicted;
    const change = delta ? `<p class="model-comparison"><strong>${t.classes[target]} · ${t.raw}</strong>
      <span>${t.visible} ${perc(data.visible.probabilities[target])} → ${t.hidden} ${perc(data.hidden.probabilities[target])}</span>
      <span>${delta.referenceDelta == null ? t.deltaClass : t.deltaRef} ${new Intl.NumberFormat(lang, { signDisplay: 'always', minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)} pp</span></p>` : '';
    return `<article class="model-card" data-model="${id}">
       <div class="model-top"><h3>${modelName(id)}</h3><small>${id === 'baseline' ? t.whole : local ? t[cropSource ?? 'auto'] : t.expert}</small></div>
       ${scoring}${result ? `<div class="model-actions"><button type="button" data-heat="${id}" aria-pressed="${mode === 'heat' && heatModel === id}">${t.viewHeat}</button></div>${change}` : ''}
     </article>`;
  }).join('');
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
  $('#viewer-title').textContent = local ? t.local : caseName(selected);
  $('#viewer-subtitle').textContent = local ? `${local.width} × ${local.height} px` : t.dataset;
  $('#reference').textContent = current?.label == null ? t.unknown : `${t.reference} · ${t.classes[current.label]}`;
  $('#run').hidden = !notice?.error;
  $('#run').disabled = !current || pending;
  $('#run').ariaBusy = String(pending);
  const status = $('#analysis-status');
  status.textContent = locating ? t.locating : pending ? t.loading : notice?.error ? notice.error : notice?.ready ? t.resultState : '';
  status.hidden = !status.textContent;
  status.classList.toggle('error', Boolean(notice?.error));
  status.classList.toggle('status-sr', !pending && Boolean(notice?.ready));
  $('#outcomes').innerHTML = modelCards();
  const target = masked ? 'hidden' : 'visible';
  const baseline = outcomes.baseline?.[target];
  $('#interpretation-example').hidden = !baseline;
  $('#interpretation-example').textContent = baseline ?
    t.readExample(t.classes[baseline.predicted], perc(baseline.probabilities[baseline.predicted])) : '';
  $('#interpretation-reference').textContent = current?.label == null ? t.readImported : t.readReference(t.classes[current.label]);
  const predictions = modelIds.map(id => outcomes[id]?.[target]?.predicted);
  const allPredicted = predictions.every(Number.isInteger);
  const state = allPredicted ? (new Set(predictions).size === 1 ? t.readAgree : t.readDisagree) :
    locating ? t.locating : notice?.error ? '' : t.readPending;
  $('#interpretation-state').textContent = state;
  $('#interpretation-state').hidden = !state;
  const cropNote = cropSource === 'auto' ? t.readAuto : cropSource === 'center' ? t.readCenter : '';
  $('#interpretation-crop').textContent = cropNote;
  $('#interpretation-crop').hidden = !cropNote;
  $('#interpretation-masked').hidden = !masked || !allPredicted;
  drawViewer();
}

function paintPixels(ctx, pixels, rectangle, heatmap) {
  const size = lab.size;
  const image = new ImageData(size, size);
  for (let i = 0; i < pixels.length; i++) {
    const p = pixels[i];
    const h = heatmap ? heatmap[i] / 255 : 0;
    const opacity = h * .72;
    image.data[4 * i] = p * (1 - opacity) + 53 * opacity;
    image.data[4 * i + 1] = p * (1 - opacity) + 123 * opacity;
    image.data[4 * i + 2] = p * (1 - opacity) + 228 * opacity;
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
  ctx.strokeStyle = outlineColor;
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
  ctx.fillStyle = '#101722';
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
      ctx.strokeStyle = outlineColor;
      ctx.lineWidth = 3;
      ctx.stroke();
    }
    caption.textContent = local ? t.localNote : t.originalNote;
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
  if (!local) return;
  previews.delete(local.preview);
  releaseSlice(local);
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
  if (attempt !== importing) { releaseSlice(imported); return; }
  removeLocal();
  local = imported;
  resetRun();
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
  const include = maskAvailable ? modelIds : ['baseline'];
  const targets = maskAvailable ? (masked ? ['hidden', 'visible'] : ['visible', 'hidden']) : ['visible'];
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
    notice = failed ? { error: textError(failed.reason) } : { ready: true };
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
  $('#example').onchange = event => chooseExample(event.target.value);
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

function chooseExample(id) {
  selected = id;
  removeLocal();
  resetRun();
  run();
}

function clickLab(event) {
  const button = event.target.closest('button');
  if (!button || page() !== 'lab') return;
  const action = button.dataset;
  if (action.example) {
    chooseExample(action.example);
    $('#sample-gallery').open = false;
    $('#viewer-title').focus();
  } else if (action.view) {
    mode = action.view;
    if (mode === 'heat' && !outcomes[heatModel]) heatModel = Object.keys(outcomes)[0];
    drawing = false;
    refresh();
  } else if (action.occlusion) {
    masked = action.occlusion === 'hidden';
    drawing = false;
    run();
  } else if (action.heat) {
    heatModel = action.heat;
    mode = 'heat';
    refresh();
    $([ '[data-heat="', heatModel, '"]' ].join(''))?.focus();
  } else if (button.id === 'run') run();
  else if (button.id === 'reanalyze-image' && local && !locating && !pending) {
    cached.delete(local);
    outcomes = {};
    run();
  }
  else if (button.id === 'open-upload' || button.id === 'new-upload') {
    uploadSource = button.id === 'new-upload' ? 'new-upload' : 'upload';
    $('#slice-file').click();
  }
  else if (button.id === 'open-report-case') {
    chooseExample(reportCase);
    $('[data-occlusion="hidden"]').focus();
  }
  else if (button.id === 'jump-predictions') $('#analysis-title').focus();
  else if (button.id === 'clear-image') {
    removeLocal();
    $('#example').focus();
    run();
  }
  else if (button.id === 'remove-region' && automatic) applyBounds(automatic.bounds, automatic.source);
  else if (button.id === 'preview-region') {
    mode = mode === 'crop' ? 'whole' : 'crop';
    drawing = false;
    refresh();
  }
  else if (button.id === 'draw') {
    drawing = !drawing;
    mode = 'whole';
    masked = false;
    run();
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
  if (page() === 'lab' && lab && !pending && !Object.keys(outcomes).length) run();
});
window.addEventListener('pagehide', event => {
  if (!event.persisted) { removeLocal(); lab?.dispose(); }
});
start();

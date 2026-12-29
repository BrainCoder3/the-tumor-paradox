import { MODEL_IDS } from './comparison.js';

// Aggregate patient results come from the same export as the inference weights.
const content = {
  en: {
    classes: ['Meningioma', 'Glioma', 'Pituitary tumor'],
    models: ['Baseline CNN', 'Cropped CNN', 'Fine-tuned MobileNetV3-Small'],
    inputs: ['Whole slice', 'Expert crop', 'Expert crop'],
    results: 'Study results',
    title: 'Three models, 35 test patients',
    intro: 'Appendix F compares the same 35 test patients and 420 slices across all three models. For each patient, we average class probabilities across their slices before choosing a label.',
    matrices: 'Confusion matrices',
    direction: 'Read across a row to see which labels the model assigned to patients with the same reference diagnosis.',
    unit: 'Matrix values',
    units: ['Patients', 'Row %'],
    changed: ['Showing patient counts.', 'Showing percentages within each reference class.'],
    actual: 'Reference',
    predicted: 'Predicted',
    correct: 'Correct',
    error: 'Error',
    none: 'No incorrect classifications',
    accuracy: 'Accuracy',
    f1: 'Macro F1',
    testOverview: 'Model scores on the internal test', model: 'Model', testDetails: 'View the test results',
    testContext: 'The 420 slices come from 35 test patients. The crop models were evaluated using expert annotations.',
    best: (model, f1, correct, patients) => `${model} scored highest on this test, with a macro F1 of ${f1} and ${correct} of ${patients} patients classified correctly.`,
    key: 'The diagonal shows correct classifications. Striped cells mark errors.',
    macro: 'Macro F1 averages the F1 score for each tumor type. F1 combines precision and recall. Accuracy is the share of patients classified correctly.',
    read: 'What changed?',
    finding: 'The compact CNN made four errors on whole slices and three on expert crops. The fine-tuned MobileNet missed one meningioma, labeling it as a pituitary tumor.',
    tied: 'The earlier and progressive MobileNet schedules agreed on all 35 patient labels. Progressive training matched the earlier score. Both runs used a previously explored test set.',
    compare: 'Why does the report also mention 47 patients?',
    cohort: 'The original study and the short native-resolution replication used 186 development patients and 47 test patients. The three models here used 163 for training, 35 for validation and 35 for testing. Of those 47 historical test patients, 33 were in this compact study’s training group, 10 in its validation group and four in its test group. Comparing scores across these protocols cannot establish which model generalizes better.',
    method: 'Study method',
    methodTitle: 'What can the model see?',
    methodIntro: 'Follow the same MRI slice from the original field of view to an expert crop, then hide the annotated tumor to see what remains.',
    source: 'Whole slice',
    crop: 'Expert crop',
    masked: 'Masked crop',
    example: 'Choose a reference class',
    caption: 'The square marks the crop. All three views show the same slice. The expert annotation determines the crop before masking.',
    patients: 'Patient split',
    roles: ['Training', 'Validation', 'Test'],
    slices: 'slices',
    people: 'patients',
    methodSteps: [
      ['Keep each patient together', 'The dataset contains 3,064 contrast-enhanced T1 MRI slices from 233 patients. All slices for one patient stay in a single group. We selected checkpoints using validation scores.'],
      ['Change the input', 'The baseline CNN receives a whole slice. A second CNN with the same architecture receives a square crop around the expert mask, with a 20% margin on each side. Both inputs are resized to 128 × 128 pixels.'],
      ['Fine-tune MobileNetV3-Small', 'Starting with ImageNet weights, we trained only the classifier for two epochs. Then we updated the last feature blocks more slowly than the classifier. Validation macro F1 first peaked at the fourth of six fine-tuning epochs.'],
      ['Inspect the prediction', 'Grad-CAM highlights regions supporting the predicted class. The maps start at 16 × 16 for the CNNs and 4 × 4 for MobileNet, so boundaries are coarse. Masking sets the annotated pixels to zero and runs the model again. The outline and surrounding tissue can still offer clues.'],
    ],
    limit: 'Research use only',
    caution: 'All study examples contain a tumor. The three-model comparison uses expert annotations for its crops. When you import a slice, the lab estimates a crop. Table F.1 does not measure the accuracy of that workflow. A heatmap cannot establish the cause of a decision. For research use only.',
    sources: 'Sources',
    dataset: 'Jun Cheng · Brain tumor dataset (v8)',
    paper: 'Selvaraju et al. · Grad-CAM',
    pdf: 'Report · Appendix F',
    goLab: 'Try the models',
    goResults: 'Compare results',
    goMethod: 'Explore the method',
  },
  fr: {
    classes: ['Méningiome', 'Gliome', 'Tumeur hypophysaire'],
    models: ['CNN de référence', 'CNN recadré', 'MobileNetV3-Small fine-tuné'],
    inputs: ['Coupe entière', 'Recadrage expert', 'Recadrage expert'],
    results: 'Résultats de l’étude',
    title: 'Trois modèles, 35 patients de test',
    intro: 'L’annexe F compare les trois modèles sur les mêmes 35 patients et 420 coupes de test. Pour chaque patient, on moyenne les probabilités prédites sur ses coupes avant de choisir une classe.',
    matrices: 'Matrices de confusion',
    direction: 'Lis chaque ligne pour voir comment le modèle a classé les patients qui partagent le même diagnostic de référence.',
    unit: 'Valeurs des matrices',
    units: ['Patients', '% par ligne'],
    changed: ['Affichage du nombre de patients.', 'Affichage du pourcentage au sein de chaque classe de référence.'],
    actual: 'Référence',
    predicted: 'Prédiction',
    correct: 'Correct',
    error: 'Erreur',
    none: 'Aucune classification erronée',
    accuracy: 'Exactitude',
    f1: 'F1 macro',
    testOverview: 'Scores des modèles sur le test interne', model: 'Modèle', testDetails: 'Voir les résultats détaillés',
    testContext: 'Le test porte sur 420 coupes de 35 patients. Les deux modèles recadrés ont été évalués avec les annotations expertes.',
    best: (model, f1, correct, patients) => `${model} obtient le meilleur F1 macro sur ce test (${f1}), avec ${correct} patients bien classés sur ${patients}.`,
    key: 'La diagonale indique les classifications correctes. Les cases hachurées signalent les erreurs.',
    macro: 'Le F1 macro est la moyenne du score F1 des trois classes. Le F1 combine précision et rappel. L’exactitude est la proportion de patients correctement classés.',
    read: 'Qu’est-ce qui a changé ?',
    finding: 'Le CNN compact a fait quatre erreurs sur les coupes entières et trois après recadrage. MobileNet a confondu un méningiome avec une tumeur hypophysaire.',
    tied: 'Les deux méthodes d’ajustement de MobileNet ont donné les mêmes décisions pour les 35 patients. Le dégel progressif a égalé le score précédent. Nous avions déjà exploré ce groupe de test.',
    compare: 'Pourquoi le rapport parle-t-il aussi de 47 patients ?',
    cohort: 'L’étude initiale et la réplication courte en résolution native ont utilisé 186 patients pour le développement et 47 pour le test. Ici, les trois modèles utilisent 163 patients pour l’entraînement, 35 pour la validation et 35 pour le test. Parmi les 47 patients du test historique, 33 étaient dans le groupe d’entraînement de l’étude compacte, 10 dans sa validation et quatre dans son test. Comparer les scores de ces deux protocoles ne permet pas de déterminer quel modèle généralise le mieux.',
    method: 'Méthode de l’étude',
    methodTitle: 'Que voit le modèle ?',
    methodIntro: 'Observe la même coupe IRM en entier, puis après recadrage autour de la tumeur. La dernière vue montre les informations qui restent après masquage.',
    source: 'Coupe entière',
    crop: 'Recadrage expert',
    masked: 'Zone masquée',
    example: 'Choisir une classe de référence',
    caption: 'Le carré indique la zone recadrée. Les trois vues montrent la même coupe. L’annotation de l’expert détermine le recadrage avant le masquage.',
    patients: 'Répartition par patient',
    roles: ['Entraînement', 'Validation', 'Test'],
    slices: 'coupes',
    people: 'patients',
    methodSteps: [
      ['Regrouper les coupes par patient', 'Le jeu de données contient 3 064 coupes IRM pondérées en T1 avec contraste pour 233 patients. Toutes les coupes d’une personne restent dans un seul groupe. Le score de validation détermine les poids retenus.'],
      ['Changer la région analysée', 'Le premier CNN reçoit la coupe entière. Un second CNN de même architecture reçoit une image carrée autour de la tumeur annotée, avec une marge de 20 % de chaque côté. Les deux entrées mesurent 128 × 128 pixels.'],
      ['Ajuster MobileNetV3-Small', 'À partir des poids ImageNet, nous avons entraîné la couche de classification seule pendant deux époques. Puis nous avons dégelé les derniers blocs avec un taux d’apprentissage plus faible que celui du classifieur. Le F1 macro de validation a atteint son maximum dès la quatrième des six époques de cette phase.'],
      ['Examiner la prédiction', 'Grad-CAM met en évidence les zones qui soutiennent la classe prédite. La carte initiale mesure 16 × 16 pour les CNN et 4 × 4 pour MobileNet. Les contours restent donc approximatifs. Le masquage met les pixels annotés à zéro avant de relancer le modèle. La forme du masque et les tissus voisins peuvent encore donner des indices.'],
    ],
    limit: 'Usage réservé à la recherche',
    caution: 'Tous les exemples de l’étude contiennent une tumeur. La comparaison des trois modèles utilise des recadrages experts. Quand vous importez une coupe, le site estime une zone. Le tableau F.1 ne mesure pas les performances de ce parcours. Une carte de chaleur ne permet pas d’établir la cause d’une décision. Usage de recherche uniquement.',
    sources: 'Sources',
    dataset: 'Jun Cheng · Jeu de données sur les tumeurs cérébrales (v8)',
    paper: 'Selvaraju et al. · Grad-CAM',
    pdf: 'Rapport de l’étude (PDF)',
    goLab: 'Tester les modèles',
    goResults: 'Comparer les résultats',
    goMethod: 'Explorer la méthode',
  },
};

function heading(kicker, title, lead) {
  return `<header class="study-intro">
    <p class="study-kicker">${kicker}</p>
    <h1>${title}</h1>
    <p>${lead}</p>
  </header>`;
}

function switcher(label, options) {
  return `<div role="group" class="study-switch" aria-label="${label}">
    ${options.map((name, index) => `<button type="button" data-study-index="${index}" aria-pressed="${index === 0}">${name}</button>`).join('')}
  </div>`;
}

function onChange(element, update) {
  const buttons = element.querySelectorAll('[data-study-index]');
  for (const button of buttons) {
    button.addEventListener('click', () => {
      for (const option of buttons) option.setAttribute('aria-pressed', String(option === button));
      update(Number(button.dataset.studyIndex));
    });
  }
  update(0);
}

function matrix(model, index, t, percent) {
  const cells = model.confusion.map((row, actual) => {
    const total = row.reduce((a, b) => a + b, 0);
    const values = row.map((count, predicted) => {
      const share = count / total;
      const kind = actual === predicted ? 'hit' : count ? 'miss' : 'empty';
      const label = percent ? percent(share) : count;
      return `<td class="study-${kind}" data-study-level="${Math.ceil(share * 4)}">
        <span class="study-sr">${actual === predicted ? t.correct : count ? t.error : t.none} · </span>
        <span class="study-cell-value">${label}</span></td>`;
    });
    return `<tr><th scope="row">${t.classes[actual]}</th>${values.join('')}</tr>`;
  });
  const columns = t.classes.map(name => `<th scope="col" title="${name}">
    <span aria-hidden="true">${name[0]}</span><span class="study-sr">${t.predicted} · ${name}</span></th>`);
  return `<table class="study-matrix">
    <caption class="study-sr">${t.matrices} · ${t.models[index]} · ${percent ? t.units[1] : t.units[0]}</caption>
    <thead><tr><th scope="col">${t.actual} ↓</th><th colspan="3">${t.predicted} →</th></tr>
      <tr><td></td>${columns.join('')}</tr></thead>
    <tbody>${cells.join('')}</tbody>
  </table>`;
}

const scorePercent = lang => new Intl.NumberFormat(lang, {
  style: 'percent', minimumFractionDigits: 2, maximumFractionDigits: 2,
}).format;
const studyModels = lab => MODEL_IDS.map(id => lab.models.find(model => model.id === id));

function bestResult(models, t, percent) {
  const best = models.reduce((leader, model) => model.macroF1 > leader.macroF1 ? model : leader);
  return `<p class="test-best">${t.best(t.models[models.indexOf(best)], percent(best.macroF1), best.correct, best.patients)}</p>`;
}

export function testOverview(lab, lang) {
  const t = content[lang];
  const models = studyModels(lab);
  const percent = scorePercent(lang);
  return `<section class="panel test-overview" aria-labelledby="test-overview-title">
    <div class="test-overview-heading"><h2 id="test-overview-title">${t.testOverview}</h2>
      <a href="#results">${t.testDetails} →</a></div>
    <p id="test-overview-context">${t.testContext}</p>
    <table aria-labelledby="test-overview-title" aria-describedby="test-overview-context">
      <thead><tr><th scope="col">${t.model}</th><th scope="col">${t.accuracy}</th><th scope="col">${t.f1}</th></tr></thead>
      <tbody>${models.map((model, index) => `<tr><th scope="row">${t.models[index]}</th>
        <td>${percent(model.correct / model.patients)} <small>(${model.correct}/${model.patients})</small></td>
        <td>${percent(model.macroF1)}</td></tr>`).join('')}</tbody>
    </table>
    ${bestResult(models, t, percent)}
  </section>`;
}

function renderResults(element, lang, t, lab) {
  const percent = scorePercent(lang);
  const rowPercent = value => value.toLocaleString(lang, {
    style: 'percent', maximumFractionDigits: 1,
  });
  const models = studyModels(lab);
  const cards = models.map((model, index) => `<article class="study-card">
    <p class="study-kicker">${t.inputs[index]}</p>
    <h3>${t.models[index]}</h3>
    <dl class="study-metrics">
      <div><dt>${t.f1}</dt><dd>${percent(model.macroF1)}</dd></div>
      <div><dt>${t.accuracy}</dt><dd>${percent(model.correct / model.patients)}</dd></div>
      <div><dt>${t.correct}</dt><dd>${model.correct}/${model.patients}</dd></div>
    </dl>
    <div data-study-matrix></div>
  </article>`);
  element.innerHTML = `<div class="study" lang="${lang}">
    ${heading(t.results, t.title, t.intro)}
    ${bestResult(models, t, percent)}
    <section class="study-compare">
      <div class="study-toolbar">
        <h2>${t.matrices}</h2>
        ${switcher(t.unit, t.units)}
      </div>
      <p class="study-reader">${t.direction} ${t.key}</p>
      <div class="study-grid">${cards.join('')}</div>
      <div class="study-sr" role="status"></div>
      <p class="study-note">${t.macro}</p>
    </section>
    <div class="study-findings">
      <section><h2>${t.read}</h2><p>${t.finding}</p><p>${t.tied}</p></section>
      <section><h2>${t.compare}</h2><p>${t.cohort}</p></section>
    </div>
    ${resources(t, 'results')}
  </div>`;
  onChange(element, index => {
    element.querySelectorAll('[data-study-matrix]').forEach((matrixNode, i) => {
      matrixNode.innerHTML = matrix(models[i], i, t, index === 1 ? rowPercent : null);
    });
    element.querySelector('[role="status"]').textContent = t.changed[index];
  });
}

function resources(t, section) {
  return `<nav class="study-links" aria-label="${t.sources}">
    <a href="#lab">${t.goLab}</a>
    ${section === 'results' ? `<a href="#method">${t.goMethod}</a>` : `<a href="#results">${t.goResults}</a>`}
    <a href="./report.pdf#page=74" target="_blank" rel="noopener">${t.pdf} ↗</a>
  </nav>`;
}

function drawSlice(canvas, sample, size, index) {
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(size, size);
  const pixels = index === 0 ? sample.full : sample.roi;
  for (let i = 0; i < pixels.length; i++) {
    const value = index === 2 && sample.roiMask[i] ? 0 : pixels[i];
    const pixel = i * 4;
    image.data[pixel] = value;
    image.data[pixel + 1] = value;
    image.data[pixel + 2] = value;
    image.data[pixel + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
  if (index === 0) {
    const [x, y, width] = sample.box.map(n => n * size);
    ctx.strokeStyle = '#b9d8ff';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x, y, width, width);
  }
}

function renderMethod(element, lang, t, lab) {
  const number = n => n.toLocaleString(lang);
  const steps = t.methodSteps.map(([title, detail], index) => `<article>
    <h2>${title}</h2><p>${detail}</p>
    ${index === 0 ? `<dl class="study-split" aria-label="${t.patients}">
      ${[[163, 2150], [35, 494], [35, 420]].map(([patients, slices], i) =>
        `<div><dt>${t.roles[i]}</dt><dd>${patients} ${t.people}<small>${number(slices)} ${t.slices}</small></dd></div>`).join('')}
    </dl>` : ''}
  </article>`);
  element.innerHTML = `<div class="study" lang="${lang}">
    ${heading(t.method, t.methodTitle, t.methodIntro)}
    <div class="study-method">
      <figure class="study-diagram">
        ${switcher(t.example, t.classes)}
        <div class="study-images">${[t.source, t.crop, t.masked].map(name =>
          `<div><canvas role="img" aria-label="${name}"></canvas><span>${name}</span></div>`).join('')}</div>
        <figcaption>${t.caption}</figcaption>
        <span class="study-sr" role="status"></span>
      </figure>
      <div class="study-steps">${steps.join('')}</div>
    </div>
    <aside class="study-caution"><h2>${t.limit}</h2><p>${t.caution}</p></aside>
    <div class="study-references">
      <h2>${t.sources}</h2>
      <a href="https://figshare.com/articles/dataset/brain_tumor_dataset/1512427/8" target="_blank" rel="noopener noreferrer">${t.dataset} ↗</a>
      <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0 ↗</a>
      <a href="https://arxiv.org/abs/1610.02391" target="_blank" rel="noopener noreferrer">${t.paper} ↗</a>
    </div>
    ${resources(t, 'method')}
  </div>`;
  onChange(element, label => {
    const example = lab.cases.find(item => item.label === label);
    element.querySelectorAll('canvas').forEach((canvas, i) => drawSlice(canvas, example, lab.size, i));
    element.querySelector('[role="status"]').textContent = t.classes[label];
  });
}

export function renderStudy(element, section, lang, lab) {
  const t = content[lang];
  if (section === 'results') renderResults(element, lang, t, lab);
  else if (section === 'method') renderMethod(element, lang, t, lab);
  else throw new RangeError('Unknown study section.');
}

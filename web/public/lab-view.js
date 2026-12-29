export function caseName(id, t) {
  return `${t.case} ${id.slice(-2)}`;
}

function segments(label, values, attribute) {
  return `<div class="segments" role="group" aria-label="${label}">${values.map(([key, title]) =>
    `<button type="button" data-${attribute}="${key}" aria-pressed="false">${title}</button>`).join('')}</div>`;
}

function uploadMessages(t, source) {
  return `<p class="upload-check" id="${source}-check" role="status" hidden>${t.checkingUpload}</p>
    <div class="upload-rejection" id="${source}-error" role="alert" tabindex="-1" hidden>
      <strong>${t.rejectedUpload}</strong>
      <p class="upload-reason"></p>
      <p>${t.format}</p>
    </div>`;
}

function introMarkup(t) {
  return `
    <section class="lab-intro" aria-labelledby="lab-title">
      <div class="intro-copy"><h1 id="lab-title">${t.title}</h1><p>${t.intro}</p>
        <dl class="intro-models">${t.models.map((name, i) => `<div><dt>${name}</dt><dd>${t.introInputs[i]}</dd></div>`).join('')}</dl>
        <small>${t.scope}</small>
      </div>
      <figure class="intro-scan">
        <img src="./engine/case-06.png" alt="" width="512" height="512" decoding="async">
        <figcaption>${t.dataset} <span>·</span> ${caseName('case-06', t)}</figcaption>
      </figure>
    </section>`;
}

function inputMarkup(t, cases) {
  const examples = t.classes.map((label, i) => `<optgroup label="${label}">${cases.filter(c => c.label === i)
    .map(c => `<option value="${c.id}">${caseName(c.id, t)} · ${label}</option>`).join('')}</optgroup>`).join('');
  const gallery = t.classes.map((label, i) => `<section class="sample-group"><h3>${label}</h3><div class="sample-grid">${cases.filter(c => c.label === i)
    .map(({ id }) => `<button type="button" class="sample-card" data-example="${id}" aria-label="${caseName(id, t)} · ${label}" aria-pressed="false">
      <img src="./engine/${id}.png" width="512" height="512" alt="" loading="lazy" decoding="async">
      <span>${caseName(id, t)}</span></button>`).join('')}</div></section>`).join('');
  return `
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
      ${uploadMessages(t, 'upload')}
    </div>`;
}

function experimentMarkup(t) {
  return `
    <div class="experiment-bar">
      <div><strong>${t.experiment}</strong><p>${t.experimentHint} <a href="./report.pdf#page=76" target="_blank" rel="noopener">${t.reportExperiment} ↗</a></p></div>
      <button type="button" class="button outline" id="open-report-case">${t.openCase}</button>
    </div>`;
}

function viewerMarkup(t, bounds) {
  return `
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
      </section>`;
}

function predictionsMarkup(t) {
  return `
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
          ${uploadMessages(t, 'new-upload')}
        </section>
      </section>`;
}

export function labMarkup(t, cases, bounds) {
  return `${introMarkup(t)}${inputMarkup(t, cases)}${experimentMarkup(t)}
    <div class="workspace">${viewerMarkup(t, bounds)}${predictionsMarkup(t)}</div>`;
}

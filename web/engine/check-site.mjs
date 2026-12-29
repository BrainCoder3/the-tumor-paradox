// The same end-to-end checks can run against the build or the deployed origin.
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(resolve(process.argv[2] || '.', 'package.json'));
const { chromium } = require('playwright-core');
const local = !process.argv[3] || process.argv[3] === '-';
const base = fileURLToPath(new URL('../dist/', import.meta.url));
const types = {
  '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.json': 'application/json',
  '.png': 'image/png', '.bin': 'application/octet-stream', '.woff2': 'font/woff2', '.svg': 'image/svg+xml',
  '.pdf': 'application/pdf',
};
const config = JSON.parse(await readFile(new URL('../../vercel.json', import.meta.url), 'utf8'));
const headers = Object.fromEntries(config.headers[0].headers.map(({ key, value }) => [key, value]));
const server = local ? createServer(async (request, response) => {
  const path = new URL(request.url, 'http://127.0.0.1').pathname;
  const target = resolve(base, '.' + (path === '/' ? '/index.html' : path));
  if (!target.startsWith(base.endsWith(sep) ? base : base + sep)) return response.writeHead(404).end();
  try {
    const data = await readFile(target);
    response.writeHead(200, { 'Content-Type': types[extname(target)], ...headers }).end(data);
  } catch {
    response.writeHead(404).end();
  }
}) : null;
if (server) await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const origin = server ? `http://127.0.0.1:${server.address().port}` : new URL(process.argv[3]).origin;
const artifact = process.argv[4];
let browser;

try {
  const executablePath = process.env.BROWSER_EXE;
  browser = await chromium.launch({ headless: true, ...(executablePath ? { executablePath } : { channel: 'msedge' }) });
  const context = await browser.newContext({ viewport: { width: 1440, height: 1060 }, serviceWorkers: 'block' });
  const finalOrigin = new URL(origin).origin;
  const errors = [];
  const uploads = [];
  const externalRequests = [];
  await context.route('**/*', route => {
    const request = route.request();
    if (!['GET', 'HEAD'].includes(request.method())) {
      uploads.push(request.method());
      return route.abort();
    }
    if (new URL(request.url()).origin !== finalOrigin) {
      externalRequests.push(new URL(request.url()).origin);
      return route.abort();
    }
    return route.continue();
  });
  const page = await context.newPage();
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => {
    if (message.type() === 'error' && /violat|content security policy/i.test(message.text())) errors.push(message.text());
  });
  const response = await page.goto(origin, { waitUntil: 'domcontentloaded' });
  assert.equal(response.status(), 200);
  assert.match(response.headers()['content-security-policy'], /img-src 'self' blob:/);
  assert.equal(await page.locator('h1').innerText(), 'Understanding MRI predictions');
  assert.equal(await page.locator('.intro-models dt').count(), 3);
  const examples = page.locator('#example');
  const predictions = model => page.locator(`[data-model="${model}"] meter`);
  const winningScore = model => page.locator(`[data-model="${model}"] .winning meter`);
  const allPredictions = async () => {
    for (const model of ['baseline', 'crop', 'finetuned']) {
      await winningScore(model).waitFor({ timeout: 45000 });
      assert.equal(await predictions(model).count(), 3);
    }
  };
  const allComparisons = async () => {
    for (const model of ['baseline', 'crop', 'finetuned']) {
      await page.locator(`[data-model="${model}"] .model-comparison`).waitFor({ timeout: 45000 });
    }
  };
  await allPredictions();
  await allComparisons();
  const comparison = page.locator('[data-model="crop"] .model-comparison');
  assert.match(await comparison.innerText(), /Original 40\.53% → Masked 92\.84%/);
  assert.equal(await page.locator('[data-occlusion="visible"]').getAttribute('aria-pressed'), 'true');
  const testScores = page.locator('.test-overview');
  assert.equal(await testScores.locator('tbody tr').count(), 3);
  for (const value of ['88.57%', '91.43%', '97.14%', '89.25%', '91.33%', '96.91%']) {
    assert.ok((await testScores.locator('table').innerText()).includes(value), value);
  }
  assert.match(await testScores.locator('.test-best').innerText(), /Fine-tuned MobileNetV3-Small.*96\.91%.*34 of 35/);
  assert.match(await page.locator('#interpretation-state').innerText(), /favor different classes/);
  assert.match(await page.locator('#interpretation-example').innerText(), /Glioma.*97\.53%/);
  assert.match(await page.locator('#interpretation-reference').innerText(), /Glioma.*reference/);
  await page.locator('.interpretation-tools summary').click();
  assert.match(await page.locator('.interpretation-tools').innerText(), /53 percentage points/);
  assert.equal(await examples.locator('option[value^="case-"]').count(), 9);
  assert.equal(await examples.inputValue(), 'case-06');
  const gallery = page.locator('#sample-gallery');
  await gallery.locator('summary').click();
  assert.equal(await gallery.locator('.sample-group').count(), 3);
  assert.equal(await gallery.locator('.sample-card img').count(), 9);
  assert.equal(await gallery.locator('[data-example="case-06"]').getAttribute('aria-pressed'), 'true');
  if (artifact) await gallery.screenshot({ path: artifact + '-gallery.png' });
  await gallery.locator('[data-example="case-05"]').click();
  await allPredictions();
  assert.equal(await gallery.evaluate(element => element.open), false);
  assert.equal(await examples.inputValue(), 'case-05');
  assert.match(await page.locator('#viewer-title').innerText(), /Case 05/);
  await examples.selectOption('case-06');
  await allPredictions();
  assert.equal(await page.locator('[data-view="crop"]').isVisible(), true);
  await page.locator('#open-report-case').click();
  assert.match(await page.locator('[data-model="crop"] .prediction').innerText(), /Meningioma/);
  await page.locator('[data-occlusion="hidden"]').click();
  await allPredictions();
  assert.match(await page.locator('[data-model="crop"] .prediction').innerText(), /Glioma/);
  assert.match(await page.locator('#interpretation-masked').innerText(), /set to zero/);
  assert.match(await page.locator('[data-model="crop"] .model-comparison').innerText(), /Original 40\.53% → Masked 92\.84%/);
  assert.match(await page.locator('[data-model="crop"] .model-comparison').innerText(), /\+52\.31 pp/);
  await page.locator('[data-heat="crop"]').click();
  assert.match(await page.locator('#caption').innerText(), /Grad-CAM/);
  await page.locator('[data-occlusion="visible"]').click();
  await page.locator('[data-view="whole"]').click();
  if (artifact) await page.screenshot({ path: artifact + '-lab.png', fullPage: true });

  await page.locator('[data-route="results"]').click();
  await page.locator('.study-matrix').first().waitFor();
  assert.equal(await page.locator('.study-matrix').count(), 3);
  const results = await page.locator('#content').innerText();
  for (const value of ['420 slices', '31/35', '32/35', '34/35', '89.25%', '91.33%', '96.91%']) assert.ok(results.includes(value), value);
  await page.locator('[data-route="method"]').click();
  await page.locator('.study-images canvas').first().waitFor();
  assert.equal(await page.locator('.study-images canvas').count(), 3);

  await page.locator('[data-route="lab"]').click();
  const request = await context.request.get(origin + '/engine/case-06.png');
  assert.equal(request.status(), 200);
  const bytes = await request.body();
  async function chooseFile(button, file) {
    const [chooser] = await Promise.all([
      page.waitForEvent('filechooser'),
      page.locator(button).click(),
    ]);
    await chooser.setFiles(file);
  }
  await chooseFile('#new-upload', process.env.MRI_EXTERNAL_FIXTURE || { name: 'fixture.png', mimeType: 'image/png', buffer: bytes });
  assert.match(await page.locator('.external-scan a').getAttribute('href'), /AFIP-00405558-Glioblastoma-Radiology\.jpg$/);
  await page.locator('#clear-image').waitFor();
  assert.equal(await examples.inputValue(), '');
  await allPredictions();
  await allComparisons();
  const reanalyze = page.locator('#reanalyze-image[aria-disabled="false"]');
  await reanalyze.waitFor();
  await Promise.all([
    page.locator('#reanalyze-image[aria-disabled="true"]').waitFor(),
    reanalyze.click(),
  ]);
  await reanalyze.waitFor({ timeout: 45000 });
  await allPredictions();
  const inputType = page.locator('[data-model="crop"] .model-top small');
  assert.match(await inputType.innerText(), /Automatic crop|Central crop/);
  if (process.env.MRI_EXTERNAL_FIXTURE) console.log(`External image: ${await inputType.innerText()}.`);
  assert.equal(await page.locator('#remove-region').isEnabled(), false);
  assert.match(await page.locator('#reference').innerText(), /No reference label/);
  assert.match(await page.locator('#interpretation-reference').innerText(), /cannot verify.*brain MRI/);
  assert.match(await page.locator('#private-note').innerText(), /stays in this browser/);
  const colorPng = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 128;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#ff0000';
    ctx.fillRect(0, 0, 128, 128);
    return canvas.toDataURL('image/png').split(',')[1];
  });
  await chooseFile('#new-upload', { name: 'color.png', mimeType: 'image/png', buffer: Buffer.from(colorPng, 'base64') });
  const lowerAlert = page.locator('#new-upload-error');
  await lowerAlert.waitFor();
  assert.match(await lowerAlert.innerText(), /Image rejected.*grayscale/s);
  assert.equal(await page.locator('#upload-error').isVisible(), false);
  assert.equal(await page.evaluate(() => document.activeElement.id), 'new-upload-error');
  await allPredictions();
  await page.locator('#preview-region').click();
  assert.match(await page.locator('#stage-label').innerText(), /Model crop · Original/);
  await page.locator('#draw').click();
  await page.locator('#mri').scrollIntoViewIfNeeded();
  const frame = await page.locator('#mri').boundingBox();
  await page.mouse.move(frame.x + frame.width * .35, frame.y + frame.height * .31);
  await page.mouse.down();
  await page.mouse.move(frame.x + frame.width * .66, frame.y + frame.height * .64, { steps: 6 });
  await page.mouse.up();
  await allPredictions();
  assert.equal(await inputType.innerText(), 'User crop');
  await page.locator('#remove-region').click();
  await allPredictions();
  assert.match(await inputType.innerText(), /Automatic crop|Central crop/);
  assert.equal(await page.locator('[data-occlusion="hidden"]').isEnabled(), true);
  await page.locator('[data-occlusion="hidden"]').click();
  await allPredictions();
  await page.locator('[data-view="crop"]').click();
  assert.match(await page.locator('#stage-label').innerText(), /Model crop · Masked/);
  assert.equal(await page.locator('.outcome').count(), 0);
  await page.locator('#clear-image').click();
  await allPredictions();
  assert.equal(await examples.inputValue(), 'case-06');
  await chooseFile('#open-upload', { name: 'wrong.gif', mimeType: 'image/gif', buffer: Buffer.from('GIF89a') });
  await page.locator('#upload-error').waitFor();
  assert.match(await page.locator('#upload-error').innerText(), /Image rejected.*PNG or JPEG/s);
  assert.equal(await lowerAlert.isVisible(), false);
  assert.equal(await page.evaluate(() => document.activeElement.id), 'upload-error');
  assert.equal(await examples.inputValue(), 'case-06');
  await allPredictions();

  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('#language').click();
  await allPredictions();
  assert.equal(await page.locator('html').getAttribute('lang'), 'fr');
  assert.match(await page.locator('#upload-error').innerText(), /Image refusée.*PNG ou JPEG/s);
  assert.equal(await page.locator('h1').innerText(), 'Comprendre les prédictions sur une IRM');
  assert.equal(await page.locator('.intro-copy small').innerText(), 'Hors diagnostic');
  assert.equal(await page.locator('[data-view="crop"]').isVisible(), true);
  assert.equal(await page.locator('#interpretation-title').innerText(), 'Comment lire ces résultats');
  assert.match(await page.locator('#interpretation-example').innerText(), /Gliome.*97,53\s%/);
  await page.locator('#jump-predictions').click();
  assert.equal(await page.evaluate(() => document.activeElement.id), 'analysis-title');
  await page.evaluate(() => window.scrollTo(0, 0));
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
  if (artifact) await page.screenshot({ path: artifact + '-mobile.png', fullPage: true });
  for (const width of [320, 620]) {
    await page.setViewportSize({ width, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
  }
  const pdf = await context.request.get(origin + '/report.pdf', { headers: { Range: 'bytes=0-4' } });
  assert.equal(pdf.status(), local ? 200 : 206);
  assert.equal((await pdf.body()).subarray(0, 5).toString(), '%PDF-');
  const hiddenFixture = await context.request.get(origin + '/engine/reference.json');
  assert.equal(hiddenFixture.status(), 404);
  await page.goto(origin + '/?experiment=case-06');
  await page.locator('[data-view="crop"]').waitFor();
  assert.equal(await examples.inputValue(), 'case-06');
  await allPredictions();
  await page.route('**/localizer.bin', route => route.abort());
  await page.locator('#slice-file').setInputFiles({ name: 'fallback.png', mimeType: 'image/png', buffer: bytes });
  await page.locator('#clear-image').waitFor();
  await allPredictions();
  assert.equal(await inputType.innerText(), 'Central crop');
  assert.match(await page.locator('#interpretation-crop').innerText(), /uses? the center|use the center/);
  assert.deepEqual(uploads, []);
  assert.deepEqual(externalRequests, []);
  assert.deepEqual(errors, []);
  assert.equal(await page.evaluate(() => localStorage.length + sessionStorage.length), 0);
  console.log(`PASS ${origin}: 9 examples, 3 models, masking, Grad-CAM, results, method, upload, invalid file, mobile FR, PDF. No image upload or page errors.`);
} finally {
  await browser?.close();
  server?.close();
}

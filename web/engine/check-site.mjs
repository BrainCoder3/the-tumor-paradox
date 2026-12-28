// The same end-to-end checks can run against the build or the deployed origin.
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(resolve(process.argv[2] || '.', 'package.json'));
const { chromium } = require('playwright-core');
const local = !process.argv[3];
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
  await context.route('**/*', route => {
    if (new URL(route.request().url()).origin !== finalOrigin) return route.abort();
    if (!['GET', 'HEAD'].includes(route.request().method())) {
      uploads.push(route.request().method());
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
  await page.locator('[data-model="finetuned"] meter').first().waitFor({ timeout: 20000 });
  assert.equal(await page.locator('[data-case]').count(), 9);
  assert.equal(await page.locator('[data-case="case-06"]').getAttribute('aria-pressed'), 'true');
  assert.match(await page.locator('[data-model="crop"] .prediction').innerText(), /Meningioma/);
  await page.locator('[data-occlusion="hidden"]').click();
  assert.match(await page.locator('[data-model="crop"] .prediction').innerText(), /Glioma/);
  await page.locator('[data-heat="crop"]').click();
  assert.match(await page.locator('#caption').innerText(), /Grad-CAM/);
  await page.locator('[data-occlusion="visible"]').click();
  await page.locator('[data-view="whole"]').click();
  if (artifact) await page.screenshot({ path: artifact + '-lab.png', fullPage: true });

  await page.locator('[data-route="results"]').click();
  await page.locator('.study-matrix').first().waitFor();
  assert.equal(await page.locator('.study-matrix').count(), 3);
  assert.match(await page.locator('#content').innerText(), /96\.91%/);
  await page.locator('[data-route="method"]').click();
  await page.locator('.study-images canvas').first().waitFor();
  assert.equal(await page.locator('.study-images canvas').count(), 3);

  await page.locator('[data-route="lab"]').click();
  await page.locator('[data-source="local"]').click();
  const request = await context.request.get(origin + '/engine/case-06.png');
  const bytes = await request.body();
  await page.locator('#slice-file').setInputFiles({ name: 'fixture.png', mimeType: 'image/png', buffer: bytes });
  await page.locator('#clear-image').waitFor();
  assert.equal(await page.locator('#active option[value=crop]').isDisabled(), true);
  await page.locator('#run').click();
  await page.locator('[data-model="baseline"] meter').first().waitFor({ timeout: 15000 });
  assert.match(await page.locator('#reference').innerText(), /No reference label/);
  assert.match(await page.locator('#private-note').innerText(), /stays in this browser/);
  assert.equal(await page.locator('[data-occlusion="hidden"]').isDisabled(), true);
  await page.locator('#draw').click();
  const frame = await page.locator('#mri').boundingBox();
  await page.mouse.move(frame.x + frame.width * .35, frame.y + frame.height * .31);
  await page.mouse.down();
  await page.mouse.move(frame.x + frame.width * .66, frame.y + frame.height * .64, { steps: 6 });
  await page.mouse.up();
  assert.equal(await page.locator('[data-occlusion="hidden"]').isEnabled(), true);
  await page.locator('#active').selectOption('all');
  await page.locator('[data-model="finetuned"] meter').first().waitFor({ timeout: 20000 });
  await page.locator('[data-occlusion="hidden"]').click();
  await page.locator('[data-view="crop"]').click();
  assert.match(await page.locator('#stage-label').innerText(), /Model crop · Masked/);
  assert.equal(await page.locator('.outcome').count(), 0);
  await page.locator('#clear-image').click();
  await page.locator('#slice-file').setInputFiles({ name: 'wrong.png', mimeType: 'image/png', buffer: Buffer.from('not an MRI') });
  await page.locator('#upload-error').waitFor();
  assert.match(await page.locator('#upload-error').innerText(), /image|file/i);
  assert.equal(await page.locator('#run').isDisabled(), true);

  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('#language').click();
  await page.locator('[data-source="examples"]').click();
  await page.locator('[data-model="finetuned"] meter').first().waitFor({ timeout: 15000 });
  assert.equal(await page.locator('html').getAttribute('lang'), 'fr');
  assert.match(await page.locator('h1').innerText(), /voit-il/);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
  if (artifact) await page.screenshot({ path: artifact + '-mobile.png', fullPage: true });
  const pdf = await context.request.get(origin + '/report.pdf');
  assert.equal(pdf.status(), 200);
  assert.equal((await pdf.body()).subarray(0, 5).toString(), '%PDF-');
  const hiddenFixture = await context.request.get(origin + '/engine/reference.json');
  assert.equal(hiddenFixture.status(), 404);
  assert.deepEqual(uploads, []);
  assert.deepEqual(errors, []);
  assert.equal(await page.evaluate(() => localStorage.length + sessionStorage.length), 0);
  console.log(`PASS ${origin}: 9 examples, 3 models, masking, Grad-CAM, results, method, upload, invalid file, mobile FR, PDF. No image upload or page errors.`);
} finally {
  await browser?.close();
  server?.close();
}

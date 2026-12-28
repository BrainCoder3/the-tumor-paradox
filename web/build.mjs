import { copyFile, cp, mkdir } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const source = new URL('./public/', import.meta.url);
const output = new URL('./dist/', import.meta.url);
await mkdir(output, { recursive: true });
await cp(source, output, {
  recursive: true,
  filter: path => !/(?:^|[\\/])(?:reference\.json|report\.pdf)$/.test(path),
});
await copyFile(new URL('../extensions/report/Tumor_Paradox.pdf', import.meta.url), new URL('report.pdf', output));
console.log(`Built the MRI lab in ${fileURLToPath(output)}`);

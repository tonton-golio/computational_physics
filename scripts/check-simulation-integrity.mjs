import { checkSimulationSources } from './check-simulation-standard.mjs';
import fs from 'node:fs';
import path from 'node:path';

const ROOT = process.cwd();
const CONTENT_ROOT = path.join(ROOT, 'content', 'topics');
const VIS_ROOT = path.join(ROOT, 'src', 'components', 'visualization');

function walkFiles(dir, extensions, acc = []) {
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  for (const entry of entries) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walkFiles(fullPath, extensions, acc);
      continue;
    }
    if (extensions.some((ext) => entry.name.endsWith(ext))) {
      acc.push(fullPath);
    }
  }
  return acc;
}

function extractPlaceholderIds() {
  const ids = new Set();
  const files = walkFiles(CONTENT_ROOT, ['.md', '.txt']);
  const pattern = /\[\[simulation\s+([^\]]+)\]\]/g;

  for (const file of files) {
    const raw = fs.readFileSync(file, 'utf-8');
    let match = pattern.exec(raw);
    while (match) {
      ids.add(match[1].trim());
      match = pattern.exec(raw);
    }
  }
  return ids;
}

const placeholders = extractPlaceholderIds();
const { ids: registered, errors } = checkSimulationSources(walkFiles(VIS_ROOT, ['.ts', '.tsx']));
if (errors.length) {
  console.error('Simulation standard violations:');
  for (const error of errors) console.error(error);
}
const missing = [...placeholders].filter((id) => !registered.has(id)).sort();

if (missing.length > 0) {
  console.error('Simulation integrity check failed. Missing simulation ids:');
  for (const id of missing) {
    console.error(`- ${id}`);
  }
  process.exit(1);
}

if (errors.length) process.exit(1);

const orphans = [...registered].filter((id) => !placeholders.has(id)).sort();
if (orphans.length) {
  console.warn(
    `Note: ${orphans.length} registered simulation ids are never referenced by a [[simulation ...]] placeholder.`
  );
  orphans.forEach((id) => console.warn('  - ' + id));
}

console.info(
  `Simulation integrity check passed (${placeholders.size} placeholders, ${registered.size} registry ids).`
);

import fs from 'node:fs';
import path from 'node:path';
import ts from 'typescript';

const standard = '@/components/ui/simulation-standard';
const settings = new Set([
  'SimulationButton',
  'SimulationPlayButton',
  'SimulationCheckbox',
  'SimulationToggle',
]);
const controls = new Set(['SimulationConfig', 'SimulationSettings']);
const slots = new Set([
  ...controls,
  'SimulationMain',
  'SimulationAux',
  'SimulationResults',
  'SimulationNote',
  'SimulationLegend',
  'SimulationComparison',
]);
const shared = new Set([
  ...slots,
  ...settings,
  'SimulationPanel',
  'SimulationReadout',
  'SimulationCanvas',
  'SimulationSvg',
  'Slider',
  'CanvasChart',
  'CanvasHeatmap',
  'SimulationLabel',
]);
const colors = /#[\da-f]{3,4}\b|#[\da-f]{6}(?:[\da-f]{2})?\b|\b(?:rgba?|hsla?|oklch|lab|hwb)\s*\(/i;
const utilities =
  /\bdark:|\b(?:bg|text|border|fill|stroke|ring|accent|from|to|via)-(?:white\b|black\b|[a-z]+-\d{2,3}\b)|\bfont-(?:sans|serif)\b/;

// Inspect JSX, literals and template fragments, including branches that don't
// render initially. Comments, whitespace and physics expressions are irrelevant.
export function checkSimulationSources(files) {
  const ids = new Set();
  const errors = [];
  for (const file of files) {
    const source = ts.createSourceFile(
      file,
      fs.readFileSync(file, 'utf8'),
      ts.ScriptTarget.Latest,
      true
    );
    const imports = new Map();
    let panels = 0;
    let plots = 0;
    function report(node, message) {
      const { line } = source.getLineAndCharacterOfPosition(node.getStart());
      errors.push(`${path.relative(process.cwd(), file)}:${line + 1} ${message}`);
    }

    for (const stmt of source.statements) {
      if (!ts.isImportDeclaration(stmt)) continue;
      const specifier = stmt.moduleSpecifier.text;
      const bindings = stmt.importClause?.namedBindings;
      if (specifier === standard && bindings && ts.isNamedImports(bindings)) {
        for (const item of bindings.elements)
          imports.set(item.name.text, (item.propertyName ?? item.name).text);
      } else if (
        /\/(?:simulation-panel|simulation-main|canvas-chart|canvas-heatmap|slider)$/.test(specifier)
      ) {
        report(stmt, `Import simulation UI from ${standard}`);
      }
    }

    function walk(node, slot) {
      if (ts.isVariableDeclaration(node) && /_SIMULATIONS$/.test(node.name.getText())) {
        if (!node.initializer || !ts.isObjectLiteralExpression(node.initializer)) {
          report(node, 'Use a registry object with explicit simulation IDs');
          return;
        }
        for (const entry of node.initializer.properties) {
          const id = entry.name?.text;
          if (!id) report(entry, 'Expected a static simulation ID');
          else if (ids.has(id)) report(entry, `Duplicate simulation ID ${id}`);
          else ids.add(id);
        }
      }

      if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node)) {
        const opening = node.openingElement ?? node;
        const name = opening.tagName.getText();
        const tag = imports.get(name) ?? name;
        const attrs = opening.attributes.properties;
        if (tag === 'SimulationPanel') {
          panels++;
          if (ts.findAncestor(node.parent, ts.isJsxElement)) {
            report(node, 'Return the shared SimulationPanel without an extra wrapper');
          }
          if (!attrs.some((a) => a.name?.text === 'title'))
            report(node, 'Give the simulation panel a title');
        }
        if (tag === 'SimulationMain') plots++;
        if (shared.has(tag) && !imports.has(name)) {
          report(node, `Import ${tag} from ${standard}`);
        }
        if (slot === 'SimulationPanel' && !slots.has(tag)) {
          report(node, `Move <${tag}> into a shared panel slot`);
        }
        if (
          tag === 'svg' &&
          attrs.some((a) => a.name?.text === 'viewBox' || a.name?.text === 'width')
        ) {
          report(node, 'Use SimulationSvg with a viewBox and an accessible name');
        }
        if (tag === 'canvas') report(node, 'Use SimulationCanvas with an accessible name');
        const type = attrs.find((a) => a.name?.text === 'type')?.initializer;
        if (
          tag === 'button' ||
          (tag === 'input' &&
            ['range', 'checkbox', 'radio'].includes(type?.expression?.text ?? type?.text))
        ) {
          report(node, 'Use the shared buttons, toggles, checkboxes and sliders');
        }
        if (
          ((settings.has(tag) || tag === 'select') && slot !== 'SimulationSettings') ||
          (tag === 'Slider' && slot !== 'SimulationConfig') ||
          (tag === 'input' && !controls.has(slot))
        ) {
          report(
            node,
            `Misplaced control <${tag}>. Use settings for actions and config for parameters`
          );
        }
        if (
          attrs.some((a) =>
            ['data-sim-slot', 'data-fs-role', 'data-simulation'].includes(a.name?.text)
          )
        ) {
          report(node, 'Only the shared host and slots may define frame attributes');
        }
        if (tag === 'SimulationPanel' || slots.has(tag)) slot = tag;
      }

      if (ts.isStringLiteralLike(node) || ts.isTemplateLiteralToken(node)) {
        const value = node.text;
        if (
          colors.test(value) ||
          utilities.test(value) ||
          (/^(?:black|white|red|blue|orange|yellow|purple|gray|grey|green|cyan|magenta|pink)$/i.test(
            value
          ) &&
            /color|fill|stroke|background|border/i.test(node.parent.getText())) ||
          /\b(?:sim-panel|sim-frame|switch-group|chart-legend|Arial|Helvetica|monospace|sans-serif)\b/.test(
            value
          )
        ) {
          report(node, 'Use the shared frame, palette and typography');
        }
      }
      ts.forEachChild(node, (child) => walk(child, slot));
    }
    walk(source);
    // Default exports are simulations. Named exports can also be supporting
    // renderers. The gallery test resolves each actual registry binding.
    const mainExport = source.statements.find(
      (stmt) =>
        ts.isExportAssignment(stmt) ||
        stmt.modifiers?.some((m) => m.kind === ts.SyntaxKind.DefaultKeyword)
    );
    if (mainExport && file.endsWith('.tsx') && !panels)
      report(mainExport, 'Missing shared SimulationPanel');
    if (plots !== panels) report(source, 'Each panel needs one SimulationMain');
  }
  return { ids, errors };
}

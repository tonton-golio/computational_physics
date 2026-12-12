import { expect, test, type Page, type TestInfo, type Locator } from '@playwright/test';
import { TOPICS } from '../../src/lib/topic-config';

const lessonExamples = {
  'advanced-deep-learning': ['vae', 'adl-latent-interpolation'],
  'applied-machine-learning': ['generative-adversarial-networks', 'aml-gan-forger-arena'],
  'applied-statistics': ['probability-density-functions', 'applied-stats-sim-7'],
  'complex-physics': ['fractals', 'fractal-dimension'],
  'continuum-mechanics': ['tensorfundamentals', 'stress-tensor-diagram'],
  'dynamical-models': ['differential-equations', 'lotka-volterra'],
  'inverse-problems': ['bayesian-inversion', 'prior-likelihood-posterior'],
  'online-reinforcement-learning': ['contextual-bandits-exp4', 'contextual-bandit-exp4'],
  'quantum-optics': ['quantization-single-mode', 'wigner-number-state'],
  'scientific-computing': ['nonlinear-systems', 'lu-decomposition'],
} satisfies Record<keyof typeof TOPICS, [string, string]>;

async function inspectThemes(
  page: Page,
  info: TestInfo,
  name: string,
  width: number,
  figure?: Locator
) {
  const toggle = page.getByRole('button', { name: /Switch to .* mode/ });
  await expect(toggle).toBeVisible();
  await page.evaluate(() => document.fonts.ready);
  for (const theme of ['dark', 'light']) {
    if ((await page.locator('html').getAttribute('data-theme')) !== theme) await toggle.click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
    if (figure) {
      await expect(figure.locator('[aria-busy=true]')).toHaveCount(0);
      await figure.evaluate((el) => el.scrollIntoView({ block: 'start', behavior: 'instant' }));
    }
    if (process.env.CAPTURE_TOPIC_SCREENSHOTS) {
      await (figure ?? page).screenshot({
        path: info.outputPath(`${name}-${width}-${theme}.png`),
        animations: 'disabled',
        // Keep the sticky site navigation out of isolated figure captures.
        style: figure
          ? '.site-header { position: static !important } html { scroll-padding: 0 !important }'
          : undefined,
      });
    }
    expect
      .soft(await page.evaluate(() => document.documentElement.scrollWidth), theme)
      .toBeLessThanOrEqual(width);
    if (!figure) continue;
    const caption = figure.locator('.sim-caption');
    await caption.evaluate((el) => el.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await expect(caption).toBeInViewport({ ratio: 0.99 });
    const overflow = await figure.evaluate((el) => {
      const frame = el.getBoundingClientRect();
      const targets = el.querySelectorAll(
        'button, input, select, [role=slider], canvas, svg[viewBox]'
      );
      return Array.from(targets).flatMap((target) => {
        const { left, right, width } = target.getBoundingClientRect();
        if (width === 0 || (left >= frame.left - 1 && right <= frame.right + 1)) return [];
        return [target.getAttribute('aria-label') || target.textContent || target.tagName];
      });
    });
    expect.soft(overflow, theme).toEqual([]);
  }
}

for (const width of [375, 1440]) {
  test.describe(`Topic experiments at ${width}px`, () => {
    test.use({ viewport: { width, height: width === 375 ? 812 : 960 }, reducedMotion: 'reduce' });

    for (const [name, path] of [
      ['cover', '/'],
      ['topics', '/topics'],
      ['map', '/topics?view=points'],
      ['gallery', '/simulations'],
      ['lesson', '/topics/complex-physics/percolation'],
    ]) {
      test(name, async ({ page }, testInfo) => {
        await page.goto(path);
        if (name === 'gallery') await expect(page.locator('.index-plate').first()).toBeVisible();
        if (name === 'map') {
          await expect(page.locator('.map-point').first()).toBeVisible();
          await expect(
            page.getByRole('navigation', { name: 'Map topics' }).getByRole('link')
          ).toHaveCount(Object.keys(TOPICS).length);
        }
        await inspectThemes(page, testInfo, `page-${name}`, width);
      });
    }

    test('graph messages use the previous layer', async ({ page }, testInfo) => {
      await page.goto('/topics/applied-machine-learning/graph-neural-networks');
      const figure = page.locator('[data-simulation="aml-graph-message-passing"]');
      await figure.scrollIntoViewIfNeeded();
      await figure.getByLabel('Preset').selectOption({ label: 'Star graph' });
      await figure.getByLabel('Inspect node').selectOption({ label: 'A' });
      await figure.getByRole('button', { name: /Step.*Layer 1/i }).click();
      const results = figure.locator('[data-sim-slot="results"]');
      await expect(results).toContainText('Center · [0.674');
      await expect(results).toContainText('After step · [0.814');
      await figure.getByLabel('Aggregation').selectOption('sum');
      await expect(results).toContainText('Messages received (mean)');
      await inspectThemes(page, testInfo, 'graph', width, figure);
    });

    for (const [topic, [slug, id]] of Object.entries(lessonExamples)) {
      for (const lesson of [false, true]) {
        const name = lesson ? `lesson-${topic}` : topic;
        test(name, async ({ page }, testInfo) => {
          await page.goto(lesson ? `/topics/${topic}/${slug}` : `/topics/${topic}`);
          const figure = page.locator(
            lesson ? `article [data-simulation="${id}"]` : 'article [data-simulation]'
          );
          await figure.scrollIntoViewIfNeeded();
          await expect(figure.locator('[data-sim-slot="main"]')).toBeVisible();
          await expect(page.locator('.katex-error')).toHaveCount(0);
          await inspectThemes(page, testInfo, name, width, figure);
        });
      }
    }
  });
}

test('the error model moves the optimal step without changing the derivative', async ({ page }) => {
  await page.goto('/topics/scientific-computing');
  const figure = page.locator('[data-simulation="error-vs-h"]');
  await figure.scrollIntoViewIfNeeded();
  const error = figure.getByRole('slider', { name: /Model error/ });
  const forward = figure.locator('[data-sim-slot="readout"]').filter({ hasText: 'h* (forward)' });
  const derivative = figure.locator('[data-sim-slot="readout"]').filter({ hasText: 'True' });
  await expect(forward).toContainText('2.2e-8');
  await expect(derivative).toContainText('0.540302');
  for (let i = 0; i < 4; i++) await error.press('ArrowRight');
  await expect(forward).toContainText('2.2e-6');
  await expect(derivative).toContainText('0.540302');
});

test('reducing the tomography grid keeps the entire anomaly inside it', async ({ page }) => {
  await page.goto('/topics/inverse-problems');
  const figure = page.locator('[data-simulation="linear-tomography"]');
  await figure.scrollIntoViewIfNeeded();
  const row = figure.getByRole('slider', { name: /Anomaly Row/ });
  const col = figure.getByRole('slider', { name: /Anomaly Col/ });
  await row.press('End');
  await col.press('End');
  await figure.getByRole('slider', { name: /Grid Size/ }).press('Home');
  await expect(row).toHaveAttribute('aria-valuenow', '3');
  await expect(col).toHaveAttribute('aria-valuenow', '3');
});

test('distribution diagnostics and gradient controls track the current experiment', async ({
  page,
}) => {
  await page.goto('/simulations?id=aml-gan-forger-arena#player');
  const gan = page.locator('[data-simulation="aml-gan-forger-arena"]');
  await gan.getByRole('button', { name: 'Train 5 steps' }).click();
  await expect(gan.getByText('Epoch · 5/200')).toBeVisible();
  await gan.getByText('Show Wasserstein distance').click();
  await expect(
    gan.locator('[data-sim-slot="readout"]').filter({ hasText: 'Wasserstein' })
  ).toHaveCount(0);

  await page.goto('/simulations?id=aml-backprop-blame#player');
  const backprop = page.locator('[data-simulation="aml-backprop-blame"]');
  await backprop.getByRole('button', { name: 'Detach H1' }).click();
  const result = backprop.locator('[data-sim-slot="readout"]');
  await expect(result).toContainText('Input 0.0000');
  await backprop.getByRole('button', { name: 'Reconnect H1' }).click();
  await expect(result).toContainText('Input 0.0625');
});

test('the LU lesson rejects unsafe pivots and recovers after reset', async ({ page }) => {
  await page.goto('/topics/scientific-computing/nonlinear-systems');
  const figure = page.locator('[data-simulation="lu-decomposition"]');
  await figure.scrollIntoViewIfNeeded();
  const solve = figure.getByRole('button', { name: 'Solve Ax = b' });
  await figure.getByLabel('Matrix A, row 1, column 1').fill('0');
  await expect(solve).toBeDisabled();
  await expect(figure.getByRole('status')).toContainText('pivot');
  await figure.getByRole('button', { name: 'Reset' }).click();
  await solve.click();
  await expect(figure.getByText('Verification: Ax =')).toBeVisible();
  await expect(figure.locator('[data-sim-slot="results"]')).toContainText('[1, 2, 3]');
});

test('the orbit range needs positive predation and returns on the next update', async ({
  page,
}) => {
  await page.goto('/topics/dynamical-models/differential-equations');
  const figure = page.locator('[data-simulation="lotka-volterra"]');
  await figure.scrollIntoViewIfNeeded();
  const rate = figure.getByRole('slider', { name: 'Beta (predation)' });
  await rate.press('Home');
  await expect(figure.getByText(/above zero to compare/)).toBeVisible();
  await rate.press('End');
  await expect(figure.locator('[aria-busy=false]')).toBeVisible();
  await expect(figure.locator('canvas')).toHaveCount(3);
  await expect(figure.getByText(/exceed numerical range/)).toHaveCount(0);
});

test('the topic map zooms, resets and keeps focused lesson details inside the plot', async ({
  page,
}) => {
  await page.goto('/topics?view=points');
  const map = page.locator('.map-surface');
  const first = map.locator('.map-point').first();
  await expect(first).toBeVisible();
  await page.getByRole('button', { name: 'Zoom in' }).click();
  await expect(page.getByText(/lessons · 1\.25×/)).toBeVisible();
  await page.getByRole('button', { name: 'Reset view' }).click();
  await expect(page.getByText(/lessons · 1\.00×/)).toBeVisible();
  await first.focus();
  const tip = map.getByRole('tooltip');
  await expect(tip).toBeVisible();
  expect(
    await tip.evaluate((el) => {
      const rect = el.getBoundingClientRect();
      const plot = el.closest('.map-surface')!.getBoundingClientRect();
      return (
        rect.left >= plot.left &&
        rect.right <= plot.right &&
        rect.top >= plot.top &&
        rect.bottom <= plot.bottom
      );
    })
  ).toBe(true);
});

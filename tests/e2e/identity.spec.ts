import { expect, test } from '@playwright/test';

test.use({ viewport: { width: 375, height: 812 } });

test('the mobile cover links directly to the subjects and gallery by keyboard', async ({
  page,
}) => {
  await page.goto('/');
  await expect(page.locator('.wordmark')).toHaveCount(1);
  await expect(page.locator('img')).toHaveCount(1);
  await expect(page.locator('canvas, .index-plate')).toHaveCount(0);
  await expect(
    page.getByRole('navigation', { name: 'Subjects' }).getByRole('listitem')
  ).toHaveCount(10);
  await page.getByRole('link', { name: 'All simulations' }).focus();
  await page.keyboard.press('Enter');
  const featured = page.getByRole('region', { name: 'Selected plates' });
  const links = featured.getByRole('link');
  await expect(links).toHaveCount(4);
  await expect(featured.locator('svg')).toHaveCount(4);
  await expect(page.locator('canvas')).toHaveCount(0);
  const destinations = await links.evaluateAll((items) =>
    items.map((item) => item.getAttribute('href'))
  );
  expect(new Set(destinations).size).toBe(4);
  for (const href of destinations) expect(href).toMatch(/^\/simulations\?id=[a-z0-9-]+#player$/);

  await links.first().focus();
  await expect(links.first()).toBeFocused();
  await page.keyboard.press('Enter');
  const sim = page.locator('[data-simulation="percolation"]');
  await expect(sim).toBeVisible();
  const probability = sim.getByRole('slider', { name: 'Occupation probability' });
  await probability.press('Home');
  await expect(sim.getByRole('status')).toContainText('Spanning clusters · 0');
  await sim.getByRole('button', { name: 'Honeycomb' }).click();
  await probability.press('End');
  await expect(sim.getByRole('status')).toContainText('Spanning clusters · 1');
});

test('mobile navigation, gallery and reader fit both themes', async ({ page }) => {
  for (const route of [
    '/',
    '/topics',
    '/topics/complex-physics/percolation',
    '/simulations',
    '/login',
    '/leaderboard',
  ]) {
    await page.goto(route);
    const toggle = page.getByRole('button', { name: /Switch to .* mode/ });
    await expect(toggle).toBeVisible();
    if (route === '/simulations') await expect(page.locator('.index-plate').first()).toBeVisible();
    if (route.endsWith('percolation'))
      await expect(page.locator('.katex-block').first()).toBeAttached();
    for (const theme of ['dark', 'light']) {
      if ((await page.locator('html').getAttribute('data-theme')) !== theme) await toggle.click();
      await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
        route
      ).toBeLessThanOrEqual(375);
    }
  }
});

test('cat state preserves its controls and legend across view and theme changes', async ({
  page,
}) => {
  await page.goto('/simulations?id=wigner-cat-state#player');
  const sim = page.locator('[data-simulation="wigner-cat-state"]');
  await expect(sim.getByRole('img', { name: /W\(q, p\)/ })).toBeVisible();
  const phase = sim.getByRole('slider', { name: 'Relative phase in degrees' });
  await phase.press('ArrowRight');
  await expect(sim.getByRole('status')).toContainText('general superposition');
  await sim.getByRole('button', { name: /3D surface/i }).click();
  await expect(sim.getByRole('img', { name: /Wigner surface/ })).toBeVisible();
  const legend = sim.locator('[data-sim-slot="legend"] i').first();
  const color = await legend.evaluate((el) => getComputedStyle(el).borderTopColor);
  await page.getByRole('button', { name: /Switch to .* mode/ }).click();
  await expect(legend).not.toHaveCSS('border-top-color', color);
  await sim.getByRole('button', { name: /Heatmap/i }).click();
  await expect(phase).toHaveAttribute('aria-valuenow', '1');
  await phase.press('End');
  await expect(sim.getByRole('status')).toContainText('even cat');
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
});

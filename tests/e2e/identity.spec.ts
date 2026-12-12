import { expect, test } from '@playwright/test';

test.use({ viewport: { width: 375, height: 812 } });

test('the mobile cover links to four illustrated experiments by keyboard', async ({ page }) => {
  await page.goto('/');
  const featured = page.getByRole('region', { name: 'Featured experiments' });
  const links = featured.getByRole('link');
  await expect(links).toHaveCount(4);
  await expect(featured.locator('svg')).toHaveCount(4);
  await expect(page.locator('canvas')).toHaveCount(0);
  const destinations = await links.evaluateAll((items) =>
    items.map((item) => item.getAttribute('href'))
  );
  expect(new Set(destinations).size).toBe(4);
  for (const href of destinations) expect(href).toMatch(/^\/simulations\?id=[a-z0-9-]+#player$/);

  await page.getByRole('link', { name: 'All simulations' }).focus();
  await page.keyboard.press('Tab');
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

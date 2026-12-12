import { expect, test } from '@playwright/test';

test.use({ viewport: { width: 375, height: 812 } });

test('the mobile cover animates, pauses and resets without losing its tracer', async ({ page }) => {
  const errors: Error[] = [];
  page.on('pageerror', (error) => errors.push(error));
  await page.goto('/');
  const pause = page.getByRole('button', { name: 'Pause trajectory' });
  await expect(pause).toBeVisible();
  const canvas = page.locator('.orbit canvas');
  const frame = () => canvas.evaluate((el: HTMLCanvasElement) => el.toDataURL());
  await expect
    .poll(() => canvas.evaluate((el: HTMLCanvasElement) => el.width))
    .toBeGreaterThan(300);
  const initial = await frame();
  await expect.poll(async () => (await frame()) !== initial).toBe(true);
  await pause.click();
  await expect(page.getByRole('button', { name: 'Play trajectory' })).toBeVisible();
  await page.locator('#rho').press('ArrowRight');
  await expect(page.locator('#rho')).toHaveValue('29');
  await page.locator('.orbit button').filter({ hasText: 'Reset' }).click();
  await expect(page.locator('#rho')).toHaveValue('28');
  expect(errors).toEqual([]);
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

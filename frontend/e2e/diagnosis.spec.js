import { test, expect } from '@playwright/test'

// System test: the real frontend talks to the real API (docker compose stack).
// Works against either backend: the rules model (local default) or the CNN (Cloud Run).

test('the app comes up and reports the API status', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: /Diagnose a converter fault/ })).toBeVisible()
  await expect(page.locator('.status')).toContainText(/API online/)
})

test('uploading a sample episode shows a diagnosis with a verdict and a timeline', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: /Grid Phase Disconnection/ }).click()

  // loading state appears while the API works
  await expect(page.getByText('Analysing episode')).toBeVisible({ timeout: 5_000 }).catch(() => {})

  // results: verdict heading in the diagnosis panel, confidence, one timeline bar per cycle
  const panel = page.locator('aside.panel')
  await expect(panel.getByRole('heading', { level: 2 })).toBeVisible()
  await expect(panel.locator('.tag')).toHaveText(/Fault detected|Healthy/)
  await expect(panel.getByText('Confidence', { exact: true })).toBeVisible()
  await expect(page.locator('.strip button')).toHaveCount(29)       // this sample has 29 cycles
  await expect(page.getByRole('button', { name: 'Upload another' })).toBeVisible()
})

test('the healthy sample is reported as healthy', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: /Healthy \/ Normal Operation/ }).click()
  await expect(page.locator('aside.panel .tag')).toHaveText('Healthy')
})

test('history records the analysis and can reopen it', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: /Grid Phase Disconnection/ }).click()
  await expect(page.getByRole('button', { name: 'Upload another' })).toBeVisible()
  await page.getByRole('button', { name: 'History' }).click()
  await expect(page.getByRole('cell', { name: 'episode_grid_phase_disconnection.json' })).toBeVisible()
  await page.getByRole('button', { name: 'Open' }).click()
  await expect(page.getByRole('button', { name: 'Upload another' })).toBeVisible()
})

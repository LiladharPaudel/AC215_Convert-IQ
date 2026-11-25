import { test, expect } from '@playwright/test'

test('a malformed file shows a visible error and leaves the upload screen in place', async ({ page }) => {
  await page.goto('/')
  await page.getByLabel('Choose an episode file').setInputFiles({
    name: 'bad.json', mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify([{ mea_value: [1, 2, 3] }])),   // 3 values instead of 60
  })
  const alert = page.getByRole('alert')
  await expect(alert).toBeVisible()
  await expect(alert).toContainText(/60|values|record/i)
  await expect(page.getByText('Drop a recorded episode here')).toBeVisible()
})

test('a non-JSON file is rejected with an error', async ({ page }) => {
  await page.goto('/')
  await page.getByLabel('Choose an episode file').setInputFiles({
    name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('this is not an episode'),
  })
  await expect(page.getByRole('alert')).toBeVisible()
})

test('the empty history state is shown before any analysis', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'History' }).click()
  await expect(page.getByText(/Nothing analysed yet/)).toBeVisible()
})

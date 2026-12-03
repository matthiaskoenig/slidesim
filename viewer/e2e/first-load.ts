// The first frames of the app's page on a store it opened (by `?result=`, its form or an
// attribute): they take longest of all, as every time of each variable loads for the range over
// all times, and SwiftShader draws the edges of a lobule on the CPU beside the other worker. The
// specs wait for them here, whichever way the store opened.
import { expect, type Page } from '@playwright/test'

/** How long the first frames of a store just opened may take, ms. */
export const FIRST_FRAMES_TIMEOUT = 20_000

/** Waits until the panels show `layers` (in order) at time index `t` of a store just opened. */
export async function firstFrames(page: Page, layers: string[], t = 0): Promise<void> {
  const viewer = page.locator('.viewer')
  const options = { timeout: FIRST_FRAMES_TIMEOUT }
  await expect(viewer).toHaveAttribute(
    'data-drawn',
    layers.map((layer) => `${layer}@${String(t)}`).join(' '),
    options,
  )
  await expect(viewer).toHaveAttribute('data-busy', 'false', options)
}

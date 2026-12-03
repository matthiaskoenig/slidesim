// The ink of the page (src/ui/ink.ts): its computed text colour as 0 to 1.
import { describe, expect, it } from 'vitest'
import { parseInk } from '../src/ui/ink'

describe('the ink of the page', () => {
  it('is the computed colour of its text, 0 to 1', () => {
    expect(parseInk('rgb(27, 31, 36)')).toEqual([27 / 255, 31 / 255, 36 / 255])
    expect(parseInk('rgba(230, 233, 238, 0.5)')).toEqual([230 / 255, 233 / 255, 238 / 255])
    expect(parseInk('rgb(255 255 255)')).toEqual([1, 1, 1])
    expect(parseInk('color(srgb 1 1 1)')).toBeUndefined()
  })
})

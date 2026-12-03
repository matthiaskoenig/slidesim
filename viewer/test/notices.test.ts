// The notices of the panels of the 3D view (src/ui/notices.ts): each sentence once, named by the
// variables of the panels which say it when not all do; what a panel told of its frame, the same
// record for a frame which told the same.
import { describe, expect, it } from 'vitest'
import { groupNotices, told } from '../src/ui/notices'

describe('the notices of the panels', () => {
  const TAGS = 'The 3D view tints the walls of the first 32 facet tags of a mesh only.'
  const ISO = 'The iso-surface is incomplete.'

  it('a sentence of every panel is said once, as it is', () => {
    expect(
      groupNotices([
        { label: 'S', sentences: [TAGS] },
        { label: 'P', sentences: [TAGS] },
      ]),
    ).toEqual([TAGS])
  })

  it('a sentence of some panels is said once, after their variables', () => {
    expect(
      groupNotices([
        { label: 'S', sentences: [TAGS, ISO] },
        { label: 'P', sentences: [TAGS] },
        { label: 'protein', sentences: [TAGS, ISO] },
      ]),
    ).toEqual([TAGS, `S, protein: ${ISO}`])
  })

  it('one panel says its sentences as they are; none say nothing', () => {
    expect(groupNotices([{ label: 'S', sentences: [ISO, ISO] }])).toEqual([ISO])
    expect(groupNotices([{ label: 'S', sentences: [] }])).toEqual([])
  })
})

describe('what the panels told of their frames', () => {
  it('a frame which tells the same keeps the record', () => {
    const one = told({}, 'S', { values: 'S@0', extent: [0, 5] as [number, number] | undefined })
    // a new array of the same span, as every frame of the volume tells
    expect(told(one, 'S', { values: 'S@0', extent: [0, 5] })).toBe(one)
    expect(told(one, 'S', { values: 'S@0', extent: [0, 5.5] })).toEqual({
      S: { values: 'S@0', extent: [0, 5.5] },
    })
    expect(told(one, 'S', { values: 'S@1', extent: [0, 5] })).not.toBe(one)
    expect(told(one, 'S', { values: 'S@0', extent: undefined })).not.toBe(one)
    // another panel: added, the first kept
    const two = told(one, 'P', { values: 'P@0', extent: undefined })
    expect(two).toEqual({ S: one.S, P: { values: 'P@0', extent: undefined } })
    expect(told(two, 'P', { values: 'P@0', extent: undefined })).toBe(two)
  })

  it('the iso-surfaces: their levels and triangles too', () => {
    const iso = { values: 'S@0', levels: '1,2', triangles: 10, span: undefined }
    const one = told({}, 'S', iso)
    expect(told(one, 'S', { ...iso })).toBe(one)
    expect(told(one, 'S', { ...iso, triangles: 11 })).not.toBe(one)
    expect(told(one, 'S', { ...iso, levels: '1,3' })).not.toBe(one)
  })
})

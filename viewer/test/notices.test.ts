// The notices of the panels of the 3D view (src/ui/notices.ts): each sentence once, named by the
// variables of the panels which say it when not all do.
import { describe, expect, it } from 'vitest'
import { groupNotices } from '../src/ui/notices'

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

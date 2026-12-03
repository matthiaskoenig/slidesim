// The volume's voxel grid and the CPU reference of its resampling (src/gpu3d/resample.ts): the
// grid follows the box's aspect with near-cubic voxels, sized by the mesh (voxels per
// tetrahedron, a floor) within the memory budget (the 2e6 example box, the flat block of the
// vessels, a thin slab, an extreme aspect, the fixture's box, the 3D example, the seven
// lobules); a linear field on the Kuhn
// box of the 3D fixture is exact at the voxel centres, NaN outside the mesh (the box turned) and
// in the tetrahedra of a missing vertex; a voxel centre on a face shared by two tetrahedra takes
// the one of the smaller index.
import { describe, expect, it } from 'vitest'
import { BOX3D_SIDE, box3dField, box3dMesh } from '../scripts/fixture-result'
import {
  gridFor,
  MAX_DIMENSION,
  MIN_VOXELS,
  OWNER_BYTES,
  resample,
  TARGET_MARGIN,
  TEXEL_BYTES,
  VOLUME_BUDGET,
  voxelCentre,
  voxelOwners,
  volumeBytes,
  VOXELS_PER_TETRAHEDRON,
} from '../src/gpu3d/resample'
import { box3, type Box3 } from '../src/slice/plane'

const L = BOX3D_SIDE
const MiB = 2 ** 20
/** The tetrahedra of the 2e6 example (the Kuhn box of n = 70): a mesh which takes the budget. */
const LARGE = 6 * 70 ** 3

const boxOf = (x: number, y: number, z: number): Box3 => ({ min: [0, 0, 0], max: [x, y, z] })

/** The edges of a voxel of `grid` in `box`, um. */
const voxelOf = (box: Box3, grid: readonly number[]) =>
  [0, 1, 2].map((a) => ((box.max[a] ?? 0) - (box.min[a] ?? 0)) / (grid[a] ?? 1))

describe('gridFor', () => {
  it('grid follows the aspect', () => {
    const box = boxOf(1000, 1000, 75)
    const grid = gridFor(box, LARGE, VOLUME_BUDGET)
    const [nx, ny, nz] = grid
    expect(nx).toBe(ny)
    expect(nz / nx).toBeCloseTo(0.075, 2)
    // many voxels thick, near-cubic voxels
    expect(nz).toBeGreaterThan(20)
    const edges = voxelOf(box, grid)
    expect(Math.max(...edges) / Math.min(...edges)).toBeLessThan(1.05)
  })

  it('memory stays under 256 MiB', () => {
    // the 2e6 example: the Kuhn box of n = 70, 2,058,000 tetrahedra
    const mesh = box3dMesh(70)
    expect(mesh.cells.length / 4).toBe(LARGE)
    const box = box3(mesh.vertices)
    const grid = gridFor(box, LARGE, VOLUME_BUDGET)
    expect(VOLUME_BUDGET).toBe(256 * MiB)
    expect(volumeBytes(grid)).toBe(8 * grid[0] * grid[1] * grid[2])
    expect(volumeBytes(grid) + TARGET_MARGIN).toBeLessThanOrEqual(256 * MiB)
    // and it takes most of its share: a cube of equal counts
    expect(volumeBytes(grid)).toBeGreaterThan(0.95 * (VOLUME_BUDGET - TARGET_MARGIN))
    expect(grid[0]).toBe(grid[1])
    expect(grid[1]).toBe(grid[2])
  })

  it('the flat block of the vessels: 5 to 1, near-cubic voxels', () => {
    const box = boxOf(100_000, 100_000, 20_000)
    // its 553,482 tetrahedra take the whole budget
    const grid = gridFor(box, 553_482, VOLUME_BUDGET)
    expect(volumeBytes(grid)).toBeGreaterThan(0.95 * (VOLUME_BUDGET - TARGET_MARGIN))
    expect(volumeBytes(grid) + TARGET_MARGIN).toBeLessThanOrEqual(VOLUME_BUDGET)
    expect(grid[0] / grid[2]).toBeCloseTo(5, 1)
    expect(grid[2]).toBeGreaterThan(50)
    const edges = voxelOf(box, grid)
    expect(Math.max(...edges) / Math.min(...edges)).toBeLessThan(1.05)
  })

  it('1 to 4 panels share the budget: one grid, one owner per voxel, a texel per panel', () => {
    // the flat block of the vessels and the 2e6 example box
    for (const box of [boxOf(100_000, 100_000, 20_000), boxOf(L, L, L)]) {
      let last = Infinity
      for (let panels = 1; panels <= 4; panels++) {
        const grid = gridFor(box, LARGE, VOLUME_BUDGET, panels)
        const voxels = grid[0] * grid[1] * grid[2]
        expect(volumeBytes(grid, panels)).toBe((4 + 4 * panels) * voxels)
        expect(volumeBytes(grid, panels) + TARGET_MARGIN).toBeLessThanOrEqual(VOLUME_BUDGET)
        // most of the share, and fewer voxels with each panel more
        expect(volumeBytes(grid, panels)).toBeGreaterThan(0.95 * (VOLUME_BUDGET - TARGET_MARGIN))
        expect(voxels).toBeLessThan(last)
        last = voxels
      }
    }
    expect(gridFor(boxOf(L, L, L), LARGE, VOLUME_BUDGET, 4)).toEqual([215, 215, 215])
    expect(() => gridFor(boxOf(L, L, L), LARGE, VOLUME_BUDGET, 0)).toThrow(/panels/)
  })

  it('a smaller budget, a coarser grid of the same aspect', () => {
    const box = boxOf(300, 200, 100)
    const grid = gridFor(box, LARGE, TARGET_MARGIN + (OWNER_BYTES + TEXEL_BYTES) * 6000)
    expect(grid).toEqual([30, 20, 10])
  })

  it('an extreme aspect: at most the largest 3D texture, the rest to the other axes', () => {
    const box = boxOf(1e6, 10, 10)
    const grid = gridFor(box, LARGE, VOLUME_BUDGET)
    expect(grid[0]).toBe(MAX_DIMENSION)
    expect(grid[1]).toBe(grid[2])
    expect(grid[1]).toBeGreaterThan(50)
    expect(volumeBytes(grid) + TARGET_MARGIN).toBeLessThanOrEqual(VOLUME_BUDGET)
    // no extent on an axis: one voxel there
    const flat = gridFor(boxOf(100, 100, 0), LARGE, VOLUME_BUDGET)
    expect(flat[2]).toBe(1)
    expect(flat[0]).toBe(MAX_DIMENSION)
  })

  it('a small mesh: the floor, far below the budget, whatever the panels', () => {
    // the fixture's box of 8^3 cubes: 3,072 tetrahedra, 203^3 voxels (64 MiB) rather than 293^3
    // (192 MiB)
    const box = boxOf(L, L, L)
    expect(MIN_VOXELS).toBe(2 ** 23)
    for (let panels = 1; panels <= 4; panels++) {
      expect(gridFor(box, 3072, VOLUME_BUDGET, panels)).toEqual([203, 203, 203])
    }
    expect(volumeBytes([203, 203, 203])).toBeLessThan(64 * MiB)
    // the floor follows the aspect too
    const slab = gridFor(boxOf(1000, 1000, 75), 3072, VOLUME_BUDGET)
    const voxels = slab[0] * slab[1] * slab[2]
    expect(voxels).toBeLessThanOrEqual(MIN_VOXELS)
    expect(voxels).toBeGreaterThan(0.95 * MIN_VOXELS)
    expect(slab[2] / slab[0]).toBeCloseTo(0.075, 2)
    // a budget below the floor: the budget
    expect(gridFor(box, 3072, TARGET_MARGIN + (OWNER_BYTES + TEXEL_BYTES) * 8 ** 3)).toEqual([
      8, 8, 8,
    ])
  })

  it('the live 75 um slab: voxels of 1.4 um, 53 across its height', () => {
    // its 32,035 tetrahedra take the floor; its box, a hexagon of 300 um radius 75 um high
    const box = boxOf(600, 519.6, 75)
    const grid = gridFor(box, 32_035, VOLUME_BUDGET)
    const voxels = grid[0] * grid[1] * grid[2]
    expect(voxels).toBeLessThanOrEqual(MIN_VOXELS)
    expect(voxels).toBeGreaterThan(0.97 * MIN_VOXELS)
    const edges = voxelOf(box, grid)
    expect(Math.max(...edges)).toBeLessThan(1.45)
    expect(Math.max(...edges) / Math.min(...edges)).toBeLessThan(1.05)
    expect(grid[2]).toBeGreaterThanOrEqual(53)
  })

  it('a mesh between: voxels in proportion to its tetrahedra', () => {
    // twice and three times the 3D example of the docs (130,505 tetrahedra, at the floor itself):
    // 64 voxels each (16.7 M and 25.1 M)
    for (const tetrahedra of [2 * 130_505, 3 * 130_505]) {
      const grid = gridFor(boxOf(L, L, L), tetrahedra, VOLUME_BUDGET)
      const voxels = grid[0] * grid[1] * grid[2]
      expect(voxels).toBeLessThanOrEqual(VOXELS_PER_TETRAHEDRON * tetrahedra)
      expect(voxels).toBeGreaterThan(0.97 * VOXELS_PER_TETRAHEDRON * tetrahedra)
      expect(grid[0]).toBe(grid[2])
    }
    expect(volumeBytes(gridFor(boxOf(L, L, L), 130_505, VOLUME_BUDGET))).toBeLessThan(65 * MiB)
    expect(volumeBytes(gridFor(boxOf(L, L, L), 2 * 130_505, VOLUME_BUDGET))).toBeLessThan(128 * MiB)
  })

  it('a large mesh: the whole budget', () => {
    // the seven lobules: 451,779 tetrahedra, past the budget for one panel and for two
    for (const panels of [1, 2]) {
      const grid = gridFor(boxOf(1100, 1000, 150), 451_779, VOLUME_BUDGET, panels)
      expect(volumeBytes(grid, panels) + TARGET_MARGIN).toBeLessThanOrEqual(VOLUME_BUDGET)
      expect(volumeBytes(grid, panels)).toBeGreaterThan(0.95 * (VOLUME_BUDGET - TARGET_MARGIN))
    }
  })

  it('a budget below the margin is refused', () => {
    expect(() => gridFor(boxOf(1, 1, 1), LARGE, TARGET_MARGIN)).toThrow(/budget/)
  })
})

describe('resample', () => {
  const n = 6
  const mesh = box3dMesh(n)
  const V = mesh.vertices.length / 3
  const at = (v: number): [number, number, number] => [
    mesh.vertices[3 * v] ?? NaN,
    mesh.vertices[3 * v + 1] ?? NaN,
    mesh.vertices[3 * v + 2] ?? NaN,
  ]
  const S = (x: number, y: number, z: number) => box3dField('S', x, y, z, 0)
  const linear = Float64Array.from({ length: V }, (_, v) => S(...at(v)))

  it('a linear field is exact at the voxel centres, x fastest', () => {
    const grid: [number, number, number] = [13, 11, 7]
    const box = box3(mesh.vertices)
    const out = resample(mesh, linear, grid)
    expect(out).toBeInstanceOf(Float32Array)
    expect(out.length).toBe(13 * 11 * 7)
    for (let k = 0; k < 7; k++) {
      for (let j = 0; j < 11; j++) {
        for (let i = 0; i < 13; i++) {
          const p = voxelCentre(box, grid, i, j, k)
          expect(p[0]).toBeCloseTo(((i + 0.5) * L) / 13, 9)
          expect(p[2]).toBeCloseTo(((k + 0.5) * L) / 7, 9)
          const value = out[i + 13 * (j + 11 * k)] ?? NaN
          expect(Math.abs(value - S(...p))).toBeLessThan(1e-6 * Math.abs(S(...p)))
        }
      }
    }
  })

  it('NaN outside the mesh', () => {
    // turned about the vertical axis: the corners of its box lie outside
    const turn = 0.4
    const turned = box3dMesh(4, 4, turn)
    const box = box3(turned.vertices)
    const field = Float64Array.from({ length: turned.vertices.length / 3 }, (_, v) =>
      S(...([...turned.vertices.subarray(3 * v, 3 * v + 3)] as [number, number, number])),
    )
    const grid: [number, number, number] = [17, 17, 3]
    const out = resample(turned, field, grid)
    let inside = 0
    let outside = 0
    for (let k = 0; k < 3; k++) {
      for (let j = 0; j < 17; j++) {
        for (let i = 0; i < 17; i++) {
          const [x, y, z] = voxelCentre(box, grid, i, j, k)
          // back into the cube's frame
          const [dx, dy] = [x - L / 2, y - L / 2]
          const u = L / 2 + Math.cos(turn) * dx + Math.sin(turn) * dy
          const w = L / 2 - Math.sin(turn) * dx + Math.cos(turn) * dy
          const margin = Math.min(u, L - u, w, L - w)
          if (Math.abs(margin) < 1e-3) continue
          const value = out[i + 17 * (j + 17 * k)] ?? NaN
          if (margin < 0) {
            expect(value).toBeNaN()
            outside++
          } else {
            expect(Math.abs(value - S(x, y, z))).toBeLessThan(1e-3)
            inside++
          }
        }
      }
    }
    expect(inside).toBeGreaterThan(400)
    expect(outside).toBeGreaterThan(100)
  })

  it('NaN in the tetrahedra of a missing vertex, the others as before', () => {
    const grid: [number, number, number] = [12, 12, 12]
    // the vertex (3, 3, 3), the centre of the cube, and its neighbour; infinite is missing too
    const centre = 3 + 7 * (3 + 7 * 3)
    const lower = 2 + 7 * (3 + 7 * 3)
    const field = Float64Array.from(linear)
    field[centre] = NaN
    field[lower] = Infinity
    const out = resample(mesh, field, grid)
    const full = resample(mesh, linear, grid)
    const owners = voxelOwners(mesh, grid)
    let missing = 0
    for (let v = 0; v < out.length; v++) {
      const t = owners[v] ?? -1
      expect(t).toBeGreaterThanOrEqual(0)
      const touches = [...mesh.cells.subarray(4 * t, 4 * t + 4)].some(
        (u) => u === centre || u === lower,
      )
      // missing exactly where the voxel's tetrahedron has a missing vertex
      if (touches) {
        expect(out[v]).toBeNaN()
        missing++
      } else {
        expect(out[v]).toBe(full[v])
      }
    }
    expect(missing).toBeGreaterThan(0)
  })

  it('values of another length are refused', () => {
    const grid: [number, number, number] = [3, 3, 3]
    const cellValues = new Float64Array(mesh.cells.length / 4)
    expect(() => resample(mesh, cellValues, grid)).toThrow(/nodal values on a mesh of 343/)
  })

  it('the owners: a tetrahedron which contains the centre, the smallest of them', () => {
    const grid: [number, number, number] = [8, 8, 8]
    const owners = voxelOwners(mesh, grid)
    const box = box3(mesh.vertices)
    // on the diagonal of a cube (of 100 um), which its six tetrahedra share: the first of them
    expect(voxelCentre(box, grid, 0, 0, 0)).toEqual([37.5, 37.5, 37.5])
    expect(owners[0]).toBe(0)
    expect(voxelCentre(box, grid, 1, 1, 1)).toEqual([112.5, 112.5, 112.5])
    expect(owners[1 + 8 * (1 + 8 * 1)]).toBe(6 * (1 + 6 * (1 + 6 * 1)))
    // outside: none
    const turned = box3dMesh(2, 2, 0.6)
    const corner = voxelOwners(turned, [4, 4, 1])
    expect(corner[0]).toBe(-1)
  })

  it('on a face of two tetrahedra: the one of the smaller index', () => {
    // two tetrahedra on either side of the face x = 0 (vertices 0, 1, 2)
    const vertices = Float64Array.of(0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, -1, 0, 0)
    const right = [0, 3, 1, 2]
    const left = [0, 4, 1, 2]
    // x centres at -2/3, 0, 2/3: the middle column lies on the face
    const grid: [number, number, number] = [3, 4, 4]
    const field = Float64Array.of(1, 2, 3, NaN, 5)
    const onFace = 1 + 3 * (0 + 4 * 0) // (0, 0.125, 0.125)
    const first = resample({ vertices, cells: Uint32Array.from([...right, ...left]) }, field, grid)
    expect(first[onFace]).toBeNaN()
    const swapped = resample(
      { vertices, cells: Uint32Array.from([...left, ...right]) },
      field,
      grid,
    )
    // on the face, the value of its three vertices: 1 + 0.125 * (2 - 1) + 0.125 * (3 - 1)
    expect(swapped[onFace]).toBeCloseTo(1.375, 6)
    // off the face, each side its own tetrahedron whatever the order
    const leftVoxel = 0 + 3 * (0 + 4 * 0)
    const rightVoxel = 2 + 3 * (0 + 4 * 0)
    expect(first[rightVoxel]).toBeNaN()
    expect(swapped[rightVoxel]).toBeNaN()
    expect(first[leftVoxel]).toBe(swapped[leftVoxel])
    expect(first[leftVoxel]).toBeCloseTo(1 + (2 / 3) * 4 + 0.125 + 0.25, 6)
  })
})

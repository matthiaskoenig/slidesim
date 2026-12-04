// The picture at rest of the volume mode (volume-draw.ts): its cloud ray marched at every pixel
// of the canvas in steps of half a voxel, in bands of about 500 ms. On SwiftShader it is the
// longest frame of the specs after the first ones, beyond the 5 s of an expect: on 2 CPUs about
// 6.5 s for the box of the 3D fixture (its grid of 203^3 voxels) on the 980 x 601 px canvas of a
// 1280 x 720 page, 9.5 s for the uniform cloud of render3d.spec.ts on 800 x 600 px. A move draws
// its coarse frames at once, but the picture at rest after it (after a turn, a drag of the clip
// plane, a new opacity), and that of new values, take the whole march again: the specs which wait
// for such a picture wait this long.

/** How long a picture at rest of the volume mode which marches its cloud again may take, ms. */
export const REST_FRAME_TIMEOUT = 20_000

// `<voxstrata-voxel-viewer>`: the voxel viewer as a custom element (its styles in its shadow root),
// its attributes the stores (`store`, comma separated), the atlas's budget (`budget`, MiB) and the
// view state (`v`, JSON); it dispatches `state` with the view state as it changes.
import { defineCustomElement } from 'vue'
import VoxelApp from './ui/VoxelApp.vue'

export const VOXEL_VIEWER_TAG = 'voxstrata-voxel-viewer'

export function register(): void {
  if (!customElements.get(VOXEL_VIEWER_TAG)) {
    customElements.define(VOXEL_VIEWER_TAG, defineCustomElement(VoxelApp))
  }
}

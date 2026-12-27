#version 450
// The voxel rays in groups of 16 (XLION_VOX_LANES=16): xlionrender_gi_vox_comp.glsl
#define GI_VOX_LANES 16
#define GI_VOX_ONLY
#include "xlionrender_gi_ref.glsl"

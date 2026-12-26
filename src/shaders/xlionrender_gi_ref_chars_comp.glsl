#version 450
// The ground truth pipeline with the characters in it (XLION_GI_CHARACTERS): only then is it used, so without them the rays cost what they did
#define GI_BVH_PIECES
#include "xlionrender_gi_ref.glsl"

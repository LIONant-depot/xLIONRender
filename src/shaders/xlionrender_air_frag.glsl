#version 450
// The air pass (xLION_Docs areas/render_pipeline/plans/volumetrics_proposal_2026-12-30.md, step 1; xlionrender_air.glsl): a full-screen
// pass after the skin pass, before the blended draws. Each pixel walks from the eye to the solid picture's depth (a ray that hits nothing:
// UBOLight.Air[7].y metres) and puts the air over what is there: L + T x the lit picture. In the materials' layout, as the sun's mask:
// set 0 the shadow atlas, the depth in slot 1, the lit picture in slot 2; set 1 the lights and their cells; set 2 the lighting block.
// Debug view 1 (Air[6].y): L in rgb and T in alpha instead (tools/air_engine.py reads them against tools/air_truth.py)
// Grid mode (AirPush.Size.z = N > 0): fills the ball's grid instead, a texel a cell (8N x N^2/8): the light falling on its middle
#define XMAT_VARYING_IN
#define XLION_NO_GI_PIXEL
#define XLION_TAIL_SCREEN
#define XLION_AIR_PASS
layout(binding = 3) uniform sampler2D AirGrid;      // (the ball's grid of light, step 2: xlionrender_air.glsl AirGridRead)
#include "mb_varying_definition_full.glsl"
VaryingFull In;
#include "mb_standard_pbr.frag"

layout(binding = 1) uniform sampler2D AirDepth;
layout(binding = 2) uniform sampler2D AirLit;
layout(push_constant) uniform air_push_t { mat4 C2W; vec4 Size; } AirPush;      // this view's clip -> camera-centred world; width, height

layout(location = 0) out vec4 OutAir;

void main()
{
    const ivec2 p = ivec2(gl_FragCoord.xy);
    if (AirPush.Size.z > 0.5)
    {
        const int   N = int(AirPush.Size.z);
        const float R = UBOLight.Air[3].w;
        const ivec3 c = ivec3(p.x % N, p.y % N, (p.x / N) + 8 * (p.y / N));
        const vec3  W = UBOLight.Air[3].xyz - R + (vec3(c) + 0.5) * (2.0 * R / float(N));
        OutAir = vec4(AirLight(W - UBOLight.CameraPos.xyz, 2.0 * R / float(N)), 1.0);
        return;
    }
    const vec4  C = texelFetch(AirLit, p, 0);
    const float z = texelFetch(AirDepth, p, 0).r;
    const vec2  Ndc = (vec2(p) + 0.5) / AirPush.Size.xy * 2.0 - 1.0;
    const vec4  W = AirPush.C2W * vec4(Ndc, z >= 1.0 ? 0.5 : z, 1.0);
    const vec3  P = W.xyz / W.w;
    const float d = length(P);
    const vec3  Dir = P / max(d, 1e-9);
    vec3 L; float T;
    AirWalk(Dir, z >= 1.0 ? UBOLight.Air[7].y : d, AirJitter(vec2(p)), L, T);
    OutAir = UBOLight.Air[6].y == 1.0 ? vec4(L, T) : vec4(L + T * C.rgb, C.a);
}

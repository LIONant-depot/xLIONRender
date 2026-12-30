#version 450
// The air pass (xLION_Docs areas/render_pipeline/plans/volumetrics_proposal_2026-12-30.md, step 1; xlionrender_air.glsl): a full-screen
// pass after the skin pass, before the blended draws. Each pixel walks from the eye to the solid picture's depth (a ray that hits nothing:
// UBOLight.Air[7].y metres) and puts the air over what is there: L + T x the lit picture. In the materials' layout, as the sun's mask:
// set 0 the shadow atlas, the depth in slot 1, the lit picture in slot 2; set 1 the lights and their cells; set 2 the lighting block.
// Debug view 1 (Air[6].y): L in rgb and T in alpha instead (tools/air_engine.py reads them against tools/air_truth.py)
// Grid mode (AirPush.Size.z = N > 0): fills the ball's grid instead, a texel a cell (8N x N^2/8): the light falling on its middle
// Froxel mode (AirPush.Size.w 1, step 2b part A): fills the fog's local field instead, a texel a cell (8 GX x 8 GY: 64 slices as 8 x 8 tiles):
// at the middle of the cell on its ray the fog's light added a metre j (rgb) and its extinction sigma_t (a); no fog there: zero
#define XMAT_VARYING_IN
#define XLION_NO_GI_PIXEL
#define XLION_TAIL_SCREEN
#define XLION_AIR_PASS
layout(binding = 3) uniform sampler2D AirGrid;      // (the fog's grid, step 2b)
layout(binding = 5) uniform sampler2D AirBallGrid;  // (the ball's grid of light, step 2: xlionrender_air.glsl AirGridRead)
#include "mb_varying_definition_full.glsl"
VaryingFull In;
#include "mb_standard_pbr.frag"

layout(binding = 1) uniform sampler2D AirDepth;
layout(binding = 2) uniform sampler2D AirLit;
layout(binding = 4) uniform sampler2D AirFar;       // (step 2b: how far each column of the fog's grid is seen - xlionrender_air_far_comp.glsl)
layout(push_constant) uniform air_push_t { mat4 C2W; vec4 Size; } AirPush;      // this view's clip -> camera-centred world; width, height

layout(location = 0) out vec4 OutAir;

void main()
{
    const ivec2 p = ivec2(gl_FragCoord.xy);
    if (AirPush.Size.w > 0.5)
    {
        const ivec2 G = ivec2(UBOLight.Air[9].xy);
        if (G.x <= 0 || G.y <= 0) { OutAir = vec4(0.0); return; }      // (the frame its targets are made: not read yet)
        const int   k = (p.x / G.x) + 8 * (p.y / G.y);
        const ivec2 c = ivec2(p.x % G.x, p.y % G.y);
        const float t0 = AirSliceT(k), t1 = AirSliceT(k + 1), t = 0.5 * (t0 + t1);
        if ((int(UBOLight.Air[9].w) & 4) != 0 && t0 > texelFetch(AirFar, c, 0).r) { OutAir = vec4(0.0); return; }      // (hidden: nobody reads it)
        // (the fog's density the mean of 2 x 2 x 2 points in the cell - a sharp edge, the box's, falls between them, not on the cell's middle only;
        // the light once, at the middle: it is the dear part)
        float kf = 0.0, sf = 0.0;
        for (int q = 0; q < 8; ++q)
        {
            const vec2  o = vec2(float(q & 1), float((q >> 1) & 1)) * 0.5 + 0.25;
            const vec4  Wq = AirPush.C2W * vec4((vec2(c) + o) / vec2(G) * 2.0 - 1.0, 0.5, 1.0);
            const float tq = mix(t0, t1, float(q >> 2) * 0.5 + 0.25);
            float kq, sq;
            AirFogMedium(normalize(Wq.xyz / Wq.w) * tq + UBOLight.CameraPos.xyz, kq, sq);
            kf += kq * 0.125; sf += sq * 0.125;
        }
        const vec4  W = AirPush.C2W * vec4((vec2(c) + 0.5) / vec2(G) * 2.0 - 1.0, 0.5, 1.0);
        const vec3  Dir = normalize(W.xyz / W.w);
        // (2026-12-31, Air[10].z: the smoke ball in the grid too - its density and glow the mean of 2 x 2 x 8 points where the cell is near the
        // ball (8 along the ray: a slice is 0.65 m deep at 6 m, the ball's edge 0.15 m); lit once at the middle with the fog: the ball's
        // per-pixel walk with every light cost 6.8 ms near the camera)
        vec3 gb = vec3(0.0);
        if (UBOLight.Air[10].z > 0.5 && UBOLight.Air[3].w > 0.0
            && distance(Dir * t + UBOLight.CameraPos.xyz, UBOLight.Air[3].xyz) < UBOLight.Air[3].w + max(t * UBOLight.Air[10].x, 0.5 * (t1 - t0)) * 1.5)
        {
            for (int q = 0; q < 32; ++q)
            {
                const vec2  o = vec2(float(q & 1), float((q >> 1) & 1)) * 0.5 + 0.25;
                const vec4  Wq = AirPush.C2W * vec4((vec2(c) + o) / vec2(G) * 2.0 - 1.0, 0.5, 1.0);
                const float tq = mix(t0, t1, (float(q >> 2) + 0.5) / 8.0);
                float kq, sq; vec3 g;
                AirBallMedium(normalize(Wq.xyz / Wq.w) * tq + UBOLight.CameraPos.xyz, kq, sq, g);
                kf += kq * (1.0 / 32.0); sf += sq * (1.0 / 32.0); gb += g * (1.0 / 32.0);
            }
        }
        // (Air[10].y, the cost's split - XLION_AIR_FROXEL_COST: bit 0 the sun unshadowed, bit 1 the lamps unshadowed, bit 2 no light at all, bit 3 the sun's
        // shadow at the cell's own level only, bit 4 with bit 3: the coarsest level alone - the leak test)
        const int Cost = int(UBOLight.Air[10].y);
        if ((Cost & 4) != 0) { OutAir = kf > 0.0 ? vec4(vec3(sf) + gb, kf) : vec4(gb, 0.0); return; }
        g_AirNoSunShadow = (Cost & 1) != 0; g_AirNoLampShadow = (Cost & 2) != 0; g_AirCheapSun = (Cost & 8) != 0; g_AirNetOnly = (Cost & 16) != 0;
        OutAir = kf > 0.0 ? vec4((sf * (1.0 / (4.0 * PI))) * AirLight(Dir * t, max(t * UBOLight.Air[10].x, 0.5 * (t1 - t0))) + gb, kf) : vec4(gb, 0.0);
        return;
    }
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
    if (UBOLight.Air[9].x > 0.5) g_AirW2C = inverse(AirPush.C2W);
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

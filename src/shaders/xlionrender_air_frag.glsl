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
layout(binding = 3) uniform sampler2D AirGrid;      // (the ball's grid of light, step 2: xlionrender_air.glsl AirGridRead)
#include "mb_varying_definition_full.glsl"
VaryingFull In;
#include "mb_standard_pbr.frag"

layout(binding = 1) uniform sampler2D AirDepth;
layout(binding = 2) uniform sampler2D AirLit;
layout(binding = 4) uniform sampler2D AirFar;       // (step 2b: how far each column of the fog's grid is seen - xlionrender_air_far_comp.glsl)
layout(push_constant) uniform air_push_t { mat4 C2W; vec4 Size; vec4 Prev[3]; } AirPush;      // (Prev: froxel mode's history, the last frame's world -> clip rows x, y, w)
layout(binding = 5) uniform sampler2D AirPrev;      // (step 2b, XLION_AIR_FROXEL_HISTORY: the last frame's local field)      // this view's clip -> camera-centred world; width, height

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
        // (history, Air[11].w: the light's point jittered within the cell, a new place a frame - 16 places, a Halton (2, 3) set in xy, a
        // golden-ratio walk along the ray - so the blend with the last frames averages the cell instead of lighting its middle again)
        vec2  oj = vec2(0.5); float tj = t;
        if (UBOLight.Air[11].w > 0.5)
        {
            const int f = int(UBOLight.Air[7].x) & 15;
            oj = vec2(AirHalton(f + 1, 2), AirHalton(f + 1, 3));
            tj = mix(t0, t1, fract(0.5 + 0.61803399 * float(f)));
        }
        const vec4  W = AirPush.C2W * vec4((vec2(c) + oj) / vec2(G) * 2.0 - 1.0, 0.5, 1.0);
        const vec3  Dir = normalize(W.xyz / W.w);
        // (Air[10].y, the cost's split - XLION_AIR_FROXEL_COST: bit 0 the sun unshadowed, bit 1 the lamps unshadowed, bit 2 no light at all, bit 3 the sun's
        // shadow at the cell's own level only)
        const int Cost = int(UBOLight.Air[10].y);
        if ((Cost & 4) != 0) { OutAir = kf > 0.0 ? vec4(vec3(sf), kf) : vec4(0.0); return; }
        g_AirNoSunShadow = (Cost & 1) != 0; g_AirNoLampShadow = (Cost & 2) != 0; g_AirCheapSun = (Cost & 8) != 0;
        if (kf <= 0.0) { OutAir = vec4(0.0); return; }
        vec3 j = (sf * (1.0 / (4.0 * PI))) * AirLight(Dir * tj, max(t * UBOLight.Air[10].x, 0.5 * (t1 - t0)));
        if (UBOLight.Air[10].z > 0.0)
        {   // (the light a metre the last frame gave this place: its cell found by projecting the cell's middle with the last frame's camera; the
            // light is stored, not the density - j / sigma_t, the light a unit of fog, is what carries over when the fog itself moved)
            const vec3  Pm = normalize((AirPush.C2W * vec4((vec2(c) + 0.5) / vec2(G) * 2.0 - 1.0, 0.5, 1.0)).xyz) * t + UBOLight.Air[11].xyz;
            const float cw = dot(AirPush.Prev[2], vec4(Pm, 1.0));
            const vec2  q  = vec2(dot(AirPush.Prev[0], vec4(Pm, 1.0)), dot(AirPush.Prev[1], vec4(Pm, 1.0))) / cw * 0.5 + 0.5;
            const int   kp = AirSliceOf(length(Pm));
            if (cw > 0.0 && all(greaterThan(q, vec2(0.0))) && all(lessThan(q, vec2(1.0))) && abs(length(Pm) - 0.5 * (AirSliceT(kp) + AirSliceT(kp + 1))) < AirSliceT(kp + 1) - AirSliceT(kp))
            {
                const ivec2 pq = ivec2(q * vec2(G)) + ivec2((kp & 7) * G.x, (kp >> 3) * G.y);
                const vec4  H  = texelFetch(AirPrev, pq, 0);
                if (H.a > 0.0) j = mix(H.rgb / H.a * kf, j, UBOLight.Air[10].z);
            }
        }
        OutAir = vec4(j, kf);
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

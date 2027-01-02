#version 450
// The air pass (xLION_Docs areas/render_pipeline/plans/volumetrics_proposal_2026-12-30.md, step 1; xlionrender_air.glsl): a full-screen
// pass after the skin pass, before the blended draws. Each pixel walks from the eye to the solid picture's depth (a ray that hits nothing:
// UBOLight.Air[7].y metres) and puts the air over what is there: L + T x the lit picture. In the materials' layout, as the sun's mask:
// set 0 the shadow atlas, the depth in slot 1, the lit picture in slot 2; set 1 the lights and their cells; set 2 the lighting block.
// Debug view 1 (Air[6].y): L in rgb and T in alpha instead (tools/air_engine.py reads them against tools/air_truth.py)
// Grid mode (AirPush.Size.z = N > 0): fills the ball's grid instead, a texel a cell (8N x N^2/8): the light falling on its middle
// Half mode (AirPush.Size.z -2, a level with a GroundMist): the walk alone, L and T, of every second pixel each way into AirHalf. Then Size.z -1: the
// full picture takes its air from there (AirFromHalf), and walks itself only where none of the four neighbours lies at its depth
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
#define XLION_PROBE_MEAN      // (SurfelGIProbes: the light from all sides, no normal)
#include "xlionrender_surfel_gi.glsl"
#include "mb_standard_pbr.frag"

layout(binding = 1) uniform sampler2D AirDepth;
layout(binding = 2) uniform sampler2D AirLit;
layout(binding = 4) uniform sampler2D AirFar;       // (step 2b: how far each column of the fog's grid is seen - xlionrender_air_far_comp.glsl)
layout(binding = 7) uniform sampler2D AirHalf;      // (with a GroundMist: the walk of every second pixel each way, L and T - the mode below)
layout(push_constant) uniform air_push_t { mat4 C2W; vec4 Size; } AirPush;      // this view's clip -> camera-centred world; width, height

layout(location = 0) out vec4 OutAir;

// The air of full-size pixel p (depth z) from the half picture, whose texel c is the walk of pixel 2c. The stored depth is linear across the screen on a
// flat surface: where the mixed depth of the neighbours is the pixel's own, they lie on one surface and their air is mixed; else the neighbour nearest
// in depth, when within 5 % of the distance; else false
bool AirFromHalf(in const ivec2 p, in const float z, out vec4 A)
{
    const ivec2 Last = ivec2(AirPush.Size.xy) - 1, i = p >> 1, o = p & 1;
    // First a soft mix, 3 or 4 texels each way (1 2 1, or 1 3 3 1 between two): it takes out the dots of the walk's shifted start. Four filtered reads
    // give those weights; the depth is asked at the four corners, whose mean is the pixel's own on a flat surface
    const vec2 H = vec2((Last >> 1) + 1), m = vec2(i) + 0.5, lo = m - mix(vec2(0.5), vec2(0.25), vec2(o)), hi = m + mix(vec2(0.5), vec2(1.25), vec2(o));
    const ivec2 c0 = (i - 1) * 2, c1 = (i + 1 + o) * 2;
    if (all(greaterThanEqual(c0, ivec2(0))) && all(lessThanEqual(c1, Last)))
    {
        const float zSoft = 0.25 * (texelFetch(AirDepth, c0, 0).r + texelFetch(AirDepth, c1, 0).r + texelFetch(AirDepth, ivec2(c0.x, c1.y), 0).r + texelFetch(AirDepth, ivec2(c1.x, c0.y), 0).r);
        if (abs(zSoft - z) <= 0.02 * (1.0 - z))
        {
            A = 0.25 * (textureLod(AirHalf, lo / H, 0.0) + textureLod(AirHalf, hi / H, 0.0) + textureLod(AirHalf, vec2(lo.x, hi.y) / H, 0.0) + textureLod(AirHalf, vec2(hi.x, lo.y) / H, 0.0));
            return true;
        }
    }
    // Near an edge: the four around it
    A = texelFetch(AirHalf, i, 0);
    if (o == ivec2(0)) return true;
    vec4  Mix = vec4(0.0); float zMix = 0.0, Best = 1e9;
    for (int q = 0; q < 4; ++q)
    {
        const ivec2 e = ivec2(q & 1, q >> 1);
        if (any(greaterThan(e, o))) continue;
        const ivec2 c = min(i + e, Last >> 1);
        const float w = (o.x == 1 ? 0.5 : 1.0) * (o.y == 1 ? 0.5 : 1.0), zq = texelFetch(AirDepth, c * 2, 0).r;
        const vec4  Aq = texelFetch(AirHalf, c, 0);
        Mix += w * Aq; zMix += w * zq;
        if (abs(zq - z) < Best) { Best = abs(zq - z); A = Aq; }
    }
    if (abs(zMix - z) <= 0.02 * (1.0 - z)) { A = Mix; return true; }
    return Best <= 0.05 * (1.0 - z);
}

// The light around a point of the fog, the mean over all directions (radiance): the bounced light's probes where the level has them (AirPush.Size.z 1 in
// the froxel mode: their buffer is bound as GIMesh), else what its surfaces take for the sky's (EnvLighting)
vec3 AirSky(in const vec3 P)
{
    if (AirPush.Size.z > 0.5)
    {
        const vec4 E = SurfelGIProbes(P, vec3(0.0));
        if (E.w > 0.5) return E.rgb * (1.0 / PI);
    }
    if (UBOLight.EnvParams.x <= 0.5) return UBOLight.AmbientLightColor.rgb * (1.0 / PI);
    vec3 Sum = vec3(0.0);
    for (int a = 0; a < 6; ++a) { vec3 D = vec3(0.0); D[a >> 1] = (a & 1) != 0 ? -1.0 : 1.0; Sum += EnvSample(D, 1.0); }
    return Sum * (UBOLight.EnvParams.y / 6.0);
}

void main()
{
    const bool  bHalf = AirPush.Size.z < -1.5;
    const ivec2 p = ivec2(gl_FragCoord.xy) * (bHalf ? 2 : 1);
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
        g_AirMistFloor = 0.02;      // (with a GroundMist a cell whose middle is under the ground takes its light from just above it: else the floor shadows it, dark rings)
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
        // (Air[10].y, the cost's split - XLION_AIR_FROXEL_COST: bit 0 the sun unshadowed, bit 1 the lamps unshadowed, bit 2 no light at all, bit 3 the sun's
        // shadow at the cell's own level only, bit 4 with bit 3: the coarsest level alone - the leak test)
        const int Cost = int(UBOLight.Air[10].y);
        if ((Cost & 4) != 0) { OutAir = kf > 0.0 ? vec4(vec3(sf), kf) : vec4(0.0); return; }
        g_AirNoSunShadow = (Cost & 1) != 0; g_AirNoLampShadow = (Cost & 2) != 0; g_AirCheapSun = (Cost & 8) != 0; g_AirNetOnly = (Cost & 16) != 0;
        g_AirGlow = UBOLight.Air[8].y; g_AirGlowDir = Dir;
        const vec3  P = vec3(Dir.x * t, UBOLight.Air[1].y > 0.0 ? max(Dir.y * t, UBOLight.Air[1].w + 0.1 - UBOLight.CameraPos.y) : Dir.y * t, Dir.z * t);
        OutAir = kf > 0.0 ? vec4((sf * (1.0 / (4.0 * PI))) * AirLight(P, max(t * UBOLight.Air[10].x, 0.5 * (t1 - t0))), kf) : vec4(0.0);
        if (kf > 0.0 && UBOLight.Air[8].z > 0.0) OutAir.rgb += (sf * UBOLight.Air[8].z) * AirSky(P);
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
    const float z = texelFetch(AirDepth, p, 0).r;
    vec4 A;
    if (AirPush.Size.z < -0.5 && !bHalf && AirFromHalf(p, z, A)) { OutAir = UBOLight.Air[6].y == 1.0 ? A : vec4(A.rgb + A.a * C.rgb, C.a); return; }
    if (UBOLight.Air[9].x > 0.5) g_AirW2C = inverse(AirPush.C2W);
    const vec2  Ndc = (vec2(p) + 0.5) / AirPush.Size.xy * 2.0 - 1.0;
    const vec4  W = AirPush.C2W * vec4(Ndc, z >= 1.0 ? 0.5 : z, 1.0);
    const vec3  P = W.xyz / W.w;
    const float d = length(P);
    const vec3  Dir = P / max(d, 1e-9);
    vec3 L; float T;
    AirWalk(Dir, z >= 1.0 ? UBOLight.Air[7].y : d, AirJitter(gl_FragCoord.xy - 0.5), L, T);      // (the half picture's own pixels: their pattern stays even)
    OutAir = bHalf || UBOLight.Air[6].y == 1.0 ? vec4(L, T) : vec4(L + T * C.rgb, C.a);
}

// The air (xLION_Docs areas/render_pipeline/plans/volumetrics_proposal_2026-12-30.md, step 1: the prototype): fog by height and a box of
// thicker fog, one ball of smoke by formula with a glowing core. Light is followed once, as tools/air_truth.py follows it: lamp or sun ->
// one bounce in the air, alike in all directions -> eye. Every stretch of air is two numbers: the light it adds (L) and the share it lets
// through (T). Included by mb_standard_pbr.frag after the lights and the sun's pages, so the walk asks the same shadows as a wall does:
// the sun's pages and the movers' maps (people), each lamp's pages and the lamps' maps of the movers.
//  - The air pass (xlionrender_air_frag.glsl): each pixel walks from the eye to what is solid there, after the skin pass, before glass.
//  - Glass (Output_PBR.glsl, XMAT_TRANSLUCENT) walks to its own depth: dual source blending makes the pane exact over the air already on
//    the solid picture: G T + (1 - tint) L + tint x behind (tools/air_check.py, the "tint" layer).
//  - Every surface's light from the sun and the lamps is cut by the air between them (AirTowards): the smoke's shadow on the floor.
// UBOLight.Air (instance::fillAir, XLION_AIR...; all world space):
//   [0] x 1 on, y the fog's extinction at its floor (a metre), z its height (it falls by e every z), w its albedo
//   [1] x how many boxes (FogVolume, up to 4: [12 + 2i] xyz low corner, w its added extinction; [13 + 2i] xyz high corner)   [2] w the fog's floor (y)
//   [3] xyz the ball's centre, w its radius                                [4] x its extinction, y its soft edge, z its albedo, w the core's radius
//   [5] xyz the core's glow (light added a metre), w the most steps a stretch of fog takes
//   [6] x steps through the ball, y the debug view (1: L and T in the picture), z 1 the steps jittered, w the grid's N for the ball's light (0: at every step)
//   [7] x this frame (the jitter), y how far a ray that hits nothing goes, z 1 surfaces take the air's shadow, w the longest step in fog (m)
//   [8] x the pixel's angle (its footprint a metre away), y the fog's glow (0 to 0.9), z how much of the light around it the fog sends on too (0 to 1), w free
//   [9] step 2b, the fog's grid (froxels; 0: off): x its columns GX, y its rows GY, z its slices N, w the read (bit 0: the fast filtered read,
//       bit 1: a test - the ball's chord is walked even when it holds nothing)        [10] x a cell's angle
//   [11] x 1: glass reads the grid (slot 13 of the lit pipelines, the main view's copy), yz 1 / the view's size
#ifndef XLIONRENDER_AIR_GLSL
#define XLIONRENDER_AIR_GLSL

bool AirOn() { return UBOLight.Air[0].x > 0.5; }

// The GroundMist (xlionrender_mist_comp.glsl): Air[1].y its extinction at the ground (0: none), z its height, w the ground's y; Air[2] x, y the world
// x, z of its square's corner, z 1 / the square's side. Only the air pass reads it (glass through the fog's grid)
// ponytail: the light's own way through it is not dimmed (AirTowards) - a low layer; the flat layer's formula there if it looks too bright
#ifdef XLION_AIR_PASS
layout(binding = 6) uniform sampler2D AirMist;
float g_AirMistFloor = 0.0;      // (the fog's grid keeps a little mist in an opened wake, so that the light is known there: AirMistStretch takes the light from it)
float AirMistRest(in const vec3 W) { const float y = W.y - UBOLight.Air[1].w; return y < -0.5 || y > 8.0 * UBOLight.Air[1].z ? 0.0 : UBOLight.Air[1].y * exp(-max(y, 0.0) / UBOLight.Air[1].z); }
float AirMistAt(in const vec3 W)
{
    if (UBOLight.Air[1].y <= 0.0) return 0.0;
    const float y = W.y - UBOLight.Air[1].w;
    if (y < -0.5 || y > 8.0 * UBOLight.Air[1].z) return 0.0;
    const vec2 u = (W.xz - UBOLight.Air[2].xy) * UBOLight.Air[2].z;
    const float m = all(greaterThan(u, vec2(0.002))) && all(lessThan(u, vec2(0.998))) ? textureLod(AirMist, u, 0.0).r : 1.0;
    return UBOLight.Air[1].y * m * exp(-max(y, 0.0) / UBOLight.Air[1].z);
}
#endif

// The fog's (by height, and the box's) extinction k and scattering s (k x albedo) at world point W
void AirFogMedium(in const vec3 W, out float k, out float s)
{
    const float y = max(W.y - UBOLight.Air[2].w, 0.0);
    float f = UBOLight.Air[0].y * exp(-y / UBOLight.Air[0].z);
#ifdef XLION_AIR_PASS
    f += g_AirMistFloor > 0.0 ? max(AirMistAt(W), g_AirMistFloor * AirMistRest(W)) : AirMistAt(W);
#endif
    k = f; s = f * UBOLight.Air[0].w;
    for (int i = 0; i < int(UBOLight.Air[1].x); ++i)      // (the FogVolume boxes: Air[12 + 2i] low corner and its added extinction, Air[13 + 2i] high corner)
        if (all(greaterThan(W, UBOLight.Air[12 + 2 * i].xyz)) && all(lessThan(W, UBOLight.Air[13 + 2 * i].xyz))) { k += UBOLight.Air[12 + 2 * i].w; s += UBOLight.Air[12 + 2 * i].w * UBOLight.Air[0].w; }
}
// The ball's extinction, scattering and glow (light added a metre) at world point W
void AirBallMedium(in const vec3 W, out float k, out float s, out vec3 g)
{
    const float r = distance(W, UBOLight.Air[3].xyz);
    k = UBOLight.Air[4].x * clamp((UBOLight.Air[3].w - r) / max(UBOLight.Air[4].y, 1e-6), 0.0, 1.0);
    s = k * UBOLight.Air[4].z;
    g = r < UBOLight.Air[4].w ? UBOLight.Air[5].xyz : vec3(0.0);
}
// Extinction k, scattering s and the glow g of everything at world point W
void AirMedium(in const vec3 W, out float k, out float s, out vec3 g)
{
    float kf, sf;
    AirFogMedium(W, kf, sf);
    AirBallMedium(W, k, s, g);
    k += kf; s += sf;
}

// The integral of exp(-max(y, 0) / H) dy from 0 to y (below the fog's floor it is as thick as at the floor)
float AirFogPrimitive(in const float y, in const float H) { return y < 0.0 ? y : H * (1.0 - exp(-y / H)); }

// The fog's and the box's optical depth from A to B (world), exactly
float AirFogDepth(in const vec3 A, in const vec3 B)
{
    const vec3  d   = B - A;
    const float Len = length(d);
    if (Len <= 0.0) return 0.0;
    const float H = UBOLight.Air[0].z, ya = A.y - UBOLight.Air[2].w, yb = B.y - UBOLight.Air[2].w, dy = yb - ya;
    float Od = abs(dy) < 1e-4 * Len ? exp(-max(0.5 * (ya + yb), 0.0) / H) * Len : (AirFogPrimitive(yb, H) - AirFogPrimitive(ya, H)) / dy * Len;
    Od *= UBOLight.Air[0].y;
    const vec3 Inv = 1.0 / mix(d, vec3(1e-9), lessThan(abs(d), vec3(1e-9)));
    for (int i = 0; i < int(UBOLight.Air[1].x); ++i)
    {
        const vec3 a = (UBOLight.Air[12 + 2 * i].xyz - A) * Inv, b = (UBOLight.Air[13 + 2 * i].xyz - A) * Inv;
        const float t0 = max(max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z)), 0.0), t1 = min(min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z)), 1.0);
        Od += UBOLight.Air[12 + 2 * i].w * max(t1 - t0, 0.0) * Len;
    }
    return Od;
}

// Where the ray A + t D (unit D) is inside the ball, within [0, Len]: false when it never is
bool AirBallSpan(in const vec3 A, in const vec3 D, in const float Len, out float t0, out float t1)
{
    t0 = 0.0; t1 = 0.0;
    if (UBOLight.Air[4].x <= 0.0 && dot(UBOLight.Air[5].xyz, vec3(1.0)) <= 0.0 && !(UBOLight.Air[9].x > 0.5 && (int(UBOLight.Air[9].w) & 2) != 0)) return false;
    const vec3  o = A - UBOLight.Air[3].xyz;
    const float b = dot(o, D), h = b * b - (dot(o, o) - UBOLight.Air[3].w * UBOLight.Air[3].w);
    if (h <= 0.0) return false;
    const float q = sqrt(h);
    t0 = max(-b - q, 0.0); t1 = min(-b + q, Len);
    return t1 > t0;
}

// The ball's optical depth from A to B (world): n steps along the chord
float AirBallDepth(in const vec3 A, in const vec3 B, in const int n)
{
    const float Len = distance(A, B);
    if (Len <= 0.0) return 0.0;
    const vec3 D = (B - A) / Len;
    float t0, t1;
    if (!AirBallSpan(A, D, Len, t0, t1)) return 0.0;
    const float h = (t1 - t0) / float(n), E = max(UBOLight.Air[4].y, 1e-6);
    float Sum = 0.0;
    for (int i = 0; i < n; ++i) Sum += clamp((UBOLight.Air[3].w - distance(A + D * (t0 + h * (float(i) + 0.5)), UBOLight.Air[3].xyz)) / E, 0.0, 1.0);
    return UBOLight.Air[4].x * Sum * h;
}

// The share of light let through from World over Dist along Dir (toward a light)
float AirTowards(in const vec3 World, in const vec3 Dir, in const float Dist)
{
    if (!AirOn()) return 1.0;
    const vec3 B = World + Dir * Dist;
    return exp(-(AirFogDepth(World, B) + AirBallDepth(World, B, 8)));
}
// The same for a surface (Air[7].z 0: surfaces do not take the air's shadow)
float AirTowardsSurface(in const vec3 World, in const vec3 Dir, in const float Dist) { return UBOLight.Air[7].z > 0.5 ? AirTowards(World, Dir, Dist) : 1.0; }

bool g_AirNoSunShadow = false, g_AirNoLampShadow = false, g_AirCheapSun = false, g_AirNetOnly = false;      // (step 2b's cost split only: XLION_AIR_FROXEL_COST)
// The fog's glow (Air[8].y; Henyey and Greenstein): how much of a light from direction L the fog sends along the ray Dir back to the eye, against sending it
// evenly (1). Only the fog's grid is filled with it (g_AirGlow, g_AirGlowDir); the ball's light and a walk without the grid stay even
float g_AirGlow = 0.0; vec3 g_AirGlowDir = vec3(0.0);
float AirGlow(in const vec3 L) { const float g = g_AirGlow, d = 1.0 + g * g - 2.0 * g * dot(L, g_AirGlowDir); return g > 0.0 ? (1.0 - g * g) / (d * sqrt(d)) : 1.0; }

// The sun's light falling on a point in the air (world), shadowed by what is solid (the pages, the people's maps) and by the air
vec3 AirSun(in const vec3 W, in const float Foot)
{
    if (UBOLight.wSpaceLightPos.w != 0.0 || UBOLight.LightParams.z <= 0.0) return vec3(0.0);
    const vec3 L = normalize(UBOLight.wSpaceLightPos.xyz);
    g_VSMFoot = max(Foot, 1e-6);
    float S = 1.0;
    if (UBOLight.VSMParams.x != 0.0 && !g_AirNoSunShadow)
    {
        if (g_AirCheapSun)
        {   // (step 2b, XLION_AIR_FROXEL_COST bit 3: the pages from three levels finer than the cell's, one 4 x 4 filter - no blocker search, no level blend:
            // a cell already averages its own volume; a level without its page: the next coarser one. The people's maps as before)
            const int n = int(UBOLight.VSMParams.z);
            int Level = clamp(int(floor(log2(max(Foot, 1e-6) / UBOLight.VSMParams.y) + UBOLight.VSMParams3.x)), 0, n - 1);
            // (three levels finer than the cell's own, then upward to the first page there: from the cell's own level a closed room leaked 4 % of
            // the open fog's sun - a coarse level cannot see a roof 1.5 m up; from level 0 none, 0.25 ms dearer; from 3 finer none, 0.16 ms dearer -
            // the leak test, records/2026-12-30_air_step2b_partA.md)
            Level = g_AirNetOnly ? n - 1 : max(Level - 3, 0);      // (g_AirNetOnly: the leak test, the net alone)
            S = -1.0;
            for (; Level < n && S < 0.0; ++Level) S = ShadowVSMAt(Level, W, L, vec2(0.0), vec2(0.0), 1.0);
            if (S < 0.0) S = 1.0;
            if (S > 0.0) S = min(S, VSMMoverMaps(W, L));
        }
        else S = ShadowVSM(W, L);
    }
    if (S <= 0.0) return vec3(0.0);
    return UBOLight.LightColor.rgb * BlackbodyTint(UBOLight.LightParams.y) * UBOLight.LightParams.z * S * AirTowards(W, L, 200.0) * AirGlow(L);
}

// The lamps' light falling on a point in the air (camera-centred P): every lamp of its cell, each with its pages, its maps of the people
// and the air on the way. A lamp past the 32 with pages lights the air unshadowed (ponytail: a ray, proposal "The steps")
vec3 AirLamps(in const vec3 P, in const float Foot)
{
    vec3 Sum = vec3(0.0);
    if (UBOLight.LocalCount.x < 0.5) return Sum;
    const int Cell = int(UBOLight.LocalCount.y) == 0 ? -1 : LocalLightCell(P + UBOLight.CameraPos.xyz);
    uint n, First = 0u, EntryBase = 0u;
    if (Cell < 0) n = uint(UBOLight.LocalCount.x);
    else
    {
        const uint Base = uint(UBOLight.LocalBase.y);
        n = LightCells[Base + 2u * uint(Cell) + 1u] & 0xFFFFFFu;
        First = LightCells[Base + 2u * uint(Cell)]; EntryBase = Base + uint(2 * kCellLevels * kLevelCells);
    }
    g_LocalFoot = max(Foot, 1e-6);
    for (uint k = 0u; k < n && k < 64u; ++k)
    {
        const int i = Cell < 0 ? int(k) : int(LightCells[EntryBase + 2u * (First + k)]);
        const LocalLightData Ld = LocalLightList[int(UBOLight.LocalBase.x) + i];
        if (Ld.DirCosOuter.w < -2.5) continue;                                      // (the GI's glowing surfels light no air)
        const vec3  ToLight = Ld.PosRadius.xyz - P;
        const float Dist = length(ToLight), s = Dist / Ld.PosRadius.w;
        if (s >= 1.0 || Dist < 1e-6) continue;
        const vec3 L = ToLight / Dist;
        float Att = LightDistanceFalloff(s, 1.0);
        if (Ld.DirCosOuter.w > -1.5) Att *= LightSpotCone(dot(-L, Ld.DirCosOuter.xyz), Ld.DirCosOuter.w, Ld.Color.w);
        if (Att < 1e-4) continue;
        g_LocalFaceN = L;
        float Sh = g_AirNoLampShadow ? 1.0 : LocalShadow(Ld, P - Ld.PosRadius.xyz, L);
        if (Sh > 0.0 && !g_AirNoLampShadow) Sh = min(Sh, LocalLampMaps(Ld, P - Ld.PosRadius.xyz));
        if (Sh <= 0.0) continue;
        Sum += Ld.Color.rgb * (Att * Sh * AirTowards(P + UBOLight.CameraPos.xyz, L, Dist) * AirGlow(L));
    }
    return Sum;
}

// The light falling on a point in the air from everything (camera-centred P)
vec3 AirLight(in const vec3 P, in const float Foot) { return AirSun(P + UBOLight.CameraPos.xyz, Foot) + AirLamps(P, Foot); }

// Idea 2 (step 2): the ball's light from a grid instead of at every step. Air[6].w = N: N^3 cells over the ball's cube (centre Air[3].xyz,
// half side its radius), each the light falling on the cell's middle (AirLight, filled by the air pass's grid mode: xlionrender_air_frag.glsl);
// laid out as N tiles of N x N, 8 a row, in a 2D target (AirGrid, slot 3). Read with the 8 cells around, weighted (trilinear). Only in the
// air pass (XLION_AIR_PASS); a pane (AirOverGlass) lights at every step
bool g_AirGrid = false;
#ifdef XLION_AIR_PASS
vec3 AirGridCell(in ivec3 c, in const int N)
{
    c = clamp(c, ivec3(0), ivec3(N - 1));
    return texelFetch(AirBallGrid, ivec2((c.z & 7) * N + c.x, (c.z >> 3) * N + c.y), 0).rgb;
}
vec3 AirGridRead(in const vec3 W)
{
    const int   N = int(UBOLight.Air[6].w);
    const float R = UBOLight.Air[3].w;
    const vec3  u = (W - (UBOLight.Air[3].xyz - R)) / (2.0 * R) * float(N) - 0.5;
    const ivec3 i = ivec3(floor(u));
    const vec3  f = u - floor(u);
    vec3 Sum = vec3(0.0);
    for (int q = 0; q < 8; ++q)
    {
        const ivec3 o = ivec3(q & 1, (q >> 1) & 1, q >> 2);
        const vec3  w = mix(vec3(1.0) - f, f, vec3(o));
        Sum += (w.x * w.y * w.z) * AirGridCell(i + o, N);
    }
    return Sum;
}
#endif
#ifndef XLION_AIR_PASS
layout(binding = 13) uniform sampler2D AirGlassGrid;      // (step 2b: the main view's fog grid, for glass - instance::m_AirGlassGrid)
#define XLION_AIR_GRID_TEX AirGlassGrid
vec2 g_AirGlassXY = vec2(0.0);
bool AirFroxelReady() { return UBOLight.Air[9].x > 0.5 && UBOLight.Air[11].x > 0.5; }
#else
#define XLION_AIR_GRID_TEX AirGrid
bool AirFroxelReady() { return UBOLight.Air[9].x > 0.5; }
#endif
// Step 2b part A, the fog's grid (Air[9]; air_step2b_design_2026-12-30.md): the local field (j, sigma_t a cell) and the summed one (L, T from the
// eye to each cell's far boundary), side by side in AirGrid (slot 3; xlionrender_air_sum_comp.glsl). A cell's xy from the camera-centred point's
// projection (g_AirW2C), its slice from the distance along its ray. Within a slice the field is constant, across x and y read bilinearly
bool g_AirFroxel = false;      // (the walk's stretch: the fog from the local field, the ball by formula)
#ifdef XLION_AIR_PASS
mat4 g_AirW2C;
#endif
float AirSliceT(in const int k) { return k <= 0 ? 0.0 : 0.1 * pow(UBOLight.Air[7].y / 0.1, float(k) / UBOLight.Air[9].z); }
int AirSliceNear(in const float d, in const float Jit) { return clamp(int(floor(UBOLight.Air[9].z * log(max(d, 0.1) / 0.1) / log(UBOLight.Air[7].y / 0.1) + Jit - 0.5)), 0, int(UBOLight.Air[9].z) - 1); }      // (one of the two slices whose middles d is between, by chance: no edge where a slice ends)
int AirSliceOf(in const float d) { return clamp(int(floor(UBOLight.Air[9].z * log(max(d, 0.1) / 0.1) / log(UBOLight.Air[7].y / 0.1))), 0, int(UBOLight.Air[9].z) - 1); }
#ifdef XLION_AIR_PASS
vec2 AirFroxelXY(in const vec3 P) { const vec4 c = g_AirW2C * vec4(P, 1.0); return (c.xy / c.w * 0.5 + 0.5) * UBOLight.Air[9].xy; }
#else
vec2 AirFroxelXY(in const vec3 P) { return g_AirGlassXY; }      // (a pane's pixel: its ray's cell column, AirOverGlass)
#endif
vec4 AirFroxelFetch(in const vec2 xy, in const int k, in const int Half)      // (Half 0: the local field, 1: the summed one)
{
    const ivec2 G = ivec2(UBOLight.Air[9].xy);
    const vec2  u = xy - 0.5;
    const ivec2 i = ivec2(floor(u));
    const vec2  f = u - floor(u);
    const ivec2 o = ivec2((k & 7) * G.x + Half * 8 * G.x, (k >> 3) * G.y);
    vec4 S = vec4(0.0);
    for (int q = 0; q < 4; ++q)
    {
        const ivec2 e = ivec2(q & 1, q >> 1);
        const vec2  w = mix(vec2(1.0) - f, f, vec2(e));
        S += (w.x * w.y) * texelFetch(XLION_AIR_GRID_TEX, o + clamp(i + e, ivec2(0), G - 1), 0);
    }
    return S;
}
// The fog from the eye to d along the ray of cell position xy: the sum to the near boundary of d's cell, then the rest of that cell by the formula
// (Air[9].w bit 0: the fast read instead, the two boundaries' sums mixed by where d is between them)
void AirFroxelPrefix(in const vec2 xy, in const float d, out vec3 L, out float T)
{
    const int   k  = AirSliceOf(d);
    const float b0 = AirSliceT(k), b1 = AirSliceT(k + 1), dd = clamp(d, 0.0, b1);
    vec4 S = k > 0 ? AirFroxelFetch(xy, k - 1, 1) : vec4(0.0, 0.0, 0.0, 1.0);
    if ((int(UBOLight.Air[9].w) & 1) != 0)
    {
        S = mix(S, AirFroxelFetch(xy, k, 1), (dd - b0) / max(b1 - b0, 1e-9));
        L = S.rgb; T = S.a; return;
    }
    const vec4  C = AirFroxelFetch(xy, k, 0);
    const float h = dd - b0, Te = exp(-C.a * h);
    L = S.rgb + S.a * (C.a > 1e-6 ? C.rgb * ((1.0 - Te) / C.a) : C.rgb * h);
    T = S.a * Te;
}
// The local field at a camera-centred point: j (light added a metre) and sigma_t
vec4 AirFroxelLocal(in const vec3 P) { return AirFroxelFetch(AirFroxelXY(P), AirSliceOf(length(P)), 0); }
vec3 AirLightAt(in const vec3 P, in const float Foot)
{
#ifdef XLION_AIR_PASS
    if (g_AirGrid) return AirGridRead(P + UBOLight.CameraPos.xyz);
#endif
    return AirLight(P, Foot);
}

// One stretch of the walk, [t0, t1] along the camera-centred ray Dir (unit), n steps, each at its fraction Jit; L, T carried on
void AirStretch(in const vec3 Dir, in const float t0, in const float t1, in const int n, in const float Jit, inout vec3 L, inout float T)
{
    const float h = (t1 - t0) / float(n), Pix = UBOLight.Air[8].x;
    for (int i = 0; i < n && T > 1e-4; ++i)
    {
        const float t = t0 + h * (float(i) + Jit);
        const vec3  P = Dir * t;
        float k, s; vec3 g;
        vec4 F = vec4(0.0);
        if (g_AirFroxel) { AirBallMedium(P + UBOLight.CameraPos.xyz, k, s, g); F = AirFroxelLocal(P); k += F.a; }      // (the fog from its grid, the ball here)
        else
        AirMedium(P + UBOLight.CameraPos.xyz, k, s, g);
        if (k <= 0.0 && dot(g, vec3(1.0)) <= 0.0 && dot(F.rgb, vec3(1.0)) <= 0.0) continue;
        vec3 S = g + F.rgb;
        if (s > 0.0) S += (s * (1.0 / (4.0 * PI))) * AirLightAt(P, max(t * Pix, 0.5 * h));
        const float e = exp(-k * h);
        L += T * (k * h > 1e-6 ? (1.0 - e) / k : h) * S;
        T *= e;
    }
}

// The fog between a and b along the ray, from its grid: the summed fog's difference - and, with a GroundMist, the stretch through its layer walked in
// fine steps: how much mist from the fluid itself, the light from the grid (light added over extinction: smooth, where the mist's curls are not).
// Where the fog lets through less than 1e-4 to a, what lies behind is dropped (its share is below that)
void AirFogDifference(in const vec2 xy, in const float a, in const float b, inout vec3 L, inout float T)
{
    if (b <= a || T <= 1e-4) return;
    vec3 Le; float Te;
    AirFroxelPrefix(xy, b, Le, Te);
    if (a <= 0.0) { L += T * Le; T *= Te; return; }
    vec3 La; float Ta;
    AirFroxelPrefix(xy, a, La, Ta);
    if (Ta > 1e-4) { L += T * ((Le - La) / Ta); T *= Te / Ta; } else T = 0.0;
}
void AirFogSpan(in const vec3 Dir, in const vec2 xy, in const float a, in const float b, in const float Jit, inout vec3 L, inout float T)
{
#ifdef XLION_AIR_PASS
    const int n = int(UBOLight.Air[10].z);
    if (UBOLight.Air[1].y > 0.0 && n > 0)
    {
        // (the layer: to 4 of its heights above the ground - 2 % of the mist is left there -, at most Air[10].w metres from the eye: past that the grid)
        const float Top = UBOLight.Air[1].w + 4.0 * UBOLight.Air[1].z - UBOLight.CameraPos.y, Low = UBOLight.Air[1].w - 0.5 - UBOLight.CameraPos.y;
        const float iy = 1.0 / (abs(Dir.y) < 1e-5 ? 1e-5 : Dir.y), t0 = min(Top * iy, Low * iy), t1 = max(Top * iy, Low * iy);
        const float m0 = clamp(t0, a, b), m1 = min(clamp(t1, a, b), max(a, UBOLight.Air[10].w));
        if (m1 > m0)
        {
            AirFogDifference(xy, a, m0, L, T);
            // (the light four times on the way, mixed between: a fetch of it costs five of the mist's)
            vec3 I[4];
            for (int i = 0; i < 4; ++i)
            {
                const float f = float(i) / 3.0;
                const vec4  F = AirFroxelFetch(xy, AirSliceNear(m0 + (m1 - m0) * f * (0.5 + 0.5 * f), Jit), 0);
                I[i] = F.a > 1e-6 ? F.rgb / F.a : i > 0 ? I[i - 1] : vec3(0.0);
            }
            float p = m0;
            for (int i = 0; i < n && T > 1e-2; ++i)
            {   // (steps growing with the way: fine near the eye)
                const float f = float(i + 1) / float(n), q = m0 + (m1 - m0) * f * (0.5 + 0.5 * f), t = mix(p, q, Jit), h = q - p;
                const vec3  P = Dir * t;
                const float y = max(P.y + UBOLight.CameraPos.y - UBOLight.Air[2].w, 0.0);
                const float k = UBOLight.Air[0].y * exp(-y / UBOLight.Air[0].z) + AirMistAt(P + UBOLight.CameraPos.xyz), e = exp(-k * h);
                const float g = (float(i) + Jit) / float(n) * 3.0; const int j = min(int(g), 2);
                L += T * (1.0 - e) * mix(I[j], I[j + 1], g - float(j));
                T *= e; p = q;
            }
            AirFogDifference(xy, m1, b, L, T);
            return;
        }
    }
#endif
    AirFogDifference(xy, a, b, L, T);
}

// The air from the eye to tEnd along the camera-centred ray Dir (unit): the ball's chord its own stretch with its own steps, the fog
// before and after it in steps of at most Air[7].w metres, at most Air[5].w of them
void AirWalk(in const vec3 Dir, in const float tEnd, in const float Jit, out vec3 L, out float T)
{
    L = vec3(0.0); T = 1.0;
    if (!AirOn() || tEnd <= 0.0) return;
    float b0, b1;
    const bool bBall = AirBallSpan(UBOLight.CameraPos.xyz, Dir, tEnd, b0, b1);
    const int  nMax = int(UBOLight.Air[5].w), nBall = max(int(UBOLight.Air[6].x), 1);
    const float Step = max(UBOLight.Air[7].w, 1e-3);
    float t = 0.0;
    if (AirFroxelReady())
    {   // Step 2b: the fog from its grid. The smoke in three stretches (the review's rule): the summed fog from the eye to the chord's start a;
        // from a to b the ball's walk with the local fog added at each step (never the sum again); behind b to the surface the summed fog's
        // difference, (L(e) - L(b)) / T(b) and T(e) / T(b) - where the fog lets through less than 1e-4 to b, what lies behind is dropped (its
        // share is below that). Past the grid's far end (Air[7].y) the fog is walked as before
        const vec2  xy = AirFroxelXY(Dir);
        const float tGrid = min(tEnd, UBOLight.Air[7].y);
        if (!bBall) AirFogSpan(Dir, xy, 0.0, tGrid, Jit, L, T);
        else
        {
            if (b0 > 0.0) AirFogSpan(Dir, xy, 0.0, b0, Jit, L, T);
#ifdef XLION_AIR_PASS
            g_AirGrid = UBOLight.Air[6].w > 0.5;
#endif
            g_AirFroxel = true;
            AirStretch(Dir, b0, b1, nBall, Jit, L, T);
            g_AirGrid = false; g_AirFroxel = false;
            if (tGrid > b1) AirFogSpan(Dir, xy, b1, tGrid, Jit, L, T);
        }
        if (tEnd > UBOLight.Air[7].y && T > 1e-4) AirStretch(Dir, UBOLight.Air[7].y, tEnd, clamp(int(ceil((tEnd - UBOLight.Air[7].y) / Step)), 1, 16), Jit, L, T);
        return;
    }
    // The fog before the ball, the ball, the fog behind it: one call site in a loop the compiler cannot unroll (its bound is read). Each
    // AirStretch is inlined with every light's shadow code: three call sites made a pane's shader 262,540 words, this 161,713 (main's 106,971;
    // that alone did not keep the driver from ending the editor - glass now reads the grid only, AirOverGlass)
    const int nSeg = 2 + int(UBOLight.Air[0].x > 0.5);
    for (int s = 0; s < nSeg; ++s)
    {
        float a = t, b = tEnd; int n = 1;
        if (s == 0)      { if (!bBall || b0 <= 0.0) continue; a = 0.0; b = b0; }
        else if (s == 1) { if (!bBall) continue; a = b0; b = b1; n = nBall; }
        else             { a = bBall ? b1 : 0.0; if (tEnd <= a) continue; }
        if (s != 1) n = clamp(int(ceil((b - a) / Step)), 1, nMax);
        g_AirGrid = s == 1 && UBOLight.Air[6].w > 0.5;
        AirStretch(Dir, a, b, n, Jit, L, T);
    }
    g_AirGrid = false;
}

// A step's fraction for pixel Px this frame (0.5: not jittered)
float AirJitter(in const vec2 Px)
{
    if (UBOLight.Air[6].z < 0.5) return 0.5;
    return fract(52.9829189 * fract(dot(Px, vec2(0.06711056, 0.00583715))) + 0.61803399 * UBOLight.Air[7].x);
}

// A pane (thin glass, dual source: dst x Trans + Color) over the air already in the solid picture: its own light let through the air in
// front of it, plus the air's light where the pane lets the light behind it through less (exact for panes that do not bend light)
void AirOverGlass(in const vec3 P, in const vec2 Px, inout vec3 Color, in const vec3 Trans)
{
#ifndef XLION_AIR_PASS
    // A pane reads the fog's grid only (step 2b): the walk (AirWalk, every light's shadow code inlined) in a pane's shader made it 2.5 times
    // the size of main's, and the driver ended the editor (exit 1, nothing logged) the first time a pane was drawn, with the air off too. Without
    // the grid the pane adds no air of its own; the smoke between the eye and a pane is not in it (records/2026-12-30_air_step2b_partA.md)
    if (!AirOn() || !AirFroxelReady()) return;
    g_AirGlassXY = Px * UBOLight.Air[11].yz * UBOLight.Air[9].xy;
    vec3 L; float T;
    AirFroxelPrefix(g_AirGlassXY, min(length(P), UBOLight.Air[7].y), L, T);
    Color = T * Color + (vec3(1.0) - Trans) * L;
#endif
}
#endif

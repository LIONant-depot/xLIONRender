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
//   [1] xyz the box's low corner, w the box's extinction (added)          [2] xyz the box's high corner, w the fog's floor (y)
//   [3] xyz the ball's centre, w its radius                                [4] x its extinction, y its soft edge, z its albedo, w the core's radius
//   [5] xyz the core's glow (light added a metre), w the most steps a stretch of fog takes
//   [6] x steps through the ball, y the debug view (1: L and T in the picture), z 1 the steps jittered, w the grid's N for the ball's light (0: at every step)
//   [7] x this frame (the jitter), y how far a ray that hits nothing goes, z 1 surfaces take the air's shadow, w the longest step in fog (m)
//   [8] x the pixel's angle (its footprint a metre away), yzw: step 2
#ifndef XLIONRENDER_AIR_GLSL
#define XLIONRENDER_AIR_GLSL

bool AirOn() { return UBOLight.Air[0].x > 0.5; }

// Extinction k, scattering s (k x albedo) and the glow g (light added a metre) of everything at world point W
void AirMedium(in const vec3 W, out float k, out float s, out vec3 g)
{
    const float y = max(W.y - UBOLight.Air[2].w, 0.0);
    float f = UBOLight.Air[0].y * exp(-y / UBOLight.Air[0].z);
    k = f; s = f * UBOLight.Air[0].w;
    if (all(greaterThan(W, UBOLight.Air[1].xyz)) && all(lessThan(W, UBOLight.Air[2].xyz))) { k += UBOLight.Air[1].w; s += UBOLight.Air[1].w * UBOLight.Air[0].w; }
    const float r = distance(W, UBOLight.Air[3].xyz);
    const float b = UBOLight.Air[4].x * clamp((UBOLight.Air[3].w - r) / max(UBOLight.Air[4].y, 1e-6), 0.0, 1.0);
    k += b; s += b * UBOLight.Air[4].z;
    g = r < UBOLight.Air[4].w ? UBOLight.Air[5].xyz : vec3(0.0);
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
    if (UBOLight.Air[1].w > 0.0)
    {
        const vec3 Inv = 1.0 / mix(d, vec3(1e-9), lessThan(abs(d), vec3(1e-9)));
        const vec3 a = (UBOLight.Air[1].xyz - A) * Inv, b = (UBOLight.Air[2].xyz - A) * Inv;
        const float t0 = max(max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z)), 0.0), t1 = min(min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z)), 1.0);
        Od += UBOLight.Air[1].w * max(t1 - t0, 0.0) * Len;
    }
    return Od;
}

// Where the ray A + t D (unit D) is inside the ball, within [0, Len]: false when it never is
bool AirBallSpan(in const vec3 A, in const vec3 D, in const float Len, out float t0, out float t1)
{
    t0 = 0.0; t1 = 0.0;
    if (UBOLight.Air[4].x <= 0.0 && dot(UBOLight.Air[5].xyz, vec3(1.0)) <= 0.0) return false;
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

// The sun's light falling on a point in the air (world), shadowed by what is solid (the pages, the people's maps) and by the air
vec3 AirSun(in const vec3 W, in const float Foot)
{
    if (UBOLight.wSpaceLightPos.w != 0.0 || UBOLight.LightParams.z <= 0.0) return vec3(0.0);
    const vec3 L = normalize(UBOLight.wSpaceLightPos.xyz);
    g_VSMFoot = max(Foot, 1e-6);
    const float S = UBOLight.VSMParams.x != 0.0 ? ShadowVSM(W, L) : 1.0;
    if (S <= 0.0) return vec3(0.0);
    return UBOLight.LightColor.rgb * BlackbodyTint(UBOLight.LightParams.y) * UBOLight.LightParams.z * S * AirTowards(W, L, 200.0);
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
        float Sh = LocalShadow(Ld, P - Ld.PosRadius.xyz, L);
        if (Sh > 0.0) Sh = min(Sh, LocalLampMaps(Ld, P - Ld.PosRadius.xyz));
        if (Sh <= 0.0) continue;
        Sum += Ld.Color.rgb * (Att * Sh * AirTowards(P + UBOLight.CameraPos.xyz, L, Dist));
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
    return texelFetch(AirGrid, ivec2((c.z & 7) * N + c.x, (c.z >> 3) * N + c.y), 0).rgb;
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
        AirMedium(P + UBOLight.CameraPos.xyz, k, s, g);
        if (k <= 0.0 && dot(g, vec3(1.0)) <= 0.0) continue;
        vec3 S = g;
        if (s > 0.0) S += (s * (1.0 / (4.0 * PI))) * AirLightAt(P, max(t * Pix, 0.5 * h));
        const float e = exp(-k * h);
        L += T * (k * h > 1e-6 ? (1.0 - e) / k : h) * S;
        T *= e;
    }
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
    if (bBall)
    {
        if (b0 > 0.0) AirStretch(Dir, 0.0, b0, clamp(int(ceil(b0 / Step)), 1, nMax), Jit, L, T);
        g_AirGrid = UBOLight.Air[6].w > 0.5;
        AirStretch(Dir, b0, b1, nBall, Jit, L, T);
        g_AirGrid = false;
        t = b1;
    }
    if (tEnd > t) AirStretch(Dir, t, tEnd, clamp(int(ceil((tEnd - t) / Step)), 1, nMax), Jit, L, T);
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
    if (!AirOn()) return;
    const float tEnd = length(P);
    vec3 L; float T;
    AirWalk(P / max(tEnd, 1e-6), tEnd, AirJitter(Px), L, T);
    Color = T * Color + (vec3(1.0) - Trans) * L;
}
#endif

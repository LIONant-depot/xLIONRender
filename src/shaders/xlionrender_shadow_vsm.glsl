#extension GL_EXT_control_flow_attributes : enable
// The sun's shadow from its virtual pages (features/shadows/xlionrender_shadow_vsm.h; documentation/lighting_strategy.md sec. 7).
// Included by mb_standard_pbr.frag after xlionrender_local_lights.glsl (the page table is in LightCells: one buffer, no new binding).
//  - Level: the one whose texel fits the pixel's light-space footprint (max of the derivatives), as the request pass picks it.
//  - Against acne: the receiver moves along its geometric normal by kVSMNormalOffset texels of the level it reads (finer texels:
//    less bias, so a constant depth bias alone shadowed curved surfaces), then a kVSMDepthBias texel depth bias, and per filter tap the
//    receiver plane's rise toward that tap's texel (Unreal's ComputeVirtualShadowMapOptimalSlopeBias: twice it, never negative, clamped
//    to kVSMMaxSlopeBias texels) - a grazing receiver (a low sun) compared with its own depth at each texel, not its centre's.
//  - Filter: a 3 x 3 PCF with bilinear weights over the 4 x 4 texels around the point, compares by hand (texelFetch: a physical page's
//    neighbour in the atlas is an unrelated page). Inside one page: one table read. Across a page border: each tap's page read from
//    the table. A tap whose page is not VALID this frame fails the level: the next coarser one is tried, down to the pinned net.
//  - Nothing valid on any level (the net not ready): lit; the request pass counts it.
// SunShadow(): the sun's shadow (the clipmap it replaced went 2026-10-27; its UBO fields stay reserved for the compiled materials).

#define XLIONRENDER_SHADOW_VSM_GLSL
const int   kVSMPageTexels   = 128;
const float kVSMNormalOffset = 1.5;
const float kVSMDepthBias    = 1.0;
const float kVSMDepthRange   = 4.0;
const float kVSMLevelBand    = 0.1;     // the share of a level (in its footprint's log2) that cross-fades into the next (0.4 made the seam longer, not softer: Tomas - the two levels' filters must match, ShadowVSM)
const int   kVSMMoverMapTexels = 256;     // (instance::mover_map_texels_v)
const int   kVSMFineMapTexels  = 512;     // (instance::fine_lamp_texels_v)
const float kVSMMaxSlopeBias = 8.0;     // texels of depth: the receiver plane's bias at most (Unreal clamps it too: flickering lit pixels)     // vsm::depth_range_v: a level's depth half range, in its window's extents

// The pages' debug views (VSMParams2.w): 2 the level per pixel (a colour a level, page borders darker), 3 the footprint against the
// texel (green: within 2x; red: the texel larger than the pixel; blue: smaller), 4 what shaded it (green its own level, yellow a coarser
// one, red none). VSMDebugOr replaces the lit colour, as GIDebugOr does
vec3 g_VSMDebug = vec3(-1.0);
vec3 VSMDebugOr(in const vec3 Lit) { return g_VSMDebug.x >= 0.0 ? g_VSMDebug : Lit; }
vec3 VSMLevelColor(in const int Level)
{
    const vec3 C[8] = vec3[8](vec3(1, 0.2, 0.2), vec3(1, 0.6, 0.1), vec3(0.9, 0.9, 0.1), vec3(0.3, 0.9, 0.2), vec3(0.1, 0.8, 0.8), vec3(0.2, 0.4, 1), vec3(0.6, 0.3, 1), vec3(0.9, 0.3, 0.8));
    return C[Level % 8] * (Level >= 8 ? 0.5 : 1.0);
}

// The 16-bit entry of a level's page (0: none), from a table (this frame's epoch's, or the previous one's: TableBase)
uint VSMEntry(in const int Level, in const ivec2 Page, in const uint TableBase)
{
    const int   W = int(UBOLight.VSMParams2.x);
    const ivec2 T = ((Page % W) + W) % W;
    const uint  i = uint((Level * W + T.y) * W + T.x);
    return (LightCells[TableBase + (i >> 1)] >> ((i & 1u) * 16u)) & 0xFFFFu;
}

bool VSMInWindow(in const vec4 Lv, in const ivec2 Page)
{
    const ivec2 Rel = Page - ivec2(Lv.xy);
    return all(greaterThanEqual(Rel, ivec2(0))) && all(lessThan(Rel, ivec2(int(UBOLight.VSMParams2.x))));
}

// The 2 x 2 texels from At in one gather (the values texelFetch reads: the atlas is sampled unfiltered): x (0, 1), y (1, 1), z (1, 0), w (0, 0)
vec4 VSMGather(in const ivec2 At)
{
    return textureGather(SamplerShadowMap, (vec2(At) + 1.0) / vec2(textureSize(SamplerShadowMap, 0)));
}

// A page's 4 x 4 texels from Lo (and the movers' page's, the nearer: bMover) in 4 gathers; VSMTap4x4 picks tap (x, y) - the sums keep their
// row order: bit for bit the 16 fetches' result
void VSMGather4x4(in const ivec2 Lo, in const ivec2 Base, in const ivec2 MBase, in const bool bMover, out vec4 G[4])
{
    for (int b = 0; b < 4; ++b)
    {
        const ivec2 At = Lo + ivec2((b & 1) * 2, (b >> 1) * 2);
        G[b] = VSMGather(Base + At);
        if (bMover) G[b] = min(G[b], VSMGather(MBase + At));
    }
}
float VSMTap4x4(in const vec4 G[4], in const int x, in const int y)
{
    const vec4 B = G[(y >> 1) * 2 + (x >> 1)];
    return (y & 1) != 0 ? ((x & 1) != 0 ? B.y : B.x) : ((x & 1) != 0 ? B.z : B.w);
}

// The mover page's origin for a page (the atlas texel of its page-space 0, as Base), or false when the movers have none there
bool VSMMoverBase(in const int Level, in const ivec2 Page, in const uint MoverBase, out ivec2 Base)
{
    Base = ivec2(0);
    if (MoverBase == 0u) return false;
    const uint E = VSMEntry(Level, Page, MoverBase - 1u);
    if (E == 0u) return false;
    const float Row = UBOLight.VSMParams2.z;
    Base = ivec2(int(E - 1u) % int(Row), int(E - 1u) / int(Row)) * kVSMPageTexels - Page * kVSMPageTexels;
    return true;
}

// One level of an epoch (Lv: its level's window and depth centre, Texel0: its level 0 texel, TableBase: its table, MoverBase: the
// movers' table + 1, 0: none): 1 lit .. 0 shadowed, or -1 when a tap's page is not there
const bool kVSMWideBand = true;     // (the level band's fine level in one 5 x 5 filter, ShadowVSMLevel; false: five ShadowVSMAt calls)
float g_VSMWide = 0.0;               // (> 0: ShadowVSMLevel's next calls are the band's fine level at this blend)
bool g_VSMSmallTap = false;     // (ShadowVSMDisc's taps: the 2 x 2 bilinear - 8 taps of the 4 x 4 were 5.7 of Bistro's 11.4 ms scene pass)
float ShadowVSMLevel(in const int Level, in const vec3 L, in const vec2 Slope, in const vec4 Lv, in const float Texel0, in const uint TableBase, in const uint MoverBase)
{
    const float Texel = Texel0 * float(1 << Level);
    const float Half  = Lv.z * UBOLight.VSMParams2.x * kVSMDepthRange;                 // the level's depth half range (vsm::DepthHalfRange)
    const float Depth = clamp((L.z - (Lv.w - Half)) / (2.0 * Half), 0.0, 1.0);
    const float Bias  = kVSMDepthBias * Texel / (2.0 * Half);
    const vec2  U     = L.xy / Texel - 0.5;
    const ivec2 Lo    = ivec2(floor(U)) - 1;
    const vec2  f     = U - floor(U);
    const vec2  SlopeT = Slope * Texel / (2.0 * Half);                                // the receiver plane's depth a texel along x, y
    const float MaxB   = kVSMMaxSlopeBias * Texel / (2.0 * Half);
    const float Row = UBOLight.VSMParams2.z;                                           // slots per row of the pool
    if (kVSMWideBand && g_VSMWide > 0.0)
    {
        // The level band's fine level (ShadowVSMPages): its 4 x 4 and the mean of four copies moved +-t/2 texels on the light's x and y,
        // mixed by t - one 5 x 5 filter with those weights (the 4 x 4's per axis: clamp(2 - |x|, 0, 1) at x texels from the centre), the
        // pages looked up once (were five ShadowVSMAt calls, 80 taps and five page walks; the copies' slope bias now from the centre)
        const float t = g_VSMWide, dl = 0.5 * t;
        const ivec2 L5 = ivec2(floor(U - dl)) - 1;
        const ivec2 QLo = ivec2(floor(vec2(L5) / float(kVSMPageTexels))), QHi = ivec2(floor(vec2(L5 + 4) / float(kVSMPageTexels)));
        if (!VSMInWindow(Lv, QLo) || !VSMInWindow(Lv, QHi)) return -1.0;
        ivec2 B5[4];
        for (int j = 0; j < 4; ++j)
        {
            const ivec2 P = ivec2((j & 1) != 0 ? QHi.x : QLo.x, (j & 2) != 0 ? QHi.y : QLo.y);
            const uint  E = VSMEntry(Level, P, TableBase);
            if (E == 0u) return -1.0;
            B5[j] = ivec2(int(E - 1u) % int(Row), int(E - 1u) / int(Row)) * kVSMPageTexels - P * kVSMPageTexels;
        }
        vec2 W0[5], WA[5];
        for (int k = 0; k < 5; ++k)
        {
            const vec2 x = vec2(L5 + k) - U;
            W0[k] = clamp(2.0 - abs(x), 0.0, 1.0);
            WA[k] = 0.5 * (clamp(2.0 - abs(x - dl), 0.0, 1.0) + clamp(2.0 - abs(x + dl), 0.0, 1.0));
        }
        const ivec2 Border = QHi * kVSMPageTexels;
        float Lw = 0.0;
        for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 5; ++x)
        {
            const float w = (1.0 - t) * W0[x].x * W0[y].y + t * WA[x].x * WA[y].y;
            if (w <= 0.0) continue;
            const ivec2 T = L5 + ivec2(x, y);
            const int   j = (T.x >= Border.x && QHi.x != QLo.x ? 1 : 0) + (T.y >= Border.y && QHi.y != QLo.y ? 2 : 0);
            float d = texelFetch(SamplerShadowMap, B5[j] + T, 0).r;
            if (MoverBase != 0u)
            {
                ivec2 MB;
                if (VSMMoverBase(Level, ivec2((j & 1) != 0 ? QHi.x : QLo.x, (j & 2) != 0 ? QHi.y : QLo.y), MoverBase, MB)) d = min(d, texelFetch(SamplerShadowMap, MB + T, 0).r);
            }
            Lw += w * ((d < Depth - Bias - min(2.0 * max(0.0, dot(SlopeT, vec2(T) - U)), MaxB)) ? 0.0 : 1.0);
        }
        return Lw / 9.0;
    }
    const ivec2 PLo   = ivec2(floor(vec2(Lo) / float(kVSMPageTexels))), PHi = ivec2(floor(vec2(Lo + 3) / float(kVSMPageTexels)));
    if (!VSMInWindow(Lv, PLo) || !VSMInWindow(Lv, PHi)) return -1.0;

    if (g_VSMSmallTap)          // (a disc's tap: the 2 x 2 bilinear, one gather - the disc's spread is the filter; inside one page, else the 4 x 4)
    {
        const ivec2 L1 = Lo + 1, Q = ivec2(floor(vec2(L1) / float(kVSMPageTexels))), Q1 = ivec2(floor(vec2(L1 + 1) / float(kVSMPageTexels)));
        if (Q == Q1)
        {
            const uint E = VSMEntry(Level, Q, TableBase);
            if (E == 0u) return -1.0;
            const ivec2 Base = ivec2(int(E - 1u) % int(Row), int(E - 1u) / int(Row)) * kVSMPageTexels - Q * kVSMPageTexels;
            ivec2 MBase;
            vec4 G = VSMGather(Base + L1);
            if (VSMMoverBase(Level, Q, MoverBase, MBase)) G = min(G, VSMGather(MBase + L1));
            const vec2  dT = vec2(L1) - U;                                             // (texel (0,0)'s offset from the point, in texels)
            const float D0 = Depth - Bias;
            const vec4  Ref = vec4(D0) - min(2.0 * max(vec4(0.0), vec4(dot(SlopeT, dT + vec2(0, 1)), dot(SlopeT, dT + vec2(1, 1)), dot(SlopeT, dT + vec2(1, 0)), dot(SlopeT, dT))), vec4(MaxB));
            const vec4  Lt = vec4(greaterThanEqual(G, Ref));                           // (gather order: (0,1) (1,1) (1,0) (0,0))
            return mix(mix(Lt.w, Lt.z, f.x), mix(Lt.x, Lt.y, f.x), f.y);
        }
    }
    const vec4  Wx  = vec4(1.0 - f.x, 1.0, 1.0, f.x), Wy = vec4(1.0 - f.y, 1.0, 1.0, f.y);
    float Lit = 0.0;
    if (PLo == PHi && UBOLight.VSMParams2.w == 0.0)                                     // (w: every tap through the table - the tests' check)
    {
        const uint E = VSMEntry(Level, PLo, TableBase);
        if (E == 0u) return -1.0;
        const ivec2 Base = ivec2(int(E - 1u) % int(Row), int(E - 1u) / int(Row)) * kVSMPageTexels - PLo * kVSMPageTexels;
        ivec2 MBase;
        const bool bM = VSMMoverBase(Level, PLo, MoverBase, MBase);
        vec4 G[4];                                                                     // (the 16 taps in 4 gathers - were 16 fetches)
        VSMGather4x4(Lo, Base, MBase, bM, G);
        for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
            Lit += Wx[x] * Wy[y] * ((VSMTap4x4(G, x, y) < Depth - Bias - min(2.0 * max(0.0, dot(SlopeT, vec2(Lo + ivec2(x, y)) - U)), MaxB)) ? 0.0 : 1.0);
        return Lit / 9.0;
    }
    // Across a page border: the footprint (4 texels) touches at most 2 x 2 pages - their entries once, each tap picks its page by which side
    // of the border it is on (was a table read and a division a tap)
    ivec2 Base[4];
    for (int j = 0; j < 4; ++j)
    {
        const ivec2 P = ivec2((j & 1) != 0 ? PHi.x : PLo.x, (j & 2) != 0 ? PHi.y : PLo.y);
        const uint  E = VSMEntry(Level, P, TableBase);
        if (E == 0u) return -1.0;
        Base[j] = ivec2(int(E - 1u) % int(Row), int(E - 1u) / int(Row)) * kVSMPageTexels - P * kVSMPageTexels;
    }
    const ivec2 Border = PHi * kVSMPageTexels;                                          // (PLo == PHi on an axis: no tap reaches it)
    for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 4; ++x)
    {
        const ivec2 T = Lo + ivec2(x, y);
        const int   j = (T.x >= Border.x && PHi.x != PLo.x ? 1 : 0) + (T.y >= Border.y && PHi.y != PLo.y ? 2 : 0);
        float d = texelFetch(SamplerShadowMap, Base[j] + T, 0).r;
        if (MoverBase != 0u)                                                           // (movers: the tap's mover page looked up here - few registers kept)
        {
            ivec2 MB;
            if (VSMMoverBase(Level, ivec2((j & 1) != 0 ? PHi.x : PLo.x, (j & 2) != 0 ? PHi.y : PLo.y), MoverBase, MB)) d = min(d, texelFetch(SamplerShadowMap, MB + T, 0).r);
        }
        Lit += Wx[x] * Wy[y] * ((d < Depth - Bias - min(2.0 * max(0.0, dot(SlopeT, vec2(T) - U)), MaxB)) ? 0.0 : 1.0);
    }
    return Lit / 9.0;
}

// One level, the current epoch's, or the previous one's where the current has no page yet (the moving sun, P1e) and while the cross-fade
// lasts the two blended; -1 when neither has it
float ShadowVSMAt(in const int Level, in const vec3 World, in const vec3 Ng, in const vec2 Slope, in const vec2 SlopeP, in const float Grazing)
{
    const vec3 Off = World + Ng * (kVSMNormalOffset * Grazing * UBOLight.VSMParams.y * float(1 << Level));
    const vec3 Lo = (UBOLight.W2Light * vec4(Off, 1.0)).xyz;
    // (VSMParams3.w: the movers' table + 1, 0 none; negative: the movers' pages a level coarser - a parallel dynamic map, Tomas 2026-11-06: their
    // own filtered visibility at Level + 1, the nearer kept; a page they have none of there: lit by them)
    const float MW = UBOLight.VSMParams3.w;
    // (one call for both mover cases - the static pages alone, or with the fine movers' table: they differed only in the last argument)
    float S = ShadowVSMLevel(Level, Lo, Slope, UBOLight.VSMLevels[Level], UBOLight.VSMParams.y, uint(UBOLight.VSMParams.w), MW > 0.0 ? uint(MW) : 0u);
    // The rare lookups - the coarse movers a level up, the previous epoch while the sun moves - through one call in a loop that is not
    // unrolled (the same math as the two calls written out): each call site was a full inlined copy of ShadowVSMLevel (A5 2026-11-12)
    const int Lm = min(Level + 1, int(UBOLight.VSMParams.z) - 1);
    [[dont_unroll]] for (int r = 1; r < 3; ++r)
    {
        if (r == 1 && !(MW < 0.0 && S >= 0.0)) continue;
        if (r == 2 && !(UBOLight.VSMPrevParams.x != 0.0 && (S < 0.0 || UBOLight.VSMPrevParams.y < 1.0))) break;
        const int   Lr  = r == 1 ? Lm : Level;
        const float Tex = r == 1 ? UBOLight.VSMParams.y : UBOLight.VSMPrevParams.z;
        const vec3  Wr  = World + Ng * (kVSMNormalOffset * Grazing * Tex * float(1 << Lr));
        const vec3  Lr3 = r == 1 ? (UBOLight.W2Light * vec4(Wr, 1.0)).xyz : (UBOLight.VSMPrevW2Light * vec4(Wr, 1.0)).xyz;
        const float v   = ShadowVSMLevel(Lr, Lr3, r == 1 ? Slope : SlopeP, r == 1 ? UBOLight.VSMLevels[Lm] : UBOLight.VSMPrevLevels[Level], Tex
                                       , r == 1 ? uint(-MW) - 1u : uint(UBOLight.VSMPrevParams.w), 0u);
        if (r == 1) { if (v >= 0.0) S = min(S, v); }
        else S = S < 0.0 ? v : v < 0.0 ? S : mix(v, S, UBOLight.VSMPrevParams.y);
    }
    return S;
}

// The penumbra at a fine level: a disc of taps (each the 4 x 4 filter) R world units wide - the coarser level whose 4 x 4 alone spans R
// switched resolution with the blocker distance inside a shadow's edge, a sharp version overtaken by a blurred one while moving (Tomas).
// Unreal's SMRT samples its finest level over the sun's disc likewise (rays, TSR averaging their noise); without a TAA the disc's rotation
// is fixed per point (a hash of its place on the finest grid: no flicker). Each tap moved along the receiver's plane
const int kVSMDiscTaps = 4;
vec2 g_VSMPixel = vec2(-1.0);      // (a fragment caller's gl_FragCoord.xy: the disc's noise in screen space; -1 none)
float ShadowVSMDisc(in const int Level, in const vec3 World, in const vec3 Ng, in const vec2 Slope, in const vec2 SlopeP, in const float Grazing, in const float R)
{
    const vec3  Ax = vec3(UBOLight.W2Light[0][0], UBOLight.W2Light[1][0], UBOLight.W2Light[2][0]);     // the light's x, y, z in world
    const vec3  Ay = vec3(UBOLight.W2Light[0][1], UBOLight.W2Light[1][1], UBOLight.W2Light[2][1]);
    const vec3  Az = vec3(UBOLight.W2Light[0][2], UBOLight.W2Light[1][2], UBOLight.W2Light[2][2]);
    const float nz = dot(Az, Ng);
    // The disc's rotation: per pixel and per frame where the caller is a pixel (interleaved gradient noise, its frame offset from the
    // lights' seed) - the taps differ pixel to pixel and frame to frame and TAA resolves them (Tomas 2026-11-12: noise belongs to the screen,
    // not to the shadow's texels); elsewhere (compute callers) by the world cell at level 0's texel, as before
    float a0;
    if (g_VSMPixel.x >= 0.0)
    {
        const vec2 p = g_VSMPixel + 5.588238 * float(uint(UBOLight.LocalCount.z) & 63u);
        a0 = fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))) * 6.2831853;
    }
    else
    {
        const ivec3 Cell = ivec3(floor(World / max(UBOLight.VSMParams.y, 1e-6)));
        uint h = uint(Cell.x) * 73856093u ^ uint(Cell.y) * 19349663u ^ uint(Cell.z) * 83492791u;
        h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15;
        a0 = float(h & 0xFFFFu) * (6.2831853 / 65536.0);
    }
    float S = 0.0, W = 0.0;
    g_VSMSmallTap = UBOLight.VSMParams2.w == 0.0;                                      // (the tests' table-check mode keeps the 4 x 4)
    const int nTaps = clamp(int(UBOLight.VSMParams.x), 1, 16);                         // (the sun's m_ShadowDiscTaps; kVSMDiscTaps its default)
    for (int k = 0; k < nTaps; ++k)
    {
        const float a = a0 + float(k) * 2.39996323, r = R * sqrt((float(k) + 0.5) / float(nTaps));     // (Vogel's disc)
        vec3 o = (Ax * cos(a) + Ay * sin(a)) * r;
        if (abs(nz) > 0.2) o -= Az * (dot(o, Ng) / nz);                                // (along the receiver's plane)
        const float v = ShadowVSMAt(Level, World + o, Ng, Slope, SlopeP, Grazing);
        if (v < 0.0) continue;
        S += v; W += 1.0;
    }
    g_VSMSmallTap = false;
    return W > 0.0 ? S / W : -1.0;
}

// Contact-hardening's blocker search (the current epoch): the 4 x 4 texels of a level around the point, the light-space distance from the
// receiver to the mean of those nearer the light than it. -2: the level's pages are not there; -1: no blocker
float VSMBlockerDistanceEp(in const int Level, in const vec3 L, in const uint MoverBase, in const vec4 LvIn, in const float Texel0, in const uint TableBase)
{
    const vec4  Lv    = LvIn;
    const float Texel = Texel0 * float(1 << Level);
    const float Half  = Lv.z * UBOLight.VSMParams2.x * kVSMDepthRange;
    const float Depth = clamp((L.z - (Lv.w - Half)) / (2.0 * Half), 0.0, 1.0);
    const float Bias  = 2.0 * kVSMDepthBias * Texel / (2.0 * Half);
    const ivec2 Lo    = ivec2(floor(L.xy / Texel - 0.5)) - 1;
    const ivec2 PLo   = ivec2(floor(vec2(Lo) / float(kVSMPageTexels))), PHi = ivec2(floor(vec2(Lo + 3) / float(kVSMPageTexels)));
    if (!VSMInWindow(Lv, PLo) || !VSMInWindow(Lv, PHi)) return -2.0;
    const float Row = UBOLight.VSMParams2.z;
    float Sum = 0.0, n = 0.0;
    if (PLo == PHi)                                                                    // (inside one page: the 16 taps in 4 gathers)
    {
        const uint E = VSMEntry(Level, PLo, TableBase);
        if (E == 0u) return -2.0;
        const ivec2 Base = ivec2(int(E - 1u) % int(Row), int(E - 1u) / int(Row)) * kVSMPageTexels - PLo * kVSMPageTexels;
        ivec2 MBase;
        const bool bM = VSMMoverBase(Level, PLo, MoverBase, MBase);
        vec4 G[4];
        VSMGather4x4(Lo, Base, MBase, bM, G);
        for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
        {
            const float d = VSMTap4x4(G, x, y);
            if (d < Depth - Bias) { Sum += d; n += 1.0; }
        }
        return n > 0.0 ? (Depth - Sum / n) * 2.0 * Half : -1.0;
    }
    // the 2 x 2 pages the footprint can touch: their entries once (one when it is inside a page), each tap picks its side of the border
    ivec2 Base[4];
    for (int j = 0; j < 4; ++j)
    {
        const ivec2 P = ivec2((j & 1) != 0 ? PHi.x : PLo.x, (j & 2) != 0 ? PHi.y : PLo.y);
        if (j > 0 && P == PLo) { Base[j] = Base[0]; continue; }
        const uint  E = VSMEntry(Level, P, TableBase);
        if (E == 0u) return -2.0;
        Base[j] = ivec2(int(E - 1u) % int(Row), int(E - 1u) / int(Row)) * kVSMPageTexels - P * kVSMPageTexels;
    }
    const ivec2 Border = PHi * kVSMPageTexels;
    for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 4; ++x)
    {
        const ivec2 T = Lo + ivec2(x, y);
        const int   j = (T.x >= Border.x && PHi.x != PLo.x ? 1 : 0) + (T.y >= Border.y && PHi.y != PLo.y ? 2 : 0);
        float d = texelFetch(SamplerShadowMap, Base[j] + T, 0).r;
        if (MoverBase != 0u)
        {
            ivec2 MB;
            if (VSMMoverBase(Level, ivec2((j & 1) != 0 ? PHi.x : PLo.x, (j & 2) != 0 ? PHi.y : PLo.y), MoverBase, MB)) d = min(d, texelFetch(SamplerShadowMap, MB + T, 0).r);
        }
        if (d < Depth - Bias) { Sum += d; n += 1.0; }
    }
    return n > 0.0 ? (Depth - Sum / n) * 2.0 * Half : -1.0;
}
// (this epoch's)
float VSMBlockerDistance(in const int Level, in const vec3 L, in const uint MoverBase)
{
    return VSMBlockerDistanceEp(Level, L, MoverBase, UBOLight.VSMLevels[Level], UBOLight.VSMParams.y, uint(UBOLight.VSMParams.w));
}

// The pixel's footprint (the level's choice): its distance to the eye times the pixel's angle, as Unreal's clipmap level (its distance to
// the clipmap's origin: VirtualShadowMapProjectionCommon.ush CalcAbsoluteClipmapLevel) - not the light-space derivatives: a wall turned
// from the sun stretched them, its shadow took a coarse level close to the eye (switches near, a blurred wall; Unreal's crisp at 12 m,
// Tomas). The request pass computes the same (xlionrender_vsm_request_comp.glsl). Set by the material in uniform control flow
float g_VSMFoot = 1e-9;
void VSMFootprint(in const vec3 World)
{
    const vec3  L = (UBOLight.W2Light * vec4(World, 1.0)).xyz;
    const vec3  V = World - UBOLight.CameraPos.xyz;
    const vec3  D = normalize(V);
    // the light-space derivatives, at most twice the distance's (the distance's alone: 10 x the pages - the ground seen at a grazing angle -
    // and leaks under a low sun)
    g_VSMFoot = max(min(max(length(dFdx(L.xy)), length(dFdy(L.xy))), 2.0 * length(V) * max(length(dFdx(D)), length(dFdy(D)))), 1e-9);
}

float ShadowVSMPages(in const vec3 World, in const vec3 Ng)
{
    const vec3  L = (UBOLight.W2Light * vec4(World, 1.0)).xyz;
    const float Foot = g_VSMFoot;
    const int   nLevels = int(UBOLight.VSMParams.z);
    const int   Mode    = int(UBOLight.VSMParams2.w);
    const float Lx      = log2(Foot / UBOLight.VSMParams.y) + UBOLight.VSMParams3.x;
    const int   First   = clamp(int(floor(Lx)), 0, nLevels - 1);
    const vec3  NL      = mat3(UBOLight.W2Light) * Ng;                                  // the receiver plane in light space: z per x, y
    const vec2  Slope   = -NL.xy / max(abs(NL.z), 1e-3) * sign(NL.z + 1e-9);
    const float Grazing = 1.0 + 1.0 * (1.0 - abs(NL.z));                              // the normal offset grows as the surface turns from the light
    const vec3  NLp     = mat3(UBOLight.VSMPrevW2Light) * Ng;
    const vec2  SlopeP  = -NLp.xy / max(abs(NLp.z), 1e-3) * sign(NLp.z + 1e-9);

    // Contact-hardening (a sun with a disc, VSMParams3.y: tan of half its angle): the blocker search a few levels coarser (VSMParams3.z of
    // them, their pages asked for by the request pass), the penumbra's half-width - the distance to the blockers x tan - and the 4 x 4
    // filter at the level whose taps span it (two levels blended): sharp at the contact, wider and smooth with the distance, no noise
    // The last kVSMLevelBand of a level cross-fades into the next (CSM's cascade blend): no line where the level steps - it popped as the
    // camera moved (Tomas). The contact-hardening's level below replaces it where it is wider
    // (the band: the sun's ShadowLevelBlend, VSMParams2.y; a smooth curve over it - Unreal's long, smooth blends, Tomas)
    const float Band = UBOLight.VSMParams2.y > 0.0 ? UBOLight.VSMParams2.y : kVSMLevelBand;
    float Lf = float(First) + (int(floor(Lx)) == First && First + 1 < nLevels ? smoothstep(0.0, 1.0, clamp((fract(Lx) - (1.0 - Band)) / Band, 0.0, 1.0)) : 0.0);
    float Pen = 0.0;            // the penumbra's half-width the disc spans (0: the 4 x 4 alone)
    if (UBOLight.VSMParams3.y > 0.0)
    {
        const int Top = min(First + int(UBOLight.VSMParams3.z), nLevels - 1);
        bool bNoPage = true;                                                           // (every level of the search without its page yet)
        for (int ls = Top; ls >= First - 2; ls -= 2)                                   // (the coarsest, then two finer: a thin caster lost in a coarse level)
        {
            float D = -2.0;
            if (ls >= First)
            {
                const float Tl = UBOLight.VSMParams.y * float(1 << ls);
                const vec3  Ls = (UBOLight.W2Light * vec4(World + Ng * (kVSMNormalOffset * Grazing * Tl), 1.0)).xyz;
                D = UBOLight.VSMParams3.w <= 0.0 ? VSMBlockerDistance(ls, Ls, 0u) : VSMBlockerDistance(ls, Ls, uint(UBOLight.VSMParams3.w));      // (coarse movers: not in the blocker search)
                if (D != -2.0) bNoPage = false;
            }
            else if (bNoPage && UBOLight.VSMPrevParams.x != 0.0)
            {
                // a new epoch (the sun moved) without the search's pages yet: the previous epoch's blockers - without them no blocker was
                // found, the penumbra 0: each shadow showed sharp, then blurred as the pages came (Tomas)
                const float Tp = UBOLight.VSMPrevParams.z * float(1 << Top);
                const vec3  Lp = (UBOLight.VSMPrevW2Light * vec4(World + Ng * (kVSMNormalOffset * Grazing * Tp), 1.0)).xyz;
                D = VSMBlockerDistanceEp(Top, Lp, 0u, UBOLight.VSMPrevLevels[Top], UBOLight.VSMPrevParams.z, uint(UBOLight.VSMPrevParams.w));
            }
            if (D < 0.0) continue;                                                     // (no page there, or no blocker: a finer level)
            {
                const float Penumbra = D * UBOLight.VSMParams3.y;                       // world units, half the width
                const float Lb = Lf;            // (no finer than the pixel's level, its band's cross-fade kept: First alone stepped at a boundary)
                Lf = clamp(float(First) + log2(max(Penumbra, 1e-9) / (1.5 * UBOLight.VSMParams.y * float(1 << First))), Lb, max(Lb, float(min(First + int(UBOLight.VSMParams3.z), nLevels - 1))));
                // (wider than the pixel's level's 4 x 4: the disc, at most two levels coarser than the pixel's - the resolution stays)
                const float Ld = max(Lb, Lf - 2.0);
                if (Lf > Ld + 1e-3) { Lf = Ld; Pen = Penumbra; }
            }
            break;
        }
    }
    const int   L0 = int(floor(Lf));
    const float t  = Lf - float(L0);
    for (int Level = L0; Level < nLevels; ++Level)
    {
        const bool bWide = kVSMWideBand && Pen <= 0.0 && t > 0.0 && Level == L0 && Level + 1 < nLevels;      // (the band's fine level, widened in one filter)
        g_VSMWide = bWide ? t : 0.0;
        float S = Pen > 0.0 ? ShadowVSMDisc(Level, World, Ng, Slope, SlopeP, Grazing, Pen) : ShadowVSMAt(Level, World, Ng, Slope, SlopeP, Grazing);
        g_VSMWide = 0.0;
        if (S < 0.0) continue;
        if (t > 0.0 && Level == L0 && Level + 1 < nLevels)
        {
            // the blend of two levels filtered alike (Tomas: "the issue is the blending"): each level's 4 x 4 spans its own texels, the
            // coarse one twice as wide - mixing a sharp and a soft image showed. Across the band the fine level's filter widens with the
            // blend (4 of its filters spread over up to half a coarse texel along the light's plane): at the band's end it is as wide as
            // the coarse one's, and the mix between them is between two equally soft images
            // (the band's lookups - the next level, then the four widened filters of this one - through one call in a loop that is not
            // unrolled: the same math as the five calls written out, each of which was a full inlined copy; the band is a small part of
            // the screen, A5 2026-11-12)
            const vec3  Ax = vec3(UBOLight.W2Light[0][0], UBOLight.W2Light[1][0], UBOLight.W2Light[2][0]);
            const vec3  Ay = vec3(UBOLight.W2Light[0][1], UBOLight.W2Light[1][1], UBOLight.W2Light[2][1]);
            const float d  = t * 0.5 * UBOLight.VSMParams.y * float(2 << Level);           // (half the coarse level's texel, times the blend)
            float S1 = -1.0, Sw = 0.0, nw = 0.0;
            [[dont_unroll]] for (int q = 1; q < 6; ++q)
            {
                if (q >= 2 && !(S1 >= 0.0 && Pen <= 0.0 && !bWide)) break;
                const int  k  = q - 2;
                const vec2 o  = vec2((k & 1) != 0 ? 1.0 : -1.0, (k & 2) != 0 ? 1.0 : -1.0) * (0.5 * d);
                const vec3 Wq = q == 1 ? World : World + Ax * o.x + Ay * o.y;
                const float v = q == 1 && Pen > 0.0 ? ShadowVSMDisc(Level + 1, Wq, Ng, Slope, SlopeP, Grazing, Pen)
                                                    : ShadowVSMAt(q == 1 ? Level + 1 : Level, Wq, Ng, Slope, SlopeP, Grazing);
                if (q == 1) S1 = v;
                else if (v >= 0.0) { Sw += v; nw += 1.0; }
            }
            if (S1 >= 0.0 && Pen > 0.0) S = mix(S, S1, t);
            else if (S1 >= 0.0 && bWide) S = mix(S, S1, t);
            else if (S1 >= 0.0)
            {
                if (nw > 0.0) S = mix(S, Sw / nw, t);
                S = mix(S, S1, t);
            }
        }
        if (Mode >= 2)
        {
            const float Texel = UBOLight.VSMParams.y * float(1 << Level);
            const vec2  InPage = fract(L.xy / (Texel * float(kVSMPageTexels)));
            const float Border = any(lessThan(min(InPage, 1.0 - InPage), vec2(1.5 / float(kVSMPageTexels)))) ? 0.4 : 1.0;
            const float Ratio  = log2(Foot / Texel);                 // 0..1: the texel within the pixel; below: texels larger
            if (Mode == 2) g_VSMDebug = VSMLevelColor(Level) * Border * (0.5 + 0.5 * S);
            if (Mode == 3) g_VSMDebug = Ratio < 0.0 ? vec3(1, 0.2, 0.2) : Ratio < 1.0 ? vec3(0.2, 1, 0.2) : vec3(0.2, 0.3, 1);
            if (Mode == 4) g_VSMDebug = (Level == First ? vec3(0.2, 1, 0.2) : vec3(1, 0.9, 0.1)) * (0.5 + 0.5 * S);
            if (Mode == 5) g_VSMDebug = VSMLevelColor(int(round(Lf)) - First + 2) * (0.5 + 0.5 * S);          // the contact-hardening's level over the pixel's
        }
        return S;
    }
    if (Mode >= 2) g_VSMDebug = vec3(1, 0, 0);
    return 1.0;
}

// The mover maps (XLION_SH_MOVER_MAPS, G1c prototype: gpu_driven_plan_2026-11-07.md): a skinned mover's sun shadow from an orthographic map of its own
// (a tile of the sun's atlas), not mover pages. The list follows the three page tables in LightCells: its count, then 8 floats a map - x0, y0,
// size (light space), z0, z range, the tile's atlas x, y, twice the mover + 1 a sharp one (of what the picture shows of a near mover: first in the list, and where it holds the point the
// mover's other map is not read). Each map whose rect holds the point, a 4 x 4 PCF; the darkest kept. 1: none of them
// (g_VSMSkipMover: not this mover's)
uint g_VSMSkipMover = ~0u;
float VSMMoverMaps(in const vec3 World, in const vec3 Ng)
{
    const uint W  = uint(UBOLight.VSMParams2.x);
    const uint TU = (uint(UBOLight.VSMParams.z) * W * W + 1u) / 2u;
    const uint B  = uint(UBOLight.VSMParams.w) + 3u * TU;
    const uint n  = LightCells[B];
    float S = 1.0;
    uvec2 Had = uvec2(~0u);
    for (uint k = 0u; k < n && k < 32u; ++k)
    {
        const uint  e  = B + 1u + 8u * k, Who = uint(uintBitsToFloat(LightCells[e + 7u]));
        const bool  bFine = (Who & 1u) != 0u;
        if ((!bFine && any(equal(Had, uvec2(Who >> 1)))) || (Who >> 1) == g_VSMSkipMover) continue;
        const float X0 = uintBitsToFloat(LightCells[e]), Y0 = uintBitsToFloat(LightCells[e + 1u]), Sz = uintBitsToFloat(LightCells[e + 2u]);
        const float Z0 = uintBitsToFloat(LightCells[e + 3u]), Zr = uintBitsToFloat(LightCells[e + 4u]);
        const ivec2 At = ivec2(uintBitsToFloat(LightCells[e + 5u]), uintBitsToFloat(LightCells[e + 6u]));
        const float T  = float(bFine ? kVSMFineMapTexels : kVSMMoverMapTexels);
        const float Texel = Sz / T;
        const vec3  L  = (UBOLight.W2Light * vec4(World + Ng * (kVSMNormalOffset * Texel), 1.0)).xyz;
        const vec2  U  = (L.xy - vec2(X0, Y0)) / Texel - 0.5;
        if (any(lessThan(U, vec2(1.0))) || any(greaterThanEqual(U, vec2(T - 3.0)))) continue;      // (outside its rect, the filter's 4 x 4 inside)
        if (bFine) Had = uvec2(Who >> 1, Had.x);
        const float Depth = (L.z - Z0) / Zr;
        if (Depth <= 0.0) continue;                                                     // (nearer the light than all of it)
        const float Bias = 2.0 * Texel / Zr;
        const ivec2 Lo = ivec2(floor(U)) - 1;
        const vec2  f  = U - floor(U);
        const vec4  Wx = vec4(1.0 - f.x, 1.0, 1.0, f.x), Wy = vec4(1.0 - f.y, 1.0, 1.0, f.y);
        float Lit = 0.0;
        for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
            Lit += Wx[x] * Wy[y] * (texelFetch(SamplerShadowMap, At + Lo + ivec2(x, y), 0).r < min(Depth, 1.0) - Bias ? 0.0 : 1.0);
        S = min(S, Lit / 9.0);
    }
    return S;
}

// Whether a point is in a mover map's rect grown by Margin (light space): its shadow there can change each frame (the sun mask's reuse refuses it)
bool VSMNearMoverMap(in const vec3 World, in const float Margin)
{
    const uint W  = uint(UBOLight.VSMParams2.x);
    const uint TU = (uint(UBOLight.VSMParams.z) * W * W + 1u) / 2u;
    const uint B  = uint(UBOLight.VSMParams.w) + 3u * TU;
    const uint n  = LightCells[B];
    const vec2 L  = (UBOLight.W2Light * vec4(World, 1.0)).xy;
    for (uint k = 0u; k < n && k < 32u; ++k)
    {
        const uint  e  = B + 1u + 8u * k;
        const vec2  Lo = vec2(uintBitsToFloat(LightCells[e]), uintBitsToFloat(LightCells[e + 1u])) - Margin;
        const float Sz = uintBitsToFloat(LightCells[e + 2u]) + 2.0 * Margin;
        if (all(greaterThanEqual(L, Lo)) && all(lessThan(L, Lo + Sz))) return true;
    }
    return false;
}

// The sun's shadow from its pages, and its skinned movers' maps
float ShadowVSM(in const vec3 World, in const vec3 Ng)
{
    const float S = ShadowVSMPages(World, Ng);
    return S <= 0.0 ? S : min(S, VSMMoverMaps(World, Ng));
}

#ifdef XMAT_SKIN
// The sun through thin skin, times its light: LocalThrough's rule (xlionrender_local_lights.glsl), from the sharp maps of the movers near the camera; a mover without one lets none through. Cos: how much the
// skin faces away from the sun
vec3 SunThrough(in const vec3 World, in const vec3 N, in const float Cos, in const vec3 Albedo)
{
    if (UBOLight.AmbientLightColor.w <= 0.0 || UBOLight.VSMParams.x == 0.0 || Cos <= 0.0) return vec3(0.0);
    const uint W  = uint(UBOLight.VSMParams2.x);
    const uint TU = (uint(UBOLight.VSMParams.z) * W * W + 1u) / 2u;
    const uint B  = uint(UBOLight.VSMParams.w) + 3u * TU;
    const uint n  = LightCells[B];
    const vec3 L  = (UBOLight.W2Light * vec4(World, 1.0)).xyz;
    vec3 Most = vec3(0.0);
    for (uint k = 0u; k < n && k < 2u; ++k)     // (the sharp ones are the first)
    {
        const uint  e  = B + 1u + 8u * k, Who = uint(uintBitsToFloat(LightCells[e + 7u]));
        if ((Who & 1u) == 0u) break;
        const float Texel = uintBitsToFloat(LightCells[e + 2u]) / float(kVSMFineMapTexels), Z0 = uintBitsToFloat(LightCells[e + 3u]), Zr = uintBitsToFloat(LightCells[e + 4u]);
        const vec2  U  = (L.xy - vec2(uintBitsToFloat(LightCells[e]), uintBitsToFloat(LightCells[e + 1u]))) / Texel - 0.5;
        const float Graze = SkinGraze(Texel, Cos);
        if (Graze <= 0.0 || any(lessThan(U, vec2(1.0))) || any(greaterThanEqual(U, vec2(float(kVSMFineMapTexels) - 3.0)))) continue;
        const ivec2 At = ivec2(uintBitsToFloat(LightCells[e + 5u]), uintBitsToFloat(LightCells[e + 6u])) + ivec2(floor(U)) - 1;
        const vec2  f  = U - floor(U);
        const vec4  Wx = vec4(1.0 - f.x, 1.0, 1.0, f.x), Wy = vec4(1.0 - f.y, 1.0, 1.0, f.y);
        const float zThin = (L.z - Z0 - 0.025) / Zr;     // (all four corners deeper than 25 mm: nothing)
        if (texelFetch(SamplerShadowMap, At, 0).r < zThin && texelFetch(SamplerShadowMap, At + 3, 0).r < zThin && texelFetch(SamplerShadowMap, At + ivec2(3, 0), 0).r < zThin && texelFetch(SamplerShadowMap, At + ivec2(0, 3), 0).r < zThin) continue;
        float z[16];
        for (int q = 0; q < 16; ++q) z[q] = texelFetch(SamplerShadowMap, At + ivec2(q & 3, q >> 2), 0).r;
        vec3 Sum = vec3(0.0);
        for (int q = 0; q < 16; ++q)
        {
            const int   x = q & 3, y = q >> 2, r = 4 * y;
            const float S = max(SkinSlope(z[r], z[r + 1], z[r + 2], z[r + 3]), SkinSlope(z[x], z[x + 4], z[x + 8], z[x + 12]));
            Sum += Wx[x] * Wy[y] / 9.0 * SkinThrough(L.z - Z0 - (z[q] - 4.0 / 65535.0 - 4.0 * S) * Zr);
        }
        if (all(lessThan(Sum, vec3(1e-3)))) continue;
        g_VSMSkipMover = Who >> 1;
        Most = max(Most, Sum * Graze * VSMMoverMaps(World, N));      // (the others' shadow on it)
        g_VSMSkipMover = ~0u;
    }
    return all(lessThan(Most, vec3(1e-3))) ? vec3(0.0) : Most * Cos * SkinThroughTint(Albedo) * abs(ShadowVSMPages(World, N));
}
#endif

// The sun's shadow (VSMParams.x 0: the sun casts none)
float SunShadow(in const vec3 World, in const vec3 Ng)
{
    return UBOLight.VSMParams.x != 0.0 ? ShadowVSM(World, Ng) : 1.0;
}

// The sun's shadow mask (shaders/xlionrender_sun_mask_frag.glsl, slot 11): per pixel the visibility (16 bits) and the prepass surface's
// distance to the eye (a half float). A fragment at that distance (within 0.3%: the prepass's depth is not bit for bit the shading's)
// reads it (UBOLight.ShadowLevels[0].x 1: this pass has the mask); any other (blended, not in the prepass) shades inline
layout(binding = 11) uniform usampler2D SamplerSunMask;
const float kSunMaskTolerance = 0.003;
// The sun's contact shadow (xlionrender_contact_comp.glsl, slot 12; UBOLight.ShadowLevels[0].z: its Div, 0 none)
layout(binding = 12) uniform sampler2D SamplerContact;
#ifndef XLION_TAIL_SCREEN
float SunShadowMaskedOnly(in const vec3 World, in const vec3 Ng)
{
    if (UBOLight.ShadowLevels[0].x == 1.0)
    {
        const uint  m = texelFetch(SamplerSunMask, ivec2(gl_FragCoord.xy), 0).r;
        const float d = length(World - UBOLight.CameraPos.xyz);
        if (abs(unpackHalf2x16(m & 0xFFFFu).x - d) <= kSunMaskTolerance * d) return float(m >> 16u) / 65535.0;
    }
    g_VSMPixel = gl_FragCoord.xy;
    return SunShadow(World, Ng);
}
float SunShadowMasked(in const vec3 World, in const vec3 Ng)
{
    const float S = SunShadowMaskedOnly(World, Ng);
    const float Div = UBOLight.ShadowLevels[0].z;
    if (Div <= 0.0 || S <= 0.0) return S;
    return S * (Div == 1.0 ? texelFetch(SamplerContact, ivec2(gl_FragCoord.xy), 0).r : textureLod(SamplerContact, gl_FragCoord.xy / (Div * vec2(textureSize(SamplerContact, 0))), 0.0).r);
}
#endif

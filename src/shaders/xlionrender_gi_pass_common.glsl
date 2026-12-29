// The GI passes' shared code (xlionrender_gi_surfel_pass_comp.glsl, xlionrender_gi_links_comp.glsl): the BVH, the data, the cast,
// the reads, the direct light - every function mirrors its CPU twin in xlionrender_surfel_gi.h. A pass defines GI_EMIT to have the reads
// report each surfel's weight (the link build: world::CompileTransport's capture), and its own bindings from 5 on
#ifndef GI_EMIT
#define GI_EMIT(Inst, s, w)
#endif
float g_ReadW = 0.0;        // the last read's normalizing weight (its light: the sum over it)
uint  g_ReadTier = 0u;      // which of its sums it used: 1 the read with the moments, 2 without, 3 the vertices', 4 the fallback's (0: none)
uint  g_CapTier = 0u;       // the link build: the tier to report (GI_EMIT) on a read again, its scale, the vertex's share, its instance
float g_CapScale = 0.0, g_CapB = 0.0;
int   g_CapInst = -1;

struct GINode     { uint m_W[16]; };     // (14-15: the children's order per ray octant)
struct GITri4     { vec4 m_V0[3]; vec4 m_E1[3]; vec4 m_E2[3]; ivec4 m_Tri; };
struct GIInstance { vec4 m_W2L[3]; ivec4 m_Info; };

layout(std430, set = 0, binding = 0) readonly  buffer nodes_b     { GINode     GIBvhNodes[]; };
layout(std430, set = 0, binding = 1) readonly  buffer tri4_b      { GITri4     GIBvhTri4[]; };
layout(std430, set = 0, binding = 2) readonly  buffer instances_b { GIInstance GIBvhInstances[]; };
layout(std430, set = 0, binding = 3) readonly  buffer tlas_b      { int        GIBvhTlasLeaves[]; };
layout(std430, set = 0, binding = 4) readonly  buffer data_b      { uint       GD[]; };


const uint  gi_none_v = 0xFFFFFFFFu;
const uint  gi_inst_v = 50u;                 // gi::world::gpu_inst_v
const float gi_pi_v   = 3.14159265;

float GF(uint i) { return uintBitsToFloat(GD[i]); }
#ifndef XLION_GI_READ_KERNEL
#define XLION_GI_READ_KERNEL
// The read's kernel over a surfel's reach (2 radii), of f = 1 - d / 2r (gi_surfel_reconstruction_proposal.md v2.1, work order 3): Wendland's
// C2, (1 - q)^4 (4q + 1) = f^4 (5 - 4f) - flat at the center (f^2's slope there drew a bump per surfel where the light is noisy), 1 at
// the center, 0 with its slope at the reach (gi::ReadKernel's twin)
float GIReadKernel(float f) { return f * f * f * f * (5.0 - 4.0 * f); }
#endif
uint  Hash32(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }     // (gi::world::Hash32)
vec3  GV(uint i) { return vec3(uintBitsToFloat(GD[i]), uintBitsToFloat(GD[i + 1u]), uintBitsToFloat(GD[i + 2u])); }

uint  InstRec(int i)  { return GD[0] + uint(i) * gi_inst_v; }
uint  MeshOf(uint R)  { return GD[R]; }

bool GISeeThroughBits(int Inst, int Tri)
{
    const uint R = InstRec(Inst), At = GD[R + 14u];
    return (GD[R + 47u] & 8u) != 0u && ((GD[At + uint(Tri) / 32u] >> (uint(Tri) % 32u)) & 1u) != 0u;     // (47: the material's flags)
}
#define GI_BVH_SEE_THROUGH
bool GISeeThrough(int Inst, int Tri) { return GISeeThroughBits(Inst, Tri); }
// A masked triangle's opacity at its hit (u, v: the hit's barycentrics; gi::world::SetSlotMask): word 49 - [nT][slot + 1 a triangle][the
// slots' masks, 128^2 bits over the UV square, wrapped]. True: opaque (no mask, or its texel set). (foliage_gi_occlusion_plan_2026-11-07.md)
const uint gi_mask_texels_v = 128u, gi_mask_words_v = gi_mask_texels_v * gi_mask_texels_v / 32u;
bool GIAlphaOpaque(int Inst, int Tri, float u, float v)
{
    const uint R = InstRec(Inst);
    if ((GD[R + 47u] & 256u) == 0u) return true;
    const uint A = GD[R + 49u], nT = GD[A], s = GD[A + 1u + uint(Tri)];
    if (s == 0u) return true;
    const uint M = MeshOf(R), UVs = GD[M + 16u];
    if (UVs == gi_none_v) return true;
    const uint b = GD[M + 3u] + 3u * uint(Tri);
    const uvec3 T = uvec3(GD[b], GD[b + 1u], GD[b + 2u]);
    const vec2 Uv0 = vec2(uintBitsToFloat(GD[UVs + 2u * T.x]), uintBitsToFloat(GD[UVs + 2u * T.x + 1u]));
    const vec2 Uv1 = vec2(uintBitsToFloat(GD[UVs + 2u * T.y]), uintBitsToFloat(GD[UVs + 2u * T.y + 1u]));
    const vec2 Uv2 = vec2(uintBitsToFloat(GD[UVs + 2u * T.z]), uintBitsToFloat(GD[UVs + 2u * T.z + 1u]));
    const vec2 Uv  = fract(Uv0 * (1.0 - u - v) + Uv1 * u + Uv2 * v);
    const uvec2 q  = min(uvec2(Uv * float(gi_mask_texels_v)), uvec2(gi_mask_texels_v - 1u));
    const uint  k  = q.y * gi_mask_texels_v + q.x;
    return ((GD[A + 1u + nT + (s - 1u) * gi_mask_words_v + k / 32u] >> (k % 32u)) & 1u) != 0u;
}
bool GIInstMasked(int Inst) { return (GD[InstRec(Inst) + 47u] & 256u) != 0u; }
// (the alpha test costs registers in every ray loop that has it - the sharp reflections' list 3.0 -> 7.8 ms with it compiled in and no mask set:
// only the shaders that ask for it, XLION_GI_ALPHA_RAYS before this file)
#ifdef XLION_GI_ALPHA_RAYS
#define GI_BVH_ALPHA
#endif
#include "xlionrender_gi_bvh.glsl"
int g_Shadows = 0, g_ReadEntries = 0, g_Probes = 0;      // (diagnostics, with g_GIBvhVisits: gi::world::gpu_result::m_Work)
int g_Accepted = 0;                                      // (diagnostics: the read entries that contributed, in the result's word 67)

// ---- an instance's placement
vec3 ToWorld(uint R, vec3 P)  { return vec3(dot(GV(R + 16u), P) + GF(R + 19u), dot(GV(R + 20u), P) + GF(R + 23u), dot(GV(R + 24u), P) + GF(R + 27u)); }
vec3 ToMesh(uint R, vec3 P)   { return vec3(dot(GV(R + 28u), P) + GF(R + 31u), dot(GV(R + 32u), P) + GF(R + 35u), dot(GV(R + 36u), P) + GF(R + 39u)); }
vec3 DirToWorld(uint R, vec3 D) { return vec3(dot(GV(R + 16u), D), dot(GV(R + 20u), D), dot(GV(R + 24u), D)); }
vec3 DirToMesh(uint R, vec3 D)  { return vec3(dot(GV(R + 28u), D), dot(GV(R + 32u), D), dot(GV(R + 36u), D)); }
vec3 NormalToWorld(uint R, vec3 N)      // world::NormalToWorld: the world-to-mesh transposed
{
    return normalize(vec3(GF(R + 28u) * N.x + GF(R + 32u) * N.y + GF(R + 36u) * N.z
                        , GF(R + 29u) * N.x + GF(R + 33u) * N.y + GF(R + 37u) * N.z
                        , GF(R + 30u) * N.x + GF(R + 34u) * N.y + GF(R + 38u) * N.z));
}

// ---- a mesh
vec3  MPos(uint M, uint v)    { return GV(GD[M + 1u] + 3u * v); }
vec3  MNrm(uint M, uint v)    { return GV(GD[M + 2u] + 3u * v); }
uvec3 MTri(uint M, int t)     { const uint b = GD[M + 3u] + 3u * uint(t); return uvec3(GD[b], GD[b + 1u], GD[b + 2u]); }
int   MVertSurfel(uint M, uint v, int k) { const uint w = GD[GD[M + 4u] + 2u * v + uint(k / 2)]; const uint s = (k % 2) == 0 ? (w & 0xFFFFu) : (w >> 16); return s == 0xFFFFu ? -1 : int(s); }
uint  MSurfel(uint M, uint Level, int s) { return GD[M + 5u + 2u * Level] + 7u * uint(s); }      // center 3, normal 3, radius
// A fine surfel's ray origin k (surfel_mesh::Origin, mesh space): 0 its own center, else its entry o0 + k - 1: a vertex of the mesh (its
// position, its normal normalized)
void GIOrigin(uint M, uint o0, uint k, int s, out vec3 P, out vec3 N)
{
    if (k == 0u) { const uint Sb = MSurfel(M, 0u, s); P = GV(Sb); N = GV(Sb + 3u); return; }
    const uint v = GD[GD[M + 15u] + o0 + k - 1u];
    P = GV(GD[M + 1u] + 3u * v); N = normalize(GV(GD[M + 2u] + 3u * v));
}
int   MParent(uint M, int s)  { return int(GD[GD[M + 9u] + uint(s)]); }

// ---- the solver's helpers
vec3 StratifiedCosineDir(vec3 N, int i, int R, float Off1, float Off2)
{
    const float u1 = fract((float(i) + 0.5) / float(R) + Off1), u2 = fract(float(i) * 0.61803398875 + Off2);
    const float r = sqrt(u1), phi = 2.0 * gi_pi_v * u2;
    const vec3 T = normalize(abs(N.x) > 0.5 ? cross(N, vec3(0, 1, 0)) : cross(N, vec3(1, 0, 0)));
    const vec3 B = cross(N, T);
    return normalize(T * (r * cos(phi)) + B * (r * sin(phi)) + N * sqrt(max(0.0, 1.0 - r * r)));
}
int MomentTexel(vec3 N, vec3 D)
{
    const vec3 T = normalize(cross(abs(N.x) < 0.9 ? vec3(1, 0, 0) : vec3(0, 1, 0), N)), B = cross(N, T);
    const float x = dot(D, T), y = dot(D, B), z = max(dot(D, N), 0.0);
    const float k = 1.0 / max(abs(x) + abs(y) + z, 1e-6);
    const float u = (x + y) * k, v = (x - y) * k;
    const int tu = clamp(int((u * 0.5 + 0.5) * 4.0), 0, 3), tv = clamp(int((v * 0.5 + 0.5) * 4.0), 0, 3);
    return tv * 4 + tu;
}
void BasisDirs(vec3 N, out vec3 D0, out vec3 D1, out vec3 D2)
{
    const vec3 T = normalize(cross(abs(N.x) < 0.9 ? vec3(1, 0, 0) : vec3(0, 1, 0), N)), B = cross(N, T);
    const float a = 0.40824829, b = 0.70710678, c = 0.57735027, d = 0.81649658;
    D0 = T * -a + B * b + N * c; D1 = T * -a + B * -b + N * c; D2 = T * d + N * c;
}
vec3 BasisWeights(vec3 D0, vec3 D1, vec3 D2, vec3 n)
{
    vec3 w = vec3(max(dot(D0, n), 0.0), max(dot(D1, n), 0.0), max(dot(D2, n), 0.0)); w *= w;
    const float Sum = w.x + w.y + w.z;
    return Sum > 1e-12 ? w / Sum : vec3(1.0 / 3.0);
}
vec3 SkyAt(vec3 D)
{
    const uint Lt = GD[2];
    if (GD[4] == 0u) return GV(Lt + 6u);
    const float x0 = D.x, y0 = D.z, z0 = -D.y;
    const float k = 1.0 / max(abs(x0) + abs(y0) + abs(z0), 1e-12);
    const float x = x0 * k, y = y0 * k, z = z0 * k;
    const float u = z >= 0.0 ? x : (1.0 - abs(y)) * (x >= 0.0 ? 1.0 : -1.0);
    const float v = z >= 0.0 ? y : (1.0 - abs(x)) * (y >= 0.0 ? 1.0 : -1.0);
    const float fx = clamp((u * 0.5 + 0.5) * 4.0 - 0.5, 0.0, 3.0), fy = clamp((v * 0.5 + 0.5) * 4.0 - 0.5, 0.0, 3.0);
    const int ix = min(int(fx), 2), iy = min(int(fy), 2);
    const float tx = fx - float(ix), ty = fy - float(iy);
    const uint O = Lt + 9u;
    const vec3 T00 = GV(O + 3u * uint(iy * 4 + ix)), T10 = GV(O + 3u * uint(iy * 4 + ix + 1)), T01 = GV(O + 3u * uint((iy + 1) * 4 + ix)), T11 = GV(O + 3u * uint((iy + 1) * 4 + ix + 1));
    return (T00 * (1.0 - tx) + T10 * tx) * (1.0 - ty) + (T01 * (1.0 - tx) + T11 * tx) * ty;
}
// Glass lets the light pass, as it lets the GI's other rays and the picture's own sun and lamps pass (XLION_GI_GLASS=0: it stops the shadow rays, as until 2026-12-29: a room behind closed windows got no bounce of its sunlight)
bool GlassPasses() { return (GD[11] & 4194304u) != 0u; }
bool Occluded(vec3 O, vec3 D, float TMax)       // world::Occluded: the first hit ends it
{
    g_GIBvhSeeThrough = GlassPasses(); g_GIBvhAnyHit = true; ++g_Shadows;
    const gi_hit H = GICast(O, D, TMax);
    g_GIBvhSeeThrough = true; g_GIBvhAnyHit = false;
    return H.m_Inst >= 0;
}
bool g_DirectNoLamps = false;       // (measurement: the links' relight without the lamps - XLION_GI_RELIGHT_NO_LAMPS)
// The sun's visibility at O (N its normal, L toward the sun): a shadow ray by default; a pass with the GI's sun shadow map defines
// GI_SUN_VIS before this file (xlionrender_gi_links_comp.glsl: the relight)
#ifndef GI_SUN_VIS
#define GI_SUN_VIS(O, N, L) (Occluded(O, L, 1e30) ? 0.0 : 1.0)
#endif
bool g_DirectNoSunShadow = false;   // (measurement: the sun unshadowed - a shadow map's lookup's upper bound, XLION_GI_RELIGHT_NO_SUN_SHADOW)
vec3 Direct(vec3 P, vec3 N)
{
    const uint Lt = GD[2];
    vec3 E = vec3(0);
    const vec3 O = P + N * 1e-3;
    const vec3 SunD = GV(Lt), SunC = GV(Lt + 3u);
    const float cs = -dot(N, SunD);
    if (cs > 0.0 && (SunC.x + SunC.y + SunC.z) > 0.0) E += SunC * (cs * (g_DirectNoSunShadow ? 1.0 : GI_SUN_VIS(O, N, SunD * -1.0)));
    const uint nP = g_DirectNoLamps ? 0u : GD[3];
    for (uint i = 0u; i < nP; ++i)
    {
        const uint b = Lt + 57u + 12u * i;              // (12 words a light: position, color, radius, the spot's direction, cos outer, cos inner)
        const vec3 D = GV(b) - P;
        const float d = length(D), s = d / GF(b + 6u);
        if (s >= 1.0 || d < 1e-6) continue;
        const float c = dot(N, D) / d;
        if (c <= 0.0) continue;
        const float Co = GF(b + 10u);
        const float Cone = Co > -1.5 ? smoothstep(Co, max(GF(b + 11u), Co + 1e-6), dot(-D, GV(b + 7u)) / d) : 1.0;     // a spot's cone (xlionrender_local_lights.glsl)
        if (Cone <= 0.0) continue;
        if (Occluded(O, D * (1.0 / d), d - 2e-3)) continue;
        E += GV(b + 3u) * ((1.0 - s * s * s * s) / (1.0 + 2.0 * s * s) * c * Cone);
    }
    return E;
}

// ---- the reads at a hit (world::Indirect, ReadPoint, ReadVertex, Visibility, Unsupported, SurfaceAt)
float Visibility(uint R, uint M, uint Level, int s, vec3 P)
{
    const uint Sb = MSurfel(M, Level, s);
    const vec3 C = GV(Sb), N = GV(Sb + 3u);
    const vec3 Dv = P - C;
    const float Reach = 2.0 * GF(Sb + 6u);
    float w = clamp(1.0 - abs(dot(Dv, N)) / (0.7 * Reach), 0.0, 1.0);
    if (w <= 0.0) return w;
    const vec3 Q = Dv + N * (0.15 * Reach);
    const float d = length(Q);
    const vec3 U = Q * (1.0 / d);
    vec3 T = abs(N.x) < 0.9 ? vec3(0, -N.z, N.y) : vec3(N.z, 0, -N.x);
    T = T * (1.0 / length(T));
    const vec3 B = cross(N, T);
    const float x = dot(U, T), y = dot(U, B), z = max(dot(U, N), 0.0);
    const float k = 1.0 / max(abs(x) + abs(y) + z, 1e-6);
    const float u = clamp(((x + y) * k * 0.5 + 0.5) * 4.0 - 0.5, 0.0, 3.0);
    const float vv = clamp(((x - y) * k * 0.5 + 0.5) * 4.0 - 0.5, 0.0, 3.0);
    const int u0 = int(u), v0 = int(vv), u1 = min(u0 + 1, 3), v1 = min(v0 + 1, 3);
    const float fu = u - float(u0), fv = vv - float(v0);
    const uint Mo = GD[R + 4u] + 32u * uint(s);
    const float a00 = (1.0 - fu) * (1.0 - fv), a10 = fu * (1.0 - fv), a01 = (1.0 - fu) * fv, a11 = fu * fv;
    const uint t00 = 2u * uint(v0 * 4 + u0), t10 = 2u * uint(v0 * 4 + u1), t01 = 2u * uint(v1 * 4 + u0), t11 = 2u * uint(v1 * 4 + u1);
    const float Mean = GF(Mo + t00) * a00 + GF(Mo + t10) * a10 + GF(Mo + t01) * a01 + GF(Mo + t11) * a11;
    const float M2   = GF(Mo + t00 + 1u) * a00 + GF(Mo + t10 + 1u) * a10 + GF(Mo + t01 + 1u) * a01 + GF(Mo + t11 + 1u) * a11;
    const float Var  = max(abs(Mean * Mean - M2), 0.0025 * Reach * Reach);
    if (d > Mean) { const float r = Var / (Var + (d - Mean) * (d - Mean) + 1e-12); w *= r * r * r; }
    return w;
}
vec3 UnpackOct(uint W, out bool bOk)
{
    const float x0 = max(float(bitfieldExtract(int(W), 0, 16)) / 32767.0, -1.0), y0 = max(float(bitfieldExtract(int(W), 16, 16)) / 32767.0, -1.0);
    vec3 V = vec3(x0, y0, 1.0 - abs(x0) - abs(y0));
    if (V.z < 0.0) { V.x = (1.0 - abs(y0)) * (x0 >= 0.0 ? 1.0 : -1.0); V.y = (1.0 - abs(x0)) * (y0 >= 0.0 ? 1.0 : -1.0); }
    bOk = true;
    return V * (1.0 / sqrt(dot(V, V)));
}
float MaskDistance(uint Mask, vec2 uv)
{
    const int su = clamp(int(uv.x * 4.0), 0, 3), sv = clamp(int(uv.y * 4.0), 0, 3);
    if ((Mask & (1u << uint(sv * 4 + su))) != 0u) return 0.0;
    float Best = 1e30;
    for (int b = 0; b < 16; ++b)
    {
        if ((Mask & (1u << uint(b))) == 0u) continue;
        const float u0 = float(b % 4) / 4.0, v0 = float(b / 4) / 4.0, e = 0.25;
        const float du = max(max(u0 - uv.x, uv.x - (u0 + e)), 0.0), dv = max(max(v0 - uv.y, uv.y - (v0 + e)), 0.0);
        Best = min(Best, max(du, dv) * 4.0);
    }
    return Best;
}
ivec3 ReadAxes(vec3 N)
{
    const float x = abs(N.x), y = abs(N.y), z = abs(N.z);
    return x >= y && x >= z ? ivec3(1, 2, 0) : y >= z ? ivec3(0, 2, 1) : ivec3(0, 1, 2);
}
// The read grid's cell of P (lifted along N), its table entry (-1: none)
int ReadEntry(uint M, vec3 P, vec3 N)
{
    const uint Size = GD[M + 11u];
    if (Size == 0u) return -1;
    const float Cell = GF(M + 13u);
    const vec3 L = (P + N * (0.05 * Cell)) / Cell;
    const ivec3 C = ivec3(floor(L));
    const uint x21 = uint(C.x) & 0x1FFFFFu, y21 = uint(C.y) & 0x1FFFFFu, z21 = uint(C.z) & 0x1FFFFFu;
    const uint KLo = (y21 << 21) | z21, KHi = (x21 << 10) | (y21 >> 11);
    const uint Mask = Size - 1u;
    uint h = ((uint(C.x) * 73856093u) ^ (uint(C.y) * 19349663u) ^ (uint(C.z) * 83492791u)) & Mask;
    const uint Tb = GD[M + 10u];
    for (uint n = 0u; n <= Mask; ++n, h = (h + 1u) & Mask)
    {
        ++g_Probes;
        const uint E0 = GD[Tb + 4u * h], E1 = GD[Tb + 4u * h + 1u];
        if (E1 == 0xFFFFFFFFu) return -1;
        if (E0 == KLo && E1 == KHi) return int(h);
    }
    return -1;
}
// A part's list (surfel_mesh::PackReadGrid; GIListEntry's twin): Code the count word, At the list's first word
uint ListCount(uint Code) { return (Code & 0x8000u) != 0u ? (Code & 0x7Fu) + ((Code >> 7u) & 0x7Fu) : Code; }
uint ListEntry(uint At, uint Code, uint i)
{
    const uint nF = (Code & 0x8000u) != 0u ? (Code & 0x7Fu) : 0xFFFFu;
    if (i < nF) return GD[At + i];
    const uint h = i - nF, w = GD[At + nF + (h >> 1u)];
    return ((h & 1u) == 0u ? (w & 0xFFFFu) : (w >> 16u)) | 0xFFFF0000u;
}
// surfel_mesh::ReadCellList: the patch of P's cell that matches it best; its list (First, Count) and its normal. false: none
bool ReadCellList(uint M, vec3 P, vec3 N, out uint First, out uint Count, out vec3 PatchN)
{
    First = 0u; Count = 0u; PatchN = N;
    const int h = ReadEntry(M, P, N);
    if (h < 0) return false;
    const uint Tb = GD[M + 10u] + 4u * uint(h), Lb = GD[M + 12u];
    const float Cell = GF(M + 13u), iCell = 1.0 / Cell;
    const vec3 Lp = (P + N * (0.05 * Cell)) * iCell;
    const vec3 Fr = Lp - floor(Lp);
    float Best = -1e30; uint Bp = 0xFFFFFFFFu;
    for (uint p = 0u; p < GD[Tb + 3u]; ++p)
    {
        const uint Pa = Lb + GD[Tb + 2u] + 4u * p;
        bool bOk;
        const vec3 n = UnpackOct(GD[Pa], bOk);
        const float c = dot(n, N);
        if (c < 0.5) continue;
        const float ax = abs(n.x), ay = abs(n.y), az = abs(n.z);
        const int Au = ax >= ay && ax >= az ? 1 : 0, Av = ax >= ay && ax >= az ? 2 : ay >= az ? 2 : 1;
        const vec2 uv = vec2(Fr[Au], Fr[Av]);
        const uint Msk = GD[Pa + 3u] >> 16;
        const int su = min(int(uv.x * 4.0), 3), sv = min(int(uv.y * 4.0), 3);
        const float D = ((Msk >> uint(sv * 4 + su)) & 1u) != 0u ? 0.0 : MaskDistance(Msk, uv);
        const float Score = c - abs(dot(P, n) - uintBitsToFloat(GD[Pa + 1u])) * iCell + 2.0 - 2.0 * min(1.0, D);
        if (Score > Best) { Best = Score; Bp = p; }
    }
    if (Bp == 0xFFFFFFFFu) return false;
    const uint Pa = Lb + GD[Tb + 2u] + 4u * Bp;
    bool bOk;
    PatchN = UnpackOct(GD[Pa], bOk);
    First = GD[Pa + 2u]; Count = GD[Pa + 3u] & 0xFFFFu;
    return true;
}
// world::ReadPoint (P, N mesh space): E, false when unsupported
bool ReadPoint(int Id, vec3 P, vec3 N, out vec3 E)
{
    E = vec3(0);
    const uint R = InstRec(Id), M = MeshOf(R), Level = GD[R + 1u];
    uint First, Count; vec3 PatchN;
    if (!ReadCellList(M, P, N, First, Count, PatchN)) return false;
    const float Cell = GF(M + 13u);
    const vec3 Lp = (P + N * (0.05 * Cell)) / Cell;
    const ivec3 Ax = ReadAxes(PatchN);
    const float fu = Lp[Ax.x] - floor(Lp[Ax.x]), fv = Lp[Ax.y] - floor(Lp[Ax.y]);
    const float k0 = (1.0 - fu) * (1.0 - fv) / 15.0, k1 = fu * (1.0 - fv) / 15.0, k2 = (1.0 - fu) * fv / 15.0, k3 = fu * fv / 15.0;
    const uint nLight = GD[M + 6u + 2u * Level];
    const uint Lb = GD[M + 12u];
    vec3 S = vec3(0), RS = vec3(0); float W = 0.0, RW = 0.0;
    for (uint i = 0u; i < ListCount(Count); ++i)
    {
        const uint e = ListEntry(Lb + First, Count, i);
        ++g_ReadEntries;
        const int s = int(e & 0xFFFFu);
        const uint Sb = MSurfel(M, 0u, s);
        const float c = dot(GV(Sb + 3u), N);
        if (c < 0.5) continue;
        const float f = 1.0 - length(P - GV(Sb)) / (2.0 * GF(Sb + 6u));
        if (f <= 0.0) continue;
        const int sl = Level == 1u ? MParent(M, s) : s;
        if (uint(sl) >= nLight) continue;
        const float t = min((c - 0.5) * 4.0, 1.0), cn = t * t * (3.0 - 2.0 * t);
        const float Corner = float((e >> 16) & 15u) * k0 + float((e >> 20) & 15u) * k1 + float((e >> 24) & 15u) * k2 + float((e >> 28) & 15u) * k3;
        const float w0 = GIReadKernel(f) * c * cn * Corner * GF(GD[R + 3u] + uint(sl));
        if (w0 <= 0.0) continue;
        const vec3 El = GV(GD[R + 2u] + 3u * uint(sl));
        RS += El * w0; RW += w0;
        if (g_CapTier == 2u) GI_EMIT(Id, sl, w0 * g_CapScale);
        const float w = w0 * Visibility(R, M, Level, sl, P);
        if (w <= 0.0) continue;
        ++g_Accepted;
        S += El * w; W += w;
        if (g_CapTier == 1u) GI_EMIT(Id, sl, w * g_CapScale);
    }
    g_ReadTier = W > 1e-6 ? 1u : 2u;
    if (W <= 1e-6) { S = RS; W = RW; }
    g_ReadW = W;
    if (W <= 1e-6) { g_ReadTier = 0u; return false; }
    E = S * (1.0 / W);
    return true;
}
vec3 ReadVertex(uint R, uint M, uint Level, uint Vertex, out float W)
{
    const vec3 P = MPos(M, Vertex), N = MNrm(M, Vertex);
    vec3 Sum = vec3(0); W = 0.0;
    int Seen[4]; int nSeen = 0;
    for (int k = 0; k < 4; ++k)
    {
        int s = MVertSurfel(M, Vertex, k);
        if (s < 0) continue;
        if (Level == 1u)
        {
            s = MParent(M, s);
            bool bSeen = false;
            for (int j = 0; j < nSeen; ++j) bSeen = bSeen || Seen[j] == s;
            if (bSeen) continue;
            Seen[nSeen++] = s;
        }
        const uint Sb = MSurfel(M, Level, s);
        const float c = dot(GV(Sb + 3u), N);
        if (c < 0.5) continue;
        const float f = max(0.0, 1.0 - length(DirToWorld(R, P - GV(Sb))) / (2.0 * GF(Sb + 6u) * GF(R + 15u)));
        const float w = (GIReadKernel(f) * c + 1e-6) * GF(GD[R + 3u] + uint(s));
        Sum += GV(GD[R + 2u] + 3u * uint(s)) * w;
        W += w;
        if (g_CapTier == 3u && w > 0.0) GI_EMIT(g_CapInst, s, w * g_CapB * g_CapScale);
    }
    return Sum;
}
// The reflections' hits read the grid wherever a mesh has one (g_HitGridRead, set by the reflection trace): the vertex read of a big
// triangle is its corners' surfels - a ceiling's are in the wall's corners, dark: black bands in a mirror. The solver's rays keep the
// mesh's own choice (its leak protection)
bool g_HitGridRead = false;
bool Indirect(int Id, int Tri, float U, float V, out vec3 E)
{
    const uint R = InstRec(Id), M = MeshOf(R), Level = GD[R + 1u];
    const uvec3 T = MTri(M, Tri);
    const float B[3] = float[3](1.0 - U - V, U, V);
    if ((GD[M + 17u] != 0u || g_HitGridRead) && GD[M + 11u] != 0u)
    {
        const vec3 P0 = MPos(M, T.x), P1 = MPos(M, T.y), P2 = MPos(M, T.z);
        return ReadPoint(Id, P0 * B[0] + P1 * B[1] + P2 * B[2], normalize(cross(P1 - P0, P2 - P0)), E);
    }
    vec3 Sum = vec3(0); float W = 0.0;
    g_CapInst = Id;
    for (int k = 0; k < 3; ++k)
    {
        float w;
        g_CapB = B[k];
        const vec3 Ev = ReadVertex(R, M, Level, T[k], w);
        Sum += Ev * B[k];
        W += w * B[k];
    }
    E = vec3(0);
    g_ReadW = W; g_ReadTier = W > 0.0 ? 3u : 0u;
    if (W <= 0.0) return false;
    E = Sum * (1.0 / W);
    return true;
}
const uint gi_fallback_cap_v = 32u;      // (gi::fallback_cap_v: the lists are nearest first, surfel_mesh::SortReadLists)
vec3 Unsupported(int Id, int Tri, float U, float V)
{
    const uint R = InstRec(Id), M = MeshOf(R), Level = GD[R + 1u];
    const vec3 Mean = GV(R + 5u);
    if (GD[M + 11u] == 0u) { g_ReadTier = 0u; return Mean; }
    const uvec3 T = MTri(M, Tri);
    const float B[3] = float[3](1.0 - U - V, U, V);
    const vec3 P0 = MPos(M, T.x), P1 = MPos(M, T.y), P2 = MPos(M, T.z);
    const vec3 P = P0 * B[0] + P1 * B[1] + P2 * B[2], N = normalize(cross(P1 - P0, P2 - P0));
    uint First, Count; vec3 PatchN;
    if (!ReadCellList(M, P, N, First, Count, PatchN)) { g_ReadTier = 0u; return Mean; }          // the patch that matches the surface (world::Unsupported's twin)
    const uint Lb = GD[M + 12u];
    const uint nLight = GD[M + 6u + 2u * Level];
    vec3 S = vec3(0); float W = 0.0;
    for (uint i = 0u; i < min(ListCount(Count), gi_fallback_cap_v); ++i)
    {
        ++g_ReadEntries;                                  // (diagnostics: the fallback's walk counts as read entries too)
        const int s = int(ListEntry(Lb + First, Count, i) & 0xFFFFu);
        const uint Sb = MSurfel(M, 0u, s);
        const float f = max(0.0, 1.0 - length(P - GV(Sb)) / (2.0 * GF(Sb + 6u)));
        const int sl = Level == 1u ? MParent(M, s) : s;
        if (uint(sl) >= nLight) continue;
        const float w = f * GF(GD[R + 3u] + uint(sl));
        if (w <= 0.0) continue;
        S += GV(GD[R + 2u] + 3u * uint(sl)) * w; W += w;
        if (g_CapTier == 4u) GI_EMIT(Id, sl, w * g_CapScale);
    }
    g_ReadW = W; g_ReadTier = W > 1e-6 ? 4u : 0u;
    return W > 1e-6 ? S / W : Mean;
}
void SurfaceAt(int Id, int Tri, float U, float V, out vec3 Albedo, out vec3 Emission)
{
    const uint R = InstRec(Id), M = MeshOf(R);
    const bool bTri = (GD[R + 47u] & 1u) != 0u;           // (47: the material's flags, world::GPUMaterial)
    Albedo = bTri ? GV(GD[R + 11u] + 3u * uint(Tri)) : GV(R + 8u);
    Emission = vec3(0);
    if ((GD[R + 47u] & 64u) != 0u) { Albedo = vec3(0); return; }     // (gi::world::SetProvisional: not captured yet)
    const bool bSA = (GD[R + 47u] & 2u) != 0u, bSE = (GD[R + 47u] & 4u) != 0u;
    if (!bSA && !bSE) return;
    const uvec3 T = MTri(M, Tri);
    const float Bc[3] = float[3](1.0 - U - V, U, V);
    const vec3 P = MPos(M, T.x) * Bc[0] + MPos(M, T.y) * Bc[1] + MPos(M, T.z) * Bc[2];
    vec3 SA = vec3(0), SE = vec3(0); float W = 0.0;
    for (int k = 0; k < 3; ++k)
        for (int j = 0; j < 4; ++j)
        {
            const int s = MVertSurfel(M, T[k], j);
            if (s < 0) continue;
            const uint Sb = MSurfel(M, 0u, s);
            const float c = dot(GV(Sb + 3u), MNrm(M, T[k]));
            if (c < 0.5) continue;
            const float f = max(0.0, 1.0 - length(P - GV(Sb)) / (2.0 * GF(Sb + 6u)));
            const float w = (GIReadKernel(f) * c + 1e-6) * Bc[k];
            if (bSA) SA += GV(GD[R + 12u] + 3u * uint(s)) * w;
            if (bSE) SE += GV(GD[R + 13u] + 3u * uint(s)) * w;
            W += w;
        }
    if (W <= 0.0) return;
    if (bSA && !bTri) Albedo = SA * (1.0 / W);
    Emission = SE * (GF(5u) / W);
}

// The emitters' direct light at a hit, when lighting shades it (setup::m_bEmitterDirectExternal, GD[11] bit 64: its emitter lights,
// instance::m_bEmitterLights): the GI keeps it out of what it shows - a surfel takes no emitter sample and no emission its rays hit -
// and in what it bounces, as it does the lights' (Direct): one emitter by weighted reservoir sampling over the table (w lum(L), the pass'
// G5), its shadow ray; the irradiance, 0 when it is hidden or there is none
bool EmitterDirectExternal() { return (GD[11] & 64u) != 0u; }
// A piece's share at P (its radiance times this is the irradiance): D to its centre, Ne its normal, A its area. From the triangles (GD[11] bit 65536, XLION_VOX_GLOW_PIECES) its normal is the shorter
// the more ways it glows: that part shows a quarter of its area from everywhere, as any closed body does; and close by it is a disc's light, A / (d2 + A / pi)
float GlowShare(in const vec3 D, in const vec3 N, in const vec3 Ne, in const float A)
{
    const float d2 = dot(D, D);
    if (d2 < 1e-10) return 0.0;
    const vec3 Dn = D * (1.0 / sqrt(d2));
    const float cr = dot(N, Dn), cf = -dot(Ne, Dn);
    if (cr <= 0.0) return 0.0;
    if ((GD[11] & 65536u) == 0u) return cf > 0.0 ? A * cr * cf / (d2 + A) : 0.0;
    const float As = A * (max(cf, 0.0) + 0.25 * max(1.0 - length(Ne), 0.0));
    return As * cr / (d2 + As * (1.0 / gi_pi_v));
}
// Whether anything hides piece e, D away. Its centre may lie inside the lamp: what the ray meets within the piece's reach and glows is the lamp itself
bool GlowHidden(in const vec3 P, in const vec3 N, in const vec3 D, in const uint e)
{
    const float d = length(D);
    const bool bAny = (GD[11] & 65536u) == 0u;      // (one cast for both lists: each place that casts is the whole tree walk again)
    g_GIBvhSeeThrough = GlassPasses(); g_GIBvhAnyHit = bAny; ++g_Shadows;
    const gi_hit H = GICast(P + N * 1e-3, D * (1.0 / d), d * 0.98);
    g_GIBvhSeeThrough = true; g_GIBvhAnyHit = false;
    if (H.m_Inst < 0) return false;
    if (bAny) return true;
    if (H.m_T < d - unpackHalf2x16(GD[e + 10u]).x - 0.05) return true;
    vec3 Al, Em; SurfaceAt(H.m_Inst, H.m_Tri, H.m_U, H.m_V, Al, Em);
    return Em.x + Em.y + Em.z <= 1e-3;
}
vec3 EmitterIrradianceAt(vec3 P, vec3 N, uint Seed)
{
    const uint Tb = GD[14], nE = GD[15];
    float Q = 0.0; int Pick = -1;
    for (uint k = 0u; k < nE; ++k)
    {
        const uint e = Tb + 12u * k;
        const float w = GlowShare(GV(e) - P, N, GV(e + 3u), GF(e + 6u));
        if (w < 1e-5) continue;
        const vec3 Le = GV(e + 7u);
        const float q = w * (0.2126 * Le.x + 0.7152 * Le.y + 0.0722 * Le.z);
        if (q <= 0.0) continue;
        Q += q;
        const float u = float(Hash32(Seed ^ k * 0x85EBCA6Bu) >> 8) * (1.0 / 16777216.0);
        if (u * Q < q) Pick = int(k);
    }
    if (Pick < 0) return vec3(0);
    const uint e = Tb + 12u * uint(Pick);
    if (GlowHidden(P, N, GV(e) - P, e)) return vec3(0);
    const vec3 Le = GV(e + 7u);
    return Le * (Q / (0.2126 * Le.x + 0.7152 * Le.y + 0.0722 * Le.z));
}

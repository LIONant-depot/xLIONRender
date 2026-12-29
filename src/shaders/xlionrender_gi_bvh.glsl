// The GI's rays on the GPU (documentation/gi_dynamic_master_plan.md, Part II, G1): the same walk as gi::world::Cast over the structures
// gi::world::PackGPU writes. Every mesh's BVH4 nodes and the TLAS's are in one array (a child code >= 0 a node, < 0 ~ a leaf: for a
// mesh its 4-triangle row, for the TLAS its entry in the TLAS leaves); per TLAS primitive the instance's world-to-mesh rows, its mesh's
// root code and its world id. The includer declares the buffers with these names (std430):
//   GINode     { uint m_W[16]; }                        GIBvhNodes[]        (64 bytes: 0-2 the origin, floats; 3 an exponent per axis; 4-9 the children's bytes, x lo, x hi, y lo ..; 10-13 the child codes; 14-15 the children front to back per ray octant, a byte an octant)
//   GITri4     { vec4 m_V0[3], m_E1[3], m_E2[3]; ivec4 m_Tri; }   GIBvhTri4[]
//   GIInstance { vec4 m_W2L[3]; ivec4 m_Info; }         GIBvhInstances[]       (m_Info.x: root code, .y: world instance, .z: not 0: a character's piece)
//   int                                                 GIBvhTlasLeaves[]      (per leaf first, count; the primitives from g_GIBvhPrimOffset)
// and sets g_GIBvhTlasRoot, g_GIBvhPrimOffset

int g_GIBvhTlasRoot   = 0;
int g_GIBvhPrimOffset = 0;
bool g_GIBvhAnyHit = false;
bool g_GIBvhInstMasked = false;     // (GI_BVH_ALPHA: the instance being walked has masked triangles - read once as the walk enters it, not per candidate)        // the first hit before TMax ends the walk (a shadow ray: gi::world::Occluded), not the nearest
#ifdef GI_BVH_PIECES
bool g_GIBvhPiece = false;          // (the instance being walked is a character's piece, m_Info.z: rigid, so the bent skin a ray starts on can lie inside it - its back faces stop nothing)
#endif
bool g_GIBvhSeeThrough = false;     // the casts leave the see-through triangles out (GISeeThrough(world instance, triangle), the includer's when it
                                    // defines GI_BVH_SEE_THROUGH); the shadow rays do not, as gi::world::Occluded
#ifndef GI_BVH_SEE_THROUGH
bool GISeeThrough(int Inst, int Tri) { return false; }
#endif

const int gi_bvh_stack_v = 128;       // (measured on Bistro, hit or miss, 1M rays: 32 entries 38 ms, 64 28.6, 128 21.4, and no stored distances 19.6: the deepest is 27. Under 128 the driver reports 168 registers against 128, and bigger code: XGPU_PIPELINE_STATS)
// A walk's most nodes and leaves (C30, 2026-11-10: a BVH whose nodes form a cycle - its data rewritten while a frame reads it - walked
// forever: the GPU never finished the frame and nothing reset it). Far above any real walk (Bistro: 58 a ray on average, the deepest few hundred)
const int gi_bvh_max_visits_v = 1 << 14;
int g_GIBvhVisits = 0;              // (diagnostics) the nodes and leaves the walks popped
int g_GIBvhTlasVisits = 0, g_GIBvhLeaves = 0;      // (diagnostics, wide_blas_design_2026-11-09.md: of those, the TLAS's nodes and leaves; the meshes' Tri4 leaves)

// Which of a node's 4 children the ray enters before TMax (a bit each), and where (TNear): bvh::Box4
vec4 GIBytes(uint w) { return vec4(uvec4(w, w >> 8, w >> 16, w >> 24) & uvec4(255u)); }
int GIBox4(int Node, vec3 O, vec3 Inv, ivec3 Near, float TMax, out vec4 TNear)
{
    // (quantized outward, in the node's own frame; an unused child's lo is above its hi: never entered)
    const uint E = GIBvhNodes[Node].m_W[3];
    const vec3 Or = vec3(uintBitsToFloat(GIBvhNodes[Node].m_W[0]), uintBitsToFloat(GIBvhNodes[Node].m_W[1]), uintBitsToFloat(GIBvhNodes[Node].m_W[2])) - O;
    const vec3 Sc = vec3(uintBitsToFloat((E & 255u) << 23), uintBitsToFloat(((E >> 8) & 255u) << 23), uintBitsToFloat(((E >> 16) & 255u) << 23));
    const vec4 nx = (Or.x + GIBytes(GIBvhNodes[Node].m_W[4 + Near.x]) * Sc.x) * Inv.x, fx = (Or.x + GIBytes(GIBvhNodes[Node].m_W[4 + (Near.x ^ 1)]) * Sc.x) * Inv.x;
    const vec4 ny = (Or.y + GIBytes(GIBvhNodes[Node].m_W[4 + Near.y]) * Sc.y) * Inv.y, fy = (Or.y + GIBytes(GIBvhNodes[Node].m_W[4 + (Near.y ^ 1)]) * Sc.y) * Inv.y;
    const vec4 nz = (Or.z + GIBytes(GIBvhNodes[Node].m_W[4 + Near.z]) * Sc.z) * Inv.z, fz = (Or.z + GIBytes(GIBvhNodes[Node].m_W[4 + (Near.z ^ 1)]) * Sc.z) * Inv.z;
    TNear = max(max(nx, ny), max(nz, vec4(0.0)));
    const vec4 tf = min(min(fx, fy), min(fz, vec4(TMax)));
    const bvec4 In = lessThanEqual(TNear, tf);
    return (In.x ? 1 : 0) | (In.y ? 2 : 0) | (In.z ? 4 : 0) | (In.w ? 8 : 0);
}

// gi::SafeInverse, as it is: a component under 1e-12 as 1e-12 (its sign dropped: the slab is then all or nothing)
vec3 GISafeInverse(vec3 D)
{
    return vec3(1.0 / (abs(D.x) > 1e-12 ? D.x : 1e-12), 1.0 / (abs(D.y) > 1e-12 ? D.y : 1e-12), 1.0 / (abs(D.z) > 1e-12 ? D.z : 1e-12));
}

// A node's entered children pushed far first in the build's order for the ray's octant (bvh::node::m_Order: its split axes, front to
// back): no sort by entry distance. Bistro Game moving, 2026-11-09: sharp reflection rays 2.26 -> 1.90 ms, visits 59.5 -> 55.6 a ray
// (a macro: a function taking the stack inout copied all 128 entries in and out at every node - the sharp rays 1.9 -> 20 ms)
#define GIPushOrdered(c, Mask, Near, Code, n) \
{ \
    const int  Oct_ = (Near.x & 1) | ((Near.y & 1) << 1) | ((Near.z & 1) << 2); \
    const uint Ord_ = (GIBvhNodes[c].m_W[14 + (Oct_ >> 2)] >> (8 * (Oct_ & 3))) & 255u; \
    for (int s_ = 3; s_ >= 0; --s_) \
    { \
        const int k_ = int((Ord_ >> (2 * s_)) & 3u); \
        if ((Mask & (1 << k_)) != 0 && n < gi_bvh_stack_v) { Code[n] = int(GIBvhNodes[c].m_W[10 + k_]); ++n; } \
    } \
}

// tri4::Intersect: the nearest of a row's 4 triangles before TMax (-1 none)
int GIIntersectTri4(int Row, int Inst, vec3 O, vec3 D, float TMax, out float Dist, out float U, out float V)
{
    int Best = -1;
    Dist = TMax; U = 0.0; V = 0.0;
    for (int k = 0; k < 4; ++k)
    {
        const vec3 E1 = vec3(GIBvhTri4[Row].m_E1[0][k], GIBvhTri4[Row].m_E1[1][k], GIBvhTri4[Row].m_E1[2][k]);
        const vec3 E2 = vec3(GIBvhTri4[Row].m_E2[0][k], GIBvhTri4[Row].m_E2[1][k], GIBvhTri4[Row].m_E2[2][k]);
        const vec3 P  = cross(D, E2);
        const float det = dot(E1, P);
        if (abs(det) <= 1e-12) continue;
#ifdef GI_BVH_PIECES
        if (g_GIBvhPiece && det < 0.0) continue;
#endif
        const float inv = 1.0 / det;
        const vec3 Tv = O - vec3(GIBvhTri4[Row].m_V0[0][k], GIBvhTri4[Row].m_V0[1][k], GIBvhTri4[Row].m_V0[2][k]);
        const float u = dot(Tv, P) * inv;
        const vec3 Q = cross(Tv, E1);
        const float v = dot(D, Q) * inv;
        const float t = dot(E2, Q) * inv;
        if (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 1e-5 && t < Dist)
        {
            if (g_GIBvhSeeThrough && GISeeThrough(Inst, GIBvhTri4[Row].m_Tri[k])) continue;     // (asked of a triangle that is hit only: three reads less for each one near the ray)
#ifdef GI_BVH_ALPHA
            if (g_GIBvhInstMasked && !GIAlphaOpaque(Inst, GIBvhTri4[Row].m_Tri[k], u, v)) continue;     // (a masked triangle's transparent texel: no hit, the walk goes on)
#endif
            Best = k; Dist = t; U = u; V = v;
        }
    }
    return Best;
}

// One BVH from Root, the nearest first; a mesh's leaves are triangle rows, the TLAS's are instances (bTlas). The nearest hit before
// TMax: its instance (Inst), its triangle (Tri: the mesh's), U, V. A mesh is walked with the ray in its space (t is the same parameter)
struct gi_hit { float m_T, m_U, m_V; int m_Inst, m_Tri; };

#ifdef GI_BVH_ONE_LOOP
// GI_BVH_ONE_LOOP (the includer's choice): the TLAS's and the meshes' walks in one loop. Measured on Bistro (2026-11-04, the same nodes): rough reflections
// 21 to 12.5 ms, mirrors the same, but the GI's rays in 2 ms 10,700 to 3,300 (247 registers), so the GI keeps the nested walks
gi_hit GICast(vec3 O, vec3 D, float TMax)
{
    gi_hit H; H.m_T = TMax; H.m_U = 0.0; H.m_V = 0.0; H.m_Inst = -1; H.m_Tri = -1;
    const vec3  WInv  = GISafeInverse(D);
    const ivec3 WNear = ivec3(WInv.x < 0.0 ? 1 : 0, WInv.y < 0.0 ? 3 : 2, WInv.z < 0.0 ? 5 : 4);
    vec3  Ro = O, Rd = D, Inv = WInv;
    ivec3 Near = WNear;
    int   Code[gi_bvh_stack_v];
    int   n = 0, Base = -1, Inst = -1, Next = 0, End = 0;     // (Base: the stack's height under the mesh being walked, -1 in the TLAS; Next, End: a TLAS leaf's instances left)
    Code[n] = g_GIBvhTlasRoot; ++n;
    int Guard = 0;
    while (true)
    {
        if (++Guard > gi_bvh_max_visits_v) break;
        if (Base >= 0 && n == Base) { Base = -1; Ro = O; Rd = D; Inv = WInv; Near = WNear; }
        if (Base < 0 && Next < End)
        {
            const int p = GIBvhTlasLeaves[g_GIBvhPrimOffset + Next]; ++Next;
            const vec4 R0 = GIBvhInstances[p].m_W2L[0], R1 = GIBvhInstances[p].m_W2L[1], R2 = GIBvhInstances[p].m_W2L[2];
            Ro = vec3(dot(R0.xyz, O) + R0.w, dot(R1.xyz, O) + R1.w, dot(R2.xyz, O) + R2.w);
            Rd = vec3(dot(R0.xyz, D), dot(R1.xyz, D), dot(R2.xyz, D));
            Inv = GISafeInverse(Rd);
            Near = ivec3(Inv.x < 0.0 ? 1 : 0, Inv.y < 0.0 ? 3 : 2, Inv.z < 0.0 ? 5 : 4);
            Inst = GIBvhInstances[p].m_Info.y;
#ifdef GI_BVH_PIECES
            g_GIBvhPiece = GIBvhInstances[p].m_Info.z != 0;
#endif
#ifdef GI_BVH_ALPHA
            g_GIBvhInstMasked = GIInstMasked(Inst);
#endif
            Base = n;
            Code[n] = GIBvhInstances[p].m_Info.x; ++n;
        }
        if (n == 0) break;
        --n;
        const int c = Code[n];
        ++g_GIBvhVisits;
        if (Base < 0) ++g_GIBvhTlasVisits;
        if (c < 0)
        {
            if (Base < 0) { Next = GIBvhTlasLeaves[2 * (~c)]; End = Next + GIBvhTlasLeaves[2 * (~c) + 1]; continue; }
            ++g_GIBvhLeaves;
            float d, u, v;
            const int k = GIIntersectTri4(~c, Inst, Ro, Rd, H.m_T, d, u, v);
            if (k >= 0) { H.m_T = d; H.m_U = u; H.m_V = v; H.m_Inst = Inst; H.m_Tri = GIBvhTri4[~c].m_Tri[k]; if (g_GIBvhAnyHit) return H; }
            continue;
        }
        vec4 TNear;
        int Mask = GIBox4(c, Ro, Inv, Near, H.m_T, TNear);
        GIPushOrdered(c, Mask, Near, Code, n);
    }
    return H;
}
#else
void GIWalkMesh(int Root, vec3 O, vec3 D, int Inst, inout gi_hit H)
{
#ifdef GI_BVH_ALPHA
    g_GIBvhInstMasked = GIInstMasked(Inst);
#endif
    const vec3  Inv  = GISafeInverse(D);
    const ivec3 Near = ivec3(Inv.x < 0.0 ? 1 : 0, Inv.y < 0.0 ? 3 : 2, Inv.z < 0.0 ? 5 : 4);
    int   Code[gi_bvh_stack_v];
    int n = 0;
    Code[n] = Root; ++n;
    int Guard = 0;
    while (n > 0 && ++Guard <= gi_bvh_max_visits_v)
    {
        --n;
        const int c = Code[n];
        ++g_GIBvhVisits;
        if (c < 0)
        {
            ++g_GIBvhLeaves;
            float d, u, v;
            const int k = GIIntersectTri4(~c, Inst, O, D, H.m_T, d, u, v);
            if (k >= 0) { H.m_T = d; H.m_U = u; H.m_V = v; H.m_Inst = Inst; H.m_Tri = GIBvhTri4[~c].m_Tri[k]; if (g_GIBvhAnyHit) return; }
            continue;
        }
        vec4 TNear;
        int Mask = GIBox4(c, O, Inv, Near, H.m_T, TNear);
        GIPushOrdered(c, Mask, Near, Code, n);
    }
}

gi_hit GICast(vec3 O, vec3 D, float TMax)
{
    gi_hit H; H.m_T = TMax; H.m_U = 0.0; H.m_V = 0.0; H.m_Inst = -1; H.m_Tri = -1;
    const vec3  Inv  = GISafeInverse(D);
    const ivec3 Near = ivec3(Inv.x < 0.0 ? 1 : 0, Inv.y < 0.0 ? 3 : 2, Inv.z < 0.0 ? 5 : 4);
    int   Code[gi_bvh_stack_v];
    int n = 0;
    Code[n] = g_GIBvhTlasRoot; ++n;
    int Guard = 0;
    while (n > 0 && ++Guard <= gi_bvh_max_visits_v)
    {
        --n;
        const int c = Code[n];
        ++g_GIBvhVisits; ++g_GIBvhTlasVisits;
        if (c < 0)
        {
            const int First = GIBvhTlasLeaves[2 * (~c)], Count = GIBvhTlasLeaves[2 * (~c) + 1];
            for (int k = 0; k < min(Count, gi_bvh_max_visits_v); ++k)
            {
                const int p = GIBvhTlasLeaves[g_GIBvhPrimOffset + First + k];
                const vec4 R0 = GIBvhInstances[p].m_W2L[0], R1 = GIBvhInstances[p].m_W2L[1], R2 = GIBvhInstances[p].m_W2L[2];
                const vec3 MO = vec3(dot(R0.xyz, O) + R0.w, dot(R1.xyz, O) + R1.w, dot(R2.xyz, O) + R2.w);
                const vec3 MD = vec3(dot(R0.xyz, D), dot(R1.xyz, D), dot(R2.xyz, D));
#ifdef GI_BVH_PIECES
                g_GIBvhPiece = GIBvhInstances[p].m_Info.z != 0;
#endif
                GIWalkMesh(GIBvhInstances[p].m_Info.x, MO, MD, GIBvhInstances[p].m_Info.y, H);
                if (g_GIBvhAnyHit && H.m_Inst >= 0) return H;
            }
            continue;
        }
        vec4 TNear;
        int Mask = GIBox4(c, O, Inv, Near, H.m_T, TNear);
        GIPushOrdered(c, Mask, Near, Code, n);
    }
    return H;
}
#endif

#version 450
// The fog's own requests for the sun's pages (step 2b, air_step2b_design_2026-12-30.md; XLION_AIR_FROXEL_PAGES = its cap): after the surfaces'
// request pass (xlionrender_vsm_request_comp.glsl), into the same bits of this frame's ring slot. A thread a cell of the fog's grid that can be
// seen (the last frame's far of its column, xlionrender_air_far_comp.glsl): the page the fog's lighting will start at (three levels finer than
// the cell's footprint: xlionrender_air.glsl AirSun) under the 4 x 4 filter's taps and the normal offset's 2 more texels, the surfaces' rule.
// Its own cap: at most Cap pages a frame the surfaces did not ask for (counter 25 of the request's counters; 26: those the cap turned away)
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

const int kMaxLevels  = 12;
const int kPageTexels = 128;
const int kCounters   = 32;
const float kDepthRange = 4.0;
struct frame_t { mat4 C2W; vec4 Eye; vec4 LX, LY, LZ; vec4 P0; vec4 Levels[kMaxLevels]; };
layout(std430, set = 0, binding = 0) readonly buffer frame_b { frame_t F[]; };
layout(std430, set = 0, binding = 1) coherent buffer req_b  { uint Req[]; };
layout(std430, set = 0, binding = 2) readonly buffer cell_b { uint Cells[]; };
layout(set = 1, binding = 0) uniform sampler2D AirFar;
layout(push_constant) uniform push_t { uint m_Frame, m_BitUints, m_GX, m_GY, m_N, m_Cap, m_UseFar, m_TableBase; float m_Near, m_Far, m_CellAngle, m_Pad1; } Push;

uint Entry(in const int Level, in const ivec2 Page)      // (this frame's page table: the page is there already)
{
    const int W = int(F[Push.m_Frame].P0.z);
    const ivec2 T = ((Page % W) + W) % W;
    const uint i = uint((Level * W + T.y) * W + T.x);
    return (Cells[Push.m_TableBase + (i >> 1)] >> ((i & 1u) * 16u)) & 0xFFFFu;
}

bool InWindow(in const int Level, in const ivec2 Page)
{
    const ivec2 Rel = Page - ivec2(F[Push.m_Frame].Levels[Level].xy);
    const int W = int(F[Push.m_Frame].P0.z);
    return all(greaterThanEqual(Rel, ivec2(0))) && all(lessThan(Rel, ivec2(W)));
}

void Request(in const int Level, in const ivec2 Page, in const uint Z, in const uint InvZ)
{
    if (!InWindow(Level, Page)) return;
    const int W = int(F[Push.m_Frame].P0.z);
    const ivec2 T = ((Page % W) + W) % W;
    const uint i = uint((Level * W + T.y) * W + T.x), w = i >> 5, b = 1u << (i & 31u);
    if ((Req[w] & b) == 0u)
    {
        if (Entry(Level, Page) != 0u) atomicOr(Req[w], b);          // (a page there already: asked for freely, to keep it)
        else
        {   // a page not there: the first to set its bit counts it against the cap; past the cap the bit is taken back (26: pages turned away)
            if (Req[Push.m_BitUints + 25u] >= Push.m_Cap) return;
            if ((atomicOr(Req[w], b) & b) != 0u) return;              // (another cell asked first)
            if (atomicAdd(Req[Push.m_BitUints + 25u], 1u) >= Push.m_Cap) { atomicAnd(Req[w], ~b); atomicAdd(Req[Push.m_BitUints + 26u], 1u); return; }
        }
    }
    const uint d = Push.m_BitUints + kCounters + 2u * i;
    if (Req[d] < Z)          atomicMax(Req[d], Z);
    if (Req[d + 1u] < InvZ)  atomicMax(Req[d + 1u], InvZ);
}

float Slice(in const uint k) { return k == 0u ? 0.0 : Push.m_Near * pow(Push.m_Far / Push.m_Near, float(k) / float(Push.m_N)); }

void main()
{
    const uvec3 g = gl_GlobalInvocationID;
    if (g.x >= Push.m_GX || g.y >= Push.m_GY || g.z >= Push.m_N) return;
    const float t0 = Slice(g.z), t1 = Slice(g.z + 1u), t = 0.5 * (t0 + t1);
    if (Push.m_UseFar != 0u && t0 > texelFetch(AirFar, ivec2(g.xy), 0).r) return;          // (hidden behind what is solid)
    const vec4  Wd = F[Push.m_Frame].C2W * vec4((vec2(g.xy) + 0.5) / vec2(Push.m_GX, Push.m_GY) * 2.0 - 1.0, 0.5, 1.0);
    const vec3  P  = normalize(Wd.xyz / Wd.w) * t + F[Push.m_Frame].Eye.xyz;
    const vec3  L  = vec3(dot(P, F[Push.m_Frame].LX.xyz), dot(P, F[Push.m_Frame].LY.xyz), dot(P, F[Push.m_Frame].LZ.xyz));
    const float T0 = F[Push.m_Frame].P0.x;
    const int   n  = int(F[Push.m_Frame].P0.y);
    const float Foot = max(t * Push.m_CellAngle, 0.5 * (t1 - t0));
    for (int l = max(clamp(int(floor(log2(Foot / T0) + F[Push.m_Frame].P0.w)), 0, n - 1) - 3, 0); l < n; ++l)
    {
        const float Texel = T0 * float(1 << l);
        const ivec2 Lo = ivec2(floor(L.xy / Texel - 0.5)) - 1, Hi = Lo + 3;
        const ivec2 PLo = ivec2(floor(vec2(Lo - 2) / float(kPageTexels))), PHi = ivec2(floor(vec2(Hi + 2) / float(kPageTexels)));
        if (!InWindow(l, PLo) || !InWindow(l, PHi)) continue;                                // (past this level's window: a coarser one)
        const vec4  Lv = F[Push.m_Frame].Levels[l];
        const float Half = Lv.z * F[Push.m_Frame].P0.z * kDepthRange;
        const float z = clamp((L.z - (Lv.w - Half)) / (2.0 * Half), 0.0, 1.0);
        const uint  Z = floatBitsToUint(max(ceil(z * 256.0) / 256.0, 1e-7)), InvZ = floatBitsToUint(max(ceil((1.0 - z) * 256.0) / 256.0, 1e-7));
        for (int y = PLo.y; y <= PHi.y; ++y) for (int x = PLo.x; x <= PHi.x; ++x) Request(l, ivec2(x, y), Z, InvZ);
        break;
    }
}

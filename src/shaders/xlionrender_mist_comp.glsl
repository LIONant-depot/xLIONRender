#version 450
// The ground mist: a flat fluid seen from above, in a square around the camera,
// pushed by what moves. One shader, a mode a dispatch (instance::updateMist):
//   0 carry, push, refill: In0 the state of the step before -> the state not yet free of sources
//   1 its divergence:      In0 that state -> In1's layout (x the pressure, 0; y the divergence times the cell)
//   2 a round of pressure: In0 the pressure -> the pressure
//   3 project:             In0 mode 0's state, In1 the pressure -> this step's state
//   4 show:                In0 this step's state, In1 the one before, mixed by Alpha -> x the amount of mist the fog reads (xlionrender_air.glsl)
// A state's texel: xy the flow (world x and z, m/s), z the mist (1 at rest). The square moves by whole cells only: Shift, the cells it moved since the
// older state, so a cell's content is fetched, never blurred, by the camera's motion. Past the square: no flow, mist 1
layout(local_size_x = 8, local_size_y = 8) in;
struct push_line { vec4 Seg; vec4 Vel; };      // a step's first kTiles^2 entries: a tile of the square each (kTile cells a side), Seg.x its first line, Seg.y how many; then the lines: Seg: a capsule's ends from above (x0 z0 x1 z1); Vel: its speed (x, z), its radius, how much of it is in the mist (0..1)
layout(std430, set = 0, binding = 0) readonly buffer lines_b { push_line Lines[]; };
layout(set = 1, binding = 0) uniform sampler2D In0;
layout(set = 1, binding = 1) uniform sampler2D In1;
layout(set = 2, binding = 0, rgba16f) writeonly uniform image2D Out;
layout(push_constant) uniform push_t
{
    ivec2 Shift; vec2 Origin;                  // (Origin: the world x, z of the square's corner)
    int Mode, First, Count, N;
    float Dt, Cell, Refill, Drag;              // (Refill, Drag: the share given back to rest, and the share of the flow kept, this step)
    float Alpha, Uneven, Pad0, Pad1;
} Push;

const vec4 kRest = vec4(0.0, 0.0, 1.0, 0.0);
const int  kTiles = 16;                        // (instance::mist_tiles_v)

float Hash(in ivec2 p) { uint h = uint(p.x) * 374761393u + uint(p.y) * 668265263u; h = (h ^ (h >> 13)) * 1274126177u; return float((h ^ (h >> 16)) & 0xFFFFu) / 65535.0; }
float Noise(in vec2 p)
{
    const ivec2 i = ivec2(floor(p)); const vec2 f = p - floor(p), u = f * f * (3.0 - 2.0 * f);
    return mix(mix(Hash(i), Hash(i + ivec2(1, 0)), u.x), mix(Hash(i + ivec2(0, 1)), Hash(i + ivec2(1, 1)), u.x), u.y);
}
// What the mist returns to at a place: 1 on average, unevenly so its motion shows
float RestAt(in vec2 W) { return 1.0 + Push.Uneven * ((Noise(W * 0.55) * 2.0 + Noise(W * 1.7)) / 3.0 * 2.0 - 1.0); }

bool Inside(in ivec2 c) { return all(greaterThanEqual(c, ivec2(0))) && all(lessThan(c, ivec2(Push.N))); }
vec4 Old(in ivec2 c) { return Inside(c) ? texelFetch(In0, c, 0) : vec4(0.0, 0.0, RestAt(Push.Origin + (vec2(c - Push.Shift) + 0.5) * Push.Cell), 0.0); }
vec4 OldAt(in vec2 u)      // (u in cells of the older square, a cell's middle at + 0.5; by hand: past the edge is rest, not the edge's cell)
{
    const vec2 q = u - 0.5; const ivec2 i = ivec2(floor(q)); const vec2 f = q - floor(q);
    return mix(mix(Old(i), Old(i + ivec2(1, 0)), f.x), mix(Old(i + ivec2(0, 1)), Old(i + ivec2(1, 1)), f.x), f.y);
}

void main()
{
    const ivec2 c = ivec2(gl_GlobalInvocationID.xy);
    if (!Inside(c)) return;
    const int e = Push.N - 1;
    if (Push.Mode == 0)
    {
        const vec2 u = vec2(c) + 0.5, W = Push.Origin + u * Push.Cell;
        const vec2 v0 = Old(c + Push.Shift).xy;
        const vec2 v1 = OldAt(u + vec2(Push.Shift) - v0 * (0.5 * Push.Dt / Push.Cell)).xy;      // (the flow half a step back: a curl keeps its round)
        vec4 S = OldAt(u + vec2(Push.Shift) - v1 * (Push.Dt / Push.Cell));
        S.xy *= Push.Drag;
        S.z += (RestAt(W) - S.z) * Push.Refill;
        const ivec2 Tile = c / (Push.N / kTiles);
        const vec2  Of = Lines[Push.First + Tile.y * kTiles + Tile.x].Seg.xy;
        for (int k = 0; k < int(Of.y); ++k)
        {
            const push_line L = Lines[Push.First + int(Of.x) + k];
            const vec2  a = L.Seg.xy, ab = L.Seg.zw - a;
            const float t = clamp(dot(W - a, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0), d = distance(W, a + ab * t);
            const float w = L.Vel.w * (1.0 - smoothstep(0.5 * L.Vel.z, L.Vel.z + Push.Cell, d));
            if (w <= 0.0) continue;
            S.xy = mix(S.xy, L.Vel.xy, w);
            S.z *= 1.0 - w * min(length(L.Vel.xy), 1.0) * (1.0 - exp(-12.0 * Push.Dt));      // (thinned where a body passes; one that stands still opens nothing)
        }
        const float Rim = clamp(float(min(min(c.x, c.y), min(e - c.x, e - c.y))) * Push.Cell * 0.5, 0.0, 1.0);      // (the outer 2 m go over to rest)
        S = mix(kRest, S, Rim);
        // (16 bits hold steps of 0.001 near 1, the slow refill is smaller: rounded by chance, so it arrives on average instead of stopping short)
        S.z = max(S.z + (Hash(c * 7 + ivec2(floatBitsToInt(Push.Alpha) & 0x3FF, floatBitsToInt(Push.Alpha) >> 10 & 0x3FF)) - 0.5) * exp2(floor(log2(max(S.z, 1e-3))) - 10.0), 0.0);
        imageStore(Out, c, S);
        return;
    }
    if (Push.Mode == 4)
    {
        const float a = texelFetch(In0, c, 0).z;
        const ivec2 o = c + Push.Shift;
        const float b = Inside(o) ? texelFetch(In1, o, 0).z : 1.0;
        imageStore(Out, c, vec4(mix(b, a, Push.Alpha), 0.0, 0.0, 0.0));
        return;
    }
    const ivec2 l = ivec2(max(c.x - 1, 0), c.y), r = ivec2(min(c.x + 1, e), c.y), d = ivec2(c.x, max(c.y - 1, 0)), t = ivec2(c.x, min(c.y + 1, e));
    if (Push.Mode == 1)
    {
        imageStore(Out, c, vec4(0.0, 0.5 * (texelFetch(In0, r, 0).x - texelFetch(In0, l, 0).x + texelFetch(In0, t, 0).y - texelFetch(In0, d, 0).y), 0.0, 0.0));
        return;
    }
    if (Push.Mode == 2)
    {
        const float Div = texelFetch(In0, c, 0).y;
        imageStore(Out, c, vec4(0.25 * (texelFetch(In0, l, 0).x + texelFetch(In0, r, 0).x + texelFetch(In0, d, 0).x + texelFetch(In0, t, 0).x - Div), Div, 0.0, 0.0));
        return;
    }
    vec4 S = texelFetch(In0, c, 0);
    S.xy -= 0.5 * vec2(texelFetch(In1, r, 0).x - texelFetch(In1, l, 0).x, texelFetch(In1, t, 0).x - texelFetch(In1, d, 0).x);
    S.z = clamp(S.z * (1.0 - clamp(texelFetch(In1, c, 0).y * Push.Dt / Push.Cell, -0.5, 0.5)), 0.0, 2.5);      // (real mist heaps up before a leg and thins behind it)
    imageStore(Out, c, S);
}

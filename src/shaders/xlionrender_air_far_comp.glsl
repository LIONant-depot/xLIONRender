#version 450
// The fog's grid, step 2b (air_step2b_design_2026-12-30.md, "what lowers the lighting"): how far each column of the grid can be seen - the farthest
// solid distance along the rays of its pixels and of its 8 neighbours' (the read mixes 2 x 2 columns), the air's far end where a ray meets nothing.
// The lighting (xlionrender_air_frag.glsl froxel mode, read bit 2) leaves the cells past it empty: no visible pixel reads them
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 1, binding = 0) uniform sampler2D Depth;
layout(set = 2, binding = 0, r32f) writeonly uniform image2D Far;
layout(push_constant) uniform push_t { mat4 m_C2W; int m_GX, m_GY, m_W, m_H; float m_Far, m_Pad0, m_Pad1, m_Pad2; } Push;

void main()
{
    const ivec2 c = ivec2(gl_GlobalInvocationID.xy);
    if (c.x >= Push.m_GX || c.y >= Push.m_GY) return;
    const vec2  Px = vec2(Push.m_W, Push.m_H) / vec2(Push.m_GX, Push.m_GY);
    const ivec2 a = clamp(ivec2(floor(vec2(c - 1) * Px)), ivec2(0), ivec2(Push.m_W, Push.m_H) - 1);
    const ivec2 b = clamp(ivec2(ceil(vec2(c + 2) * Px)) - 1, ivec2(0), ivec2(Push.m_W, Push.m_H) - 1);
    float zMax = 0.0;
    for (int y = a.y; y <= b.y; ++y)
        for (int x = a.x; x <= b.x; ++x) zMax = max(zMax, texelFetch(Depth, ivec2(x, y), 0).r);
    float d = Push.m_Far;
    if (zMax < 1.0)
    {   // (the farthest depth of the block; its distance along the farthest corner's ray, the longest of the block's at that depth)
        d = 0.0;
        for (int q = 0; q < 4; ++q)
        {
            const vec2 p = vec2((q & 1) != 0 ? b.x + 1 : a.x, (q >> 1) != 0 ? b.y + 1 : a.y);
            const vec4 W = Push.m_C2W * vec4(p / vec2(Push.m_W, Push.m_H) * 2.0 - 1.0, zMax, 1.0);
            d = max(d, length(W.xyz / W.w));
        }
    }
    imageStore(Far, c, vec4(d));
}

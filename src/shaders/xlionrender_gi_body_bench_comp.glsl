#version 450
// XLION_GI_BODY_BENCH (measurement, plan A43 step 2): what the bodies' soft shadow costs - n strips at each point of a 960 x 540 floor, nothing drawn, nothing read by anyone else
layout(local_size_x = 8, local_size_y = 8) in;
#include "xlionrender_gi_body_shadow.glsl"
layout(std430, set = 0, binding = 0) readonly buffer caps_b { gi_capsule Caps[]; };      // 0-19 the figure's pieces, 20-39 whole bodies as one each
layout(std430, set = 0, binding = 1) writeonly buffer out_b { float Light[]; };
layout(std430, set = 0, binding = 2) writeonly buffer check_b { float Check[]; };        // every 8192nd point, for the CPU
layout(push_constant) uniform push_t { uint m_W, m_H, m_nStrips, m_CheckAt; } Push;      // m_nStrips 100: mixed by the 8 x 8 tile, 1 in 12 all 20, the others one
void main()
{
    const uvec2 p = gl_GlobalInvocationID.xy;
    if (p.x >= Push.m_W || p.y >= Push.m_H) return;
    const uint i = p.y * Push.m_W + p.x;
    const vec3 P = vec3((float(p.x) + 0.5) / float(Push.m_W) * 4.0 - 2.0, 0.0, (float(p.y) + 0.5) / float(Push.m_H) * 3.0 - 1.5);
    uint n = Push.m_nStrips;
    if (n == 100u) n = (gl_WorkGroupID.x * 7u + gl_WorkGroupID.y * 5u) % 12u == 0u ? 20u : 1u;
    const uint First = n == 20u ? 0u : 20u;
    float T = 1.0;
    for (uint k = 0u; k < n; ++k) T *= 1.0 - GIBodyStrip(P, vec3(0.0, 1.0, 0.0), Caps[First + k]);
    Light[i] = T;
    if (i % 8192u == 17u) Check[Push.m_CheckAt + i / 8192u] = T;
}

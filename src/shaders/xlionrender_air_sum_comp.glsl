#version 450
// The fog's grid, step 2b part A (xLION_Docs areas/render_pipeline/plans/air_step2b_design_2026-12-30.md): the local field (Local: a cell a texel,
// the 64 slices as 8 x 8 tiles of GX x GY - xlionrender_air_frag.glsl's froxel mode: the light added a metre j in rgb, the extinction sigma_t in a)
// summed from the eye, a thread a column: Out's left half the local field again, its right half L and T from the eye to each cell's far boundary.
// The slices along the ray: boundary k at Near (Far / Near)^(k / N), the first from 0. In a cell of constant sigma_t over d: T = e^(-sigma_t d),
// L = j (1 - T) / sigma_t (j d when sigma_t is 0); the sums in 32 bits, stored in 16
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 1, binding = 0) uniform sampler2D Local;
layout(set = 2, binding = 0, rgba16f) writeonly uniform image2D Out;
layout(push_constant) uniform push_t { int m_GX, m_GY, m_N, m_Pad; float m_Near, m_Far, m_Pad1, m_Pad2; } Push;

float Boundary(in const int k) { return k <= 0 ? 0.0 : Push.m_Near * pow(Push.m_Far / Push.m_Near, float(k) / float(Push.m_N)); }

void main()
{
    const ivec2 c = ivec2(gl_GlobalInvocationID.xy);
    if (c.x >= Push.m_GX || c.y >= Push.m_GY) return;
    vec3 L = vec3(0.0); float T = 1.0;
    for (int k = 0; k < Push.m_N; ++k)
    {
        const ivec2 q = ivec2((k & 7) * Push.m_GX + c.x, (k >> 3) * Push.m_GY + c.y);
        const vec4  C = texelFetch(Local, q, 0);
        imageStore(Out, q, C);
        const float h = Boundary(k + 1) - Boundary(k), Te = exp(-C.a * h);
        L += T * (C.a > 1e-6 ? C.rgb * ((1.0 - Te) / C.a) : C.rgb * h);
        T *= Te;
        imageStore(Out, q + ivec2(8 * Push.m_GX, 0), vec4(L, T));
    }
}

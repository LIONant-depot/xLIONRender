#version 450
// Skin (xLION_Docs areas/lighting_shadows/plans/skin_plan_2026-12-29.md): light that goes in comes out a few millimetres away, red furthest. The skin's soft light is blurred on the screen by the
// curve measured for it (tools/skin_truth.py), its shine and its colour map are not. Which pixel is skin, how bright its colour map is and how much of its light is shine: the lit image's alpha
// (mb_standard_pbr.frag SkinAlpha). Only the difference the blur makes is added: where the light is even nothing changes, however well shine and soft light were told apart.
// Every other pixel is copied: Dst goes back into the lit image, alpha 1 where skin was.
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 1, binding = 0) uniform sampler2D HDR;
layout(set = 1, binding = 1) uniform sampler2D Depth;
layout(set = 2, binding = 0, rgba16f) writeonly uniform image2D Dst;
layout(push_constant) uniform push_t { mat4 m_C2W; vec4 m_Spread; ivec4 m_Size; } Push;      // Spread: red, green, blue in metres (the curve's d: its mean distance / 2.5); Size: w, h, mode (0: only the alpha put back)

const vec3 Lum = vec3(0.2126, 0.7152, 0.0722);
const int  N = 24;
const float Radius[N] = float[N](0.0423, 0.1305, 0.2241, 0.3237, 0.4299, 0.5437, 0.6659, 0.7976, 0.9403, 1.0955, 1.2651, 1.4517, 1.6581, 1.8883, 2.1472, 2.4412, 2.7792, 3.1739, 3.6437, 4.2184, 4.9495, 5.9412, 7.4616, 10.7513);      // (for d = 1: each stands for the same share of red's light)

vec3 Place(in const ivec2 p, in const float z) { const vec4 W = Push.m_C2W * vec4((vec2(p) + 0.5) / vec2(Push.m_Size.xy) * 2.0 - 1.0, z, 1.0); return W.xyz / W.w; }
vec3 Curve(in const float r) { return (exp(-r / Push.m_Spread.rgb) + exp(-r / (3.0 * Push.m_Spread.rgb))) / Push.m_Spread.rgb; }      // (x r: what is left out cancels below)
// The light that fell on a skin pixel and went in: its soft light by the colour map's brightness (Y)
vec3 Entered(in const vec4 C, out float Y)
{
    const uint  q = (packHalf2x16(vec2(C.a, 0.0)) & 0x7FFFu) - 0x400u;
    const float a = float(q / 239u) / 127.0, Share = float(q % 239u) / 238.0;
    Y = max(a * a, 0.02);
    return max(C.rgb - Share * dot(C.rgb, Lum), 0.0) / Y;
}
void main()
{
    const ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p, Push.m_Size.xy))) return;
    vec4 C = texelFetch(HDR, p, 0);
    if (C.a < 0.0)
    {
        const float z = texelFetch(Depth, p, 0).r;
        const vec3  P = Place(p, z);
        const float PerMetre = 1.0 / max(length(Place(p + ivec2(1, 0), z) - P), 1e-7), Px = Push.m_Spread.r * PerMetre;      // (pixels a metre here; red's d in pixels)
        if (Push.m_Size.z != 0 && Px > 0.1)
        {
            float Y, Yq;
            const vec3  Own  = Entered(C, Y);
            const float Turn = 6.2831853 * fract(52.9829189 * fract(dot(vec2(p), vec2(0.06711056, 0.00583715))));
            vec3 Sum = vec3(0.0), W = vec3(0.0);
            for (int i = 0; i < N; ++i)
            {
                const float r = Radius[i] * Push.m_Spread.r, f = Turn + 2.3999632 * float(i);
                const ivec2 q = p + ivec2(round(vec2(cos(f), sin(f)) * r * PerMetre));
                if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, Push.m_Size.xy))) continue;
                const vec4 Cq = texelFetch(HDR, q, 0);
                if (Cq.a >= 0.0) continue;      // (not skin)
                const float D = max(distance(Place(q, texelFetch(Depth, q, 0).r), P), r);      // (the real distance: over a gap in depth it is long)
                const vec3  w = Curve(D) * r / (D * Curve(r).r);
                Sum += w * Entered(Cq, Yq); W += w;
            }
            C.rgb = max(C.rgb + Y * (Sum / max(W, vec3(1e-6)) - Own) * vec3(greaterThan(W, vec3(1e-3))), 0.0);
        }
        C.a = 1.0;
    }
    imageStore(Dst, p, C);
}

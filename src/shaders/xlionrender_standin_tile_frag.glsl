#version 450
// xlionrender_standin_frag.glsl for the tile pass: its graph's pixels (the test of xlionrender_tile_pixel.glsl TilePixelSetup) in plain grey, while the
// graph's own pipeline is being made on a worker thread
layout(early_fragment_tests) in;
layout(binding = 2) uniform sampler2D TileNormal;
layout(binding = 3) uniform sampler2D TileId;
layout(std430, set = 1, binding = 9) readonly buffer MaterialParams { vec4 P[]; } g_Mat;
layout(push_constant) uniform tile_push { mat4 C2W; uint Graph; uint Pad0, Pad1, Pad2; } push;
layout(location = 0) out vec4 outColor;

layout(set = 2, binding = 1) uniform lighting_uniforms      // (the start of mb_standard_pbr.frag's)
{
    vec4 LightColor;
    vec4 AmbientLightColor;
    vec4 wSpaceLightPos;        // (w 0: xyz the direction towards the light)
} UBOLight;

void main()
{
    const ivec2 Px = ivec2(gl_FragCoord.xy);
    const vec4  Id = texelFetch(TileId, Px, 0);
    if (Id.w < 0.5) discard;
    const uint Base = uint(Id.w) - 1u;
    if (Base == 0u || floatBitsToUint(g_Mat.P[Base - 1u].x) != (push.Graph & 0xFFFFu)) discard;
    const vec2 o = texelFetch(TileNormal, Px, 0).xy;
    vec3 N = vec3(o, 1.0 - abs(o.x) - abs(o.y));
    if (N.z < 0.0) N.xy = (1.0 - abs(N.yx)) * vec2(N.x >= 0.0 ? 1.0 : -1.0, N.y >= 0.0 ? 1.0 : -1.0);
    N = normalize(N);
    const vec3 E = UBOLight.LightColor.rgb * max(dot(N, normalize(UBOLight.wSpaceLightPos.xyz)), 0.0) / 3.14159265 + UBOLight.AmbientLightColor.rgb + 0.25 * (0.6 + 0.4 * N.y);
    outColor = vec4(0.4 * E, 1.0);
}

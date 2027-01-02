#version 450
// The stand-in of a material whose pipeline is still being made on a worker thread (instance::ReadyOrStandIn): plain grey, lit by the sun and a soft
// light from above. Small on purpose: the driver builds it in a few milliseconds. Nothing is read but what every vertex path writes
#include "mb_varying_definition_full.glsl"

layout(location = 0) in VaryingFull In;
layout(location = 0) out vec4 outColor;

layout(set = 2, binding = 1) uniform lighting_uniforms      // (the start of mb_standard_pbr.frag's)
{
    vec4 LightColor;
    vec4 AmbientLightColor;
    vec4 wSpaceLightPos;        // (w 0: xyz the direction towards the light)
} UBOLight;

void main()
{
    const vec3 N = normalize(In.Normal);
    const vec3 E = UBOLight.LightColor.rgb * max(dot(N, normalize(UBOLight.wSpaceLightPos.xyz)), 0.0) / 3.14159265 + UBOLight.AmbientLightColor.rgb + 0.25 * (0.6 + 0.4 * N.y);
    outColor = vec4(0.4 * E, 1.0);
}

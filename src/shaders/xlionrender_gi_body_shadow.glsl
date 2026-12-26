// The share of a point's soft light that a body's capsules block (plan A43 step 2, characters_in_soft_light_design_2026-12-26.md): each capsule a flat strip that
// faces the point, cut at the point's horizon, its share the polygon's exact one (Lambert). They add up as if independent. C++ twin: features/gi/xlionrender_gi_body_bench.h
struct gi_capsule { vec4 A; vec4 B; };      // (A: an end, w the radius; B: the other)
float GIBodyEdge(in const vec3 p, in const vec3 q, in const vec3 N)      // (p, q: unit; the angle between them, times the cosine of their plane)
{
    const float x = clamp(dot(p, q), -1.0, 1.0);
    return dot(cross(p, q), N) * (x > 0.999 ? 1.0 + (1.0 - x) / 3.0 : acos(x) * inversesqrt(max(1.0 - x * x, 1e-7)));
}
float GIBodyStrip(in const vec3 P, in const vec3 N, in const gi_capsule C)
{
    const vec3  a = C.A.xyz - P, b = C.B.xyz - P;
    const float r = C.A.w;
    if (max(dot(a, N), dot(b, N)) <= -r) return 0.0;
    const vec3  ax = b - a;
    const float L2 = dot(ax, ax);
    const vec3  u = L2 > 1e-12 ? ax * inversesqrt(L2) : vec3(1.0, 0.0, 0.0);
    vec3 w = cross(u, a + b);
    const float w2 = dot(w, w);
    if (w2 < 1e-12) return 0.0;      // (the point on its axis)
    w *= r * inversesqrt(w2);
    const vec3 e = u * (r * 0.78539816);
    const vec3 V[4] = vec3[4](a - e - w, b + e - w, b + e + w, a - e + w);
    float S = 0.0;
    vec3  Out = vec3(0.0), In = vec3(0.0);
    bool  bCut = false;
    for (int i = 0; i < 4; ++i)
    {
        vec3 p = V[i], q = V[(i + 1) & 3];
        const float hp = dot(p, N), hq = dot(q, N);
        if (hp <= 0.0 && hq <= 0.0) continue;
        if (hq <= 0.0)      { q = normalize(p + (q - p) * (hp / (hp - hq))); p = normalize(p); Out = q; bCut = true; }
        else if (hp <= 0.0) { p = normalize(p + (q - p) * (hp / (hp - hq))); q = normalize(q); In = p; }
        else                { p = normalize(p); q = normalize(q); }
        S += GIBodyEdge(p, q, N);
    }
    if (bCut) S += GIBodyEdge(Out, In, N);      // (along the horizon)
    return min(abs(S) * 0.15915494, 1.0);
}

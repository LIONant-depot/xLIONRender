// The editors' ground grid as a surface's albedo (scene::material::m_bEditorGrid, xlionrender_forward_standard_frag.glsl): the pattern of
// xeditor_tools' grid (xeditor_tools_grid_frag.glsl: the lines of two scales blended by the distance, the X and Z axes with their arrows)
// in world XZ (metres) - lit by PBRLighting, so the ground receives the same sun shadow (virtual pages or clipmap), lights and GI as the
// geometry on it, instead of a shadow map of its own.
#ifndef XLIONRENDER_EDITOR_GRID_GLSL
#define XLIONRENDER_EDITOR_GRID_GLSL
const float kGridBias        = 1.0;
const float kGridMajorDiv    = 10.0;
const vec4  kGridBaseColor       = vec4(0.61, 0.63, 0.7, 1.0);
const vec4  kGridLineColor       = vec4(0.31, 0.33, 0.4, 1.0);
const float kGridLineWidth       = 1.00;
const float kGridMajorLineWidth  = 2.5;
const float kGridFadePower       = 0.7;
const float kGridArrowSpacing    = 10.0;
const float kGridArrowStemLength = 4.0;
const float kGridArrowHeadLength = 1.0;
const float kGridArrowStemWidth  = 0.5;
const float kGridArrowHeadWidth  = 1.5;
const vec4  kGridXAxisColor      = vec4(1.0, 0.0, 0.0, 1.0);
const vec4  kGridZAxisColor      = vec4(0.0, 0.0, 1.0, 1.0);
const float kGridTanHalfFov     = 0.4142;       // the grid's line scale follows the distance as xeditor_tools' does at its 45 degree field of view

float GridSdBox(in vec2 p, in vec2 a, in vec2 b, float th)
{
    const float l = length(b - a);
    const vec2  d = (b - a) / l;
    vec2 q = p - (a + b) * 0.5;
    q = mat2(d.x, -d.y, d.y, d.x) * q;
    q = abs(q) - vec2(l, th) * 0.5;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
}

float GridSdTriangle(in vec2 p, in vec2 q)
{
    p.x = abs(p.x);
    const vec2  a = p - q * clamp(dot(p, q) / dot(q, q), 0.0, 1.0);
    const vec2  b = p - q * vec2(clamp(p.x / q.x, 0.0, 1.0), 1.0);
    const float s = -sign(q.y);
    const vec2  d = min(vec2(dot(a, a), s * (p.x * q.y - p.y * q.x)), vec2(dot(b, b), s * (p.y - q.y)));
    return -sqrt(d.x) * sign(d.y);
}

float GridSdArrow(in vec2 p)
{
    const float d1 = GridSdBox(p, vec2(kGridArrowStemLength, 0.0), vec2(0.0, 0.0), kGridArrowStemWidth);
    const vec2  pr = mat2(0.0, 1.0, -1.0, 0.0) * p;
    const float d2 = GridSdTriangle(pr + vec2(0, kGridArrowHeadLength), vec2(kGridArrowHeadWidth / 2.0, kGridArrowHeadLength));
    return min(d1, d2);
}

// One level's lines (cells of size 1): their coverage of this pixel - the editor grid's LinesCoverage (xeditor_tools_grid_frag.glsl):
// a line thinner than a pixel is drawn a pixel wide at the opacity its width covers; where cells shrink toward a pixel, the mean coverage
float GridLinesCoverage(in const vec2 UV, in const vec2 Deriv, in const float WidthPx)
{
    const vec2 D      = max(Deriv, vec2(1e-6));
    const vec2 Want   = max(WidthPx, 0.0) * D;
    const vec2 Drawn  = clamp(Want, D, vec2(0.5));
    const vec2 Dist   = abs(fract(UV + 0.5) - 0.5);
    vec2 C = 1.0 - smoothstep(Drawn * 0.5 - D * 0.75, Drawn * 0.5 + D * 0.75, Dist);
    C *= clamp(Want / Drawn, 0.0, 1.0);
    C  = mix(C, min(Want, vec2(1.0)), clamp(D * 2.0 - 1.0, 0.0, 1.0));
    return C.x + C.y - C.x * C.y;
}

// UV: world XZ; ToFrag: the camera to the fragment (world)
vec3 GridAlbedo(in const vec2 UV, in const vec3 ToFrag)
{
    // The plain ground only (2026-11-23, Tomas: "make the grid standard across all editors"): the lines and the axes are xeditor_tools::grid's,
    // drawn over the lit image by the editor (they follow what is under them); what follows is kept for a ground with its own lines
    if (true) return kGridBaseColor.rgb * kGridBaseColor.rgb;
    const float Dist      = max(length(ToFrag), 1e-4);
    const float CosTheta  = pow(abs(ToFrag.y / Dist), kGridFadePower);
    const float LogLength = log(Dist * kGridTanHalfFov) / log(kGridMajorDiv) - kGridBias;
    const float LogA      = floor(LogLength);
    const float Blend     = fract(LogLength);
    const float ScaleA = pow(kGridMajorDiv, LogA), ScaleB = ScaleA * kGridMajorDiv, ScaleC = ScaleB * kGridMajorDiv;
    const float WA = kGridLineWidth * (1.0 - Blend), WB = mix(kGridMajorLineWidth, kGridLineWidth, Blend), WC = kGridMajorLineWidth * Blend;
    const vec2  dX = dFdx(UV), dY = dFdy(UV);
    const vec2  Len = vec2(length(vec2(dX.x, dY.x)), length(vec2(dX.y, dY.y)));
    // the editor grid's line coverage (xeditor_tools_grid_frag.glsl LinesCoverage): no dashes where lines go thinner than a pixel
    const float Grid = clamp(GridLinesCoverage(UV / ScaleA, Len / ScaleA, WA)
                           + max(GridLinesCoverage(UV / ScaleB, Len / ScaleB, WB), GridLinesCoverage(UV / ScaleC, Len / ScaleC, WC)), 0.0, 1.0);
    const float AxisZ = 1.0 - smoothstep((WB - 1.5) * Len.x, (WB + 1.5) * Len.x, abs(UV.x));        // the Z axis at x = 0
    const float AxisX = 1.0 - smoothstep((WB - 1.5) * Len.y, (WB + 1.5) * Len.y, abs(UV.y));        // the X axis at z = 0

    float ArrowX = 0.0, ArrowZ = 0.0;
    const float aa = 0.5 * (Len.x + Len.y);
    const float CellX = round(UV.x / kGridArrowSpacing), CellZ = round(UV.y / kGridArrowSpacing);
    if (CellX >= 0.0) ArrowX = max(ArrowX, smoothstep(-aa, aa, -GridSdArrow(mat2(-1.0, 0.0, 0.0, -1.0) * (UV - vec2(CellX * kGridArrowSpacing + kGridArrowStemLength, 0.0)))));
    if (CellX <= 0.0) ArrowX = max(ArrowX, smoothstep(-aa, aa, -GridSdBox(UV - vec2(CellX * kGridArrowSpacing, 0.0), vec2(0.0), vec2(-kGridArrowStemLength, 0.0), kGridArrowStemWidth)));
    if (CellZ >= 0.0) ArrowZ = max(ArrowZ, smoothstep(-aa, aa, -GridSdArrow(mat2(0.0, 1.0, -1.0, 0.0) * (UV - vec2(0.0, CellZ * kGridArrowSpacing + kGridArrowStemLength)))));
    if (CellZ <= 0.0) ArrowZ = max(ArrowZ, smoothstep(-aa, aa, -GridSdBox(mat2(0.0, 1.0, -1.0, 0.0) * (UV - vec2(0.0, CellZ * kGridArrowSpacing - kGridArrowStemLength)), vec2(0.0), vec2(-kGridArrowStemLength, 0.0), kGridArrowStemWidth)));

    vec4 C = mix(kGridBaseColor, kGridLineColor, Grid * CosTheta);
    C = mix(C, kGridXAxisColor, AxisX * CosTheta);
    C = mix(C, kGridZAxisColor, AxisZ * CosTheta);
    C = mix(C, kGridXAxisColor, ArrowX * CosTheta);
    C = mix(C, kGridZAxisColor, ArrowZ * CosTheta);
    return C.rgb * C.rgb;           // (the grid's own approximation of sRGB to linear)
}

// The level editor viewport's grid on a mesh (XLION_GRID_DEFAULT_MATERIAL=1): xeditor_tools_grid_frag.glsl's look in world space - its three
// cell levels chosen by the distance (powers of kGridMajorDiv, kGridBias), their widths blended (kGridLineWidth .. kGridMajorLineWidth),
// the distance-field lines of GridLinesCoverage (the editor's LinesCoverage: one pixel wide at least, anti-aliased by the screen
// derivatives), and its adaptive lines (grid::m_bAdaptiveLines, the viewport's default): the line is what it is drawn over (here the base
// colour, display space) + kGridLineContrast, wrapped, faded only at grazing view. No axes, no arrows, no halo (the adaptive lines have none)
const float kGridLineContrast = -0.15;     // (xeditor_tools::grid::m_LineContrast)
float GridPlaneLines(in const vec2 UV, in const float Dist)
{
    const float LogLength = log(Dist * kGridTanHalfFov) / log(kGridMajorDiv) - kGridBias;
    const float LogA = floor(LogLength), Blend = fract(LogLength);
    const float ScaleA = pow(kGridMajorDiv, LogA), ScaleB = ScaleA * kGridMajorDiv, ScaleC = ScaleB * kGridMajorDiv;
    const float WA = kGridLineWidth * (1.0 - Blend), WB = mix(kGridMajorLineWidth, kGridLineWidth, Blend), WC = kGridMajorLineWidth * Blend;
    const vec2  dX = dFdx(UV), dY = dFdy(UV);
    const vec2  Len = vec2(length(vec2(dX.x, dY.x)), length(vec2(dX.y, dY.y)));
    return clamp(GridLinesCoverage(UV / ScaleA, Len / ScaleA, WA)
               + max(GridLinesCoverage(UV / ScaleB, Len / ScaleB, WB), GridLinesCoverage(UV / ScaleC, Len / ScaleC, WC)), 0.0, 1.0);
}

// World: the point (metres), N: its normal, ToFrag: the camera to the point. The three axis projections (YZ, XZ, XY) blended by the normal,
// each faded as the editor fades its plane: by the view against that plane's normal
vec3 GridTriplanarAlbedo(in const vec3 World, in const vec3 N, in const vec3 ToFrag)
{
    const float Dist = max(length(ToFrag), 1e-4);
    vec3 W = pow(abs(N), vec3(4.0));
    W /= max(W.x + W.y + W.z, 1e-5);
    const vec3  Fade = smoothstep(vec3(0.03), vec3(0.15), abs(ToFrag) / Dist);
    // (all three every pixel: their derivatives in uniform control flow)
    const float Lx = GridPlaneLines(World.zy, Dist), Ly = GridPlaneLines(World.xz, Dist), Lz = GridPlaneLines(World.xy, Dist);
    const float Cov = W.x * Lx * Fade.x + W.y * Ly * Fade.y + W.z * Lz * Fade.z;
    const vec3  Line = fract(kGridBaseColor.rgb + kGridLineContrast);
    const vec3  C = mix(kGridBaseColor.rgb, Line, Cov);
    return C * C;                   // (the grid's own approximation of sRGB to linear)
}

#endif

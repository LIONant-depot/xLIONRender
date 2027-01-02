#ifndef XLIONRENDER_SCENE_H
#define XLIONRENDER_SCENE_H
#pragma once

// The snapshot a tool or the game hands to the renderer: plain data, no GPU objects, no ECS.
// Meshes are GPU resources owned by an xlionrender::instance and referenced here by id.

#include "dependencies/xmath/source/xmath.h"
#include <cstdint>
#include <memory>
#include <vector>
#include <optional>

namespace xgpu { struct texture; }

namespace xlionrender::gi { struct character_pieces; }

namespace xlionrender
{
    // Vertex layout of meshes created through instance::CreateMesh. Matches the mb_* varying interface
    // (position, UV, color, normal, tangent with the binormal sign in w).
    struct vertex
    {
        float           m_Pos[3];
        float           m_UV[2];
        std::uint32_t   m_Color;
        float           m_Normal[3];
        float           m_Tangent[4];
    };

    // Generation-checked ids: a destroyed slot can be reused without old ids reaching the new object
    struct mesh_id
    {
        std::uint32_t   m_Index         = ~0u;
        std::uint32_t   m_Generation    = 0;
        bool isValid() const noexcept { return m_Index != ~0u; }
    };

    // A compiled material (its HDR shader + textures), see instance::CreateMaterial
    struct material_id
    {
        std::uint32_t   m_Index         = ~0u;
        std::uint32_t   m_Generation    = 0;
        bool isValid() const noexcept { return m_Index != ~0u; }
        bool operator==(const material_id&) const noexcept = default;
    };

    // A compiled material's pipeline settings (instance::CreateMaterial): the material's render settings (xmaterial.plugin
    // xmaterial_render_settings.h, mapped by xmaterial_xlionrender.h). Each combination is its own pipeline.
    struct material_state
    {
        enum class blend : std::uint8_t
        { OFF               // opaque
        , MASKED            // opaque, the shader discards below its cutoff (its shadow too); solid for the GI
        , ALPHA             // translucent: src alpha, one minus src alpha; drawn after the opaque ones, back to front
        , ADD               // additive: one, one; drawn with the translucent ones
        };
        blend           m_Blend         = blend::OFF;
        bool            m_bDoubleSided  = false;        // no culling
        bool            m_bDepthWrite   = true;
        bool            m_bDepthTest    = true;
        bool            m_bCastShadows  = true;
        bool            m_bWireframe    = false;        // debug: the triangles' edges
        bool            m_bSkin         = false;        // its shader marks its pixels as skin in the lit image's alpha: the skin pass runs (xlionrender_skin_comp.glsl)
        std::int8_t     m_SortPriority  = 0;            // blended: lower priorities first, back to front within one

        constexpr bool isBlended( void ) const noexcept { return m_Blend == blend::ALPHA || m_Blend == blend::ADD; }
        constexpr bool operator==( const material_state& ) const noexcept = default;
    };

    // What a material is to visibility (documentation/lighting_strategy.md 6.2): one answer for the shadow casters, the GI's
    // see-through and the later ray masks, from the material's state. Emission is not here (a separate property, with the material
    // compiler's flag, not made yet)
    struct material_visibility
    {
        enum class opacity : std::uint8_t { SOLID /* opaque (OPAQUE is a wingdi.h macro) */, MASKED, BLENDED };
        opacity m_Opacity     = opacity::SOLID;
        bool    m_bCastsShadow = true;              // drawn in the shadow passes (a blended one as opaque, as today)
    };
    constexpr material_visibility MaterialVisibilityOf( const material_state& S ) noexcept
    {
        using o = material_visibility::opacity;
        const o Op = S.isBlended() ? o::BLENDED : S.m_Blend == material_state::blend::MASKED ? o::MASKED : o::SOLID;
        return { Op, S.m_bCastShadows };
    }

    // Standard metal/roughness material (glTF-style), scene-linear values
    struct material
    {
        xmath::fvec3    m_BaseColor     { 0.8f, 0.8f, 0.8f };
        float           m_Metallic      = 0.0f;
        float           m_Roughness     = 0.5f;
        float           m_AO            = 1.0f;
        float           m_F0            = 0.04f;        // dielectric reflectance
        xmath::fvec3    m_Emissive      { 0, 0, 0 };
        bool            m_bCastShadows  = true;
        bool            m_bEditorGrid   = false;        // the albedo: the editors' ground grid (shaders/xlionrender_editor_grid.glsl), lit as any surface
    };

    // A draw's entity parameters (plugins/xmaterial.plugin/documentation/material_contract.md section 4): the EntityParams entry of its
    // instance slot (std430, 64 B). A field replaces the material's value where its m_Mask bit is set and the material opts the
    // parameter into that field; mask 0 (the default): every material reads its own values
    struct entity_params
    {
        enum : std::uint32_t { TINT = 1u << 0, PARAM0 = 1u << 1, PARAM1 = 1u << 2 };
        std::uint32_t   m_Mask      = 0;
        std::uint32_t   m_SlotMask  = 0;                // reserved (per-slot targeting), 0 in v1
        std::uint32_t   m_Pad[2]    = {};
        xmath::fvec4    m_Tint      { 0, 0, 0, 0 };     // linear rgba
        xmath::fvec4    m_Param0    { 0, 0, 0, 0 };
        xmath::fvec4    m_Param1    { 0, 0, 0, 0 };
    };
    static_assert(sizeof(entity_params) == 64);

    struct draw
    {
        mesh_id                     m_Mesh;
        xmath::fmat4                m_L2W           = xmath::fmat4::fromIdentity();
        material                    m_Material;         // used where m_Materials has no valid entry for a material slot
        std::vector<material_id>    m_Materials;        // per material slot of the mesh (xgeom_static submesh m_iMaterial)
        std::uint64_t               m_UserID        = 0;    // e.g. the entity; what editor pick/ID passes write
        // Low 32 bits: the caller's instance id - its data stays in the renderer's instance buffer across frames and is
        // written only when it changes (0: none, written every frame). The caller owns the ids (unique among its draws).
        // High 32 bits: flags. Bits 32-33: its gi_role (draw_gi_role_shift_v).
        std::uint64_t               m_Instance      = 0;
        entity_params               m_EntityParams;     // read by the materials through its instance slot
        // Its world bounds when its geometry's box is not them (a skinned mesh's pose: the box of its bones this frame - its casters' pages,
        // the shadows' overlaps). Empty (the default, min > max): its mesh's box times m_L2W
        xmath::fbbox                m_Bounds        { xmath::fvec3(1e30f), xmath::fvec3(-1e30f) };
        // A character in the soft light's rays (XLION_GI_CHARACTERS): its pieces by bone, and each one's matrix this frame, mesh space at rest -> world. None: not in them
        std::shared_ptr<const gi::character_pieces> m_pGIPieces;
        std::vector<xmath::fmat4>   m_GIPieceL2W;
    };

    // What an instance does in the GI's transport (documentation/gi_dynamic_master_plan.md, Phase 5), overriding its geometry's GI mode:
    // RECEIVER is lit by the GI but neither occludes its rays nor bounces or emits into it (a prop, a character); FULL does all of it
    enum class gi_role : std::uint8_t { ASSET = 0, RECEIVER = 1, FULL = 2 };
    constexpr int draw_gi_role_shift_v = 32;

    // The directional light (the sun): shades everything, shadowed by the shadow clipmap
    struct sun_light
    {
        xmath::fvec3    m_Direction     { -0.5f, -1.0f, -0.3f };    // the direction the light travels
        float           m_Temperature   = 0;                        // Kelvin tint, 0 = none
        xmath::fvec3    m_Color         { 1, 1, 1 };
        float           m_Intensity     = 4.0f;                     // ponytail: unitless until the physical-unit contract (research doc §6) is approved
        bool            m_bCastShadows  = true;
        float           m_ShadowTileSize = 1.0f;                    // world size of a clipmap level-0 tile (512 texels); the levels double it
        bool            m_bGI           = true;                     // in the GI's lights (off: direct light only)
        float           m_SourceAngle   = 0.5357f;                  // the sun's disc, degrees across (Unreal's default): contact-hardening shadows,
                                                                    // sharp at the contact and wider with the distance to the caster; 0: hard
        float           m_ShadowLevelBlend = 0.1f;                  // the share of a shadow level that cross-fades into the next, smoothly (the components' default 0.5: Unreal's long blends, Tomas)
        int             m_ShadowDiscTaps = 2;                       // the soft edge's samples a pixel (the sun's disc, m_SourceAngle > 0): fewer, cheaper, coarser (2026-11-07: 2 graded as 4 against the path tracer, 25.34 % off against 25.60, noise the same, -0.5 ms on Bistro Game)
        float           m_ShadowDetailDistance = 1.0f;             // how far each shadow level keeps its detail: each switches this many times farther (1: texels half the pixel; the components' default 10, Tomas)
    };

    // A point or spot light (up to max_local_lights_v per scene, the nearest first is up to the caller); shadows from atlas tiles:
    // 6 for a point light (a cube), 1 for a spot
    struct local_light
    {
        enum class type : std::uint8_t { POINT, SPOT };

        type            m_Type          = type::POINT;
        xmath::fvec3    m_Position      { 0, 0, 0 };
        xmath::fvec3    m_Direction     { 0, -1, 0 };               // SPOT: where it points
        float           m_Radius        = 5.0f;                     // falloff radius (zero light at and beyond it)
        float           m_InnerAngle    = 0.4f;                     // SPOT: radians from the axis: full light inside, fading to the outer
        float           m_OuterAngle    = 0.6f;                     // SPOT: radians (shadowed up to 1.45: shadows::max_spot_angle_v)
        xmath::fvec3    m_Color         { 1, 1, 1 };
        float           m_Intensity     = 4.0f;
        bool            m_bCastShadows  = true;
        bool            m_bGI           = true;                     // in the GI's lights (off: direct light only)
        float           m_SourceRadius  = 0.0f;                     // the emitter's radius (world units): contact-hardening shadows, sharp at the
                                                                    // contact and wider with the distance to the caster; 0: hard
        std::uint64_t   m_Handle        = 0;                        // the light's identity from frame to frame (its entity; lighting_strategy.md
                                                                    // sec. 6.1): what follows it when it moves; 0: none (its index in the list)
    };
    constexpr int max_local_lights_v = 32;

    // The sky: a procedural gradient that lights the scene through the environment probe (image-based: diffuse + specular).
    // m_Intensity 0: off - the flat m_Ambient lights instead. The sun is the direct light (it is not in the probe: no double count).
    struct sky
    {
        xmath::fvec3    m_Zenith        { 0.20f, 0.40f, 0.85f };
        xmath::fvec3    m_Horizon       { 0.70f, 0.78f, 0.90f };
        xmath::fvec3    m_Ground        { 0.22f, 0.20f, 0.18f };
        float           m_Intensity     = 0.0f;
        bool            m_bVisible      = false;        // the cubemap is also drawn as the background: seen from inside an infinitely far sphere, behind everything (m_Intensity times its colors)
        const xgpu::texture* m_pCubemap = nullptr;      // a cubemap texture lights instead of the gradient (its colors times m_Intensity; HDR or not)
        const xgpu::texture* m_pBackground = nullptr;   // the background's own cubemap (a SkyDome's; null: m_pCubemap) and its intensity (< 0: m_Intensity)
        float           m_BackgroundIntensity = -1.0f;
    };

    // A reflection probe: the renderer captures the scene around m_Position (6 faces, prefiltered like the sky) and surfaces in its
    // box reflect it, box-projected (parallax); the box's faces fade it over m_Blend. Re-captured when a caster in its box changes,
    // a local light reaching its box changes, or the sun / sky / ambient change.
    struct reflection_probe
    {
        xmath::fvec3    m_Position  { 0, 0, 0 };
        xmath::fvec3    m_BoxMin    { -5, -5, -5 };         // world: influence and parallax box
        xmath::fvec3    m_BoxMax    {  5,  5,  5 };
        float           m_Blend     = 0.1f;
    };

    // Diffuse GI (features/gi/xlionrender_surfel_gi.h): draws of meshes given surfels (instance::SetMeshGI) with a persistent
    // m_Instance id; solved on the CPU (m_RayBudget rays per render, the changed first), read per vertex (surfel weights)
    // The GI's debug views (shaders/xlionrender_surfel_gi.glsl): every pixel the color of the surfel that dominates its read (black: none
    // reaches it - a gap in the placement), or the GI light alone (no textures, no direct light)
    enum class gi_debug : std::uint8_t { NONE = 0, SURFELS = 1, LIGHT = 2, SURFACE_COLOR = 4, COVERAGE = 5 };      // the shaders' codes (3: the GI's material capture; xlionrender_surfel_gi.glsl GIDebugCode)

    struct gi_settings
    {
        bool            m_bEnable       = false;
        int             m_RayBudget     = 16384;
        bool            m_bPerPixel     = true;     // near (the fine surfels) the pixels read the surfels themselves (the mesh's read grid), far the vertices
        gi_debug        m_Debug         = gi_debug::NONE;
        int             m_RaysPerSurfel = 8;        // rays a surfel casts per update (stratified over its hemisphere): more is less noise, fewer surfels per frame
        int             m_FilterPasses  = 4;        // the shown GI light's spatial filter: each pass blends every surfel with its neighbors (0: none)
        bool            m_bMoments      = true;     // the reads' depth-moment test (a surfel hidden from the point is faded); off: only the plane test
        float           m_TraceAllowanceMs = 1.0f;  // the GI trace's main-thread time per frame (documentation/gi_dynamic_master_plan.md, Phase 1); 0: no limit
        bool            m_bPathTraced   = false;    // debugging: the indirect light of what the gather reads from a brute path tracer (features/gi: RefStep), converging while the view and the lights hold still - the ground truth to judge the GI against; far too slow for a game
        bool            m_bGPUTrace     = true;     // the GI's rays on the GPU (Part II, G3: gi::gpu_trace); off, or no compute: on the CPU within m_TraceAllowanceMs
        bool            m_bEmitterSampling = true;  // the emitters' light by light sampling in each pass (G5), not the links the CPU builds (a minute for Police)
        bool            m_bHalfRes      = true;     // the opaque pixels' GI read at half resolution, upsampled by depth and normal (the main view; not the debug views)
        bool            m_bTemporal     = true;     // that read: some of its pixels a frame, the rest reprojected from the last (XLION_GI_TEMPORAL=0: off)
        std::uint8_t    m_TemporalRate  = 1;        // its fresh tiles: 1 in 1, 2 or 4 a frame (XLION_GI_TEMPORAL=1/2/4). 1: at 4 a fresh tile differs from its carried neighbours while the voxels change: a grid of squares on the moto (Tomas 2026-11-04); on Bistro 1 costs 0.08 ms
        bool            m_bAO           = true;     // short-range ambient occlusion on that read's irradiance (xlionrender_ao_comp.glsl; XLION_AO=0/1 overrides)
        float           m_AORadius      = 0.5f;     // its range (world units): the occlusion below the GI's own resolution
        float           m_AOThickness   = 0.15f;    // a depth sample's assumed thickness (world units): thin geometry does not hide what is behind it
        bool            m_bProbes       = true;     // the probe grid: the GI of what has no surfels of its own (skinned meshes), around the eye
        float           m_ProbeSpacing  = 1.0f;     // its probes' spacing (32 x 16 x 32 of them)
        float           m_GPUBudgetMs   = 2.0f;     // the GPU time a frame's GI slice may take (its rays: the measured rays per ms times this); 0: no limit, every batch (m_RayBudget) in one slice
        float           m_PixelsPerSurfel = 0;      // the screen area (pixels) an instance needs per fine surfel: below it the GI holds its parent surfels, whatever its shape
                                                    // (0: never - the fine surfels at every distance. A whole instance switching put a tree's leaves on their parents,
                                                    // several leaves' mean, a few metres away at 256 and still too early at 16, Tomas; the read's cost is per pixel)
        float           m_Saturation    = 1;        // the shown GI light's saturation (1: as solved; luminance kept): the filter and the coarse surfels average its colors toward grey
        float           m_EmissiveScale = 100;      // self-illuminated materials are lights with no light entity, their emission a texture color (0..1): the GI takes it this many times brighter (their look on screen stays)
        bool            m_bShowBlend    = false;    // the shown GI light moves toward the new one over time (two speeds, frame-rate independent: Tomas, "never a jump"); off: as solved - the tests' steady states (the editors and the game turn it on)
        bool            m_bEmitterLights = false;   // the GI's emitters as lighting's lights (instance::m_bEmitterLights): their direct light shaded by lighting, the GI keeps their bounces
    };

    // The frame's bloom and auto exposure (xlionrender_post_comp.glsl), off by default
    struct post_settings
    {
        float   m_Bloom         = 0.0f;     // how much of what is too bright is added, blurred (0: off)
        float   m_BloomThreshold = 0.99f;   // exposed light where it starts (1: white, 0.18: middle grey)
        float   m_BloomKnee     = 0.5f;     // how softly it starts
        float   m_BloomSpread   = 0.7f;     // 0 tight around the light .. 1 wide (the weight of each wider level)
        bool    m_bAutoExposure = false;
        bool    m_bTAA          = false;    // temporal antialiasing (the view jitters a sub-pixel a frame)
        float   m_TAABlend      = 0.1f;     // this frame's share over the history
        float   m_ExposureKey   = 0.115f;   // what the metered light is brought to (Wicked: 0.115)
        float   m_ExposureRate  = 1.5f;     // how fast the eye adapts (1 / seconds)
        float   m_ExposureMin   = 0.03f;
        float   m_ExposureMax   = 30.0f;
    };

    // The air (the Fog, FogVolume and Smoke components; instance::fillAir): world space. On when any of them is in the level
    struct mist_body { std::uint64_t m_Key = 0; xmath::fvec3 m_A{ 0, 0, 0 }, m_B{ 0, 0, 0 }; float m_Radius = 0; };      // (a capsule that can push the mist: a bone; its key the same every frame)
    struct air_settings
    {
        constexpr static int max_boxes_v = 4;
        bool            m_bOn           = false;
        float           m_FogDensity    = 0, m_FogHeight = 2.5f, m_FogWhite = 0.9f, m_FogGlow = 0, m_FogSky = 0, m_FogFloor = 0, m_Far = 100;
        bool            m_bSurfaces     = true;
        int             m_nBoxes        = 0;
        xmath::fvec3    m_BoxLo[max_boxes_v]{}, m_BoxHi[max_boxes_v]{};
        float           m_BoxDensity[max_boxes_v]{};
        bool            m_bBall         = false;
        xmath::fvec3    m_BallAt        { 0, 0, 0 };
        float           m_BallRadius = 0, m_BallDensity = 0, m_BallEdge = 0.15f, m_BallWhite = 0.8f, m_GlowRadius = 0;
        xmath::fvec3    m_Glow          { 0, 0, 0 };        // light added a metre in the core
        bool            m_bMist         = false;            // the GroundMist (instance::updateMist): a flat fluid around the camera, the fog's extinction raised by it
        float           m_MistDensity = 0, m_MistHeight = 0.4f, m_MistGround = 0, m_MistClose = 8, m_MistUneven = 0.5f;
        int             m_nMists = 0;
        int             m_nFogs = 0, m_nBoxesSeen = 0, m_nBalls = 0;      // (how many components were met: a second Fog or Smoke, a fifth box, is reported)
    };

    struct scene
    {
        std::vector<draw>           m_Draws;
        std::vector<mist_body>      m_MistBodies;           // what moves near the ground this frame (only while the level has a GroundMist)
        air_settings                m_Air;
        sun_light                   m_Sun;
        std::vector<local_light>    m_LocalLights;
        xmath::fvec3                m_Ambient   { 0, 0, 0 };
        sky                         m_Sky;
        std::uint64_t               m_SelectedUser = ~0ull;     // the draw (its m_UserID) the editor has selected: outlined with the editor's outline shader (xlionrender_outline_obb_*)
        gi_settings                 m_GI;
        post_settings               m_Post;
        std::vector<reflection_probe> m_Probes;           // any number: the nearest 32 (instance::probe_slots_v) are resident
        bool                        m_bDebugReflectionMirror = false;   // debug: with m_bDebugReflection, every material a perfect flat mirror (Unreal's Reflections view)
        bool                        m_bDebugReflectionPathTraced = false;   // debug: with m_bDebugReflectionMirror, the mirror view's ground truth from the path tracer instead (converges while still, slow)
        bool                        m_bDebugReflection = false;  // debug: every lit pixel shows only its environment / probe / reflection specular (R^ of documentation/reflections_strategy.md sec. 5)
        // Reflections (documentation/reflections_strategy.md, milestone B): the main view traces a ray a thin G-buffer texel through the GI's
        // BVH, lights its hit with the GI's model, and the opaque materials take it as their environment specular. Receivers rougher than
        // this keep the probes (B: the sharp ones; from half of it they fade to the probes). 0: off. Needs the GI (its BVH and data)
        float                       m_ReflectionMaxRoughness = 0.0f;
        xmath::fvec4                m_ReflectionPlane { 0, 0, 0, 0 };   // a planar receiver's plane (n, d: n.x + d = 0, n toward the viewer's side): the planar view; 0: none;
                                                                        // d NaN: the floor under the eye (the GI's geometry straight down, a surface facing n)
        // A new ray a texel every frame (for a consumer that accumulates them: D's reconstruction, a test's mean); off, each texel keeps
        // its one ray - with nothing accumulating them, a new ray every frame only made the glossy receivers (and a mirror's edges,
        // through VNDF's 0.045 floor) flicker
        bool                        m_bReflectionJitter = false;
        // The reflections' reconstruction (milestone D: temporal by the reflection's virtual motion, then spatial by the lobe; it accumulates,
        // so the rays change every frame while it runs). Off: the one ray a texel as traced
        bool                        m_bReflectionReconstruct = true;
        // The screen trace (SSR: shaders/xlionrender_refl_ssr_comp.glsl) over the probes, every roughness: what is on screen reflected where
        // it is (a character in a mirror the probes' boxes flatten onto their walls); where the BVH trace above runs, its records stay
        // OPEN CHOICE, kept visible on purpose (Tomas, 2026-11-04, decided later): the rays along the mirror direction, not over the rough lobe.
        // For: Bistro, rays to roughness 0.3, about 1.2 ms off the frame (tomas 10.48 to 9.25), steady, no noise. Against: no blur yet, so
        // surfaces near 0.3 reflect too sharply, and it shows straight bright stripes on floors and walls (not understood yet, reflections_ssr_plan_2026-11.md)
        bool                        m_bReflectionFixedRays = false;
        bool                        m_bReflectionScreen = false;
        // The receivers up to this roughness see the hits' own material - each hit shaded by its material's capture variant (textures,
        // per-entity parameters); rougher ones its per-triangle capture, blended over the last quarter. 0: none
        float                       m_ReflectionTextureMaxRoughness = 0.3f;
        // ... and whose reflection shows: their visible reflectance (F0 through the split sum's directional albedo) times their sharpness at
        // least this (a white dielectric reflects 4%: its hits keep the capture's; metals and mirrors get their hits' textures)
        float                       m_ReflectionTextureMinReflectance = 0.6f;
    };
}

#endif

#ifndef XLIONRENDER_INSTANCE_H
#define XLIONRENDER_INSTANCE_H
#pragma once

// One renderer. A process may hold several (each editor its own, the level DLL its own); nothing is global.
// Owns the GPU side: pipelines, meshes, per-frame uniforms and GPU timings. Draws a scene (snapshot) into a
// render_view as seen from an xgpu::tools::view camera.

#include "xlionrender_env.h"
#include "scene/xlionrender_scene.h"
#include "view/xlionrender_render_view.h"
#include "meshes/xlionrender_cluster_geom.h"
#include "features/shadows/xlionrender_shadow_clipmap.h"
#include "features/shadows/xlionrender_shadow_local.h"
#include "features/instances/xlionrender_instance_slots.h"
#include "features/lights/xlionrender_light_cells.h"
#include "features/culling/xlionrender_frustum.h"
#include "features/gi/xlionrender_surfel_gi_gpu.h"
#include "features/gi/xlionrender_surfel_gi_chunks.h"
#include "features/gi/xlionrender_gi_characters.h"
#include "features/gi/xlionrender_gi_body_bench.h"
#include "plans/forward/xlionrender_plan_forward.h"     // (details::push_static_geom, draw_indexed_indirect: the half-resolution GI pass's lists)
#include "features/cull/xlionrender_gpu_cull.h"
#include "features/shadows/xlionrender_shadow_pairs.h"
#include "features/shadows/xlionrender_shadow_local_pages.h"
#include "xlionrender_view.h"
#include <chrono>
#include <memory>
#include "dependencies/xGPU/source/Tools/xgpu_view.h"
#include "dependencies/xGPU/source/Details/OffsetAllocator/offsetAllocator_inline.hpp"
#include <span>
#include <vector>
#include <functional>
#include <unordered_map>
#include <map>
#include <tuple>
#include <deque>

namespace xlionrender
{
    namespace details { struct ubo_lighting; }     // plans/forward/xlionrender_plan_forward.h

    // The GPU layout of a mesh's surfels (xlionrender_instance.cpp): pure, so a worker can pack it (Phase 7)
    std::vector<std::uint32_t> PackMeshGI( const gi::surfel_mesh& Surfels, std::span<const std::uint32_t> ClusterFirstTri, std::span<const xmath::fvec3> TriColors ) noexcept;

    class instance
    {
    public:

        // GPU time of the last finished frame, in milliseconds (measured with xgpu::timestamps, never stalls)
        struct gpu_times
        {
            double  m_ShadowMs      = 0;        // the instance copy + every shadow pass
            double  m_SceneMs       = 0;
            double  m_ToneMapMs     = 0;
        };

        // The last Render's CPU time per stage (recording, not GPU execution)
        struct cpu_times
        {
            double  m_InstancesMs   = 0;        // instance slots + the ring
            double  m_ShadowsMs     = 0;        // caster diff, clipmap / local updates, recording the shadow passes
            double  m_LightCellsMs  = 0;        // the world-cell build (CELLS / SAMPLED)
            double  m_RenderMs      = 0;        // the whole Render call
        };

                                instance        ( void )                                                        noexcept = default;
                               ~instance        ( void )                                                        noexcept;
                                instance        ( const instance& )                                             = delete;
        instance&               operator=       ( const instance& )                                             = delete;

        // Per platform / per use sizes: the shadows' (features/shadows/xlionrender_shadow_local.h), the reflection probes
        struct setup
        {
            shadows::setup  m_Shadows;
            bool            m_bProbes = true;       // the reflection probes' atlas (24 MiB); false: a 1x1 stand-in, no probe resident
            bool            m_bSunMask = true;      // the sun's shadow mask's target (XLION_SUN_MASK; 32 MiB at its largest view) - not for a preview
            // An editor preview or thumbnail renderer: a sun pool of 256 slots (the net 64 of them, 128 with the previous epoch's), a local part
            // of 32 slots, no probes - 12 MiB of shadow atlas instead of 160, no probe atlas (a renderer per preview panel and thumbnail runtime)
            static setup Preview( void ) noexcept
            {
                setup S;
                if( xlionrender::Env("XLION_PREVIEW_FULL_POOLS") ) return S;      // (A/B: the previews with the renderer's sizes)
                S.m_Shadows.m_SunPoolWidth   = S.m_Shadows.m_SunPoolHeight = 2048;
                S.m_Shadows.m_SunPinnedRadius = 4;
                S.m_Shadows.m_LocalAtlasSize = 1024;
                S.m_Shadows.m_LocalAtlasHeight = 512;
                S.m_bProbes = false;
                S.m_bSunMask = xlionrender::Env("XLION_SUN_MASK_PREVIEW") != nullptr;     // (measurement: the scorecard's sequence is a preview)
                return S;
            }
        };
        [[nodiscard]] xgpu::device::error* Init         ( xgpu::device& Device, const setup& Setup ) noexcept;
        [[nodiscard]] xgpu::device::error* Init         ( xgpu::device& Device ) noexcept { return Init( Device, setup{} ); }     // (clang: no default argument of a nested class with member initializers)

        [[nodiscard]] xgpu::device::error* CreateMesh   ( mesh_id& Id, std::span<const vertex> Vertices, std::span<const std::uint32_t> Indices ) noexcept;
        // An xgeom_static/xgeom_skin mesh (MakeClusterGeom / MakeSkinGeom). References Geom's GPU buffers (not owned, not
        // copied): they must outlive the mesh id
        [[nodiscard]] xgpu::device::error* CreateClusterGeom( mesh_id& Id, cluster_geom Geom )                  noexcept;
                      void                 DestroyMesh  ( mesh_id Id )                                          noexcept;
        // Surfel GI for a cluster mesh (CreateClusterGeom, rigid): its baked surfels (gi::surfel_mesh::Bake) in the mesh's vertex
        // order - the resource pipeline's product (the xgeom GI options); kept by the renderer. scene::m_GI turns GI on.
        [[nodiscard]] xgpu::device::error* SetBakedSdf  ( const gi::sdf_bake::level& Level ) noexcept;      // ponytail: one level, the world's (XLION_SDF 11, 12): rays aren't moved into an instance's space
        [[nodiscard]] xgpu::device::error* SetMeshGI    ( mesh_id Id, gi::surfel_mesh&& Surfels, std::vector<std::uint32_t>&& Packed = {} ) noexcept;     // Packed: PackMeshGI's data made on a worker (empty: packed here)
        // A geometry over one GI mesh's cap (xgeom_static version 7): its GI in sections, each its own surfels (gi::LoadSection) and display
        // buffer; per cluster its section and the delta from its vertices to its section's (gi::LoadSection's VMap)
        struct gi_section_in
        {
            gi::surfel_mesh                 m_Surfels;
            std::vector<std::uint32_t>      m_Packed;       // PackMeshGI's data (made on a worker)
            std::uint32_t                   m_nOwned = 0;   // its owned fine surfels; its ghosts after them
            std::vector<gi::chunk_ghost>    m_Ghosts;       // per ghost: its owner (section, local index)
        };
        [[nodiscard]] xgpu::device::error* SetMeshGISections( mesh_id Id, std::vector<gi_section_in>&& Sections, std::vector<std::uint16_t>&& ClusterSection, std::vector<int>&& ClusterVertexDelta ) noexcept;
        // The mesh the selection's outline is made from (the editor's outline shader draws it expanded in screen space): per vertex position and
        // normal (6 floats), the triangles, the local box (its center and half extents) the shader's cage is made from. Once per mesh.
        [[nodiscard]] xgpu::device::error* SetOutlineProxy( mesh_id Id, std::span<const float> PosNrm, std::span<const std::uint32_t> Indices, const xmath::fvec3& Center, const xmath::fvec3& Half ) noexcept;
                      bool                 HasOutlineProxy( mesh_id Id ) const                                  noexcept { const auto* p = findMesh(Id); return p && p->m_nOutlineIndices > 0; }
        // The last render's GI update (instances, rays, CPU ms)
                      const gi::world::stats& getGIStats( void ) const                                      noexcept { return m_GIStats; }
                      const gi::world*        getGIWorld( void ) const                                      noexcept { return m_pGIWorld.get(); }      // tests, tools
                      bool                    isGICapturingAny( void ) const                                noexcept { return !m_GICaptures.empty(); }
                      int                     DumpGI( const char* pPath ) const                             noexcept;
                      // (diagnostics) What the GI reads where a ray from O along D first hits: the hit, its instance, its cell's list (each
                      // surfel: where, facing, its corner weights, its light) and the triangle's vertex surfels. The light is the CPU's copy:
                      // after DumpGI when the GPU owns it
                      std::string             DescribeGIRead( const xmath::fvec3& O, const xmath::fvec3& D ) const          noexcept;      // gi::world::Dump, and the frame log to pPath + ".frames.csv" (DumpGIFrames)
        // The GI's frame log (Phase 0 of documentation/gi_dynamic_master_plan.md): the last gi_frame_log_v frames' stage times and counts, as CSV
                      int                     DumpGIFrames( const char* pPath ) const                       noexcept;
        // A mesh's GI was made ready on the main thread (scene_renderer::MeshOf): its time goes into this frame's record
                      void                    NoteGILoad( double Ms )                                       noexcept { m_GILoadMsAcc += Ms; }
                      bool                    isGISunMapValid( void ) const                                 noexcept { return m_bGISunMapValid; }     // the GI's sun shadow map is the sun's (renderShadows)
                      void                    setGISunRays( bool b )                                        noexcept { m_bGISunRays = b; }     // the relight's sun by shadow rays, not the map
                      int                     getGIId( std::uint64_t Instance ) const                       noexcept { const auto It = m_GIIds.find(std::uint32_t(Instance)); return It == m_GIIds.end() ? -1 : It->second; }    // a draw's instance in getGIWorld (-1: none)
                      int                     getGISectionId( std::uint64_t Instance, int Section ) const   noexcept { const auto It = m_GISecIds.find((std::uint64_t(std::uint32_t(Instance)) << 16) | std::uint64_t(Section)); return It == m_GISecIds.end() ? -1 : It->second; }    // (GI sections: a draw's section's)
                      bool                    hasGI( std::uint64_t Instance ) const                         noexcept { return getGIId(Instance) >= 0 || getGISectionId(Instance, 0) >= 0; }    // a draw is in the GI's world (its BVH): whole or by sections
                      bool                    isGICapturing( void ) const                                   noexcept { return !m_GICaptures.empty(); }

        // A material: its HDR fragment shader (xmaterial::rt::getShaderHDR()) and its sampler bindings in shader order - slot 0
        // is the shadow map: the renderer binds its shadow atlas there whatever is given; then the textures. Neither is
        // copied or owned: they must outlive the id. The same material draws rigid and skinned geometry: the pipeline of each
        // vertex path is built the first time the material is drawn with it.
        // State: its pipeline settings (blend, culling, depth, shadows); a blended one is drawn after the opaque ones, sorted, and the
        // GI's rays pass through it (gi::world::SetSeeThrough)
        // Params: its parameter block (vec4s as floats: xmaterial::data_file::m_pDefaultBlock, m_BlockBytes / 4), copied into
        // MaterialParams (set 1 binding 9); the shader reads it from g_Mat.P[MaterialBase + n]. Empty: the shader reads none.
        // TextureTable (xmaterial::data_file::flags::m_bTextureTable): the shader reads the textures (Textures[1..]) through an xgpu::texture_table at
        // set 3 instead of samplers 1-7 - bindless, by the ids the renderer writes after the parameter block (two slots a vec4: texture_id,
        // sampler_id; the sampler: the texture's own); otherwise binding i of the table's set. No limit of 7 textures
        [[nodiscard]] xgpu::device::error* CreateMaterial( material_id& Id, const xgpu::shader& FragmentHDR, std::span<xgpu::texture* const> Textures, const material_state& State = {}, std::span<const float> Params = {}, bool bTextureTable = false ) noexcept;
        // A texture-table material's slot i (Textures[i + 1] of CreateMaterial) now reads Texture: the id in its block and its table (bindless: the
        // block only - a texture swap costs what a color change does)
        [[nodiscard]] xgpu::device::error* SetMaterialTexture( material_id Id, int iSlot, xgpu::texture& Texture ) noexcept;
        // The material's parameter block (CreateMaterial's Params) from vec4 FirstVec4 on: the frames recorded from now read it (a private
        // block's value changed in place: material_overrides)
        [[nodiscard]] xgpu::device::error* SetMaterialParams( material_id Id, std::span<const float> Params, std::uint32_t FirstVec4 = 0 ) noexcept;
        // How many materials exist (tests)
                      int                  getMaterialCount( void ) const                                       noexcept { int n = 0; for (const auto& M : m_Materials) n += M.m_bAlive; return n; }
        // The renderer's default material (shaders/xlionrender_default_material_frag.glsl: PBR with a diffuse texture), for a slot whose
        // material does not resolve. Textures: slot 0 the shadow map (the renderer's atlas), slot 1 the diffuse texture.
        [[nodiscard]] xgpu::device::error* CreateDefaultMaterial( material_id& Id, std::span<xgpu::texture* const> Textures ) noexcept;
                      void                 DestroyMaterial( material_id Id )                                    noexcept;

        [[nodiscard]] xgpu::device::error* CreateView   ( render_view& View, const render_view::setup& Setup )  noexcept;
                      void                 DestroyView  ( render_view& View )                                   noexcept;

        // Optional editor pass (grid, wire frame, debug lines): recorded after tone mapping into View.m_Output with
        // the scene's depth, so it draws display-space colors and is occluded by the scene. Camera is the same view.
        using overlay_fn = std::function<void(xgpu::cmd_buffer&)>;

        // Records the forward plan (plans/forward) into Window's frame: scene -> View.m_HDR, then tone map ->
        // View.m_Output (alpha 0 where nothing was drawn), then Overlay. Call between Window.BeginRendering() and
        // Window.PageFlip(), outside any other render pass.
                      void                 Render       ( xgpu::window& Window, const scene& Scene, render_view& View, xgpu::tools::view& Camera, const overlay_fn& Overlay = {} ) noexcept;

        // Draws View.m_Output into the current render pass and viewport as is (no color conversion, alpha blended), e.g. from an
        // ImGui render callback. Not ImGui::Image: the xGPU ImGui shader gamma encodes textures again.
                      void                 Blit         ( xgpu::cmd_buffer& CmdBuffer, render_view& View )      noexcept;

        // The editor's click (gpu_pick_plan_2026-11-09.md): what View's last G-buffer prepass drew at pixel (X, Y) - its draw's
        // scene::draw::m_UserID; ~0: nothing there (the sky, a pixel outside, no prepass). Reads its one texel of the id target back (synchronous: a click)
        [[nodiscard]] std::uint64_t        PickPixel    ( render_view& View, int X, int Y, float* pDistance = nullptr ) noexcept;     // (pDistance: the surface's distance to the eye)

        // Shadows: false re-renders every shadow tile every frame (the reference the caching is tested against)
        bool                                       m_bShadowCache = true;
        // At most this many local light shadow pages render per frame besides the pinned ones (the others wait, a dirty one stays stale)
        int                                        m_ShadowUpdatesPerFrame = 64;
        // Local light pages draw only the casters in the page's frustum (false: every caster in the light's sphere)
        bool                                       m_bShadowFaceCull = true;
        bool                                       m_bShadowMoversCoarse = true;    // the sun's movers' pages a level coarser (shadows::vsm::m_bMoversCoarse)
        // The sun's movers (casters changed lately, skinned) in mover pages of their own, never dirtying the static pages (P1b); false: every
        // caster in the pages (the tests' reference: the two layers composed must equal it)
        bool                                       m_bShadowSplitMovers = true;
        // The sun's pages drawn through GPU page/caster pairs (P1c, features/shadows/xlionrender_shadow_pairs.h): the rigid opaque clusters, a
        // draw a geometry; false (or no drawIndirectCount): a draw a cluster and page from the CPU (the tests' reference)
        bool                                       m_bShadowGPUPairs = true;
        // Tests: every filter tap of the pages through the table (the border path everywhere): the image must not change
        bool                                       m_bVSMTapTranslation = false;
        // The pages' debug views (shaders/xlionrender_shadow_vsm.glsl): 0 off, 2 the level, 3 the footprint against the texel, 4 what shaded the pixel
        // (its own level, a coarser one, none). XLION_VSM_DEBUG=n at Init
        int                                        m_VSMDebugView = 0;
        // The pages' numbers: this frame's admission (shadows::vsm::stats) and the request pass's counters of a ring ago (the pixels, the
        // ones shaded by their own level, by a coarser one, by none; crossing a page border; per level; per log2(footprint / texel) + 4)
        struct vsm_report
        {
            shadows::vsm::stats             m_Pages;
            std::array<std::uint32_t, 32>   m_Counters{};
            bool                            m_bCounters = false;     // the counters arrived (a ring after the first request pass)
            double                          m_RequestGpuMs = 0;      // the request pass (a ring late)
            double                          m_RenderGpuMs  = 0;      // the sun's pages rendered (a ring late; 0: none rendered)
        };
                      const vsm_report&    getVSMReport( void ) const                                           noexcept { return m_VSMReport; }
        struct skin_lod_report { int m_nSubmeshes[4] = {}; };     // the skinned draws' submeshes by their LOD this frame (0, 1, 2, 3+): Render
                      const skin_lod_report& getSkinLODReport( void ) const                                     noexcept { return m_SkinLODReport; }
        // The local lights' pages (P1d): this frame's page stats; a ring late the request pass's counters (0 pixel-light pairs, 1 shaded by
        // their level, 2 by a coarser one, 3 by none, 5-9 per level)
        struct local_report { shadows::local_pages::stats m_Pages; std::array<std::uint32_t, 32> m_Counters{}; bool m_bCounters = false; };
                      const local_report&  getLocalReport( void ) const                                         noexcept { return m_LocalReport; }
        // This frame's local pages rendered (tests: which lights)
                      const std::vector<shadows::local_pages::page_to_render>& getLocalPagesRendered( void ) const noexcept { return m_LocalPages.m_ToRender; }
        // Their setup (tests: a small pool, a budget): starts them over
                      void                 configureLocalPages( const shadows::local_pages::setup& Setup )     noexcept { m_LocalPages.Init(Setup); }
        // Invariant 1 on this frame's local table
                      bool                 validateLocalPages( void ) const                                     noexcept { std::vector<std::uint32_t> T; m_LocalPages.BuildTable(T); return m_LocalPages.Validate(T); }
        struct pairs_report { int m_nCandidates = 0, m_nRuns = 0, m_nPairs = 0, m_nDropped = 0; std::int64_t m_Triangles = 0; bool m_bGPU = false; };
        // The screen tail's last frame (light_mode::SCREEN): its passes' GPU time (a ring late) and its targets' memory
        struct tail_report { bool m_bOn = false; int m_Width = 0, m_Height = 0; double m_GBufferMs = 0, m_TailMs = 0, m_DenoiseMs = 0, m_TemporalMs = 0, m_MemoryMB = 0; int m_nGBufferDraws = 0, m_nNoVariant = 0; };     // (m_DenoiseMs: both passes, m_TemporalMs the first)     // (m_nNoVariant: lit submeshes left out, their material without a G-buffer variant)
                      const tail_report&   getTailReport( void ) const                                          noexcept { return m_TailReport; }
        // Reflections milestone A (documentation/reflections_strategy.md sec. 11): the world trace's benchmark (m_ReflTraceBench), the last
        // 120 frames' means: its GPU ms, the rays (a texel of the thin G-buffer each), the hits, the BVH's visits per ray
        struct refl_report { int m_Mode = 0; double m_Ms = 0, m_Rays = 0, m_HitRate = 0, m_VisitsPerRay = 0; int m_Frames = 0; };
                      const refl_report&   getReflReport( void ) const                                          noexcept { return m_ReflReport; }
        // A material's G-buffer variant (its fragment compiled with XLION_GBUFFER_OUTPUT): it is drawn into the screen tail's thin G-buffer
        // (without one, a material shades its tail inline - the sampled path)
        [[nodiscard]] xgpu::device::error* SetMaterialGBuffer( material_id Id, const xgpu::shader& FragmentGBuffer ) noexcept;
        // The material's tile variant (the material compiler's XLION_TILE_PIXEL), for the tile pass under XLION_TILE
        [[nodiscard]] xgpu::device::error* SetMaterialTile( material_id Id, const xgpu::shader& FragmentTile ) noexcept;
        // The sun's GPU page/caster pairs (P1c): this frame's candidates and runs, whether the GPU drew the pages; a ring late the pairs, those
        // dropped and the triangles
                      const pairs_report&  getPairsReport( void ) const                                         noexcept { return m_PairsReport; }
        // The pages' setup (tests: a small pool, a larger budget): starts them over. Its pool must fit the clipmap's part of the atlas
                      void                 configureVSM( const shadows::vsm::setup& Setup )                    noexcept { m_VSM.Init(Setup); }
        // Invariant 1 on this frame's table (tests): every entry names a VALID slot holding exactly that page
                      // (tests: a cluster mesh's resident finest LOD set as cluster_geom::Refresh does when its buffers gain or lose LOD 0)
                      void                 setMoverMaps( bool b )                                               noexcept { m_bMoverMaps = b; }     // (tests: the skinned movers' sun maps, G1c - with a pool short of the atlas: configureVSM)
                      bool                 setMeshResidentLOD( mesh_id Id, int k )                              noexcept { auto* p = const_cast<mesh_slot*>(findMesh(Id)); if( p == nullptr || !p->m_bCluster ) return false; p->m_Geom.m_FinestLOD = k; p->m_Geom.m_Submeshes = p->m_Geom.LODSubmeshes(k); return true; }
                      bool                 validateVSM ( void ) const                                           noexcept { std::vector<std::uint32_t> T; m_VSM.BuildTable(T); return m_VSM.Validate(T); }
        // The pages' CPU side, read only (tests: levels, texel size)
                      void                 setShadowInstantTris( int n )                                        noexcept { m_ShadowInstantTris = n; }     // (a small scene's sun shadows within the frame: at most n triangles; 0 never)
                      const shadows::vsm&  getVSM      ( void ) const                                           noexcept { return m_VSM; }

        // The lighting lab (features/lights/xlionrender_light_cells.h): how local lights are found per pixel
        enum class light_mode : std::uint8_t
        { EXACT                 // every light
        , CELLS                 // the world cell's list of the lights that reach it (the same image as EXACT)
        , SAMPLED               // the cell's head_v most important lights exactly + one tail light, sampled (unbiased, noisy)
        , SCREEN                // the head exactly + the tail sampled at half size in screen space and denoised (documentation/lighting_p3_design.md
                                // "The decision"); the main view only (the others: CELLS); a pixel the screen tail does not cover: the list exactly
        , AUTO                  // CELLS below m_LightScreenThreshold lights, SCREEN from it
        };
        light_mode                                 m_LightMode     = light_mode::AUTO;      // CELLS (exact) or, past the threshold, SCREEN (research doc: lab; lighting_p3_design.md)
        int                                        m_LightScreenThreshold = 512;            // AUTO: the lights from which SCREEN is used (the night-market rig: CELLS costs less up to ~300)
        float                                      m_TailTraceLength = 1.0f;                // SCREEN: the tail's unshadowed lights' screen trace (contact shadows), world units (0: none)
        int                                        m_TailTraceSteps  = 12;
        bool                                       m_bTailTraceBvh   = true;                // SCREEN: those lights' shadow ray also through the GI's BVH (P4; the opaque rigid GI meshes, off screen too)
        int                                        m_SSRSteps        = 48;                  // reflections' screen trace (scene::m_bReflectionScreen): its steps a ray (half size), its length and thickness (world units)
        float                                      m_SSRMaxDist      = 30.0f;
        float                                      m_SSRThickness    = 0.15f;
        bool                                       m_bReflSharpSeen  = true;                // (last frames' half size trace saw a receiver that sharp: the full size runs)
        float                                      m_ReflSharpMax    = 0.1f;                // reflections: the receivers sharper than this trace at the view's full size (their own G-buffer); 0: all at half size
        int                                        m_ReflTraceBench  = 0;                   // (measurement) SCREEN, the GI on: a reflection ray a thin G-buffer texel through the GI's BVH (shaders/xlionrender_refl_trace_comp.glsl): 1 mirror, 2 roughness 0.5, 3 the materials'; checks shown as the records (with ReflectionDebug): 4 the camera's ray through the BVH against the G-buffer's depth (green agrees, red / blue 10 x the error; hits: within 1%), 5 the G-buffer's normal, 6 its N.V, 7 its F0 luminance (the motion target's w: the hits' texturing selects by it); 0 off. Init: XLION_REFL_BENCH
        // Emissive surfaces as lights (documentation/lighting_gi_interface_notice.md): the GI's emitter view (gi::world::ForEachEmitter) as
        // lights without shadow pages. Off by default: the GI's bounce already holds the emitters' light on the surfaces around them - with
        // both, it counts twice - so this one switch also hands that term to lighting (gi::world::setup::m_bEmitterDirectExternal: the GI keeps
        // the emitters' bounces, not their direct light). Or scene::gi_settings::m_bEmitterLights (the Environment's GIEmitterLights)
        bool                                       m_bEmitterLights   = false;
        int                                        m_EmitterLightsMax = 2048;               // the strongest by power (luminance x area); the rest folded into their nearest (getLightStats m_nEmittersMerged)
        float                                      m_EmitterCutoff    = 0.002f;             // an emitter light's reach: where its luminance x A / (d^2 + A) falls under this
        int                                        m_LightHead     = 4;
        int                                        m_LightTailSamples = 1;     // SAMPLED: stratified tail samples per pixel
        int                                        m_LightTailCandidates = 8;  // SAMPLED: > 1, the tail resampled (RIS) from this many candidates, one shaded (0: the plain samples)
        bool                                       m_bLightTailVisibility = true;  // SAMPLED, resampled: a candidate's weight holds its shadow too (one tap)
        float                                      m_LightCellSize = 2.0f;     // level 0 cells, world units
        bool                                       m_bLightCellsGPU = true;    // the cells built on the GPU (shaders/xlionrender_light_cells_comp.glsl); off: the CPU's Build
        // CPU time of the last render's cell build (ms; with the GPU build its CPU part only), and a frame's GPU build (ms, a ring late)
                      double               getLightBuildMs( void ) const                                        noexcept { return m_LightBuildMs; }
                      double               getLightBuildGpuMs( void ) const                                     noexcept { return m_LightBuildGpuMs; }
        // The last render's cell lists as the shader reads them (headers, then entries: light_cells::m_Data's layout); waits for its frame
                      bool                 readLightCells( std::vector<std::uint32_t>& Out ) noexcept;
        // The last render's cell data (uints; 0 when the mode was EXACT or fell back to it) and the mode it used
                      int                  getLightCellUints( void ) const                                      noexcept { return m_LightCellUints; }
                      light_mode           getLightModeUsed( void ) const                                       noexcept { return m_LightModeUsed; }
        // The last render's local lights and what it could not shade as asked (documentation/lighting_strategy.md sec. 3, 9): lights past
        // the buffer (not shaded at all), shadowed lights shaded unshadowed (no map yet: the declared fallback), maps sampled while waiting
        // for a redraw (stale: what P1a removes), cells whose list overflowed (shaded with every light: exact, slower)
        struct light_stats { int m_nLights = 0; int m_nDropped = 0; int m_nShadowed = 0; int m_nShadowFallback = 0; int m_nShadowStale = 0; int m_nOverflowCells = 0; double m_CellRingMB = 0; int m_nEmitters = 0; int m_nEmittersLeftOut = 0; int m_nEmittersMerged = 0; };     // (m_nEmitters: emitter lights among m_nLights)     // (m_CellRingMB: the light cell ring's memory)
                      light_stats          getLightStats( void ) const                                          noexcept { return m_LightStats; }
        // How many clipmap tiles + local light maps the last Render drew (a static scene: 0 after its first frame)
                      int                  getShadowTilesRendered( void ) const                                 noexcept { return m_nShadowTilesRendered; }

        // The scene pass skips draws whose world bounds are outside the camera's frustum (false: draw everything - the reference)
        bool                                       m_bFrustumCull = true;
        // The main view's opaque rigid clusters with a material are culled on the GPU and drawn indirectly (documentation/gpu_cluster_culling.md;
        // false or XLION_NO_GPU_CULL=1: the CPU path). The last Render's candidates (its clusters handed to the cull) and runs (indirect draws)
        bool                                       m_bGPUCull     = true;
        // A lit material whose pipeline is not made yet is drawn in plain grey (a blended one not at all) while worker threads make it
        // (xgpu::device::isPipelineReady); off: its first draw waits for it, seconds for one the driver never met. For a view a person looks at, not for a
        // picture that is kept (a thumbnail)
        bool                                       m_bStandIns    = false;
        int                         getPipelinesWaiting( void ) noexcept { return m_Device.getPipelinesWaiting(); }      // still being made (0: nothing is grey for want of its shader)
        // m_bStandIns: false while the bounced light's programs are still being made; render with scene::m_GI.m_bEnable off until then
        bool                        isGIReady( const scene& Scene ) noexcept;
        // with occlusion, in two passes (the clusters seen last frame, then the rest against the Hi-Z of their depth; false or
        // XLION_NO_GPU_OCCLUSION=1: the frustum only)
        bool                                       m_bGPUOcclusion = true;
        // its view-size rule: a view of fewer triangles (in the frustum) skips it - it costs more than it saves there
        std::int64_t                               m_GPUOcclusionMinTriangles = 500'000;
        // Freeze: the last cull's lists drawn again, seen from wherever the camera goes - what was culled shows as missing (a debug view;
        // ignored when the scene's runs change)
        bool                                       m_bFreezeCull   = false;
        // and, read back a few frames late, the clusters the GPU kept (drawn shaded - both passes -, in the depth prepass, shaded by pass 2)
        struct cull_stats { int m_nCandidates = 0; int m_nRuns = 0; int m_nDrawn = 0; int m_nPrepassDrawn = 0; int m_nDrawnPass2 = 0; bool m_bFrozen = false; std::int64_t m_nTriangles = 0;
                            bool m_bOcclusionSkipped = false; float m_OccludedShare = 0; double m_CullGpuMs = 0, m_OccludeGpuMs = 0; };     // (adaptive occlusion; the GPU's times)
                      cull_stats           getCullStats( void ) const                                           noexcept { return { int(m_CullCandidates.size()), int(m_CullRuns.size()), m_pCull ? m_pCull->m_Drawn : 0, m_pCull ? m_pCull->m_PrepassDrawn : 0, m_pCull ? m_pCull->m_Drawn2 : 0, m_bFreezeCull && m_CullFrozen.m_bValid, m_pCull ? m_pCull->m_Triangles : 0
                                                                                                                       , m_pCull && m_pCull->isOcclusionSkipped(), m_pCull ? m_pCull->m_OccludedShare : 0.0f, m_pCull ? m_pCull->m_CullGpuMs : 0.0, m_pCull ? m_pCull->m_OccludeGpuMs : 0.0 }; }
        // How many of the scene's draws the last Render drew in the scene pass
                      int                  getDrawsRendered( void ) const                                       noexcept { return m_nDrawsRendered; }
        // How many persistent instance slots this frame wrote (new or changed: transform, constant material, entity parameters)
                      int                  getSlotsWritten( void ) const                                        noexcept { return m_nSlotsWritten; }

        // The editor's view of huge meshes (view_options::m_bBoxesOnly, m_FrameBudgetMs), in Render's scene pass. Boxes only: no cluster mesh is drawn. A frame budget (> 0, ms;
        // the frame is the time from one Render to the next): only the clusters in the view are drawn, the biggest on the screen first, as many as fit the allowance of indices;
        // the allowance shrinks while the frames are slower than the budget and grows back (to no limit) while they are faster. What was not drawn: getNotDrawn, the boxes the
        // editor draws instead (the clusters outside the view have none)
        bool                                       m_bBoxesOnly    = false;
        float                                      m_FrameBudgetMs = 0;
        struct budget_stats
        {
            int             m_nClusters = 0;        // the clusters of the visible cluster draws, in the view
            int             m_nDrawn    = 0;        // of them, the ones drawn
            std::uint64_t   m_Allowance = 0;        // indices (0: no limit)
            float           m_FrameMs   = 0;        // the frame time the allowance was last decided on
        };
                      std::span<const wire_box> getNotDrawn( void ) const                                      noexcept { return m_NotDrawn; }
                      const budget_stats&  getBudgetStats( void ) const                                         noexcept { return m_BudgetStats; }
                      int                  getSceneBinds( void ) const                                          noexcept { return m_nSceneBinds; }    // the last Render's scene-pass state binds
        // Whether the last scene pass left cluster iCluster (an index into its cluster_geom::m_Clusters) of scene draw iDraw out (its box is drawn, or it is outside the view)
                      bool                 isClusterSkipped( std::size_t iDraw, std::uint32_t iCluster ) const  noexcept
                      {
                          if( iDraw >= m_ClusterBase.size() || m_ClusterBase[iDraw] == ~0u ) return false;
                          const std::size_t i = std::size_t(m_ClusterBase[iDraw]) + iCluster;
                          return i < m_ClusterSkip.size() && m_ClusterSkip[i] != 0;
                      }
        // Whether it was left out as its box (Boxes only, or over the budget; not for being outside the view): the shadows leave it out too (what is left out of the
        // view still casts into it)
                      bool                 isClusterBoxed( std::size_t iDraw, std::uint32_t iCluster ) const    noexcept
                      {
                          if( iDraw >= m_ClusterBase.size() || m_ClusterBase[iDraw] == ~0u ) return false;
                          const std::size_t i = std::size_t(m_ClusterBase[iDraw]) + iCluster;
                          return i < m_ClusterSkip.size() && m_ClusterSkip[i] == cluster_boxed_v;
                      }

        // true when a newer frame's timings arrived since the last call
                      bool                 getGPUTimes  ( gpu_times& Times )                                    noexcept;
        // the latest timings any getGPUTimes read (several readers share them: each set reaches only the first)
                      const gpu_times&     getLastGPUTimes( void ) const                                        noexcept { return m_LastGPUTimes; }
                      const cpu_times&     getCPUTimes  ( void ) const                                          noexcept { return m_CPUTimes; }
        // How many material pipelines exist (materials of one fragment shader and state share them; tests)
                      int                  getPipelineCount( void ) const                                       noexcept { return int(m_SharedPipelines.size()); }

    private:

        struct mesh_slot
        {
            xgpu::buffer            m_VertexBuffer;
            xgpu::buffer            m_IndexBuffer;
            int                     m_nIndices      = 0;
            xmath::fbbox            m_BBox;                             // local bounds of a CreateMesh mesh
            cluster_geom            m_Geom;                             // used when m_bCluster
            std::unique_ptr<gi::surfel_mesh> m_pGI;                     // SetMeshGI: the surfels (CPU) ...
            xgpu::buffer            m_GIBuffer;                         // ... and the vertex shader's copy (xlionrender_static_geom_body.glsl GIMesh)
            bool                    m_bTriColors = false;               // m_GIBuffer has its triangles' captured colors (the SURFACE_COLOR view)
            std::uint64_t           m_GIStamp    = 0;                   // which SetMeshGI made m_pGI (a new one can land at the old one's address)
            // SetMeshGISections: the GI in sections (m_pGI empty); each section's surfels, display buffer, owned count and ghosts' owners
            struct gi_section_slot
            {
                std::unique_ptr<gi::surfel_mesh>    m_pGI;
                xgpu::buffer                        m_Buffer;
                std::uint32_t                       m_nOwned = 0;
                std::vector<gi::chunk_ghost>        m_Ghosts;
            };
            std::vector<gi_section_slot>    m_GISections;
            std::vector<std::uint16_t>      m_GIClusterSection;         // per cluster its section
            std::vector<int>                m_GIClusterVertexDelta;     // per cluster: its section's vertex is its own plus this (push_static_geom)
            std::uint32_t           m_Generation    = 0;
            bool                    m_bAlive        = false;
            bool                    m_bCluster      = false;
            xgpu::buffer            m_OutlineVB, m_OutlineIB;           // SetOutlineProxy: the selection's outline mesh (position, normal) and its triangles
            int                     m_nOutlineIndices = 0;
            xmath::fvec3            m_OutlineCenter{ 0, 0, 0 }, m_OutlineHalf{ 0, 0, 0 };
        };

        static constexpr std::size_t capture_path_v = std::size_t(geom_kind::COUNT);      // the GI material capture's pipelines (getCaptureInstance)
        static constexpr std::size_t shadow_path_v  = capture_path_v + 1;                 // a masked material's shadow casters, per vertex path (getMaterialInstance bShadow)
        static constexpr std::size_t records_path_v = shadow_path_v + capture_path_v;     // the rigid path reading its draws' records (getRecordsInstance: GPU culling)
        static constexpr std::size_t gbuffer_path_v = records_path_v + 1;                 // the screen tail's G-buffer, per vertex path (getGBufferInstance)
        static constexpr std::size_t cutout_path_v  = gbuffer_path_v + capture_path_v;    // a rigid masked material's depth prepass: its state, depth written (getCutoutInstance)
        static constexpr std::size_t pairs_cut_path_v = cutout_path_v + 1;               // a rigid masked material's cutout through the sun pairs' records (getPairsCutInstance)
        static constexpr std::size_t skin_cutout_path_v = pairs_cut_path_v + 1;          // a skinned masked or double-sided material's depth prepass (getCutoutInstance): as the rigid one's

        struct material_slot
        {
            // Copies of the handles (they share the GPU objects): its pipelines are built on first use, after whoever handed them over may
            // have let theirs go (a material instance's texture compiled again - pointers into a resource there were freed memory)
            xgpu::shader                                            m_Fragment;
            std::vector<xgpu::texture>                              m_Textures;     // slot 0 (shadow map) may be empty: white
            std::vector<xgpu::texture*> TexturePointers() noexcept { std::vector<xgpu::texture*> P; for (auto& T : m_Textures) P.push_back(T.m_Private ? &T : nullptr); return P; }
            // Per vertex path (geom_kind), the GI capture, the shadow casters per vertex path, the records path: built on first use. Its own
            // textures; the pipeline is shared with every material of the same fragment and state (m_SharedPipelines)
            std::array<xgpu::pipeline_instance, skin_cutout_path_v + 1> m_Instance;
            int                     m_TileGraph     = -1;           // SetMaterialTile: its graph in m_TileGraphs (-1: the raster path)
            xgpu::shader            m_GBufferFragment;              // SetMaterialGBuffer: its G-buffer variant (none: not in the thin G-buffer)
            std::uint32_t           m_Generation    = 0;
            bool                    m_bAlive        = false;
            material_state          m_State;                        // CreateMaterial: its pipelines' settings
            std::uint32_t           m_ParamBase     = 0;            // its block in MaterialParams: the first vec4 (push constant MaterialBase), how many
            std::uint32_t           m_ParamCount    = 0;
            OffsetAllocator::Allocation m_ParamRange;               // m_ParamAlloc's: freed by DestroyMaterial
            // A texture-table material (CreateMaterial bTextureTable): its textures' table (set 3), their ids from vec4 m_IDsAt of its block
            bool                    m_bTable        = false;
            xgpu::texture_table     m_Table;
            std::uint32_t           m_IDsAt         = 0;
        };

        const mesh_slot*            findMesh        ( mesh_id Id ) const                                        noexcept;
        material_slot*              findMaterial    ( material_id Id )                                          noexcept;
        void                        renderShadows   ( xgpu::window& Window, const scene& Scene, render_view& View, const xmath::fvec3& Eye, const xmath::fmat4& W2C, float ProjScale ) noexcept;
        void                        updateInstances ( xgpu::window& Window, const scene& Scene, const xmath::fvec3& Eye ) noexcept;
        void                        writeLocalLights( xgpu::window& Window, const scene& Scene, const xmath::fvec3& Eye, details::ubo_lighting& Light ) noexcept;
        void                        updateEnvironment( xgpu::window& Window, const scene& Scene )               noexcept;
        void                        renderScenePass ( xgpu::window& Window, const scene& Scene, render_view& View, const xmath::fmat4& W2C, const xmath::fvec3& Eye, bool bMain ) noexcept;
        void                        skinPass        ( xgpu::window& Window, render_view& View, const xmath::fmat4& W2C, bool bMain ) noexcept;
        // The air (volumetrics_proposal_2026-12-30.md step 1, XLION_AIR): its numbers into the lighting block; its pass over the lit picture, after the skin's
        void                        fillAir         ( details::ubo_lighting& Light, const render_view& View, const xmath::fmat4& W2C ) noexcept;
        void                        updateMist      ( xgpu::window& Window, const scene& Scene, const xmath::fvec3& Eye ) noexcept;      // (the GroundMist's fluid, before the lighting block is filled)
        void                        setAir          ( const scene& Scene ) noexcept;      // (this frame's Fog, FogVolume and Smoke)
        void                        airPass         ( xgpu::window& Window, render_view& View, const xmath::fmat4& W2C, const xmath::fvec3& Eye, bool bMain, xgpu::buffer* pProbes ) noexcept;
        static bool                 airOn           () noexcept;
        // The selection's outline (Scene.m_SelectedUser's draw): its triangles into the view's mask, then the outline over m_Output (before the overlays)
        void                        renderOutline   ( xgpu::window& Window, const scene& Scene, render_view& View, const xmath::fmat4& W2C, const xmath::fvec3& Eye ) noexcept;
        void                        renderDebugView ( xgpu::window& Window, render_view& View, bool bAutoExposure ) noexcept;      // View.m_DebugImage over m_Output (before the overlays)
        xgpu::device::error*        createOutlineTargets( render_view& View ) noexcept;
        void                        destroyOutlineTargets( render_view& View ) noexcept;
        xgpu::device::error*        createGIScreenTargets( render_view& View ) noexcept;
        // The GI screen read's resolution: 1 / this of the view's - a quarter (Bistro moving run, frame p95: half 15.9, quarter 13.7, an
        // eighth 12.7 ms; the scorecard's GI views alike, 0.08% / 0.23% of pixels over 8 levels; Lumen's screen probes: 1 a 16 x 16).
        // XLION_GI_SCREEN_DIV overrides (2..16)
        static int                  GIScreenDivisor( void ) noexcept { static const int s = [] { const char* p = xlionrender::Env("XLION_GI_SCREEN_DIV"); const int d = p ? std::atoi(p) : 2; return d >= 2 && d <= 16 ? d : 2; }(); return s; }     // (half: Tomas - the others do it at half; the single geometry pass is the fix)
        void                        destroyGIScreenTargets( render_view& View ) noexcept;
        xgpu::device::error*        createCullTargets   ( render_view& View ) noexcept;      // render_view::m_ScenePassLoad, m_HiZ (the first time)
        xgpu::device::error*        createGPreTargets   ( render_view& View ) noexcept;      // render_view::m_GPrePass, its targets, the GI gather's (the first time)
        // The GI gather's table, a ring frame's region (xlionrender_gi_gather_common.glsl). ponytail: fixed, 4 MB - its slots' firsts and the
        // visible GI instances' clusters (Bistro ~1.6k): past it the rest gather no GI (GATHERFULL printed); grow it per frame if a scene needs
        static constexpr int        gather_table_uints_v = 1 << 20;
        void                        updateProbes    ( xgpu::window& Window, const scene& Scene, const xmath::fvec3& Eye ) noexcept;
        void                        renderPlanar    ( xgpu::window& Window, const scene& Scene, const render_view& Main, const xgpu::tools::view& Camera ) noexcept;
        void                        prefilterInto   ( xgpu::window& Window, xgpu::renderpass& Pass, float OriginX, float OriginY ) noexcept;
        std::vector<xgpu::pipeline::sampler>                    LitSamplers ( void ) const                     noexcept;
        std::vector<xgpu::pipeline_instance::sampler_binding>   LitBindings ( std::span<xgpu::texture* const> Textures, bool bShadowAtlas = true ) noexcept;     // false: white in slot 0 (a pass that renders into the atlas)
        xgpu::pipeline_instance*    ReadyOrStandIn  ( xgpu::pipeline_instance* pInstance, xgpu::renderpass& Pass, geom_kind Kind, bool bRecords, bool bBlended ) noexcept;      // m_bStandIns: the instance, the stand-in, or null (not drawn)
        material_slot               m_StandIn;                              // the stand-in's pipelines, a vertex path each (not one of m_Materials)
        bool                        m_bStandInDrawn = false;                // ReadyOrStandIn gave something else than asked
        bool                        m_bGIWaiting = false;                   // isGIReady said no
        bool                        m_bShadowStandIn = false;               // a masked caster drawn whole in the last shadow pages: all of them again (renderShadows)
        bool                        m_bProbeStandIn = false;                // one of the faces the probe being captured has: it is captured again (updateProbes)
        xgpu::pipeline_instance*    getMaterialInstance( material_slot& Material, geom_kind Kind, bool bShadow = false ) noexcept;     // bShadow: its shadow caster (a masked material's cutout)
        static void                 ApplyState         ( xgpu::pipeline::setup& Setup, const material_state& S ) noexcept;
        xgpu::pipeline_instance*    getCaptureInstance ( material_slot& Material )                              noexcept;
        xgpu::pipeline_instance*    getRecordsInstance ( material_slot& Material )                              noexcept;     // RIGID, the draw's push constants from its record (binding 12)
        xgpu::pipeline_instance*    getGBufferInstance ( material_slot& Material, geom_kind Kind )              noexcept;     // its G-buffer variant (nullptr: none)
        xgpu::pipeline_instance*    getCutoutInstance  ( material_slot& Material, geom_kind Kind = geom_kind::RIGID )                              noexcept;     // a rigid masked one's depth prepass variant
        xgpu::pipeline_instance*    getPairsCutInstance( material_slot& Material )                              noexcept;     // a rigid masked one's shadow cutout through the pairs' records
        // The screen tail (light_mode::SCREEN, the main view): the thin G-buffer, the tail pass and the denoiser, before the scene pass
        xgpu::device::error*        createTailTargets  ( render_view& View )                                    noexcept;
        xgpu::device::error*        createSharpTargets ( render_view& View )                                    noexcept;     // (the records grow by the full-size region)
        void                        destroyTailTargets ( render_view& View )                                    noexcept;
        void                        renderMoverMotion  ( xgpu::window& Window, const scene& Scene, render_view& View, bool bPlan ) noexcept;     // (the TAA's motion of the characters without the full-size G-buffer)
        void                        renderTail         ( xgpu::window& Window, const scene& Scene, render_view& View, const xmath::fmat4& W2C, const xmath::fvec3& Eye, details::ubo_lighting& Light, bool bPlan ) noexcept;
        xgpu::pipeline              m_TailFromSharpPipeline;        // the half-size thin G-buffer from the full-size one (no second scene draw)
        xgpu::pipeline              m_ForwardGBPipeline, m_StaticGeomGBPipeline, m_TailPipeline;     // the built-in materials' G-buffer variants; the tail pass
        xgpu::pipeline_instance     m_ForwardGBInstance, m_StaticGeomGBInstance;
        xgpu::shader                m_TailDenoiseShader;
        xgpu::compute               m_TailDenoise;
        xgpu::shader                m_AOShader;                     // the ambient occlusion (renderScenePass, before the GI gather: xlionrender_ao_comp.glsl)
        xgpu::compute               m_AOCompute;
        // The material tile pass (XLION_TILE; SetMaterialTile): a graph's tile variant and its full-screen pipeline, made from a material of the graph
        struct tile_graph { xgpu::shader m_Frag; xgpu::pipeline m_Pipeline; xgpu::pipeline m_StandIn; };      // (m_StandIn: grey, while the driver makes the other: m_bStandIns)
        std::vector<tile_graph>     m_TileGraphs;
        xgpu::buffer                m_TileCount, m_TileCountStats;      // (XLION_TILE_ABLATE bit 8: the light funnel's counters, a ring for the TILECOUNT line)
        double                      m_TileCountSum[13] = {};
        int                         m_TileCountN = 0;
        xgpu::shader                m_TileVert;
        xgpu::shader                m_TileStandInFrag;
        // A5.2: the tile pass's draws tested EQUAL against a classification of each pixel's graph (XLION_TILE_CLASSIFY=0: off)
        static bool TileClassify( void ) noexcept { static const bool s_b = [] { const char* p = xlionrender::Env("XLION_TILE_CLASSIFY"); return !(p && p[0] == '0'); }(); return s_b; }
        const tile_graph*           m_pBuildTile = nullptr;         // (buildMaterialPipeline: that pipeline)
        gi::body_bench              m_BodyBench;                    // XLION_GI_BODY_BENCH
        xgpu::shader                m_NoiseLagsShader;              // XLION_NOISE_LAGS (xlionrender_noise_lags_comp.glsl): the noise by lag, at the real frame rate
        xgpu::compute               m_NoiseLagsCompute;
        xgpu::buffer                m_NoiseLagsRing;
        std::vector<std::uint8_t>   m_NoiseLagsHist;
        int                         m_NoiseLagsN = 0;
        double                      m_NoiseLagsSum[7] = {}, m_NoiseLagsCnt[7] = {}, m_NoiseLagsOver[7][3] = {};
        std::chrono::steady_clock::time_point m_NoiseLagsT0{}, m_NoiseLagsT1{};
        xgpu::shader                m_ContactShader;                // the sun's contact shadow (XLION_CONTACT; xlionrender_contact_comp.glsl)
        xgpu::compute               m_ContactCompute;
        xgpu::shader                m_GIDenoiseShader;              // the voxels' GI read cleaned on the screen (XLION_GI_DENOISE)
        xgpu::compute               m_GIDenoiseCompute;
        // The published voxel light (XLION_VOX_PUBLISHED, gi_published_store_plan_2026-11-08.md): its resolve, its buffer (counts, the
        // requests' bits, an entry a slot, two request lists - xlionrender_vox_levels.glsl), its statistics read back (an entry a ring frame)
        xgpu::shader                m_GIPublishShader;
        xgpu::compute               m_GIPublishCompute;
        xgpu::shader                m_HeatShader;           // XLION_HEAT (render_view::m_HeatBuffer): the gather's clock as colours
        xgpu::compute               m_HeatCompute;
        xgpu::shader                m_LightTilesShader;     // A5.3: the screen tiles' light lists (xlionrender_light_tiles_comp.glsl, render_view::m_LightTiles)
        xgpu::compute               m_LightTilesCompute;
        xgpu::buffer                m_VoxPub, m_VoxPubStats, m_VoxPubFrameB;      // (FrameB: the frame a ring slot, copied into the buffer's [3] for the gather)
        xgpu::timestamps            m_VoxPubTimes;
        double                      m_VoxPubMs = 0; int m_VoxPubN = 0; std::uint32_t m_VoxPubFrame = 0;
        // The GI bricks (XLION_GI_BRICKS, B0 - xlionrender_gi_brick.glsl): the store's first levels published as toroidal 3D textures, a level 6 faces
        // (B10G11R11) and 2 validities (RGBA8) of gi_brick_dim_v^3 (the store's window, clip_dim_v); the publisher, the self-check against the
        // store's read, its counts (8 uints a ring slot) and the publisher's GPU time
        static constexpr int        gi_brick_levels_v = 2, gi_brick_dim_v = 64;
        xgpu::shader                m_GIBrickShader, m_GIBrickCheckShader;
        xgpu::compute               m_GIBrickCompute, m_GIBrickCheckCompute;
        std::array<std::array<xgpu::texture, 8>, gi_brick_levels_v> m_GIBricks;
        xgpu::buffer                m_GIBrickStats;
        xgpu::timestamps            m_GIBrickTimes;
        bool                        m_bGIBricksFailed = false, m_bGIBricksFull = true, m_bGIBricksGather = false;
        int                         m_GIBrickSlab = 0, m_GIBrickN = 0;
        double                      m_GIBrickMs = 0;
        std::array<std::uint64_t, 2 * 8> m_GIBrickSum{};
        xgpu::texture               m_ContactTex;                   // R32_SFLOAT, sun_mask_w_v x sun_mask_h_v
        bool                        m_bSkin = false;                // a skin material was made: the skin pass runs from then on
        xgpu::shader                m_SkinShader;                   // light inside the skin, blurred on the screen (XLION_SKIN; xlionrender_skin_comp.glsl)
        xgpu::compute               m_SkinCompute;
        xgpu::timestamps            m_SkinTimes;
        xgpu::pipeline              m_AirPipeline;                  // the air pass (shaders/xlionrender_air_frag.glsl), in the materials' layout
        xgpu::timestamps            m_AirTimes;
        xgpu::shader                m_AirSumShader;                 // step 2b: the fog's grid summed from the eye (shaders/xlionrender_air_sum_comp.glsl)
        xgpu::compute               m_AirSumCompute;
        xgpu::shader                m_AirFarShader;                 // step 2b: how far each column of the fog's grid is seen (shaders/xlionrender_air_far_comp.glsl)
        xgpu::compute               m_AirFarCompute;
        xgpu::texture               m_AirGlassGrid;                 // step 2b: the main view's fog grid copied for glass (slot 13 of every lit pipeline; XLION_AIR_FROXEL at Init)
        static constexpr int        mist_cells_v = 256, mist_tiles_v = 16, mist_lines_v = 2048, mist_steps_v = 2, mist_rounds_v = 16;
        static constexpr float      mist_cell_m = 0.125f;
        struct mist_line { xmath::fvec4 m_Seg, m_Vel; };
        xgpu::shader                m_MistShader;                   // the GroundMist (shaders/xlionrender_mist_comp.glsl); made with the first one a level has
        xgpu::compute               m_MistCompute;
        xgpu::timestamps            m_MistTimes;
        xgpu::buffer                m_MistLines;                    // the capsules that push it: mist_lines_v a step, mist_steps_v steps a frame, ring_frames_v frames
        xgpu::texture               m_MistState[2], m_MistTemp, m_MistPressure[2], m_MistShown;
        std::unordered_map<std::uint64_t, std::pair<xmath::fvec3, xmath::fvec3>> m_MistWas;      // (each capsule's ends at the last step)
        std::chrono::steady_clock::time_point m_MistAt{};
        float                       m_MistOwed = 0, m_MistOrigin[2]{};
        int                         m_MistTick = 0, m_MistNow = 0, m_MistShift[2]{}, m_MistCell[2]{};
        bool                        m_bMistReady = false, m_bMistFailed = false;
        const void*                 m_pAirGlassView = nullptr;      // (the view whose grid it holds: fillAir tells only that view's glass to read it)
        xgpu::timestamps            m_ContactTimes;
        bool                        m_bContactReady = false;
        xgpu::shader                m_PostShader;                   // bloom and auto exposure (xlionrender_post_comp.glsl)
        xgpu::compute               m_PostCompute;
        xgpu::shader                m_TAAShader;                    // xlionrender_taa_comp.glsl
        xgpu::compute               m_TAACompute;
        xgpu::buffer                m_TailFrames;                   // the denoiser's frame (host visible, a slot a ring frame)
        xgpu::timestamps            m_TailTimes;                    // the screen tail's passes: start, G-buffer, tail, denoiser
        // The sun's shadow mask (XLION_SUN_MASK, xLION_Docs shadows_gpu_plan.md S1a): 3 the materials read it (UBOLight.ShadowLevels[0].x 1),
        // 4 and its pass skips the filter where every tap is proven lit (S1b: the pages' depth bounds, ShadowLevels[0].y 1; 5 such pixels half lit: tests);
        // 6 and it keeps last frame's value where it holds (the reuse: the sun unchanged, the same surface, its pages not rendered since; 7 such
        // pixels half lit: tests);
        // measurement: 1 the pass runs and the materials keep their own lookup (its cost alone), 2 the materials skip theirs (VSMParams.x 0)
        int                         m_SunMaskMode = 0;
        xgpu::pipeline              m_SunMaskPipeline;
        xgpu::timestamps            m_SunMaskTimes;
        xgpu::shader                m_VSMBoundsShader;              // the sun's pages' depth bounds (S1b): a page rendered this frame reduced into its slot's entry
        xgpu::compute               m_VSMBoundsCompute;
        xgpu::buffer                m_VSMBounds, m_VSMBoundsList;   // per slot: least | greatest << 16; this frame's pages (their atlas origin, a ring)
        void                        vsmBounds( xgpu::window& Window ) noexcept;
        double                      m_SunMaskSum = 0; int m_SunMaskSumN = 0;
        xgpu::shader                m_WorldSdfShader;               // (XLION_SDF, prototype) the world's distance field: xlionrender_world_sdf_comp.glsl
        xgpu::compute               m_WorldSdf;
        xgpu::buffer                m_WorldSdfB, m_WorldSdfSurfB;
        xgpu::buffer                m_BakedSdfB;                    // SetBakedSdf (XLION_SDF 11, 12)
        bool                        m_bBakedSdf = false;
        int                         m_WorldSdfCascade = 0, m_WorldSdfSlice = 0, m_WorldSdfAge = 0;
        xmath::fvec3                m_WorldSdfCenter{};
        xgpu::shader                m_ReflTraceShader;              // the reflection trace's benchmark (m_ReflTraceBench): its pass, counters (4 per ring slot), timestamps
        xgpu::compute               m_ReflTrace;
        xgpu::shader                m_ReflDenoiseShader;            // the reflections' reconstruction (milestone D: xlionrender_refl_denoise_comp.glsl), its frames (a ring slot each)
        xgpu::compute               m_ReflDenoise;
        xgpu::buffer                m_ReflFrames;
        xgpu::shader                m_ReflSSRShader;                // the screen trace (SSR: xlionrender_refl_ssr_comp.glsl), its timestamps (XLION_GPU_TIMES: SSRGPU)
        xgpu::compute               m_ReflSSR;
        xgpu::timestamps            m_ReflSSRTimes;
        double                      m_ReflSSRSum = 0; int m_ReflSSRSumN = 0;
        // Reflections, the hits' textures (shaders/xlionrender_refl_hits_comp.glsl): the hits binned by their draw's material and shaded by
        // the material's capture variant, a pixel each, into m_HitShadeTex (the albedo's rows, then the emission's); made on first use
        static constexpr std::uint32_t hit_width_v = 1024, hit_cap_v = 1024 * 1024, hit_max_bins_v = 4096;     // (a million hits: Police's mirror from 0.7 m at 3778 x 1600 is 0.85 million)
        xgpu::shader                m_ReflHitsShader;
        xgpu::compute               m_ReflHits;
        xgpu::texture               m_HitShadeTex;
        xgpu::renderpass            m_HitShadePass;
        xgpu::buffer                m_HitVB, m_HitIB, m_HitCapture, m_HitTables, m_HitBins, m_HitCounts, m_HitDraws;
        std::uint32_t               m_HitTableCap   = 0;        // m_HitTables' words a ring slot
        std::vector<std::pair<material_id, std::uint32_t>> m_HitBinKeys;   // per bin: its material and draw slot (this frame's)
        std::vector<std::vector<std::pair<material_id, std::uint32_t>>> m_HitBinKeysAt;      // per ring slot: the bins its counts are of
        xgpu::buffer                m_HitList;                  // the trace's hits to shade: their counts, then three uvec4 a hit (hit_cap_v)
        xgpu::device::error*        createHitTargets( void ) noexcept;
        void                        shadeReflectionHits( xgpu::window& Window, const scene& Scene, render_view& View, const gi::gpu_trace::bvh_view& BvhR, int Slot, std::uint32_t HalfKeys, std::uint32_t FullBase ) noexcept;
        xgpu::buffer                m_ReflStats;
        xgpu::buffer                m_ReflSharpList;        // the sharp receivers' list (refl_trace_comp.glsl): 2 counts, then 262144 texels
        std::uint32_t               m_ReflSharpRuns = 0;
        xmath::fvec3                m_SunDirSeen{ 0, 0, 0 };          // the sun's direction last frame and when it last changed (fewer disc taps while it turns)
        std::chrono::steady_clock::time_point m_SunMoved{};
        xgpu::buffer                m_ReflPTAccum;          // XLION_REFL_PT: the ground truth's sums (refl_trace_comp.glsl), made when first used
        xgpu::timestamps            m_ReflTimes;
        double                      m_ReflTlasSum = 0, m_ReflLeafSum = 0;     // (measurement, BVHSPLIT: the TLAS's visits and the Tri4 leaves, summed)
        double                      m_ReflSplit[4] = {}, m_ReflTextured = 0, m_ReflTexturedFull = 0, m_ReflHitSplit[3] = {};     // (the hits' shading: bins, draws, relight)            // (measurement) the sharp trace, the trace, the hits' shading, the reconstruction: ms summed over the report's frames
        refl_report                 m_ReflReport;
        double                      m_ReflSum[4] = {};              // (the report's running sums: ms, rays, hits, visits)
        int                         m_ReflSumN = 0;
        double                      m_ReflPlanarSum = 0, m_ReflPlanarRough = 0, m_ReflIncompleteSum = 0;
        bool                        m_bReflTraceCycle = false;      // (XLION_REFL_BENCH=9: each report the next mode)
        tail_report                 m_TailReport;
        xgpu::buffer*               m_pTailRecords = nullptr;       // binding 14 of the lit pipelines this render: the view's records (SCREEN), else none
        xgpu::buffer*               TailBuffer( void ) noexcept     { return m_pTailRecords ? m_pTailRecords : &m_GIDummy; }
        // The materials' pipelines, shared by (fragment shader, the state the path uses, path): materials differ by their instances (textures)
        using pipeline_key = std::tuple<const void*, std::uint32_t, std::size_t>;
        struct shared_pipeline { xgpu::pipeline m_Pipeline; xgpu::pipeline_instance m_Globals; int m_nUsers = 0; };      // m_Globals: the texture-table materials' set 0 (the renderer's textures only)
        std::map<pipeline_key, shared_pipeline> m_SharedPipelines;
        static pipeline_key         PipelineKey        ( const material_slot& Material, std::size_t k )         noexcept;
        // Material's instance k on the shared pipeline (made by Build when it is new); nullptr when either could not be created
        xgpu::pipeline_instance*    makeInstance       ( material_slot& Material, std::size_t k, bool bShadowAtlas, const std::function<xgpu::device::error*(xgpu::pipeline&)>& Build ) noexcept;
        void                        releaseInstances   ( material_slot& Material )                              noexcept;
        xgpu::device::error*        buildMaterialPipeline( xgpu::pipeline& Pipeline, const material_slot& Material, geom_kind Kind, bool bShadow, bool bRecords = false, bool bGBuffer = false, bool bCutout = false, bool bPairsCut = false ) noexcept;
        std::uint8_t                TableSlots         ( const material_slot& Material ) const                  noexcept;
        xgpu::shader                m_StaticGeomGIVert, m_SkinGeomVert, m_GICaptureVert, m_StaticGeomGIRecordsVert, m_ShadowPairsCutVert;     // the material pipelines' vertex shaders
        void                        BindClusterStreams ( xgpu::cmd_buffer& Cmd, const cluster_geom& Geom )      noexcept;   // the core + optional streams (m_StaticGeomVD / m_SkinGeomVD)
        void                        processGICapture( xgpu::window& Window )                                    noexcept;

        // The GI's material capture (processGICapture): a mesh's surfels drawn through their slots' real material shaders into
        // m_GICaptureTex (each a 2 x 2 block: the albedo in the top half, the emission in the bottom), read back a few frames later into
        // the solver (gi::world::SetSurfelMaterial). One job at a time
        struct gi_capture_job
        {
            int                         m_GIId = -1;
            mesh_id                     m_Mesh;
            std::vector<material_id>    m_Materials;
            std::uint32_t               m_Slot = 0;             // the draw's instance slot (the constant material reads it)
            std::vector<int>            m_Order;                // placement -> surfel (sorted by material slot)
            bool                        m_bTriangles = false;   // the mesh's triangles m_First.. (else its surfels)
            std::uint32_t               m_First = 0;
            int                         m_Section = -1;         // GI sections: the section's surfels and triangles (-1: the mesh's m_pGI)
            xgpu::buffer                m_Data;
            std::uint64_t               m_Frame = 0;
            bool                        m_bRecorded = false;
            int                         m_MaskSlot = -1;        // >= 0: a masked material slot's opacity mask (gi::world::mask_texels_v^2 UV points; the mesh not read)
        };
        // The masked materials' opacity masks for the GI's rays (foliage_gi_occlusion_plan_2026-11-07.md): captured once a material (its key: index,
        // generation), then given to every GI instance and slot that uses it (SetSlotMask); the ones waiting for a capture
        std::unordered_map<std::uint64_t, std::vector<std::uint32_t>>  m_GIMaskCache;
        struct gi_mask_wait { int m_GIId; std::uint32_t m_Slot; std::uint64_t m_Key; };
        std::vector<gi_mask_wait>   m_GIMaskWaiting;
        xgpu::device::error*        buildMeshGI( mesh_slot& M, std::span<const xmath::fvec3> TriColors ) noexcept;
        xgpu::device::error*        createMeshGI( mesh_slot& M, std::span<const std::uint32_t> Data ) noexcept;      // the GPU buffer of PackMeshGI's data     // M.m_GIBuffer from M.m_pGI (+ its triangles' colors)
        static constexpr int        gi_capture_passes_v = 4;       // albedo, emission, F0's color, roughness + metallic (the last two: reflections' secondary hits)
        static constexpr int        gi_capture_w_v = 1024, gi_capture_h_v = 1024, gi_capture_max_v = (gi_capture_w_v / 2) * (gi_capture_h_v / (2 * gi_capture_passes_v));   // 65536 surfels
        std::deque<gi_capture_job>  m_GICaptures;
        bool                        m_bCapturesWaited = false;  // a capture's program was being made (processGICapture)
        int                         m_GICapturesQuiet = 0;      // frames since the captures were last pending (updateGI: XLION_GI_HOLD_CAPTURES)
        xgpu::texture               m_GICaptureTex;
        xgpu::buffer                m_GICaptureReadB;               // its texels copied in the capture's frame (Window.CopyTextureToBuffer), read ring frames later
        xgpu::renderpass            m_GICapturePass;
        xgpu::buffer                m_GICaptureVB, m_GICaptureIB;
        xgpu::pipeline              m_GIConstCapturePipeline;   // the constant material's capture (geom standard)
        xgpu::pipeline_instance     m_GIConstCaptureInstance;

        xgpu::device                m_Device;
        xgpu::vertex_descriptor     m_MeshVD;
        xgpu::vertex_descriptor     m_FullscreenVD;
        xgpu::pipeline              m_ForwardPipeline;
        xgpu::pipeline_instance     m_ForwardInstance;
        xgpu::pipeline              m_ForwardStandInPipeline;       // (grey, while the one above is being made)
        xgpu::pipeline_instance     m_ForwardStandInInstance;
        xgpu::vertex_descriptor     m_StaticGeomVD;                     // the core streams + the optional ones (dynamic strides): BindClusterStreams
        xgpu::pipeline              m_StaticGeomPipeline;
        xgpu::pipeline_instance     m_StaticGeomInstance;
        // The depth prepass (renderScenePass): the rigid clusters' depth, through the same vertex shader (the same positions) and no color,
        // before their shading - which then runs once a pixel, at the depth it wrote (LESS_OR_EQUAL). Its layout is m_StaticGeomPipeline's
        xgpu::pipeline              m_DepthPrepassPipeline;
        xgpu::pipeline_instance     m_DepthPrepassInstance;
        xgpu::pipeline              m_GPrePipeline, m_GPreRecordsPipeline;     // the G-buffer prepass: the CPU path's, the records' (GPU culling)
        xgpu::pipeline_instance     m_GPreInstance, m_GPreRecordsInstance;
        xgpu::pipeline              m_GPre2SPipeline;                  // (the CPU path's, culling nothing: double-sided opaque submeshes)
        xgpu::pipeline_instance     m_GPre2SInstance;
        xgpu::pipeline              m_GPreSkinPipeline;                // (skinned meshes: single sided, opaque)
        xgpu::pipeline_instance     m_GPreSkinInstance;
        // The GI gather from it (xlionrender_gi_gather_common.glsl; its instances are the views': render_view::m_GIClassifyInstance ...):
        // the classification (each half-size pixel's GI buffer as its depth), the passes (one a GI buffer, tested EQUAL)
        xgpu::pipeline              m_GIClassifyPipeline, m_GIGatherPipeline;
        xgpu::pipeline              m_TileClassifyPipeline;     // the tile pass's classification (XLION_TILE_CLASSIFY, A5.2)
        // Both phases of that pass draw in indirect runs: their vertex shader reads each draw's push constants from the view's record
        // buffer (xlionrender_static_geom_gi_records_vert.glsl, binding 12); the depth phase's pipeline is m_DepthPrepassPipeline's with it
        xgpu::pipeline              m_GIScreenDepthPipeline;
        xgpu::pipeline_instance     m_GIScreenDepthInstance;
        xgpu::buffer                m_StaticGeomUBO;        // the view block of both cluster vertex paths (details::ubo_geom_view)

        // Instance data (features/instances): a device-local buffer (persistent slots, then this frame's transient ones) kept up to
        // date by GPU copies from a CPU ring, one region of the ring per frame in flight
        static constexpr int        max_instances_v         = 65536;
        static constexpr int        max_transient_v         = 16384;
        static constexpr int        ring_frames_v           = 3;        // frames in flight (xGPU keeps resources 2 flips) + the one recorded
        static constexpr float      origin_grid_v           = 1024.0f;  // the instance buffer's origin snaps to this grid near the eye
        xgpu::buffer                m_InstanceBuffer;
        xgpu::buffer                m_InstanceRing;
        instance_slots              m_InstanceSlots;
        int                         m_RingUsed              = 0;        // entries of this frame's ring region already written
        int                         m_ParamRingUsed         = 0;        // vec4s of this frame's MaterialParams ring region already written
        int                         m_nSlotsWritten         = 0;        // persistent slots written this frame (getSlotsWritten)
        std::vector<std::uint32_t>  m_DrawSlot;             // per scene draw: its slot this frame (instance_slots::none_v: not drawn)
        std::vector<std::uint64_t>  m_SlotUser;             // per instance slot: the m_UserID of the draw that last had it (PickPixel)
        std::vector<std::uint8_t>   m_DrawChanged;          // per scene draw: its persistent slot is new or changed this render
        std::array<int, 8>          m_ChangeWhy{};          // (measurement, VSMEVENT: why casters changed this frame - slot moved, new, mesh, materials, gone, settled, hashed settled, hashed new)

        // Material parameters (plugins/xmaterial.plugin/documentation/material_contract.md, section 0): every material's block in one
        // device-local buffer (set 1 binding 9), a range per material; a new block goes into this frame's ring region (packed: the
        // region is much smaller than the buffer, what does not fit waits for the next frame) and is copied over by updateInstances.
        // EntityParams (binding 10): a 64 B entry per instance slot (draw::m_EntityParams), written with its instance entry: the same
        // ring entry index in its own ring, copied by the same regions.
        static constexpr int        max_material_params_v   = 262144;   // vec4s (4 MiB: 10k override materials of a 20-vec4 block)
        static constexpr int        param_ring_v            = 16384;    // vec4s a frame can write (256 KiB a ring region)
        xgpu::buffer                m_MaterialParams;
        xgpu::buffer                m_MaterialParamsRing;
        xgpu::buffer                m_EntityParams;
        xgpu::buffer                m_EntityParamsRing;
        OffsetAllocator::Allocator  m_ParamAlloc            { max_material_params_v };     // the materials' ranges (vec4s): O(1), freed ranges merge
        std::vector<std::pair<int, std::vector<float>>> m_ParamPending; // blocks not copied yet (first vec4, floats)

        // Surfel GI: the CPU world, draw id -> world instance, per draw this render's (first surfel in the light ring, level)
        static constexpr int        gi_light_region_v       = 1 << 17;  // surfels per frame at the start (a uvec4: the HL2 basis' colors in RGB9E5, the validity)
        int                         m_GIRegion              = gi_light_region_v;     // ... now: grown to the drawn surfels (updateGI; the Bistro in sections: 507k)
        struct gi_track
        {
            xmath::fmat4            m_L2W;
            const gi::surfel_mesh*  m_pMesh     = nullptr;
            std::uint64_t           m_GIStamp   = 0;                    // mesh_slot::m_GIStamp of the surfels it was added with
            std::uint64_t           m_Render    = 0;                    // the last render that drew it
            std::vector<material_id> m_Materials;                       // what its colors are captured from (a change: captured again)
            std::uint32_t           m_DrawSlot  = 0;                    // its draw's instance slot this frame (the reflections' hit shading: the capture's)
            std::vector<std::uint32_t> m_Moments;                       // its moments packed for the GPU (the last update's surfels repacked)
            std::uint32_t           m_MomentsReset = ~0u;               // gi::world::MomentsReset when they were packed (another: all again)
            int                     m_Offset    = -1;                   // its place in every frame slot of the rings (its mean, then its surfels): updateGI
            int                     m_Size      = 0;                    // its surfels
            std::array<bool, ring_frames_v> m_bFull{}, m_bMomFull{};    // a slot gets all of its light, its moments
            std::array<std::vector<int>, ring_frames_v> m_Pending, m_MomPending;   // the surfels a slot has not had since they changed
        };
        std::unique_ptr<gi::world>  m_pGIWorld;
        // The GI's GPU slice (methodology: 2 ms of the frame's 16): its steady cost (the GPU update and Show, measured while no relight is
        // owed, smoothed) and the relight's budget a frame, what the slice leaves (instance::updateGI)
        float                       m_GISliceMs = 2.0f;
        xgpu::timestamps            m_VoxTS;                        // experiment X1c: the voxels' rays, by their ms
        bool                        m_bVoxTS = false, m_bVoxTSTried = false, m_bVoxOn = false, m_bVoxTSPending = false;      // (Pending: a timed frame with static rays not read yet - C53)
        bool                        m_bAsyncVoxThisFrame = false;
        std::function<void()>       m_DeferredVox;
        void                        runDeferredVox( xgpu::window& Window ) noexcept;      // the voxel rays, recorded after the GI gather on the second queue (XLION_ASYNC=0: in place)
        double                      m_VoxRays = 16384.0;
        xmath::fvec3                m_VoxFwd{ 0.0f, 0.0f, 0.0f };
        std::chrono::steady_clock::time_point m_VoxTurned{};
        std::size_t                 m_VoxPixels = 0;
        std::uint32_t               m_VoxKey = 0;
        xgpu::timestamps            m_GISliceTS;                    // 0 before Submit, 1 after the probes, 2 before Show, 3 after it, 4 before the probes
        bool                        m_bGISliceTS = false, m_bGISliceTSTried = false;
        double                      m_GISteadyMs = -1;              // (-1: not measured yet)
        double                      m_GISteadyNoProbesMs = -1;      // the same without the probe grid's update (a relight frame skips it)
        int                         m_GIQuietFrames = 0;            // frames since a relight was owed (the timestamps read are a few frames old)
        std::vector<std::uint64_t>  m_GISliceNs;
        // The GI's sun shadow map (renderShadows): the whole level's GI geometry from the sun, ortho over its light-space box, drawn when the
        // sun turns or that box changes; the relight's sun visibility reads it (gi::gpu_trace::SetSunMap). XLION_GI_SUN_RAYS: shadow rays
        static constexpr int        gi_sun_map_v = 2048;
        float                       m_VSMLevelBand = 0.1f;          // the sun's shadow-level blend this frame (scene's sun_light::m_ShadowLevelBlend: the request pass and the shading)
        bool                        m_bGISunRays = xlionrender::Env("XLION_GI_SUN_RAYS") != nullptr;     // (tests, measurement: the shadow rays instead)
        xgpu::texture               m_GISunMap;
        xgpu::renderpass            m_GISunPass;
        bool                        m_bGISunMapMade = false, m_bGISunMapTried = false, m_bGISunMapValid = false;
        xmath::fmat4                m_GISunW2C = xmath::fmat4::fromIdentity();
        float                       m_GISunTexel = 0, m_GISunDepthPerMeter = 0;
        std::array<float, 9>        m_GISunKey{};                   // (the sun's direction and the box it was drawn for)
        xgpu::timestamps            m_GISunTimes;                   // (its draw's GPU time: GISUNMAP with XLION_GPU_TIMES)
        std::unique_ptr<gi::gpu_trace> m_pGITrace;              // G3: the GI's trace on the GPU (scene::gi_settings::m_bGPUTrace)
        bool                        m_bGITraceFailed = false;   // its Init failed: the CPU traces
        bool                        m_bGIToCPU = false, m_bGIToCPUAsked = false;     // the GPU turned off: its light read back first (updateGI)
        mutable std::string         m_GIDumpPath;               // DumpGI with the light on the GPU: written when it is read back (updateGI)
        mutable bool                m_bGIDumpAsked = false;
        std::chrono::steady_clock::time_point m_GIStart{};      // the first GI frame (the frame log's clock)
        std::unordered_map<std::uint32_t, int> m_GIIds;
        std::unordered_map<std::uint64_t, int> m_GISecIds;              // GI sections: (draw id << 16 | section) -> world instance
        struct gi_character      // (XLION_GI_CHARACTERS: a character's pieces in the GI's world, handed on when it leaves)
        {
            std::shared_ptr<const gi::character_pieces> m_pPieces;
            std::vector<int>            m_Ids;                          // per piece its world instance
            std::vector<xmath::fmat4>   m_Last, m_Seen;                 // where each piece is, and was when it last counted as moved
            std::uint32_t               m_Owner   = 0;                  // the draw's instance id
            std::uint64_t               m_Render  = 0;
            bool                        m_bHidden = false;
        };
        std::vector<gi_character>   m_GICharacters;
        std::uint32_t               m_GICharacterGen = 0;               // one more each frame a character in the rays moved
        std::vector<gi_track>       m_GITrack;                          // per world instance
        std::vector<std::pair<std::uint32_t, std::uint32_t>> m_DrawGI;  // per draw: offset, level (0xFFFFFFFF: none)
        std::vector<std::vector<std::pair<std::uint32_t, std::uint32_t>>> m_DrawGISec;     // GI sections: per draw, per section the same
        xgpu::buffer                m_GILightRing;
        xgpu::buffer                m_GIMomentRing;             // per surfel of m_GILightRing: gi::moment_texels_v uints (half mean, half mean^2) - ponytail: 48 MB host-visible, size it to the scenes if it matters
        // The rings the draws do not read now: while the GPU traces (its Show writes every surfel, every frame) the rings are device-local -
        // host-visible memory written by the GPU and read by every pixel's GI read cost the Bistro 1.9 ms of Show alone - and these the
        // host-visible pair the CPU world writes into (swapped in when the CPU takes over). Made at the first switch, dropped when the region grows
        xgpu::buffer                m_GILightOther, m_GIMomentOther;
        int                         m_GIOtherRegion = 0;
        bool                        m_bGIRingsLocal = false;
        xgpu::buffer                m_GIDummy;                          // bound as GIMesh for meshes without surfels
        xgpu::buffer                m_WhiteColorStream;                 // one RGBA8 white: the COLOR0 stream of a cluster geom without colors (stride 0)
        xgpu::buffer                m_NoUV1Stream;                      // one float2 marker (mb_input_definition_full.vert: the shaders read UV0): the UV1 stream of a cluster geom without one (stride 0)
        std::uint64_t               m_GIRender = 0;
        double                      m_GIOverheadMs = 0;         // the GI's main-thread work in updateGI outside gi::world::Update (the upload), smoothed: its allowance's pre-charge
        struct gi_frame { std::uint64_t m_Frame; gi::world::stats m_Stats; double m_SceneGpuMs = -1; };     // (SceneGpuMs: the scene pass' GPU time, getGPUTimes: -1 not known)
        static constexpr std::size_t gi_frame_log_v = 1200;     // about 20 s at 60 FPS
        std::vector<gi_frame>       m_GIFrames;                 // DumpGIFrames
        double                      m_GILoadMsAcc = 0;
        int                         m_GIAllocTop = 0;                   // the places in a slot of the rings (gi_track::m_Offset): the top, the free blocks
        std::vector<std::pair<int, int>> m_GIFree;
        gi::world::stats            m_GIStats;
        void                        MakeGITrace     ( const scene& Scene ) noexcept;      // m_pGITrace, when the scene wants it and there is none
        void                        updateGI        ( xgpu::window& Window, const scene& Scene, const xmath::fvec3& Eye, float ProjScale ) noexcept;

        // Shadow casters by persistent slot: what they were the last time they were seen, so an unchanged caster costs a compare,
        // not a hash, and a caster that stops being drawn is found from the list of the last render's slots
        struct slot_caster
        {
            xmath::fbbox            m_World;
            mesh_id                 m_Mesh;
            std::uint64_t           m_MaterialsHash = 0;
            std::uint64_t           m_BoxedHash     = 0;        // its clusters left out as boxes (renderShadows' BoxedHash): the shadow changes with them
            std::uint64_t           m_Seen          = 0;
            bool                    m_bValid        = false;
            std::uint64_t           m_ChangedPass   = 0;        // the shadow pass it last changed in (a mover until static_frames_v later)
        };
        std::vector<slot_caster>    m_SlotCasters;
        std::vector<std::uint32_t>  m_CasterSlots, m_CasterSlotsPrev;
        std::uint64_t               m_ShadowPassCount       = 0;
        std::vector<xmath::fbbox>   m_DrawWorld;            // per scene draw: its world bounds this frame (computed with the shadow casters)
        struct visible_draw { const mesh_slot* m_pMesh; std::uint32_t m_Material; std::uint32_t m_iDraw; };
        std::vector<visible_draw>   m_Visible;              // this view's visible draws, sorted by state
        // The half-resolution GI read's header (renderScenePass)
        static constexpr int        screen_header_v         = 8;        // the half-resolution GI buffers' header entries (xlionrender_gi_gather_frag.glsl)
        // The GI gather's (renderScenePass): this frame's table (xlionrender_gi_gather_common.glsl), its region's first uint in the
        // view's ring, the GI buffers its passes read (a pass each, by index)
        std::vector<std::uint32_t>                  m_GatherTable;
        std::uint32_t                               m_GatherTableBase = 0;
        std::vector<const xgpu::buffer*>            m_GatherBuffers;
        // Milestone A (milestone_a_impl_2026-11-13.md): the movers' probe blocks - a skinned draw keeps its block (by its instance id) while it is seen
        struct mover_block { std::uint64_t m_Key = 0; std::uint64_t m_Seen = ~0ull; float m_Origin[3]{}, m_Lo[3]{}, m_Hi[3]{}; bool m_bNew = false; };
        std::array<mover_block, 64>                 m_MoverBlocks{};
        std::chrono::steady_clock::time_point       m_MoverAt{};
        // GPU culling (features/cull): the main view's opaque rigid clusters with a material, culled into runs of indirect draws - a run a bind
        // state (records pipeline, material, geometry, GI buffer), a prepass run a geometry (m_pInstance null). XLION_NO_GPU_CULL=1: the CPU path
        struct cull_run { xgpu::pipeline_instance* m_pInstance; material_slot* m_pMat; const cluster_geom* m_pGeom; xgpu::buffer* m_pGI; std::uint32_t m_First = 0, m_Max = 0; };
        std::unique_ptr<gpu_cull>                   m_pCull;                // null: not supported (drawIndirectCount)
        std::vector<gpu_cull::candidate>            m_CullCandidates, m_CullCandidatesLast;     // (Last: last frame's - the list goes up only when it changed, A39)
        std::vector<gpu_cull::lod_group>            m_CullGroups, m_CullGroupsLast;             // (the LOD groups: the GPU picks the LOD, A39 S3)
        std::vector<cull_run>                       m_CullRuns;
        std::vector<std::uint8_t>                   m_CullPrepass;          // per run: a prepass run
        struct cull_frozen { bool m_bValid = false; std::size_t m_nRuns = 0; std::uint32_t m_Second = 0; bool m_bPass2 = false; } m_CullFrozen;   // the last cull (m_bFreezeCull)
        xmath::fvec3                                m_CullPrevEye{ 0, 0, 0 }, m_CullPrevFwd{ 0, 0, 0 };     // the last cull's camera (a cut: gpu_cull::WantOcclusion)
        std::map<std::tuple<const void*, const void*, const void*, const void*>, std::uint32_t> m_CullRunOf;
        std::vector<std::uint32_t>                  m_CullSubBase;          // per scene draw: its submeshes' first flag in m_CullSub (~0: none)
        std::vector<std::uint8_t>                   m_CullSub;              // 1: the submesh is culled on the GPU (the CPU loops leave it)
        int                         m_nDrawsRendered        = 0;
        // The editor's view of huge meshes (m_bBoxesOnly, m_FrameBudgetMs): planClusters, updateBudget
        void                        planClusters    ( const scene& Scene, const xmath::fvec3& Eye, const frustum& Frustum ) noexcept;
        void                        updateBudget    ( void ) noexcept;
        struct cluster_pick { float m_Priority; std::uint32_t m_iSkip; std::uint32_t m_nIndices; std::uint32_t m_iDraw; std::uint32_t m_iCluster; const cluster_geom* m_pGeom; };
        std::vector<cluster_pick>   m_ClusterPicks;
        std::vector<wire_box>       m_NotDrawn;             // the last scene pass's boxes of what it did not draw
        static constexpr std::uint8_t cluster_culled_v = 1, cluster_boxed_v = 2;
        std::vector<std::uint8_t>   m_ClusterSkip;          // per cluster of each visible cluster draw (from m_ClusterBase): 0 drawn, cluster_culled_v outside the view, cluster_boxed_v its box
        std::vector<std::uint32_t>  m_ClusterBase;          // per scene draw: its first entry in m_ClusterSkip (~0: not planned, every cluster drawn)
        std::vector<std::uint64_t>  m_ClusterPlanKey;       // per scene draw planned: its mesh and entity, so the next frame's renderShadows (before the plan) finds it is the same draw
        double                      m_IndexAllowance        = 0;        // indices a frame may draw (0: no limit)
        std::uint64_t               m_IndicesVisible        = 0;        // the indices of the clusters in the view, last scene pass
        std::chrono::steady_clock::time_point m_LastRender{};
        double                      m_BudgetWindowMs        = 0;        // the frames since the allowance was last decided on
        int                         m_BudgetWindowFrames    = 0;
        budget_stats                m_BudgetStats;
        int                         m_nSceneBinds           = 0;
        xmath::fvec3                m_Origin                {};
        bool                        m_bOriginSet            = false;
        std::uint64_t               m_InstanceFrame         = ~0ull;
        int                         m_TransientCount        = 0;
        xgpu::vertex_descriptor     m_SkinGeomVD;
        xgpu::pipeline              m_ToneMapPipeline;
        xgpu::pipeline              m_BlitPipeline;
        xgpu::texture               m_WhiteTexture;
        // The sun's shadow mask's target (R32_UINT: the visibility in 16 bits, a hash of the prepass depth in 16 - the materials read it where
        // their own depth hashes the same: shaders/xlionrender_sun_mask_frag.glsl), the size of the largest main view it serves; a view
        // larger shades inline. Every lit pipeline samples it in slot 11 (the dummy without it)
        xgpu::renderpass            m_SunMaskClear;                     // (its first use: a clear - in the read layout before any draw samples it)
        bool                        m_bSunMaskCleared = false;
        xgpu::texture               m_SunMaskTex, m_SunMaskDummy;      // (the dummy: 1 x 1 R32_UINT - slot 11's format whatever the instance)
        xgpu::texture               m_SunMaskNew;                      // the mask pass's target: copied into m_SunMaskTex after it (the pass reads last frame's there)
        static constexpr int        sun_mask_w_v = 3840, sun_mask_h_v = 2160;
        xgpu::shader                m_DefaultMaterialFrag, m_DefaultMaterialGBFrag;     // (CreateDefaultMaterial: its HDR fragment and its G-buffer variant)

        // Shadows (features/shadows): the atlas (16 bits: the sun's page pool on the left, the local pages' part on the right),
        // its passes (a clear for its first use, then load), the tile clear, the casters' depth pipelines per vertex path (float
        // mesh, rigid, skin), the scratch the local maps' casters render into and the remap from it into the atlas
        shadows::setup                          m_ShadowSetup;
        xgpu::texture                           m_ShadowAtlas;
        xgpu::renderpass                        m_ShadowClearPass, m_ShadowPass;
        xgpu::pipeline                          m_ShadowClearPipeline;
        xgpu::pipeline_instance                 m_ShadowClearInstance;
        std::array<xgpu::pipeline, 3>           m_ShadowPipeline;
        std::array<xgpu::pipeline_instance, 3>  m_ShadowInstance;
        xgpu::pipeline                          m_ShadowPairsPipeline;      // RIGID clusters through the pairs' records (xlionrender_shadow_pairs_vert.glsl)
        xgpu::pipeline_instance                 m_ShadowPairsInstance;
        xgpu::pipeline                          m_ShadowSkinPagesPipeline;  // SKIN movers into all their mover pages, a draw a cluster (xlionrender_shadow_skin_pages_vert.glsl)
        xgpu::pipeline_instance                 m_ShadowSkinPagesInstance;
        xgpu::buffer                            m_SkinPagesBuffer;          // (its pages: world -> clip, the atlas fold - a frame's region of the ring)
        xgpu::buffer                            m_SkinPagesList;            // (its page lists: a skinned draw's pages, contiguous)
        static constexpr int                    skin_pages_v      = 4096;   // pages a frame
        // (XLION_SH_MOVER_MAPS, G1c prototype - gpu_driven_plan_2026-11-07.md: a skinned mover's sun shadow from a map of its own, one orthographic
        // tile of mover_map_texels_v at the sun pool's bottom, not from mover pages; the shading reads the list after the page tables)
        static constexpr int                    mover_map_texels_v = 256;
        struct mover_map { float m_X0, m_Y0, m_Size, m_Z0, m_ZRange, m_AtlasX, m_AtlasY, m_Who; bool isFine( void ) const noexcept { return int(m_Who) & 1; } };      // (m_Who: twice its draw, + 1 a sharp one: fine_lamp_texels_v)
        std::vector<mover_map>                  m_MoverMaps;        // this frame's (renderShadows), read by vsmTableBase
        // (the lamps' likewise: a skinned mover and a shadowed lamp reaching it, a perspective tile of lamp_map_texels_v toward it in the two rows above the
        // sun's maps; the shading reads them by the lamp's light slot - xlionrender_local_lights.glsl LocalLampMaps)
        static constexpr int                    lamp_map_texels_v  = 128;
        struct lamp_map { float m_Axis[3], m_R[3], m_U[3], m_TanHalf, m_A, m_B, m_Near, m_AtlasX, m_AtlasY; std::uint32_t m_Slot; };        // (m_Slot: the light slot, << 16 the draw, the top bit a sharp one)
        // (a sharp one a lamp for the characters near the camera, of what the picture shows of them, in a row above the others - none in a small atlas)
        static constexpr int                    fine_lamp_texels_v = 512;
        int                                     fineLampRows( void ) const noexcept { return sunAtlasHeight() >= 4096 ? fine_lamp_texels_v : 0; }
        std::vector<std::uint32_t>              m_NearSkins;        // the characters near the camera last frame (their instance slots)
        std::vector<lamp_map>                   m_LampMaps;         // this frame's, sorted by light slot (localTableBase)
        int                                     MoverMapRows( void ) const noexcept { return m_bMoverMaps ? mover_map_texels_v + 2 * lamp_map_texels_v + fineLampRows() : 0; }
        bool                                    m_bMoverMaps = xlionrender::Env("XLION_SH_MOVER_MAPS") != nullptr;     // (tests: set it, then configureVSM with a pool short of the atlas by mover_map_texels_v)
        static constexpr int                    skin_page_list_v  = 65536;  // list entries a frame
        std::unique_ptr<shadow_pairs>           m_pShadowPairs;             // null: not supported (drawIndirectCount)
        pairs_report                            m_PairsReport;
        xgpu::buffer                            m_ShadowUBO;
        // The sun's virtual pages: the CPU side, the request pass (its frame data a ring slot each, its bits and counters zeroed and copied
        // back a ring late), each ring slot's windows (to decode its requests), this frame's table in the cell ring (written once a frame)
        shadows::vsm                            m_VSM;
        xgpu::shader                            m_VSMRequestShader;
        xgpu::compute                           m_VSMRequest;
        xgpu::buffer                            m_VSMFrames, m_VSMReq, m_VSMReqHost, m_VSMZeros;
        xgpu::timestamps                        m_VSMTimes;                 // the request pass's GPU time
        xgpu::timestamps                        m_VSMRenderTimes;           // the sun's pages' rendering GPU time
        struct vsm_pages_rendered { std::uint64_t m_Frame = ~0ull; int m_nPages = 0; };
        std::array<vsm_pages_rendered, ring_frames_v> m_VSMRenderPages{};   // a ring slot's frame and the sun pages it rendered (m_VSMPageCost)
        // The sun pages' GPU time as fixed + a page x pages (C37: a frame that renders any page pays the skinned casters' draw into the atlas once,
        // ~0.19 ms on Bistro Game, the pages ~2 us each - time / pages mixed them). A least-squares line over the frames, exponentially forgotten
        struct page_cost_fit
        {
            double m_N = 0, m_T = 0, m_NN = 0, m_NT = 0; bool m_bAny = false;
            void Add( double n, double t ) noexcept { constexpr double a = 0.05; if( !m_bAny ) { m_N = n; m_T = t; m_NN = n * n; m_NT = n * t; m_bAny = true; return; } m_N += (n - m_N) * a; m_T += (t - m_T) * a; m_NN += (n * n - m_NN) * a; m_NT += (n * t - m_NT) * a; }
            double PageMs( void ) const noexcept { const double Var = m_NN - m_N * m_N; return Var > 1.0 ? std::max((m_NT - m_N * m_T) / Var, 1e-4) : m_N > 0 ? std::max(m_T / m_N, 1e-4) : 0.05; }      // (one page count only: no slope - time / pages)
            double FixedMs( void ) const noexcept { const double Var = m_NN - m_N * m_N; return Var > 1.0 ? std::max(m_T - PageMs() * m_N, 0.0) : 0.0; }
        };
        page_cost_fit                           m_VSMPageCost   {};         // (renderShadows: the frame's page budget from it)
        xgpu::buffer*                           m_pGatherRefS = nullptr, *m_pGatherRefA = nullptr;     // the ground truth's buffers this frame (XLION_GI_REF)
        xgpu::buffer*                           m_pGatherClip   = nullptr;  // experiment X1: the clipmap the gather reads this frame (XLION_GI_CLIP)
        float                                   m_LODProjScale  = 0;        // the main view's pixels per unit at distance 1 (its LOD pick: renderScenePass)
        struct { int m_nGroups[4] = {}; int m_nLODs = 0; float m_MinError[4] = { 1e30f, 1e30f, 1e30f, 1e30f }; } m_LODReport;
        skin_lod_report                            m_SkinLODReport;                // the main view's LOD groups by their pick this frame (LOD 0, 1, 2, 3+)
        int                                     m_ShadowInstantTris = 300000;       // a scene with at most this many triangles: its sun shadows within the frame (setShadowInstantTris; XLION_SH_INSTANT_TRIS)
        float                                   m_ShadowPagesMs = 1.3f;     // the pages' share of the shadows' 2.0 ms slice (methodology 3: request pass, bounds, the locals' in the rest, and the pages' spread around their mean cost: 1.6 let 7 of 12.6k Bistro frames pass 2.0); 0: no frame budget
        std::array<shadows::vsm::snapshot, ring_frames_v> m_VSMSnap{};
        std::vector<shadows::vsm::key>          m_VSMRequests;
        std::vector<std::uint32_t>              m_VSMGot;                   // (the request readback's copy, kept: a frame's room)
        std::vector<std::uint32_t>              m_VSMTable;
        std::uint64_t                           m_VSMTableFrame = ~0ull;
        int                                     m_VSMTableBase  = 0;
        vsm_report                              m_VSMReport;
        int  vsmBitUints( void ) const noexcept { return (m_VSM.getSetup().TableEntries() + 31) / 32; }
        int  vsmReqUints( void ) const noexcept { return vsmBitUints() + 32 + 2 * m_VSM.getSetup().TableEntries(); }      // bits, counters, depth ranges
        // The sun's part of the shadow atlas (from its left): the pages' pool, 8192 x 4096;
        // the local lights' part is to its right
        // renderShadows' light-space boxes of the casters, kept between frames (with the world boxes and the light basis they were of)
        std::vector<shadows::lbox>              m_CasterLight;
        std::vector<xmath::fbbox>               m_CasterLightWorld;
        std::array<xmath::fvec3, 3>             m_CasterLightBasis{};
        std::vector<shadow_pairs::candidate>    m_PairCandidates;           // (the pairs' candidates, kept: their room)
        std::uint32_t                           m_PairLODs = 0;             // (A39: every sun page LOD seen so far - the list keeps them, so it stays the same frame to frame)
        std::vector<int>                        m_PairLit;                  // (A39: every local light that has had pages - likewise)
        int                                     m_VSMSoftLevels = 0;        // the coarser levels the request pass asks for too (contact-hardening)
        static constexpr std::uint64_t          static_frames_v = 4;        // a caster unchanged this many shadow passes is static (in the sun's pages), else a mover
        int  sunAtlasWidth( void ) const noexcept { return m_ShadowSetup.m_SunPoolWidth > 0 ? m_ShadowSetup.m_SunPoolWidth : 2 * shadows::atlas_tiles_v * m_ShadowSetup.m_ClipmapTileSize; }
        int  sunAtlasHeight( void ) const noexcept { return m_ShadowSetup.m_SunPoolHeight > 0 ? m_ShadowSetup.m_SunPoolHeight : 2 * shadows::atlas_tiles_v * m_ShadowSetup.m_ClipmapTileSize; }
        void vsmRequestPass( xgpu::window& Window, render_view& View, const xmath::fmat4& W2C, const xmath::fvec3& Eye ) noexcept;
        int  vsmTableBase( void ) noexcept;
        // The local lights' shadow pages (P1d, features/shadows/xlionrender_shadow_local_pages.h): their request pass (a ring slot each, with
        // the light slots' generations of then) and this frame's table in the cell ring
        shadows::local_pages                    m_LocalPages;
        std::vector<shadows::local_pages::key>  m_LocalRequests;
        std::vector<std::uint32_t>              m_LocalGot, m_LocalTable;
        std::uint64_t                           m_LocalTableFrame = ~0ull;
        int                                     m_LocalTableBase  = 0;
        xgpu::shader                            m_LocalRequestShader;
        xgpu::compute                           m_LocalRequest;
        xgpu::buffer                            m_LocalFrames, m_LocalReq, m_LocalReqHost;
        std::array<std::array<std::uint32_t, max_local_lights_v>, ring_frames_v> m_LocalReqGen{};
        std::array<bool, ring_frames_v>         m_LocalReqValid{};
        local_report                            m_LocalReport;
        int  localBitUints( void ) const noexcept { return (shadows::local_pages::max_faces_v * shadows::local_pages::face_entries_v + 31) / 32; }
        int  localTableBase( void ) noexcept;
        void localRequestPass( xgpu::window& Window, const scene& Scene, render_view& View, const xmath::fmat4& W2C, const xmath::fvec3& Eye ) noexcept;
        bool requestStage( render_view& View, stage::plan& Plan, const char* pStage, const stage::desc& BuiltIn, const char* pKernel, xgpu::compute& Kernel, const char* pRecorded
                         , const std::array<xgpu::buffer*, 3>& Buffers, std::array<const char*, 3> Names, const std::uint32_t (&Push)[8] ) noexcept;      // (render graph: a shadow request pass as a stage)
        struct prev_caster { xmath::fbbox m_World; std::uint64_t m_First; };       // (m_First: the shadow pass the key first appeared in)
        std::unordered_map<std::uint64_t, prev_caster> m_PrevCasters;   // last frame's casters (key -> world bounds), to find what changed
        int                                     m_nShadowTilesRendered = 0;
        double                                  m_SplitShadowMs = 0, m_SplitProbesMs = 0;     // (measurement: the shadow passes alone, the probes + planar - XLION_FRAME_CSV)
        struct { int m_CpuDraws, m_CpuCasters, m_IndirectDraws, m_IndirectMax, m_PageClears; std::int64_t m_CpuTris; } m_ShadowDrawStats{};     // (measurement: the shadow pass's commands a frame - XLION_FRAME_CSV)
        bool                                    m_bShadowAtlasReady    = false;         // stands in for the shadow map until shadows exist
        xgpu::buffer                m_LightUBO;

        // The environment probe (features/environment; shaders/xlionrender_environment*.glsl): the sky into an octahedral source, the
        // source prefiltered into a roughness atlas, the split-sum DFG table. Lit pipelines bind the atlas and the table at samplers
        // 8 and 9 (0-7: the shadow atlas and the material's textures, padded with white).
        static constexpr int        lit_samplers_v          = 14;           // + 10: the probe atlas, 11: the sun's shadow mask, 12: its contact shadow, 13: the fog's grid for glass
        static constexpr int        env_source_size_v       = 256;
        static constexpr int        env_dfg_size_v          = 64;
        static constexpr int        env_source_levels_v     = 6;            // the source pyramid: 256 .. 8 (filtered importance sampling)
        std::array<xgpu::texture, env_source_levels_v>    m_EnvSource;
        std::array<xgpu::renderpass, env_source_levels_v> m_EnvSourcePass;
        std::array<xgpu::pipeline_instance, env_source_levels_v> m_EnvDownsampleInstance;      // [k]: level k from level k-1 (0 unused)
        xgpu::texture               m_EnvAtlas, m_EnvDFG;
        xgpu::renderpass            m_EnvAtlasPass, m_EnvDFGPass;
        xgpu::pipeline              m_EnvSkyPipeline, m_EnvPrefilterPipeline, m_EnvDFGPipeline, m_EnvDownsamplePipeline;
        xgpu::pipeline_instance     m_EnvSkyInstance, m_EnvPrefilterInstance, m_EnvDFGInstance;
        std::uint64_t               m_EnvKey                = 0;            // the sky the atlas holds (0: none yet)
        xgpu::pipeline              m_EnvCubemapPipeline;                   // a cubemap texture (scene::sky::m_pCubemap) into the source
        xgpu::pipeline_instance     m_EnvCubemapInstance;
        xgpu::pipeline              m_MaskPipeline[3];                      // the selection's mask: the casters' vertex paths with the mask's fragment (renderOutline)
        xgpu::pipeline              m_OutlineCompositePipeline;             // the outline over the tone-mapped image
        xgpu::pipeline              m_DebugViewPipeline;                    // DebugView: an image in place of the frame (xlionrender_debug_view_frag.glsl)
        bool                        m_bOutlineReady = false;
        xgpu::vertex_descriptor     m_OutlineVD;                            // the outline mesh: position and normal
        xgpu::pipeline              m_OutlinePipeline;                      // the editor's outline shader (xlionrender_outline_obb_*), drawn over the scene after it
        xgpu::pipeline_instance     m_OutlineInstance;
        xgpu::pipeline              m_SkyBackgroundPipeline;                // the cubemap as the background (scene::sky::m_bVisible)
        xgpu::pipeline_instance     m_SkyBackgroundInstance;
        const xgpu::texture*        m_pSkyBackground        = nullptr;      // the cubemap m_SkyBackgroundInstance binds
        const xgpu::texture*        m_pEnvCubemap           = nullptr;      // the cubemap m_EnvCubemapInstance binds
        xmath::fvec3                m_EnvMean               { 0, 0, 0 };    // the cubemap's mean color (the GI's sky)
        std::array<xmath::fvec3, 16> m_EnvOct               {};             // and its coarsest prefiltered level, 4 x 4 (gi::lights::m_SkyOct)
        bool                        m_bEnvOct               = false;
        std::uint64_t               m_EnvMeanFrame          = 0;            // the frame it was prefiltered in (0: read)
        bool                        m_bEnvDFGReady          = false;
        bool                        m_bEnvOn                = false;
        float                       m_EnvIntensity          = 0;
        // Reflection probes: an 8x4 atlas of the sky layout's slots (the nearest probe_slots_v probes are resident), 6 capture views
        // (128^2) for the probe being captured, the cube -> octahedral pass into the environment source (then the sky's pyramid and
        // prefilter, into the probe's slot)
        static constexpr int        probe_face_size_v       = 128;
        static constexpr int        probe_slots_v           = 32;
        static constexpr int        probe_slots_x_v         = 8;
        int                         m_ProbeSlots            = probe_slots_v;   // resident probes at most (0: setup::m_bProbes false)
        struct probe_state
        {
            std::uint64_t           m_Key       = 0;        // the probe it holds (position, box)
            std::uint64_t           m_LightKey  = 0;        // the lights it saw: the local lights reaching its box, sun, sky, ambient
            int                     m_Slot      = -1;       // its slot in the atlas (-1: not resident)
            bool                    m_bValid    = false;    // captured since it got its slot
            bool                    m_bDirty    = true;
        };
        xgpu::texture               m_ProbeAtlas;
        xgpu::renderpass            m_ProbeAtlasClearPass, m_ProbeAtlasPass;
        bool                        m_bProbeAtlasReady      = false;
        std::array<render_view, 6>  m_CaptureViews;
        render_view                 m_PlanarView;                   // reflections' planar view (renderPlanar): the scene mirrored in scene::m_ReflectionPlane, the screen tail's size
        xgpu::shader                m_PlanarMipsShader;             // its pyramid (shaders/xlionrender_refl_planar_mips_comp.glsl): the pass, the levels, its parameters a ring slot each
        xgpu::compute               m_PlanarMips;
        xgpu::buffer                m_PlanarMipsBuffer, m_PlanarParams;
        int                         m_PlanarLevels = 0;
        static constexpr int        refl_boxes_v = 64;              // the reflection pass's parameters: the boxes of the drawn things the GI's BVH does not hold (a ray crossing one: PREFIX_INCOMPLETE)
        bool                        m_bPlanarOn = false;            // (this frame's: the reflection pass resolves its records from it)
        int                         m_PlanarWhy = 1;                // (diagnostics: 0 on, 1 off, 2 its view, 3 no GI world, 4 no floor under the eye, 5 the oblique plane)
        xmath::fvec4                m_PlanarPlane { 0, 0, 0, 0 };   // (its plane this frame, unit normal: the scene's or the floor found under the eye)
        xgpu::pipeline              m_CubeToOctPipeline;
        xgpu::pipeline_instance     m_CubeToOctInstance;
        std::vector<probe_state>    m_ProbeStates;                      // per scene probe
        std::vector<int>            m_ProbeOrder;                       // this scene pass' captured probes, innermost first
        std::vector<xmath::fbbox>   m_ProbeBoxes;
        int                         m_ProbeCapturing        = -1;       // the probe being captured
        int                         m_ProbeNextFace         = 0;
        int                         m_nProbeCaptures        = 0;
        std::vector<xmath::fbbox>   m_FrameChanged;                     // this frame's changed caster bounds (shadows), for the probes
    public:
        // At most this many probe faces are captured per frame (a probe needs 6; Flax does 1)
        int                         m_ProbeFacesPerFrame    = 1;
        // Completed probe captures so far (tests)
                      int                  getProbeCaptures( void ) const                                       noexcept { return m_nProbeCaptures; }
                      const xgpu::texture& getProbeAtlas( void ) const                                          noexcept { return m_ProbeAtlas; }
        // How many times the environment's atlas was (re)built (tests: a static sky builds it once)
                      int                  getEnvironmentBuilds( void ) const                                   noexcept { return m_nEnvBuilds; }
                      const xmath::fvec3&  getEnvironmentMean  ( void ) const                                   noexcept { return m_EnvMean; }     // a cubemap sky's mean color (the GI's sky)
        // The prefiltered environment atlas (tests read it back)
                      const xgpu::texture& getEnvironmentAtlas( void ) const                                    noexcept { return m_EnvAtlas; }
    private:
        int                         m_nEnvBuilds            = 0;

        // The local lights and their cells: host-visible storage buffers, a region per frame in flight, written per render
        static constexpr int        max_lights_v            = 4096;
        static constexpr int        light_region_v          = 4 * max_lights_v;    // a frame's lights: the main view + probe capture faces
        static constexpr int        max_cell_uints_v        = light_cells::levels_v * light_cells::level_cells_v * light_cells::header_uints_v + 2 * 262144;     // the start
        int                         m_CellStride            = max_cell_uints_v;    // a frame's region of the cell ring (grows: beginCellFrame)
        int                         m_CellNeed              = 0;                   // the largest a frame needed that did not fit
        void                        beginCellFrame( std::uint64_t Frame ) noexcept;
        xgpu::buffer                m_LightRing;
        xgpu::buffer                m_CellRing;
        light_cells                 m_LightCells;
        std::vector<light_cells::light> m_CellLights;
        struct emitter_light { xmath::fvec3 m_Pos, m_Normal, m_Radiance; float m_Area, m_Radius; };
        std::vector<emitter_light>      m_EmitterLights;                    // the GI's emitters as lights (m_bEmitterLights), made again when its generation changes
        std::uint64_t                   m_EmitterLightsGen  = 0;
        int                             m_EmitterLightsMaxUsed = 0;
        int                             m_nEmittersLeftOut  = 0;
        int                             m_nEmittersMerged   = 0;                    // folded into their neighbours (over m_EmitterLightsMax)
        void                            refreshEmitterLights( bool bOn ) noexcept;
        int                         m_LightRingUsed         = 0;
        int                         m_CellRingUsed          = 0;
        std::uint64_t               m_LightFrame            = ~0ull;
        std::uint32_t               m_LightSeed             = 0;
        double                      m_LightBuildMs          = 0;
        double                      m_LightBuildGpuMs       = 0;
        int                         m_LightCellBase         = 0;                   // the last render's cells in the cell ring
        std::vector<std::uint32_t>  m_CellInput;                                   // the GPU build's input (light_cells::GPUInput)
        xgpu::buffer                m_CellScratch;                                 // the GPU build's lists and input (device-local; grows)
        int                         m_CellScratchUints      = 0;
        std::uint64_t               m_CellScratchKey        = 0;                   // what the scratch's lists were built from (light_cells::Key; 0: nothing)
        std::uint32_t               m_CellScratchBound      = 0;
        int                         m_nCellBuilds           = 0;                   // GPU builds run (a render with the same lights and windows reuses the last)
        xgpu::shader                m_LightCellsShader;
        xgpu::compute               m_LightCellsCompute;
        xgpu::timestamps            m_LightCellsTimes;
        bool                        m_bLightCellsTimed      = false;
        int                         m_LightCellUints        = 0;
        light_mode                  m_LightModeUsed         = light_mode::EXACT;
        light_stats                 m_LightStats;
        xgpu::buffer                m_MaterialUBO;
        xgpu::buffer                m_FullscreenVB;
        xgpu::buffer                m_FullscreenIB;
        xgpu::timestamps            m_Timestamps;
        cpu_times                   m_CPUTimes;
        std::vector<mesh_slot>      m_Meshes;
        std::vector<material_slot>  m_Materials;
        std::vector<std::uint64_t>  m_TimestampNs;
        gpu_times                   m_LastGPUTimes          = {};         // (getLastGPUTimes)
        std::uint64_t               m_GPUTimesSerial        = 0;          // counts the timings getGPUTimes read (whoever asked: the ledger records each once)
        bool                        m_bReady        = false;
    };
}

#endif

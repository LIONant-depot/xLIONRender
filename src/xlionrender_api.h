#ifndef XLIONRENDER_API_H
#define XLIONRENDER_API_H
#pragma once

// The only two functions xLION.exe calls on this DLL directly (ordinary compile-time import-lib
// linking, not GetProcAddress - these have a fixed, always-present signature, unlike the ECS
// component/system set the self-registration entry points in xlionrender_plugin_entry.cpp handle).
// Init/Draw are the host's own turn: Init sets up the device once; Draw fires once per frame, from
// the host's own render callback, after the ECS's turn (system::OnUpdate, compiled into this same
// DLL) already collected what to draw via the renderer's internal Submit - see
// xlionrender_renderer.h's own comment for that split. Named XLIONRENDER_API (not XECS_API - that
// name is specific to the ECS's own cross-DLL symbols, this is a different, render-specific boundary).
#include "dependencies/xGPU/source/xGPU.h"
#include "dependencies/xmath/source/xmath.h"
#include "xlionrender_view.h"
#include "dependencies/xGPU/source/Tools/xgpu_view.h"
#include <cstdint>
#include <limits>

#if defined(XLIONRENDER_BUILD_SHARED)
    #if defined(XLIONRENDER_EXPORTS)
        #define XLIONRENDER_API __declspec(dllexport)
    #else
        #define XLIONRENDER_API __declspec(dllimport)
    #endif
#else
    #define XLIONRENDER_API
#endif

namespace xanimation { struct live_clip; }

namespace xlionrender
{
    XLIONRENDER_API bool Init (xgpu::device& Device) noexcept;

    // The renderer's latest note for the person (a second Fog or Smoke in a level; xlionrender_env.h UserNotice): its count, which grows
    // with each new note, and its text. Here, not inline: the note is kept in this DLL, and an inline function's static has one copy per module
    XLIONRENDER_API std::uint32_t LatestNotice (const char** ppText) noexcept;

    // ViewportW/H (pixels) size the selected entity's outline width in screen space - see
    // xlionrender_renderer.h's own comment on the outline pass.
    // pWorld: the xecs::game_mgr::instance whose entities to draw (each open Level has its own).
    XLIONRENDER_API void Draw (const void* pWorld, xgpu::cmd_buffer& CmdBuffer, const xmath::fmat4& W2C, float ViewportW, float ViewportH, view View = view::SCENE, const roles* pRoles = nullptr) noexcept;

    // CPU ray-pick against every rendered entity's transform box (xeditor_tools::picking, shared
    // with xskeleton.plugin's own bone picking) - closest hit wins. MaxT caps the ray so a closer
    // ground/grid hit can occlude entities behind the floor without a GPU ID buffer. Returns
    // xecs::component::entity::invalid_entity_v (0xFFFFFFFFFFFFFFFF) as raw m_Value on a miss, so the
    // host never needs to include xecs.h just to call this; it already keys its own scene entity maps
    // (m_RuntimeToLocal) by this same raw value.
    XLIONRENDER_API std::uint64_t Pick(const void* pWorld, const xmath::fvec3& Origin, const xmath::fvec3& Dir, float MaxT = std::numeric_limits<float>::max(), view View = view::SCENE, const roles* pRoles = nullptr) noexcept;

    // The entity (raw xecs::component::entity::m_Value, or invalid_entity_v for none) to draw with an
    // outline this frame - the host calls this once per frame with its own current selection.
    XLIONRENDER_API void SetSelectedEntity(std::uint64_t EntityValue) noexcept;

    // The same four calls as a pure virtual interface that a COPY of this DLL hands out (xlionrender_editor.cpp, factory CreateEditorName): the editor calls the copy that belongs to the copy of the core
    // its world is in, found by the name of that module (GetProcAddress), instead of importing these functions - an import is bound to the one DLL the exe was linked with. Everything that crosses is
    // the host's (xgpu, xmath) or a world address / raw entity value, never an xecs type. Release() frees it.
    struct xRenderEditor
    {
        static constexpr std::uint32_t kVersion = 23;               // 23: LiveClips; 22: BlitScene and ReleaseScene take the view (the Game window has its own renderer); 21: ReleaseScene (a hidden Level's renderer gives its GPU memory back); 20: OverlaySource (a copy of the image an overlay draws over); 19: OverlayJitter (the TAA jitter of the depth an overlay is tested against); 18: EditPost (the post chain's edits: bypass, insert, remove, move); 17: DescribePost (the post chain: recipe, parameters, expanded passes); 16: DescribeGraph (the render graph's last frame: the editor's view); 15: PickPixel's distance; 14: PickPixel (the G-buffer prepass's id under the mouse); 13: view_options::m_bPathTraced (the path traced ground truth on a Level); 12: view_options::m_bNoGPUCull / m_bNoGPUOcclusion / m_bFreezeCull (GPU cluster culling), DescribeScene's GPUCull lines; 11: OldMaterials, UpgradeOldMaterials (old files' MeshMaterial into the Mesh's slots); 10: NotDrawnBoxes and view_options::m_bBoxesOnly / m_FrameBudgetMs (huge meshes: drawn as their boxes, or as many clusters as a frame budget allows); 9: GITraceMs and view_options::m_GITraceAllowanceMs (the host's shared GI allowance); 8: EntityBox (an entity's box in the world: the editor's selection outline and the camera's frame); 7: SetViewOptions (the editor's GI view, not saved); 6: DumpGI (the GI's surfels to a file); 5: RenderScene, BlitScene, DescribeScene (the world's Meshes and lights through the forward renderer); 4: DrawRoles, PickRoles, DescribeRoleDraw (editing in context: context scenes drawn faded, never picked); 3: Draw and Pick say which view asks
        virtual std::uint32_t Version() const noexcept = 0;
        virtual void          Release() noexcept = 0;
        virtual bool          Init(xgpu::device& Device) noexcept = 0;
        virtual void          Draw(const void* pWorld, xgpu::cmd_buffer& CmdBuffer, const xmath::fmat4& W2C, float ViewportW, float ViewportH, view View) noexcept = 0;
        virtual std::uint64_t Pick(const void* pWorld, const xmath::fvec3& Origin, const xmath::fvec3& Dir, float MaxT, view View) noexcept = 0;
        virtual void          SetSelectedEntity(std::uint64_t EntityValue) noexcept = 0;
        // What the layout of the Text of an entity is (lines, glyphs, the box of the text, or why there is none yet: the font is not loaded), as lines of text written to pOut (at most Capacity
        // bytes, zero ended). Returns the length written, or -1 when the entity has no Text. Version 2.
        virtual int           DescribeText(const void* pWorld, std::uint64_t EntityValue, char* pOut, int Capacity) noexcept = 0;
        // What the last draw of the Texts did (labels and glyphs sent, draw calls made, labels dropped for lack of room), written like DescribeText. Returns the length written. Version 2.
        virtual int           DescribeTextDraw(char* pOut, int Capacity) noexcept = 0;
        // Draw and Pick with the roles of the entities of the world in this editing session (xlionrender::roles: the context is drawn first and faded, never picked; the hidden are not drawn nor picked). The host
        // owns the arrays for the call. Draw and Pick above are these with no roles. Version 4.
        virtual void          DrawRoles(const void* pWorld, xgpu::cmd_buffer& CmdBuffer, const xmath::fmat4& W2C, float ViewportW, float ViewportH, view View, const roles& Roles) noexcept = 0;
        virtual std::uint64_t PickRoles(const void* pWorld, const xmath::fvec3& Origin, const xmath::fvec3& Dir, float MaxT, view View, const roles& Roles) noexcept = 0;
        // The box of an entity in the world (the box Pick tests): its center, its rotation and its half extents. A Mesh: its geometry's bounds placed by the entity; a primitive: its
        // unit box scaled. False when it has none (a light, a text, an entity that is not there). Version 8.
        virtual bool          EntityBox(const void* pWorld, std::uint64_t EntityValue, xmath::fvec3& Center, xmath::fquat& Rotation, xmath::fvec3& HalfExtents) noexcept = 0;
        // What the last draw did with the roles (items of the context, items of the document, whether the fade was drawn), written like DescribeTextDraw. Returns the length written. Version 4.
        virtual int           DescribeRoleDraw(char* pOut, int Capacity) noexcept = 0;
        // The world's Meshes, lights and Environment through the forward renderer (xlionrender::instance: shadows, probes, GI) into the world's own
        // W x H view, with pOverlay drawn over the tone-mapped image with the scene's depth (the host's grid). Records render passes: call while the
        // frame is built, before the UI is rendered; then BlitScene from a render callback of the viewport. Version 5.
        using overlay_fn = void (*)(xgpu::cmd_buffer& CmdBuffer, void* pUser) noexcept;
        virtual void          RenderScene(const void* pWorld, xgpu::window& Window, xgpu::tools::view& Camera, int W, int H, view View, overlay_fn pOverlay, void* pUser, const roles* pRoles) noexcept = 0;
        virtual void          BlitScene(const void* pWorld, xgpu::cmd_buffer& CmdBuffer, view View) noexcept = 0;
        // What the last RenderScene of the world had (Meshes, drawn, waiting for their resources, material slots on the constant material, lights), written like DescribeTextDraw. Version 5.
        virtual int           DescribeScene(const void* pWorld, char* pOut, int Capacity) noexcept = 0;
        // The GI's surfels of the world's last RenderScene to a CSV file (positions, the solver's light, the shown light, validity, albedo). Returns the surfels written, -1: no GI or no file. Version 6.
        virtual int           DumpGI(const void* pWorld, const char* pPath) noexcept = 0;
        // The world's viewing choices from now on (view_options: the GI view of an editor's viewport, on top of its Environment). Version 7.
        virtual void          SetViewOptions(const void* pWorld, const view_options& Options) noexcept = 0;
        // The main-thread time the world's GI used in its last RenderScene, all of it (Phase 6b). Version 9.
        virtual float         GITraceMs(const void* pWorld) noexcept = 0;
        // What the world's last RenderScene did not draw the inside of (view_options::m_bBoxesOnly, m_FrameBudgetMs): its boxes, at most MaxBoxes of them into pOut (the most
        // important first), for the host to draw as lines. Returns how many there are (more than MaxBoxes: the rest were not copied). Version 10.
        virtual int           NotDrawnBoxes(const void* pWorld, wire_box* pOut, int MaxBoxes) noexcept = 0;
        // Old files' material data (a MeshMaterial, the Mesh's deprecated Materials list): the entities the world's last RenderScene found with it, at most MaxEntities
        // into pOut; returns how many there are. UpgradeOldMaterials moves one entity's into its Mesh's own slots (Override Materials) and empties the old data:
        // true when it did (the host then removes the MeshMaterial and marks the entity changed), false while its materials load. Version 11.
        virtual int           OldMaterials(const void* pWorld, std::uint64_t* pOut, int MaxEntities) noexcept = 0;
        virtual bool          UpgradeOldMaterials(const void* pWorld, std::uint64_t EntityValue) noexcept = 0;
        // What the world's last RenderScene drew at pixel (X, Y) of its W x H view, from the G-buffer prepass's id target: the entity (raw
        // m_Value), or invalid_entity_v - nothing there (the sky), or no prepass. Exact per pixel (a merged street, a skinned character); a
        // light, a text, a gizmo draw no id: the host's ray Pick for those. Synchronous (a click). Version 14.
        // pDistance (may be null): the picked surface's distance to the eye - the host lets what its ray pick finds in front of it win (a lamp). Version 15
        virtual std::uint64_t PickPixel(const void* pWorld, int X, int Y, float* pDistance) noexcept = 0;
        // The ray pick without the Meshes (they are PickPixel's): the primitives, texts and lamps before MaxT. Version 15
        virtual std::uint64_t PickNoMeshes(const void* pWorld, const xmath::fvec3& Origin, const xmath::fvec3& Dir, float MaxT, view View) noexcept = 0;
        // The render graph's declarations of the world's last RenderScene (rg::graph::Text: a line per error, scope and access, fields split
        // by tabs). Returns the whole text's length (copied up to Capacity - 1, zero ended): call again with more room if it is larger;
        // -1: no such world. Call between frames. Version 16
        virtual int           DescribeGraph(const void* pWorld, char* pOut, int Capacity) noexcept = 0;
        // The post chain of the world's view (post::Describe: its nodes, parameters with their effective values, the passes it expands to and
        // whether each ran last frame), as DescribeGraph returns text. Version 17
        virtual int           DescribePost(const void* pWorld, char* pOut, int Capacity) noexcept = 0;
        // An edit of the world's post chain, all or nothing (post::Edit: "bypass <node> <0|1>", "insert <gap> <type>", "remove <node>",
        // "move <node> <to>"; "insertable <gap>" lists the types an insert there accepts). The reply (ok, or why not) as DescribeGraph's
        // text; true: applied. The chain lives on the world's view until the render graph resource owns it. Version 18
        virtual bool          EditPost(const void* pWorld, const char* pEdit, char* pOut, int Capacity) noexcept = 0;
        // The TAA jitter (NDC: W2C = T(jitter) * the un-jittered one) the world's last RenderScene drew its depth with: an overlay drawn without it (lines must
        // not shimmer) is depth-tested against a depth half a pixel off - xeditor_tools::grid matches it per pixel. Version 19.
        virtual xmath::fvec2  OverlayJitter(const void* pWorld) noexcept = 0;
        // The tone-mapped image as it was just before the overlays of the world's last RenderScene (display-encoded RGBA8, the view's size), for an
        // overlay to read what it draws over: the grid's lines are what they draw over + a step, wrapped. Null before the first overlay. Version 20.
        virtual const xgpu::texture* OverlaySource(const void* pWorld) noexcept = 0;
        // The overlay callback runs twice a frame: 0 (draw only the grid's fill), then the copy (OverlaySource), then 1 (everything else). Version 20.
        virtual int           OverlayPhase(const void* pWorld) noexcept = 0;
        // Frees the world's scene renderer (its views, GI, shadow atlas, probes, meshes: ~0.9 GB on the example's levels) until the next RenderScene
        // makes it again - the host calls it for a Level whose view has not been drawn for a while (a hidden tab). Version 21.
        virtual void          ReleaseScene(const void* pWorld, view View) noexcept = 0;
        // What the characters of the running world play right now, at most Max of them into pOut (xanimation_live_clips.h). Returns how many were
        // written. The world notes it only while it is asked at least once a second. Version 23.
        virtual int           LiveClips(const void* pWorld, xanimation::live_clip* pOut, int Max) noexcept = 0;
    };

    constexpr const char* kCreateEditorName = "XLionRender_CreateEditor";
    using pfn_create_editor = xRenderEditor* (*)() noexcept;
}

#endif // XLIONRENDER_API_H

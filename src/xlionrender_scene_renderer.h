#ifndef XLIONRENDER_SCENE_RENDERER_H
#define XLIONRENDER_SCENE_RENDERER_H
#pragma once

// One world's forward renderer (xlionrender::instance): the Level's Meshes, lights and Environment (xlionrender_scene_components.h) become a
// scene snapshot each frame, drawn into this world's own render_view; the host blits that into its viewport. Owned by the world's render system
// (xlionrender_system.h), so every open Level has its own.
//
// Resources come from the resource system of the core this DLL is bound to (xlioncore::resources::GetResource): the GeomStatic's GPU buffers
// become a mesh of the renderer (referenced, not copied), a MaterialInstance its material (the Material's HDR shader + the instance's textures).
// A resource not loaded yet is asked for again next frame; until then a mesh is not drawn and a material slot draws with the constant material.
// ponytail: renderer meshes/materials are kept until the world closes (a recompiled resource is a new pointer: a new entry); evict when it shows.
#include <map>
#include <mutex>
#include "xlionrender_instance.h"
#include "xlionrender_scene_components.h"
#include "scene/xlionrender_material_overrides.h"
#include "dependencies/xLIONCore/src/resources/xlioncore_resources_api.h"

#include "plugins/xtexture.plugin/source/xtexture_xgpu_rsc_loader.h"
#include "plugins/xmaterial.plugin/source/xmaterial_xgpu_rsc_loader.h"
#include "plugins/xmaterial_instance.plugin/source/xmaterial_instance_xgpu_rsc_loader.h"
#include "plugins/xrender_graph.plugin/source/xrender_graph_bundle.h"       // (the RenderGraph's runtime form: the post chain a Level's view runs)
#include "plugins/xmaterial.plugin/source/xmaterial_runtime.h"
#include "plugins/xmaterial.plugin/source/xmaterial_xlionrender.h"
#include "plugins/xmaterial_instance.plugin/source/xmaterial_instance_runtime.h"
#include "plugins/xgeom_static.plugin/source/xgeom_static_xgpu_rsc_loader.h"
#include "plugins/xgeom_static.plugin/source/xgeom_static_xgpu_runtime.h"
#include "plugins/xskeleton.plugin/source/xskeleton_xgpu_rsc_loader.h"
#include "plugins/xanim_package.plugin/source/xanim_package_xgpu_rsc_loader.h"
#include "dependencies/xGPU/source/Tools/editors/xgpu_editor_anim_pose.h"     // the pose of a skeleton at a clip's time (the skin editor's preview poses it the same way)
#include "dependencies/xAnimation/source/xanimation.h"                         // K0: the animation library poses the skeleton too (XLION_ANIM), bit for bit the same arithmetic
#include "dependencies/xAnimation/source/adapters/xanimation_resources.h"
#include "dependencies/xLIONCore/src/physics/xlioncore_ragdoll_api.h"
#include "xlionrender_primitive.h"
#include "xlionrender_way.h"
#include "dependencies/xprim_geom/source/xprim_geom.h"                         // (AddPrimitive: the shapes the old overlay drew)
#include "dependencies/xLIONCore/src/transform/xlioncore_hierarchy.h"
#include "xlionrender_anim_pose.h"                                          // (K0c) the pose stack: sample, transition, warp, ground, foot lock, look-at          // an active Ragdoll poses the skeleton from its bodies
#if __has_include("xprofile.h")
    #include "xprofile.h"
#else
    #define XPROFILE_SCOPE(NAME)
    #define XPROFILE_GPU_SCOPE(TARGET, NAME)
#endif
#include <cstdlib>
#include <cstring>

#include "dependencies/xLIONRender/src/xlionrender_env.h"
#include <cstdio>
#include <unordered_map>
#include <chrono>
#include <unordered_set>

namespace xlionrender
{
    struct scene_renderer : anim_poser       // (K0c: the poser is shared with the Animation system, which poses once per update; this one poses what it did not)
    {
        const anim_poser*                               m_pUpdated = nullptr;           // (K0c: the world's Animation system's poser, set by the render system each frame)
        const std::uint64_t                             m_Serial = [] { static std::atomic<std::uint64_t> N{0}; return ++N; }();   // (this renderer's own number: the trace's world; an address is reused by the next world)
        instance                                        m_Renderer;
        render_view                                     m_View;
        scene                                           m_Scene;
        bool                                            m_bReady    = false;
        bool                                            m_bFailed   = false;
        // per loaded geometry (keyed by its address while it lives - DropReplacedMeshes: a geometry replaced lets it go): the renderer's mesh, and
        // the reference it was asked by (what it resolves to now)
        struct geom_mesh { mesh_id m_Id; std::uint64_t m_Ref = 0; };
        std::unordered_map<const void*, geom_mesh>      m_Meshes;
        // Primitives (AddPrimitive): one mesh per shape (a capsule: one per size - its caps stay round, as the old overlay's vertex shader made them)
        std::unordered_map<std::uint64_t, mesh_id>      m_PrimMeshes;
        struct made_material { material_id m_Id; std::vector<const void*> m_From; };     // m_From: the instance, its material, its textures it was made from
        std::unordered_map<std::uint64_t, made_material> m_Materials;  // per material instance (instance guid)
        std::uint64_t                                   m_RenderGraph = 0;              // the Environment's RenderGraph (instance; 0: the built-in post chain)
        std::uint64_t                                   m_AppliedRenderGraph = ~0ull;   // the one the view's post chain came from, and its loaded bundle (a recompile: another)
        const void*                                     m_pAppliedPost = nullptr;
        std::uint32_t                                   m_UpdateCount = 0;              // xlioncore::resources::UpdateCount when the materials were last checked
        instance_ids                                    m_InstanceIds;                  // per drawn entity: its draw's instance id
        std::unordered_set<std::uint64_t>               m_StaleReported;                // the instances E_LAYOUT_STALE was said for (once each)
        std::unordered_map<std::uint64_t, int>          m_SourceTries;                  // an instance whose textures did not load: the times it was asked (MaterialSources' bAllowMissing)
        // The Meshes' "Override materials": the entity slots' own materials (shared when equal, copy on write), per (entity, slot) the one it
        // draws with and the frame it last did (a slot not drawn for a frame lets it go)
        material_overrides                              m_Overrides;
        // (m_Check: what the slot's material was made from - its instance's own material, which a compile replaces, and the slot's overrides
        // as written - so a frame that changed neither returns it without resolving them again; 0: resolve)
        struct override_slot { material_overrides::slot m_Slot; std::uint32_t m_Frame = 0; std::uint64_t m_Check = 0; };
        std::unordered_map<std::uint64_t, override_slot> m_OverrideSlots;
        std::uint32_t                                   m_Frame = 0;

        struct stats
        {
            int m_Meshes = 0, m_Drawn = 0, m_Waiting = 0, m_Lights = 0, m_bSun = 0, m_Materials = 0, m_ConstantSlots = 0, m_GIMeshes = 0;
            int m_PosedByUpdate = 0;     // (K0c: skinned meshes whose pose the Animation system made this frame)
        };
        double                                          m_GILoadPartMs[3] = { 0, 0, 0 };   // the first uses: decode (main), surfels (worker), renderer (main) (Phase 7)
        struct gi_load
        {
            std::atomic<bool> m_bDone{ false }; bool m_bOk = false; double m_WorkerMs = 0; gi::surfel_mesh m_Surfels; std::vector<std::uint32_t> m_Packed;
            std::vector<instance::gi_section_in> m_Sections;                                     // xgeom_static version 7: the GI in sections (m_Surfels: the whole geometry, no surfels)
            std::vector<std::uint16_t> m_ClusterSection; std::vector<int> m_ClusterVertexDelta;
        };
        std::unordered_map<const void*, std::shared_ptr<gi_load>>  m_GILoads;      // Phase 7: the surfels being made on a worker, per geometry
        double                                          m_TotalGILoadMs = 0;           // every geometry's surfels made ready so far (DescribeScene)
        std::unordered_map<const void*, int>            m_GIBaked;
        // The Skinned Meshes, per entity: its bones' skinning matrices in a buffer per frame in flight (written without waiting), each with its
        // renderer mesh (a mesh reads its bones from one buffer); let go when the entity is not drawn for a while (Begin)
        static constexpr int                            skin_frames_v = 3;      // (instance::ring_frames_v: the frames in flight and the one recorded)
        struct skinned_entity
        {
            const void*                         m_pGeom  = nullptr;
            int                                 m_nBones = 0;
            std::vector<xmath::fmat4>           m_Last;             // last frame's skinning matrices (each buffer: this frame's, then these - the motion)
            std::array<xgpu::buffer, skin_frames_v> m_Bones;
            std::array<mesh_id, skin_frames_v>  m_Mesh;
            std::uint32_t                       m_Frame  = 0;
            std::vector<bool>                   m_BoundBone;        // the bones its bounds follow: those inside its bind box at rest (not a camera target's, an effect root's)
            xmath::fbbox                        m_Box;              // where it was drawn last, in the world (EntityBox: what F frames)
            float                               m_Margin = 0;       // how far its mesh reaches past those bones at rest (each side, the largest)
        };
        std::unordered_map<std::uint64_t, skinned_entity> m_Skinned;
        std::unordered_map<const void*, std::shared_ptr<gi::character_load>> m_GIPieces;     // per skinned geometry (XLION_GI_CHARACTERS); let go with its last user (Begin)
        std::unordered_map<const void*, std::vector<std::vector<xanimation::sole_point>>> m_Soles;      // per skinned geometry: the undersides of its feet (recordings only)
        std::vector<xmath::fmat4>                       m_PoseWorlds, m_SkinMatrices, m_CheckWorlds;
        xanimation::pose                                m_RdPose;                       // (scratch: a ragdoll's local pose)
        std::vector<xanimation::rigid>                  m_RdAnim, m_RdOut;
        std::vector<float>                              m_RdScale;
        std::uint64_t                                   m_AnimChecked = 0, m_AnimMismatch = 0;     // XLION_ANIM=check
        xgpu::device*                                   m_pDevice = nullptr;
        std::unordered_set<const void*>                 m_OutlineMade;  // per geometry: its outline mesh given to the renderer (made the first time it is the selected one)      // per geometry: its surfels given to the renderer (1), or it has none (0)
        stats                                           m_Stats;

        bool Init(xgpu::device& Device) noexcept
        {
            if (m_bReady || m_bFailed) return m_bReady;
            if (m_Renderer.Init(Device)) { m_bFailed = true; return false; }
            m_pDevice = &Device;
            m_bReady = true;
            return true;
        }

        // The renderer's mesh of a geometry (null: the geometry is not loaded yet)
        const mesh_id* MeshOf(const geom_static_ref& Ref) noexcept
        {
            if (Ref.empty()) return nullptr;
            auto* pGeom = static_cast<xgeom_static::xgpu::geom*>(xlioncore::resources::GetResource(geom_static_type_guid_v.m_Value, Ref.m_Instance.m_Value));
            if (!pGeom) return nullptr;
            auto [It, bNew] = m_Meshes.try_emplace(pGeom);
            if (bNew && m_Renderer.CreateClusterGeom(It->second.m_Id, MakeClusterGeom(*pGeom))) { m_Meshes.erase(It); return nullptr; }
            if (bNew) It->second.m_Ref = Ref.m_Instance.m_Value;
            // GI on: the surfels the GeomStatic compiler baked, with the rays' structures built from the geometry's CPU copy, the first time.
            // Phase 7: the geometry's arrays are copied here; it is decoded, and its surfels, the rays' BVH, the read grid and the GPU
            // buffer's data are made on a worker (0.6 s for the Police building, all of it on the main thread before); when they are
            // ready the buffer is made here and they go to the renderer. Until then the
            // mesh has no surfels: it draws with the declared fallback (the scene's ambient)
            if (m_Scene.m_GI.m_bEnable && !m_GIBaked.contains(pGeom))
            {
                const auto Ms = [](std::chrono::steady_clock::time_point A) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - A).count(); };
                auto& P = m_GILoads[pGeom];
                const auto T0 = std::chrono::steady_clock::now();
                if (!P)
                {
                    P = std::make_shared<gi_load>();
                    auto Copy = std::make_shared<gi::geom_gi_copy<xgeom_static::xgpu::geom>>(*pGeom);
                    m_GILoadPartMs[0] += Ms(T0);                               // (where a first use goes) the geometry's arrays copied, here
                    gi::Scheduler().SubmitLambda(xscheduler::str_v<"GI mesh">, [P, Copy]() noexcept
                    {
                        const auto T1 = std::chrono::steady_clock::now();
                        gi::FromXGeomStatic(P->m_Surfels, *Copy);              // decoded on the worker too
                        if (!Copy->getGISections().empty())                    // over one GI mesh's cap: its sections (gi_chunks_plan.md)
                        {
                            std::vector<gi::loaded_section> L;
                            P->m_bOk = gi::SectionsFromXGeomStatic(P->m_Surfels, *Copy, L, P->m_ClusterSection, P->m_ClusterVertexDelta);
                            std::printf("GI sections loaded: %s, %zu sections, %.0f ms\n", P->m_bOk ? "ok" : "FAILED", L.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - T1).count()); std::fflush(stdout);
                            for (auto& S : L)
                            {
                                if (S.m_Surfels.m_ReadTable.empty()) S.m_Surfels.BuildReadGrid();
                                auto Packed = PackMeshGI(S.m_Surfels, {}, {});
                                P->m_Sections.push_back({ std::move(S.m_Surfels), std::move(Packed), S.m_nOwned, std::move(S.m_Ghosts) });
                            }
                            P->m_WorkerMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - T1).count();
                            P->m_bDone.store(true, std::memory_order_release);
                            return;
                        }
                        P->m_bOk = gi::SurfelsFromXGeomStatic(P->m_Surfels, *Copy) && P->m_Surfels.m_Levels[0].size() < 0xFFFF;
                        if (P->m_bOk && P->m_Surfels.m_ReadTable.empty()) P->m_Surfels.BuildReadGrid();
                        if (P->m_bOk) P->m_Packed = PackMeshGI(P->m_Surfels, {}, {});             // the GPU buffer's data too
                        P->m_WorkerMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - T1).count();
                        P->m_bDone.store(true, std::memory_order_release);
                    });
                }
                else if (P->m_bDone.load(std::memory_order_acquire))
                {
                    m_GILoadPartMs[1] += P->m_WorkerMs;                        // the surfels and the rays' structures, on the worker
                    const bool bGI = P->m_bOk && (P->m_Sections.empty() ? !m_Renderer.SetMeshGI(It->second.m_Id, std::move(P->m_Surfels), std::move(P->m_Packed))
                                                                         : !m_Renderer.SetMeshGISections(It->second.m_Id, std::move(P->m_Sections), std::move(P->m_ClusterSection), std::move(P->m_ClusterVertexDelta)));
                    m_GILoadPartMs[2] += Ms(T0);                               // handed to the renderer (its GPU buffers), here
                    m_GIBaked[pGeom] = bGI;
                    m_GILoads.erase(pGeom);
                }
                const double LoadMs = Ms(T0);                                  // the main thread's part
                m_TotalGILoadMs += LoadMs;
                m_Renderer.NoteGILoad(LoadMs);
            }
            if (auto G = m_GIBaked.find(pGeom); G != m_GIBaked.end()) m_Stats.m_GIMeshes += G->second;
            return &It->second.m_Id;
        }

        // A geometry replaced (compiled again, or a background load taking over): what was made from the old one goes - its mesh reads the
        // old one's buffers, and the old address, once freed, can be a later geometry's, which must not find it. The geometry's reference
        // resolves to something else now: its mesh, GI and outline are made again from the new one when next asked for.
        // (Only a replacement frees a geometry mid-session - xlioncore's resource cache holds every loaded one - and each one moves UpdateCount)
        void DropReplacedMeshes() noexcept
        {
            int nDropped = 0;
            for (auto It = m_Meshes.begin(); It != m_Meshes.end();)
            {
                if (xlioncore::resources::GetResource(geom_static_type_guid_v.m_Value, It->second.m_Ref) == It->first) { ++It; continue; }
                m_Renderer.DestroyMesh(It->second.m_Id);
                m_GIBaked.erase(It->first);
                m_GILoads.erase(It->first);         // (a GI job still running keeps its own copy of the geometry)
                m_OutlineMade.erase(It->first);
                It = m_Meshes.erase(It);
                ++nDropped;
            }
            if (nDropped) { std::printf("Renderer: %d mesh(es) of replaced geometries dropped, %zu left\n", nDropped, m_Meshes.size()); std::fflush(stdout); }
        }

        // The renderer's material of a material instance (invalid: not loaded yet, or it does not resolve - the slot draws with the constant material)
        material_id MaterialOf(std::uint64_t MIInstance) noexcept
        {
            if (MIInstance == 0) return {};
            if (auto It = m_Materials.find(MIInstance); It != m_Materials.end()) return It->second.m_Id;
            std::vector<const void*> From;
            if (!MaterialSources(MIInstance, From, AllowMissing(MIInstance))) return {};
            auto* pMI  = static_cast<xmaterial_instance::rt*>(const_cast<void*>(From[0]));
            auto* pMat = static_cast<xmaterial::rt*>(const_cast<void*>(From[1]));
            std::vector<xgpu::texture*> Textures;
            if (pMat->m_Flags.m_bSamplersFrom1) Textures.push_back(nullptr);    // a graph material has no slot-0 entry in its list: its textures are samplers 1..
            for (auto& E : pMI->getTextures())
            {
                if (!pMat->m_Flags.m_bSamplersFrom1 && &E == pMI->getTextures().data()) { Textures.push_back(nullptr); continue; }    // slot 0: the renderer's shadow atlas
                Textures.push_back(static_cast<xgpu::texture*>(const_cast<void*>(From[1 + Textures.size()])));
            }
            // An instance compiled against another layout than the material has now (the material was compiled again, the instance not yet): its block would be read
            // wrong, so the slot draws with the constant material until the instance is rebuilt (documentation/material_contract.md section 5)
            if (pMI->m_LayoutHash != pMat->m_LayoutHash)
            {
                if (m_StaleReported.insert(MIInstance).second) std::fprintf(stderr, "E_LAYOUT_STALE: material instance %016llX was compiled against another layout than its material\n", static_cast<unsigned long long>(MIInstance));
                return {};
            }
            material_id Id;
            if (Textures.empty() || m_Renderer.CreateMaterial(Id, pMat->getShaderHDR(), Textures, xmaterial::RenderState(pMat->m_Render, pMI->m_DoubleSided), { pMI->m_pParams, pMI->m_BlockBytes / 4u }, pMat->m_Flags.m_bTextureTable)) return {};
            if (pMat->getShaderTile().m_Private) (void)m_Renderer.SetMaterialTile(Id, pMat->getShaderTile());
            if (pMat->getShaderGBuffer().m_Private) (void)m_Renderer.SetMaterialGBuffer(Id, pMat->getShaderGBuffer());     // (the screen tail's thin G-buffer)
            m_Materials[MIInstance] = { Id, std::move(From) };
            return Id;
        }

        // An entity slot's material with its overrides (the instance's own when it overrides nothing): the instance as material_overrides needs it
        material_id OverrideOf(std::uint64_t Entity, std::size_t iSlot, std::uint64_t MIInstance, const std::vector<mesh_param>& Params) noexcept
        {
            if (Params.empty() || MIInstance == 0) return MaterialOf(MIInstance);
            auto& S = m_OverrideSlots[(Entity << 8) ^ iSlot];
            S.m_Frame = m_Frame;
            const material_id Base = MaterialOf(MIInstance);
            if (!Base.isValid()) return {};
            std::uint64_t Check = 14695981039346656037ull;
            const auto Mix = [&](const void* p, std::size_t n) { for (std::size_t i = 0; i < n; ++i) { Check ^= static_cast<const std::uint8_t*>(p)[i]; Check *= 1099511628211ull; } };
            Mix(&Base, sizeof(Base));
            for (const auto& P : Params)
            {
                Mix(&P.m_ID, sizeof(P.m_ID));
                if (P.m_ID == 0) Mix(P.m_Name.data(), P.m_Name.size());
                Mix(&P.m_X, sizeof(float) * 4);
                if (!P.m_Texture.empty())                                                           // (the texture as loaded: a compile replaces it)
                {
                    const void* pTex = xlioncore::resources::GetResource(texture_type_guid_v.m_Value, P.m_Texture.m_Instance.m_Value);
                    Mix(&pTex, sizeof(pTex));
                }
            }
            Check |= 1;
            if (S.m_Check == Check) return S.m_Slot.m_Id;

            std::vector<const void*> From;
            if (!MaterialSources(MIInstance, From, AllowMissing(MIInstance))) return {};
            auto* pMI  = static_cast<xmaterial_instance::rt*>(const_cast<void*>(From[0]));
            auto* pMat = static_cast<xmaterial::rt*>(const_cast<void*>(From[1]));
            if (pMI->m_LayoutHash != pMat->m_LayoutHash) return {};
            std::vector<xgpu::texture*> Textures;
            if (pMat->m_Flags.m_bSamplersFrom1) Textures.push_back(nullptr);
            for (auto& E : pMI->getTextures())
            {
                if (!pMat->m_Flags.m_bSamplersFrom1 && &E == pMI->getTextures().data()) { Textures.push_back(nullptr); continue; }
                Textures.push_back(static_cast<xgpu::texture*>(const_cast<void*>(From[1 + Textures.size()])));
            }
            if (Textures.empty()) return {};

            // What the overrides address (the material's parameters) and the overrides themselves, by id (a name alone: found here), in id order
            std::vector<material_param> Info;
            for (const auto& P : pMat->getParams()) Info.push_back({ .m_ID = P.m_ID, .m_Type = material_param::type(P.m_Type), .m_ByteOffset = P.m_ByteOffset, .m_Slot = P.m_Slot });
            std::vector<param_override> Overrides;
            for (const auto& P : Params)
            {
                const auto Ps = pMat->getParams();
                auto It = P.m_ID ? std::ranges::find_if(Ps, [&](const auto& I) { return I.m_ID == P.m_ID; }) : Ps.end();       // by id, else by name (set by name; renamed)
                if (It == Ps.end() && !P.m_Name.empty()) It = std::ranges::find_if(Ps, [&](const auto& I) { return P.m_Name == I.m_Name; });
                if (It == Ps.end()) continue;                                                       // (no such parameter any more)
                const auto* pInfo = &*It;
                param_override O{ .m_ID = pInfo->m_ID, .m_V = { P.m_X, P.m_Y, P.m_Z, P.m_W } };
                if (xmaterial::param_type(pInfo->m_Type) == xmaterial::param_type::TEXTURE)
                {
                    auto* pTex = P.m_Texture.empty() ? nullptr : static_cast<xgpu::texture*>(xlioncore::resources::GetResource(texture_type_guid_v.m_Value, P.m_Texture.m_Instance.m_Value));
                    if (pTex == nullptr) { Check = 0; continue; }                                  // (not loaded yet: the instance's until it is - resolved again next frame)
                    O = { .m_ID = pInfo->m_ID, .m_pTexture = pTex, .m_TextureKey = reinterpret_cast<std::uint64_t>(pTex) };
                }
                Overrides.push_back(O);
            }
            if (Overrides.empty()) { m_Overrides.Release(m_Renderer, S.m_Slot); S.m_Check = 0; return Base; }
            std::ranges::sort(Overrides, {}, &param_override::m_ID);

            std::uint64_t Key = 14695981039346656037ull;                                            // the instance as loaded now: what it is made of
            for (auto p : From) { Key ^= reinterpret_cast<std::uint64_t>(p); Key *= 1099511628211ull; }
            const material_source Source{ .m_Key = Key, .m_pFragment = &pMat->getShaderHDR(), .m_Textures = Textures, .m_State = xmaterial::RenderState(pMat->m_Render, pMI->m_DoubleSided)
                                        , .m_Block = { pMI->m_pParams, pMI->m_BlockBytes / 4u }, .m_bTextureTable = pMat->m_Flags.m_bTextureTable, .m_Params = Info };
            const material_id Id = m_Overrides.Acquire(m_Renderer, Source, Overrides, S.m_Slot);
            S.m_Check = Id.isValid() ? Check : 0;
            return Id;
        }

        // What a material instance's renderer material is made from, as loaded now: the instance, its material, its textures (but slot 0's).
        // False while one of them cannot be had.
        // A texture that never loads (missing, or a compiled file of another layout - "the size of the structure ... is different") made the whole slot
        // draw the constant material, the skin editor's preview drawing it with white there (Bistro Game 2026-11-06: four characters grey in the level,
        // textured in the skin editor). After an instance has asked for missing_tries_v frames, its missing textures are null: the material white
        // there (instance::LitBindings), the rest of it as it is; a texture compiled again later rebuilds it (UpdateCount: its sources changed)
        static constexpr int missing_tries_v = 300;
        bool AllowMissing(std::uint64_t MIInstance) noexcept { return ++m_SourceTries[MIInstance] > missing_tries_v; }
        static bool MaterialSources(std::uint64_t MIInstance, std::vector<const void*>& From, bool bAllowMissing = false) noexcept
        {
            using namespace xlioncore::resources;
            From.clear();
            // (XLION_MATERIAL_LOG, measurement: why a slot draws the constant material - once an instance and reason)
            static const bool s_bLog = xlionrender::Env("XLION_MATERIAL_LOG") != nullptr;
            const auto Why = [&](const char* pWhat, std::uint64_t Of) { if (s_bLog) { static std::unordered_set<std::uint64_t> s_Seen; if (s_Seen.insert(MIInstance ^ (Of * 31)).second) { std::printf("MATERIAL %016llX: %s %016llX\n", (unsigned long long)MIInstance, pWhat, (unsigned long long)Of); std::fflush(stdout); } } return false; };
            auto* pMI  = static_cast<xmaterial_instance::rt*>(GetResource(material_instance_type_guid_v.m_Value, MIInstance));
            if (!pMI) return Why("no instance", MIInstance);
            auto* pMat = GetResource(material_type_guid_v.m_Value, pMI->m_MaterialRef.m_Instance.m_Value);
            if (!pMat) return Why("no material", pMI->m_MaterialRef.m_Instance.m_Value);
            From = { pMI, pMat };
            const bool bFrom1 = static_cast<xmaterial::rt*>(pMat)->m_Flags.m_bSamplersFrom1;
            for (auto& E : pMI->getTextures())
            {
                if (!bFrom1 && &E == pMI->getTextures().data()) continue;
                auto* pTexture = GetResource(texture_type_guid_v.m_Value, E.m_TexureRef.m_Instance.m_Value);
                if (!pTexture && !bAllowMissing) return Why("no texture", E.m_TexureRef.m_Instance.m_Value);
                if (!pTexture) Why("no texture, white in its place", E.m_TexureRef.m_Instance.m_Value);
                From.push_back(pTexture);
            }
            return true;
        }

        // A Primitive entity into the scene (2026-11-18, Tomas: the soccer stadium's primitives hid the characters): drawn by the same renderer as the
        // Meshes - one depth, shadows, GI - instead of over the scene picture with their own depth (they covered every Mesh, near or far). The
        // shapes are the old overlay's (xlionrender_renderer.cpp Init: the same xprim_geom calls); a capsule's size is baked into its mesh as
        // xlionrender_capsule_vert.glsl did (round caps at any scale), the others scale by L2W. The color is a constant material's base color.
        static xmath::fvec3 LinearOf(const xmath::fvec3& C) noexcept { const auto Lin = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }; return { Lin(C.m_X), Lin(C.m_Y), Lin(C.m_Z) }; }     // (the old overlay wrote the color as the display's: sRGB; the scene's base color is linear)
        void AddPrimitive(shape Shape, const xmath::fvec3& Color, const xlioncore::world_pose& T, std::uint64_t Entity) noexcept
        {
            constexpr float CapsuleR = 0.25f;           // (renderer.cpp kCapsuleUnitRadius)
            const bool bCapsule = Shape == shape::CAPSULE;
            std::uint64_t Key = std::uint64_t(Shape);
            if (bCapsule)
                for (int a = 0; a < 3; ++a) Key = Key * 1000003ull + std::uint64_t(std::llround(double((&T.m_Scale.m_X)[a]) * 1000.0)) + 1;     // (millimetres)
            auto It = m_PrimMeshes.find(Key);
            if (It == m_PrimMeshes.end())
            {
                const xprim_geom::mesh G = Shape == shape::CUBE    ? xprim_geom::cube::Generate(0, 0, 0, 0, { 1.0f, 1.0f, 1.0f })
                                         : Shape == shape::CAPSULE ? xprim_geom::capsule::Generate(4, 12, CapsuleR, 1.0f)
                                         : Shape == shape::SPHERE  ? xprim_geom::uvsphere::Generate(8, 12, 1.0f, 0.5f)
                                         :                           xprim_geom::cylinder::Generate(4, 12, 1.0f, 0.5f, 0.5f);
                std::vector<vertex> V(G.m_Vertices.size());
                for (std::size_t i = 0; i < V.size(); ++i)
                {
                    const auto& S = G.m_Vertices[i]; auto& D = V[i];
                    xmath::fvec3 P{ S.m_Position.m_X, S.m_Position.m_Y, S.m_Position.m_Z };
                    if (bCapsule)           // (the spine point scaled by y, the radial offset by x and z - the old vertex shader, on the CPU once)
                    {
                        const xmath::fvec3 N{ S.m_Normal.m_X, S.m_Normal.m_Y, S.m_Normal.m_Z };
                        const float Sy = (P - N * CapsuleR).m_Y * T.m_Scale.m_Y;
                        P = xmath::fvec3(CapsuleR * N.m_X * T.m_Scale.m_X, Sy + CapsuleR * N.m_Y * 0.5f * (T.m_Scale.m_X + T.m_Scale.m_Z), CapsuleR * N.m_Z * T.m_Scale.m_Z);
                    }
                    D = { { P.m_X, P.m_Y, P.m_Z }, { S.m_Texcoord.m_X, S.m_Texcoord.m_Y }, 0xFFFFFFFFu, { S.m_Normal.m_X, S.m_Normal.m_Y, S.m_Normal.m_Z }
                        , { S.m_Tangent.m_X, S.m_Tangent.m_Y, S.m_Tangent.m_Z, S.m_Tangent.m_D } };
                }
                mesh_id Id;
                if (m_Renderer.CreateMesh(Id, V, G.m_Indices)) return;
                It = m_PrimMeshes.emplace(Key, Id).first;
            }
            xmath::fmat4 L2W;
            L2W.setupSRT(bCapsule ? xmath::fvec3::fromOne() : T.m_Scale, T.m_Rotation, T.m_Position);
            draw D{ .m_Mesh = It->second, .m_L2W = L2W, .m_UserID = Entity, .m_Instance = std::uint64_t(m_InstanceIds.Of(Entity)) };
            D.m_Material.m_BaseColor = LinearOf(Color);
            ++m_Stats.m_Drawn;
            m_Scene.m_Draws.push_back(std::move(D));
        }

        // A Mesh entity into the scene: its geometry's mesh and per slot its MeshMaterial's material instance, else the Mesh's deprecated
        // one (old files), else the geometry's own; the MeshMaterial's entity values into the draw's entity parameters
        void AddMesh(const mesh& Mesh, const mesh_material* pMaterial, const xmath::fmat4& L2W, std::uint64_t Entity) noexcept
        {
            ++m_Stats.m_Meshes;
            const mesh_id* pMesh = MeshOf(Mesh.m_Geom);
            if (!pMesh) { ++m_Stats.m_Waiting; return; }
            auto* pGeom = static_cast<xgeom_static::xgpu::geom*>(xlioncore::resources::GetResource(geom_static_type_guid_v.m_Value, Mesh.m_Geom.m_Instance.m_Value));
#if 0       // The first attempt (the OBB outline shader over a proxy mesh): replaced by the mask and the composite (instance::renderOutline)
            if( Entity == m_Scene.m_SelectedUser && m_OutlineMade.insert(pGeom).second )       // the selection's outline: the geometry's triangles in position and normal (the editor's outline shader draws it)
            {
                gi::surfel_mesh Decoded;
                gi::FromXGeomStatic(Decoded, *pGeom);
                std::vector<float> PosNrm; PosNrm.reserve(Decoded.m_Pos.size() * 6);
                for( std::size_t v = 0; v < Decoded.m_Pos.size(); ++v ) { const auto& P = Decoded.m_Pos[v]; const auto& N = Decoded.m_Nrm[v]; PosNrm.insert(PosNrm.end(), { P.m_X, P.m_Y, P.m_Z, N.m_X, N.m_Y, N.m_Z }); }
                std::vector<std::uint32_t> Idx; Idx.reserve(Decoded.m_Tris.size() * 3);
                for( const auto& T : Decoded.m_Tris ) Idx.insert(Idx.end(), { std::uint32_t(T[0]), std::uint32_t(T[1]), std::uint32_t(T[2]) });
                const xmath::fvec3 Center = (pGeom->m_BBox.m_Min + pGeom->m_BBox.m_Max) * 0.5f, Half = (pGeom->m_BBox.m_Max - pGeom->m_BBox.m_Min) * 0.5f;
                (void)m_Renderer.SetOutlineProxy(*pMesh, PosNrm, Idx, Center, Half);
            }
#endif
            for (int c = 0; c < 8; ++c)       // (the frame's world bounds: the fallback probe's anchor)
            {
                const xmath::fvec3 K{ (c & 1) ? pGeom->m_BBox.m_Max.m_X : pGeom->m_BBox.m_Min.m_X, (c & 2) ? pGeom->m_BBox.m_Max.m_Y : pGeom->m_BBox.m_Min.m_Y, (c & 4) ? pGeom->m_BBox.m_Max.m_Z : pGeom->m_BBox.m_Min.m_Z };
                const auto W = L2W * K;
                m_FrameLo = xmath::fvec3::Min(m_FrameLo, W); m_FrameHi = xmath::fvec3::Max(m_FrameHi, W);
            }
            draw D{ .m_Mesh = *pMesh, .m_L2W = L2W, .m_UserID = Entity
                  , .m_Instance = std::uint64_t(m_InstanceIds.Of(Entity)) | (std::uint64_t(Mesh.m_GIRole) << draw_gi_role_shift_v)
                  , .m_EntityParams = pMaterial ? pMaterial->Params() : entity_params{} };
            const auto Defaults = pGeom->getDefaultMaterialInstances();
            D.m_Materials.resize(Defaults.size());
            for (std::size_t i = 0; i < Defaults.size(); ++i)
            {
                // The slot's instance (its swap, else the geometry's) with the entity's own values; old files (a MeshMaterial, the Materials list) as
                // they were, until the editor moves them into the slots (UpgradeOldMaterials)
                if (Mesh.m_bOverrideMaterials && !HasOldMaterials(Mesh, pMaterial))
                {
                    const auto* pSlot = i < Mesh.m_Slots.size() ? &Mesh.m_Slots[i] : nullptr;
                    const std::uint64_t MI = pSlot && pSlot->m_Material.m_Instance.m_Value ? pSlot->m_Material.m_Instance.m_Value : Defaults[i].m_Instance.m_Value;
                    D.m_Materials[i] = GridMaterial(MI) ? material_id{} : pSlot ? OverrideOf(Entity, i, MI, pSlot->m_Params) : MaterialOf(MI);
                    m_Stats.m_ConstantSlots += !D.m_Materials[i].isValid();
                    continue;
                }
                const auto Swap = [i](const std::vector<material_instance_ref>& V) -> std::uint64_t { return i < V.size() ? V[i].m_Instance.m_Value : 0; };
                const std::uint64_t Override = pMaterial && Swap(pMaterial->m_Slots) ? Swap(pMaterial->m_Slots) : Swap(Mesh.m_Materials);
                D.m_Materials[i] = GridMaterial(Override ? Override : Defaults[i].m_Instance.m_Value) ? material_id{} : MaterialOf(Override ? Override : Defaults[i].m_Instance.m_Value);
                m_Stats.m_ConstantSlots += !D.m_Materials[i].isValid();
            }
            ++m_Stats.m_Drawn;
            m_Scene.m_Draws.push_back(std::move(D));
        }

        // A Skinned Mesh entity into the scene (pAnim: its Animation; null: the rest pose): its skeleton posed at the clip's time (the Animation's
        // package, else the geometry's own animations), each bone's skinning matrix (its world times its inverse bind pose, as the skin editor's
        // preview) into this frame's bone buffer, its materials as the Mesh's. Not in the GI's geometry (no surfels: it moves): a RECEIVER
        // KUX1: the segments of the bones the Animation's fields name, in the world, from the pose just made (m_PoseWorlds): the trail's chain, the
        // springs' and the overlay's bones (each bone to its parent, the whole branch), the aim bone's axis, the copy's link, the offset's chain
        void SeeBones(const xskeleton::skeleton& Skel, const animation& A, const xmath::fmat4& L2W) noexcept
        {
            A.m_bSeeBones = false;        // (asked again by the editor each frame it wants them)
            if (!A.m_pSeen) A.m_pSeen = std::make_shared<std::vector<animation::seen_segment>>();
            auto& Out = *A.m_pSeen; Out.clear();
            const auto Bones = Skel.getBones(); const int n = int(Bones.size());
            if (n == 0 || int(m_PoseWorlds.size()) != n) return;
            auto P = [&](int b) { return L2W * m_PoseWorlds[std::size_t(b)].ExtractPosition(); };
            auto Find = [&](const std::string& Name) { return Name.empty() ? -1 : Skel.findBoneIndex(xstrtool::CRC32(Name)); };
            auto Under = [&](int b, int Top) { for (; b >= 0; b = Bones[std::size_t(b)].m_iParent) if (b == Top) return true; return false; };
            auto Branch = [&](int Top, std::uint8_t Kind) { if (Top >= 0) for (int b = 0; b < n; ++b) if (b != Top && Under(b, Top)) Out.push_back({ P(Bones[std::size_t(b)].m_iParent), P(b), Kind }); };
            auto Chain = [&](int From, int To, std::uint8_t Kind)
            {
                if (From < 0 || To < 0 || !Under(To, From)) return;
                for (int b = To; b != From; b = Bones[std::size_t(b)].m_iParent) Out.push_back({ P(Bones[std::size_t(b)].m_iParent), P(b), Kind });
            };
            Chain(Find(A.m_TrailFrom), Find(A.m_TrailTo), 0);
            Branch(Find(A.m_SpringFrom), 1);
            Branch(Find(A.m_OverlayFrom), 2);
            if (const int b = Find(A.m_AimBone); b >= 0)
            {
                const auto W = L2W * m_PoseWorlds[std::size_t(b)];
                const float Len = 0.25f * L2W.ExtractScale().m_Y;
                Out.push_back({ P(b), P(b) + (W.ExtractRotation().NormalizeSafeCopy() * A.m_AimAxis).NormalizeSafeCopy() * Len, 3 });
            }
            if (const int f = Find(A.m_CopyFrom), t = Find(A.m_CopyTo); f >= 0 && t >= 0) Out.push_back({ P(f), P(t), 4 });
            if (int b = Find(A.m_OffsetBone); b >= 0)
                for (int k = 1; k < std::max(1, A.m_OffsetSpread) && Bones[std::size_t(b)].m_iParent >= 0; ++k, b = Bones[std::size_t(b)].m_iParent) Out.push_back({ P(Bones[std::size_t(b)].m_iParent), P(b), 5 });
            if (const int b = Find(A.m_OffsetBone); b >= 0 && A.m_OffsetSpread <= 1) Out.push_back({ P(b), P(b), 5 });       // (one bone: a point)
            if (Out.size() != m_SeenLast) { m_SeenLast = Out.size(); std::printf("[AnimSee] the selected character's fields name %zu bone segments%c", Out.size(), 10); std::fflush(stdout); }
        }
        std::size_t m_SeenLast = ~std::size_t(0);

        // The box a character was drawn in last, in the world: null, it is not drawn
        const xmath::fbbox* SkinBox(std::uint64_t Entity) const noexcept { const auto It = m_Skinned.find(Entity); return It == m_Skinned.end() || !It->second.m_pGeom ? nullptr : &It->second.m_Box; }

        // The parts of a character its mood shows on, in the world, from the pose just made: back, neck, tail and ears as they were found, or as its skeleton names them (asked by the editor: expression::m_bSee)
        void SeeParts(const skinned_mesh& Skin, const expression& X, const xmath::fmat4& L2W) noexcept
        {
            using namespace xlioncore::resources; using part = expression::part;
            auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            const int n = pSkel ? int(pSkel->getBones().size()) : 0; if (n == 0 || int(m_PoseWorlds.size()) != n) return;
            X.m_bSee = false; X.m_SkeletonSeen = pGeom->getSkeletonRef().m_Instance.m_Value; if (!X.m_pSeen) X.m_pSeen = std::make_shared<std::vector<expression::seen_part>>();
            auto& Out = *X.m_pSeen; Out.clear(); const auto& S = SkeletonOf(*pSkel); const auto P = [&](int b) { return L2W * m_PoseWorlds[std::size_t(b)].ExtractPosition(); };
            const auto Add = [&](int b, part K) { if (b >= 0) if (const int p = S.m_Parent[std::size_t(b)]; p >= 0) Out.push_back({ P(p), P(b), std::int16_t(b), std::int16_t(p), K }); };
            for (const int b : S.m_Warp.m_Spine) Add(b, part::BACK);
            for (const int b : S.m_MoodBody.m_Neck) Add(b, part::NECK);
            Add(S.m_MoodBody.m_Head, part::NECK);
            for (std::size_t k = 1; k < S.m_Tail.size(); ++k) Add(S.m_Tail[k], part::TAIL);
            for (const auto& E : S.m_MoodBody.m_Ears) for (int b = E.m_Tip; b >= 0 && b != E.m_Bone; b = S.m_Parent[std::size_t(b)]) Add(b, E.m_Side > 0 ? part::LEFT_EAR : part::RIGHT_EAR);
        }

        // A material of one colour for a skinned body (the renderer's constant material is not on the skins' path: a body with it was not drawn at all): its default material with a picture of one point. Kept, one a colour
        struct plain_material { xgpu::texture m_Texture; material_id m_Id; }; std::map<std::uint32_t, plain_material> m_Plain;
        material_id PlainMaterial(const xmath::fvec3& Color) noexcept
        {
            const auto L = LinearOf(Color); const auto Byte = [](float c) { return std::uint32_t(std::lround(255 * std::clamp(c, 0.0f, 1.0f))); }; const std::uint32_t Texel = Byte(L.m_X) | (Byte(L.m_Y) << 8) | (Byte(L.m_Z) << 16);      // (its alpha 0: this colour, not the grid that things without a material wear)
            if (const auto It = m_Plain.find(Texel); It != m_Plain.end()) return It->second.m_Id;
            auto& P = m_Plain[Texel]; const auto Mips = std::array{ xgpu::texture::setup::mip_size{ sizeof(Texel) } }; const auto Slots = std::array<xgpu::texture*, 2>{ nullptr, &P.m_Texture };
            if (m_pDevice->Create(P.m_Texture, { .m_Format = xgpu::texture::format::R8G8B8A8_UNORM, .m_Width = 1, .m_Height = 1, .m_MipSizes = Mips, .m_AllFacesData = { reinterpret_cast<const std::byte*>(&Texel), sizeof(Texel) }, .m_isGamma = false })
                || m_Renderer.CreateDefaultMaterial(P.m_Id, Slots)) P.m_Id = {};
            return P.m_Id;
        }

        // Who can use a handle, and one of them doing it (asked by the editor: handle::m_bSee). GroundAt(P, Up, Down): how high the ground is there, at most Up over P and Down under it; P's own height when there is none. The same place to stand and the same reach as the game's (xanimation::LookAtReach), from where each stands now
        struct onlooker { std::uint64_t m_Id; std::string m_Name; const skinned_mesh* m_pSkin; const animation* m_pAnim; xmath::fmat4 m_L2W; const void* m_pRagdoll; std::uint64_t m_Own = 0; };      // (Ragdoll: the body it can let go loose; how big that is, HangBody says. Own: the entity its capsule is on)
        template<typename T_GROUND, typename T_BODY, typename T_SHAPES> void SeeHandle(std::uint64_t Id, std::uint64_t Thing, const handle& H, const xanimation::reach_place& G, const xmath::fquat& Q, std::vector<onlooker>& All, T_GROUND&& GroundAt, T_BODY&& HangBody, T_SHAPES&& ShapesIn) noexcept
        {
            using namespace xlioncore::resources; using with = handle::user::with; using xanimation::reach_limb;
            H.m_bSee = false; if (!H.m_pSeen) H.m_pSeen = std::make_shared<handle::seen>(); auto& Out = *H.m_pSeen; Out.m_P = G.m_At; Out.m_Q = Q;
            const auto GeomOf = [](const skinned_mesh& S) { return S.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, S.m_Geom.m_Instance.m_Value)); };
            const auto SkelOf = [](const xgeom_skin::xgpu::geom& Ge) { return static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, Ge.getSkeletonRef().m_Instance.m_Value)); };
            // (one of each kind, the nearest: ten of the same body give one answer)
            std::ranges::sort(All, {}, [&](const onlooker& O) { return (O.m_L2W.ExtractPosition() - G.m_At).LengthSq(); }); std::vector<const onlooker*> Kinds;
            for (const auto& O : All) if (Kinds.size() < 4 && !std::ranges::any_of(Kinds, [&](const onlooker* p) { return p->m_pSkin->m_Geom.m_Instance.m_Value == O.m_pSkin->m_Geom.m_Instance.m_Value && std::fabs(p->m_L2W.ExtractScale().m_X - O.m_L2W.ExtractScale().m_X) < 0.02f; }))
                if (auto* pGe = GeomOf(*O.m_pSkin); pGe && SkelOf(*pGe)) Kinds.push_back(&O);
            // (what each stands on: in the editor many are placed a little over it, and drop onto it when the game starts)
            float Floor[4]{}; for (std::size_t k = 0; k < Kinds.size(); ++k) Floor[k] = GroundAt(Kinds[k]->m_L2W.ExtractPosition(), 0.5f, 20.0f);
            // (what stands between: the way there goes round it)
            xmath::fvec3 Lo = G.m_At, Hi = G.m_At; for (std::size_t k = 0; k < Kinds.size(); ++k) { const auto P = Kinds[k]->m_L2W.ExtractPosition(); Lo = xmath::fvec3(std::min(Lo.m_X, P.m_X), std::min(Lo.m_Y, Floor[k]), std::min(Lo.m_Z, P.m_Z)); Hi = xmath::fvec3(std::max(Hi.m_X, P.m_X), std::max(Hi.m_Y, Floor[k]), std::max(Hi.m_Z, P.m_Z)); }
            std::vector<xlioncore::physics::seen_shape> Around; if (!Kinds.empty()) ShapesIn(Lo - xmath::fvec3(4, 0, 4), Hi + xmath::fvec3(4, 2.5f, 4), Around);
            // (found again when the handle, one of them or a thing between has moved)
            std::vector<float> Key{ G.m_At.m_X, G.m_At.m_Y, G.m_At.m_Z, Q.m_X, Q.m_Y, Q.m_Z, Q.m_W, G.m_Grip, float(H.m_Kind) }; for (const auto& p : Kinds) { const auto P = p->m_L2W.ExtractPosition(), F = p->m_L2W * xmath::fvec3(0, 0, 1) - P; for (const float v : { P.m_X, Floor[std::size_t(&p - Kinds.data())], P.m_Z, F.m_X, F.m_Z }) Key.push_back(std::round(20 * v)); Key.push_back(float(p->m_Id & 0xFFFFFF)); Key.push_back(p->m_pRagdoll ? 1.0f : 0.0f); }
            for (const auto& T : Around) for (const float v : { T.m_At.m_X, T.m_At.m_Y, T.m_At.m_Z, T.m_HalfX, T.m_HalfZ, T.m_Yaw }) Key.push_back(std::round(20 * v));
            if (Key != Out.m_Key || Out.m_nBodies != int(Kinds.size()))
            {
                const auto T0 = std::chrono::steady_clock::now(); const auto Wanted = Out.m_iWanted >= 0 && Out.m_iWanted < int(Out.m_Users.size()) ? std::pair{ Out.m_Users[std::size_t(Out.m_iWanted)].m_Who, Out.m_Users[std::size_t(Out.m_iWanted)].m_With } : std::pair{ std::uint64_t(0), with::HAND };
                Out.m_Key = Key; Out.m_nBodies = int(Kinds.size()); Out.m_Users.clear(); Out.m_iWanted = -1;
                for (const auto& p : Kinds)
                {
                    const auto& Skel = *SkelOf(*GeomOf(*p->m_pSkin)); const auto& S = SkeletonOf(Skel); auto Pos = p->m_L2W.ExtractPosition(); Pos.m_Y = Floor[std::size_t(&p - Kinds.data())]; const auto Fw = p->m_L2W * xmath::fvec3(0, 0, 1) - Pos; const float Sc = std::max(1e-6f, p->m_L2W.ExtractScale().m_X);
                    const std::uint64_t Pg = !p->m_pAnim ? 0 : p->m_pAnim->m_Package.empty() ? GeomOf(*p->m_pSkin)->getAnimationRef().m_Instance.m_Value : p->m_pAnim->m_Package.m_Instance.m_Value; const auto* pPkg = Pg ? static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, Pg)) : nullptr;
                    xanimation::pose Start = S.m_Rest; xanimation::mouth_habit Habit; if (pPkg && pPkg->getClips().size() && int(pPkg->getBoneNameHashes().size()) == int(S.m_Parent.size()))
                    {   // (how it stands, and how it goes to the ground: from its clips, once)
                        auto& Kp = m_StandsAs[{ &Skel, pPkg }]; if (Kp.m_pClips != pPkg->m_pClips) { Kp = { pPkg->m_pClips, S.m_Rest, {} }; if (!xanimation::SampleClip(S, *pPkg, std::max(0, xanimation::StandClip(S, *pPkg)), 0, false, Kp.m_Stand, m_AnimScratch)) Kp.m_Stand = S.m_Rest; if (S.m_Mouth.valid()) Kp.m_Habit = xanimation::MouthHabit(S, *pPkg); }
                        Start = Kp.m_Stand; Habit = Kp.m_Habit;
                    }
                    // (how it walks to where it would stand, as the game has it: WayThrough; drawn along the ground)
                    const auto WalkTo = [&](handle::user& U)
                    {
                        const auto W = WayThrough({ &S, p->m_Id, p->m_Own, H.m_Kind == handle_kind::PLACE ? 0 : Thing, 0, Pos, std::atan2(Fw.m_X, Fw.m_Z), Sc }, U.m_At, Around, nullptr, GroundAt); const auto& Pt = W.m_Points; U.m_bWay = !Pt.empty() || U.m_Walk < 0.6f * Sc; const auto Put = [&](float x, float z) { const float y = U.m_Way.empty() ? Pos.m_Y : U.m_Way.back().m_Y; U.m_Way.push_back(xmath::fvec3(x, GroundAt(xmath::fvec3(x, y, z), 0.5f * Sc, 1.0f), z)); };
                        for (std::size_t i = 0; i < Pt.size(); ++i) { const int n = i ? std::clamp(int(xanimation::details::FlatDist(Pt[i - 1], Pt[i]) / (0.5f * Sc)), 1, 16) : 1; for (int k = 1; k <= n; ++k) { const float u = i ? float(k) / float(n) : 1.0f; const auto& a = Pt[i ? i - 1 : 0]; Put(a.m_X + (Pt[i].m_X - a.m_X) * u, a.m_Z + (Pt[i].m_Z - a.m_Z) * u); } }
                    };
                    const auto Body = xanimation::BodyOf(S, Habit); if (H.m_Kind == handle_kind::HANG)
                    {   // (by its tail, and seen as it hangs there: also where it would touch the ground, or cannot leap so high)
                        if (!xanimation::HasLimb(Body, reach_limb::TAIL)) continue; const auto Big = p->m_pRagdoll ? HangBody(p->m_pRagdoll, S) : xanimation::hang_body{}; auto L = xanimation::LookAtHang(Body, &Big, G, Pos, Sc, Start);
                        if (const float y = GroundAt(L.m_Stand.m_Hand >= 0 ? L.m_Stand.m_At : xmath::fvec3(G.m_At.m_X, Pos.m_Y, G.m_At.m_Z), 0.4f * Sc, 20.0f); std::fabs(y - Pos.m_Y) > 0.01f) L = xanimation::LookAtHang(Body, &Big, G, xmath::fvec3(Pos.m_X, y, Pos.m_Z), Sc, Start);
                        auto& U = Out.m_Users.emplace_back(); U.m_Who = p->m_Id; U.m_Name = p->m_Name; U.m_With = with::TAIL; U.m_iHand = 2; U.m_Scale = Sc; if (!L.can()) U.m_Why = L.Text(); U.m_bHolds = L.m_Stand.m_Hand >= 0; if (!U.m_bHolds) continue;
                        U.m_Miss = L.can() ? L.m_Out.m_Miss * Sc : 1e30f; U.m_Walk = L.m_Stand.m_Way; U.m_At = L.m_Stand.m_At; U.m_Yaw = L.m_Stand.m_Yaw; U.m_End = G.m_At; U.m_bHangs = true; U.m_Body = L.m_At; U.m_Turn = L.m_Turn; U.m_Worlds.resize(S.m_Parent.size()); xanimation::ComputeBoneWorlds(S.view(), L.m_Pose, U.m_Worlds);
                        { xanimation::details::rigid_worlds Wf; xanimation::details::Worlds(S.view(), Start, Wf); U.m_Wide = 0.1f * Sc; for (const auto& Leg : S.m_Warp.m_Legs) { const auto& F = Wf.m_P[std::size_t(Leg.m_Ball >= 0 ? Leg.m_Ball : Leg.m_Foot)]; U.m_Wide = std::max(U.m_Wide, 1.15f * Sc * std::hypot(F.m_X, F.m_Z)); } }
                        WalkTo(U); if (L.can()) { const auto Turn = xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), U.m_Yaw); for (int k = 0; k <= 16; ++k) U.m_Leap.push_back(U.m_At + Turn * (Body.m_pTail->m_Root * Sc + L.m_Plan.At(L.m_Plan.m_Time * float(k) / 16))); }
                        if (U.m_Who == Wanted.first && U.m_With == Wanted.second) Out.m_iWanted = int(Out.m_Users.size()) - 1; continue;
                    }
                    for (const auto Limb : { reach_limb::HAND, reach_limb::MOUTH, reach_limb::TAIL })
                    {
                        if (!xanimation::HasLimb(Body, Limb) || (Limb == reach_limb::TAIL && H.m_Kind == handle_kind::PLACE)) continue;      // (how a tail puts a thing down hangs on what it carries)
                        auto L = xanimation::LookAtReach(Body, Limb, G, Pos, std::atan2(Fw.m_X, Fw.m_Z), Sc, Start);
                        if (L.m_bHas) if (const float y = GroundAt(L.m_Stand.m_At, 0.4f * Sc, 20.0f); std::fabs(y - Pos.m_Y) > 0.01f) L = xanimation::LookAtReach(Body, Limb, G, xmath::fvec3(Pos.m_X, y, Pos.m_Z), std::atan2(Fw.m_X, Fw.m_Z), Sc, Start);      // (it goes up a step to it, or down)
                        auto& U = Out.m_Users.emplace_back(); U.m_Who = p->m_Id; U.m_Name = p->m_Name; U.m_With = with(Limb); U.m_iHand = L.m_Stand.m_Hand; U.m_bHolds = L.m_bHas; U.m_bRoom = L.m_bRoom; U.m_Scale = Sc; if (!L.m_bHas) continue;
                        const auto Turn = xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), L.m_Stand.m_Yaw); U.m_Miss = L.m_Miss; U.m_Over = L.m_Over; U.m_Walk = L.m_Stand.m_Way; U.m_At = L.m_Stand.m_At; U.m_Yaw = L.m_Stand.m_Yaw; U.m_End = U.m_At + Turn * L.m_Out.m_Point * Sc; U.m_Worlds.resize(S.m_Parent.size()); xanimation::ComputeBoneWorlds(S.view(), L.m_Pose, U.m_Worlds);
                        U.m_Wide = 0.1f * Sc; for (const auto& Leg : S.m_Warp.m_Legs) { const auto F = U.m_Worlds[std::size_t(Leg.m_Ball >= 0 ? Leg.m_Ball : Leg.m_Foot)].ExtractPosition(); U.m_Wide = std::max(U.m_Wide, 1.15f * Sc * std::hypot(F.m_X, F.m_Z)); }
                        WalkTo(U); if (U.m_Who == Wanted.first && U.m_With == Wanted.second) Out.m_iWanted = int(Out.m_Users.size()) - 1;
                    }
                }
                std::string T = H.UsedByText(); H.m_bSee = false; std::printf("[HandleSee] entity 0x%llX, used by: %s (%.2f ms)\n", (unsigned long long)Id, T.c_str(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - T0).count()); std::fflush(stdout);
            }
            // the one that was asked for; else the first that gets there, else the one that comes nearest
            int i = Out.m_iWanted < int(Out.m_Users.size()) ? Out.m_iWanted : -1; if (i < 0) for (int k = 0; k < int(Out.m_Users.size()); ++k) if (const auto& U = Out.m_Users[std::size_t(k)]; U.m_bHolds && (i < 0 || (U.Reaches() && !Out.m_Users[std::size_t(i)].Reaches()) || (!U.Reaches() && !Out.m_Users[std::size_t(i)].Reaches() && U.m_Miss < Out.m_Users[std::size_t(i)].m_Miss))) i = k;
            Out.m_iShown = i; if (i < 0) return; const auto& U = Out.m_Users[std::size_t(i)]; const auto It = std::ranges::find(Kinds, U.m_Who, [](const onlooker* p) { return p->m_Id; }); if (It == Kinds.end()) return;
            const auto& Skin = *(*It)->m_pSkin; auto* pGe = GeomOf(Skin); m_PoseWorlds = U.m_Worlds; xmath::fmat4 L2W; L2W.setupSRT(xmath::fvec3(U.m_Scale), U.m_bHangs ? U.m_Turn : xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), U.m_Yaw), U.m_bHangs ? U.m_Body : U.m_At); const xmath::fvec3 C = U.Reaches() ? xmath::fvec3(0.42f, 0.78f, 0.50f) : xmath::fvec3(0.86f, 0.38f, 0.32f);
            DrawSkin(Skin, *pGe, *SkelOf(*pGe), L2W, Id ^ (0x5EEull << 52), Id, &C);
        }
        // Who can ride a seat, and one of them on it (asked by the editor: seat::m_bSee), with what the game itself uses (xlionrender_ride.h). Worlds, L2W: its mount as it was just drawn; empty: it has none
        ride_measures m_RideMeasures;
        template<typename T_ROOM> void SeeSeat(std::uint64_t Id, const seat& X, const xmath::fvec3& Where, std::uint64_t Mount, const skinned_mesh* pMount, std::span<const xmath::fmat4> Worlds, const xmath::fmat4& L2W, const std::vector<onlooker>& All, T_ROOM&& RoomAt) noexcept
        {
            using namespace xlioncore::resources; X.m_bSee = false; if (!X.m_pSeen) X.m_pSeen = std::make_shared<seat::seen>(); auto& Out = *X.m_pSeen; Out.m_P = Where; Out.m_bBack = Out.m_bSides = false; Out.m_Joints.clear(); const auto Who = Out.m_iShown >= 0 && Out.m_iShown < int(Out.m_Riders.size()) ? Out.m_Riders[std::size_t(Out.m_iShown)].m_Who : 0; Out.m_Riders.clear(); Out.m_iShown = 0;
            const auto GeomOf = [](const skinned_mesh& S) { return S.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, S.m_Geom.m_Instance.m_Value)); };
            const auto SkelOf = [](const xgeom_skin::xgpu::geom& Ge) { return static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, Ge.getSkeletonRef().m_Instance.m_Value)); };
            auto* pG = pMount ? GeomOf(*pMount) : nullptr; auto* pSk = pG ? SkelOf(*pG) : nullptr; if (!pSk || Worlds.size() != pSk->getBones().size()) return; const auto* pB = m_RideMeasures.Back(Id, X, *pG, *pSk, SkeletonOf(*pSk)); Out.m_bNoJoint = m_RideMeasures.Lacks(X, *pSk); if (!pB) return;
            const auto P = SeatPlace(*pB, X.m_Offset, X.m_Turn, Worlds, L2W); Out.m_bBack = true; Out.m_P = P.m_At; Out.m_Q = P.m_Tilt; Out.m_Scale = P.m_Scale;
            const onlooker* pShown = nullptr; for (const auto& O : All)
            {
                if (O.m_Id == Mount) continue; auto* pR = GeomOf(*O.m_pSkin); auto* pRs = pR ? SkelOf(*pR) : nullptr; if (!pRs || pRs->getBones().empty() || !m_RideMeasures.Rider(*pR, *pRs, SkeletonOf(*pRs))) continue;
                if (O.m_Id == Who) Out.m_iShown = int(Out.m_Riders.size()); if (!pShown || O.m_Id == Who) pShown = &O; Out.m_Riders.push_back({ O.m_Id, O.m_Name });
            }
            if (!pShown || X.m_By) return;      // (somebody really sits there)
            auto& Ge = *GeomOf(*pShown->m_pSkin); const auto& Skel = *SkelOf(Ge); const auto& S = SkeletonOf(Skel); const float Sc = std::max(1e-6f, pShown->m_L2W.ExtractScale().m_X); const auto* pRig = m_RideMeasures.Rider(Ge, Skel, S); const auto At = RiderPlace(P, *pB, *pRig, Sc);
            // (both places to get on, and the way up from each, as animation_system goes them)
            Out.m_bSides = true; Out.m_Wide = 0.28f * pRig->m_High * Sc; const auto Mq = L2W.ExtractRotation().NormalizeSafeCopy(); const auto Mp = L2W.ExtractPosition(); const auto F = P.m_Tilt * xmath::fvec3(0, 0, 1); const float h = 0.5f * std::atan2(F.m_X, F.m_Z); const xmath::fquat Yaw(0, std::sin(h), 0, std::cos(h));
            for (int i = 0; i < 2; ++i)
            {
                auto& Sd = Out.m_Sides[i]; const float Side = i ? -1.0f : 1.0f; Sd.m_At = BesideSeat(*pB, P.m_At, Mp, Mq, L2W.ExtractScale().m_X, Side, Sc); Sd.m_bRoom = RoomAt(Sd.m_At, Sc, pShown->m_Id, pShown->m_Own); Sd.m_Way.clear();
                const auto In = Yaw.ConjugateCopy() * (Sd.m_At + xmath::fvec3(0, pRig->m_High * Sc, 0) - P.m_At) * (1 / Sc); auto W = xanimation::mount_way::From(*pB, P.m_Scale / Sc, *pRig, In.m_Y, 0, pRig->m_Deep, Side); W.m_Out = In.m_X * Side; W.m_Along = In.m_Z;
                for (int k = 0; k <= 24; ++k) Sd.m_Way.push_back(P.m_At + Yaw * W.At(W.m_TEnd * float(k) / 24).m_Hips * Sc);
            }
            const std::uint64_t Pg = pShown->m_pAnim->m_Package.empty() ? Ge.getAnimationRef().m_Instance.m_Value : pShown->m_pAnim->m_Package.m_Instance.m_Value; const auto* pPkg = Pg ? static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, Pg)) : nullptr;
            xanimation::pose Pose; if (!pPkg || pPkg->getClips().empty() || int(pPkg->getBoneNameHashes().size()) != S.view().count() || !xanimation::SampleClip(S, *pPkg, std::max(0, xanimation::StandClip(S, *pPkg)), 0, false, Pose, m_AnimScratch)) Pose = S.m_Rest;
            (void)xanimation::SitOn(S.view(), *pRig, Pose, At.m_Sits.m_Seat, At.m_Sits.m_Tilt, *pB, At.m_Sits.m_Scale); m_PoseWorlds.resize(std::size_t(S.view().count())); xanimation::ComputeBoneWorlds(S.view(), Pose, m_PoseWorlds);
            xmath::fmat4 M; M.setupSRT(xmath::fvec3(Sc, Sc, Sc), At.m_Q, At.m_Root); for (const auto& W : m_PoseWorlds) Out.m_Joints.push_back(M * W.ExtractPosition()); const xmath::fvec3 C(0.42f, 0.78f, 0.50f); DrawSkin(*pShown->m_pSkin, Ge, Skel, M, Id ^ (0x5EA7ull << 48), Id, &C);
        }
        struct stands_as { const void* m_pClips = nullptr; xanimation::pose m_Stand; xanimation::mouth_habit m_Habit; }; std::map<std::pair<const void*, const void*>, stands_as> m_StandsAs;

        void AddSkinnedMesh(const skinned_mesh& Skin, const animation* pAnim, const xmath::fmat4& L2W, std::uint64_t Entity, const xlioncore::physics::ragdoll* pRagdoll = nullptr, float Alpha = 1.0f) noexcept
        {
            using namespace xlioncore::resources;
            ++m_Stats.m_Meshes;
            auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            if (pGeom == nullptr || pSkel == nullptr || pGeom->m_nVertices == 0 || m_pDevice == nullptr) { ++m_Stats.m_Waiting; return; }
            if (pAnim) pAnim->m_SkeletonSeen = pGeom->getSkeletonRef().m_Instance.m_Value;     // (KUX1: the bone pickers' skeleton)
            const auto Bones  = pSkel->getBones();
            const int  nBones = int(Bones.size());
            if (nBones == 0) { ++m_Stats.m_Waiting; return; }

            const std::uint64_t Pkg = pAnim == nullptr ? 0 : pAnim->m_Package.empty() ? pGeom->getAnimationRef().m_Instance.m_Value : pAnim->m_Package.m_Instance.m_Value;
            auto* pPkg = Pkg ? static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, Pkg)) : nullptr;
            const bool bClip = pPkg && pAnim->m_Clip >= 0 && pAnim->m_Clip < int(pPkg->getClips().size()) && int(pPkg->getBoneNameHashes().size()) == nBones;
            const auto Mode  = AnimMode();
            if (pRagdoll)       // the bodies pose it (the clip still poses the bones they do not own)
            {
                XPROFILE_SCOPE("Animation: ragdoll pose");
                PoseWithLibrary(*pSkel, bClip ? pPkg : nullptr, bClip ? pAnim->m_Clip : 0, bClip ? pAnim->m_Time : 0.0f, bClip && pAnim->m_bMirror, m_PoseWorlds);
                PoseFromRagdoll(*pSkel, *pRagdoll, Alpha, L2W, m_PoseWorlds);
            }
            else if (Mode == anim_mode::OLD)
            {
                if (bClip) xgpu::tools::editors::ComputeAnimatedBoneWorlds(*pSkel, *pPkg, pAnim->m_Clip, pAnim->m_Time, m_PoseWorlds);
                else       xgpu::tools::editors::ComputeRestBoneWorlds(*pSkel, m_PoseWorlds);      // (no animation, its package not loaded yet, or another skeleton's)
            }
            else
            {
                // K0c: the Animation system posed it in this world's last update (once a frame, on game time): its pose as it is; otherwise
                // (no update ran: a preview, a world not updating) posed here as before. CHECK: no transitions, the bits must match
                if (const auto* pP = Mode == anim_mode::NEW && m_pUpdated ? m_pUpdated->Posed(Entity) : nullptr; pP && pP->m_Worlds.size() == std::size_t(nBones))
                    { m_PoseWorlds = pP->m_Worlds; m_pAnimUsed = &pP->m_Local; ++m_Stats.m_PosedByUpdate; }
                else
                {
                    XPROFILE_SCOPE("Animation: pose");
                    PoseEntity(*pSkel, pPkg, bClip, pAnim, L2W, Mode == anim_mode::NEW && pAnim ? Entity : 0, m_PoseWorlds);
                }
                if (Mode == anim_mode::CHECK && !(bClip && pAnim->m_bMirror))      // both computed (a mirrored clip: the old code has no mirror): the library must give exactly today's matrices
                {
                    if (bClip) xgpu::tools::editors::ComputeAnimatedBoneWorlds(*pSkel, *pPkg, ShownClip(*pSkel, *pPkg, *pAnim), pAnim->m_Time, m_CheckWorlds);
                    else       xgpu::tools::editors::ComputeRestBoneWorlds(*pSkel, m_CheckWorlds);
                    ++m_AnimChecked;
                    if (m_CheckWorlds.size() != m_PoseWorlds.size() || std::memcmp(m_CheckWorlds.data(), m_PoseWorlds.data(), m_PoseWorlds.size() * sizeof(xmath::fmat4)) != 0)
                        if (m_AnimMismatch++ < 8) std::fprintf(stderr, "ANIMCHECK mismatch: entity %llu clip %d time %g\n", (unsigned long long)Entity, bClip ? pAnim->m_Clip : -1, bClip ? pAnim->m_Time : 0.0f);
                    if ((m_AnimChecked & 0x3FFF) == 1) std::fprintf(stderr, "ANIMCHECK %llu poses checked, %llu mismatches\n", (unsigned long long)m_AnimChecked, (unsigned long long)m_AnimMismatch);
                }
            }
            if (pAnim) TraceAnimation(Entity, *pSkel, *pAnim, L2W, pGeom);
            if (pAnim && pAnim->m_bSeeBones) SeeBones(*pSkel, *pAnim, L2W);
            DrawSkin(Skin, *pGeom, *pSkel, L2W, Entity, Entity);
        }

        // A skinned mesh in the pose of m_PoseWorlds. Key: whose bones these are (one entity can be drawn twice, in two poses); Entity: what a click on it picks; pPlain: all of it in this one colour (as displayed)
        void DrawSkin(const skinned_mesh& Skin, xgeom_skin::xgpu::geom& Geom, const xskeleton::skeleton& Skel, const xmath::fmat4& L2W, std::uint64_t Key, std::uint64_t Entity, const xmath::fvec3* pPlain = nullptr) noexcept
        {
            auto* const pGeom = &Geom; const auto* const pSkel = &Skel; const auto Bones = Skel.getBones(); const int nBones = int(Bones.size()); if (int(m_PoseWorlds.size()) != nBones) return;
            auto& E = m_Skinned[Key];
            if (E.m_pGeom != pGeom || E.m_nBones != nBones)
            {
                ReleaseSkinned(E);
                for (int k = 0; k < skin_frames_v; ++k)
                {
                    auto Geom = MakeSkinGeom(*pGeom, E.m_Bones[k]);
                    Geom.m_PrevBones = std::uint32_t(nBones);
                    if (m_pDevice->Create(E.m_Bones[k], { .m_Type = xgpu::buffer::type::STORAGE, .m_Usage = xgpu::buffer::setup::usage::CPU_WRITE_GPU_READ, .m_EntryByteSize = sizeof(xmath::fmat4), .m_EntryCount = 2 * nBones, .m_pName = "Geometry: skin bones", .m_bWriteOnly = true })
                        || m_Renderer.CreateClusterGeom(E.m_Mesh[k], Geom))
                    { ReleaseSkinned(E); ++m_Stats.m_Waiting; return; }
                }
                E.m_Last.clear();
                E.m_pGeom = pGeom; E.m_nBones = nBones;

                // Its bounds (draw::m_Bounds): the box of its bones this frame, grown by how far its mesh reaches past them at rest. The bind box
                // grown 2x (MakeSkinGeom) put Bistro Game's 10 characters in 344 sun and 316 lamp pages a frame
                // ponytail: one margin for every side and pose; per bone radii (the vertices each bone moves) if a pose reaches past it
                std::vector<xmath::fmat4> Rest;
                xgpu::tools::editors::ComputeRestBoneWorlds(*pSkel, Rest);
                const auto& Bind = pGeom->m_BBox;
                const auto  Slack = (Bind.m_Max - Bind.m_Min) * 0.05f;
                xmath::fbbox Bones{ xmath::fvec3(1e30f), xmath::fvec3(-1e30f) };
                E.m_BoundBone.assign(std::size_t(nBones), false);
                for (int i = 0; i < nBones && i < int(Rest.size()); ++i)
                {
                    const auto P = Rest[std::size_t(i)].ExtractPosition();
                    if (!(P.m_X >= Bind.m_Min.m_X - Slack.m_X && P.m_Y >= Bind.m_Min.m_Y - Slack.m_Y && P.m_Z >= Bind.m_Min.m_Z - Slack.m_Z
                       && P.m_X <= Bind.m_Max.m_X + Slack.m_X && P.m_Y <= Bind.m_Max.m_Y + Slack.m_Y && P.m_Z <= Bind.m_Max.m_Z + Slack.m_Z)) continue;
                    E.m_BoundBone[std::size_t(i)] = true;
                    Bones.m_Min = xmath::fvec3::Min(Bones.m_Min, P); Bones.m_Max = xmath::fvec3::Max(Bones.m_Max, P);
                }
                const auto Lo = Bones.m_Min - Bind.m_Min, Hi = Bind.m_Max - Bones.m_Max;
                E.m_Margin = Bones.m_Min.m_X <= Bones.m_Max.m_X ? std::max({ 0.0f, Lo.m_X, Lo.m_Y, Lo.m_Z, Hi.m_X, Hi.m_Y, Hi.m_Z }) : -1.0f;      // (-1: no bone inside: the mesh's box)
            }
            E.m_Frame = m_Frame;
            const int k = int(m_Frame % skin_frames_v);
            m_SkinMatrices.resize(std::size_t(nBones));
            for (int i = 0; i < nBones; ++i) m_SkinMatrices[std::size_t(i)] = m_PoseWorlds[std::size_t(i)] * Bones[std::size_t(i)].m_InvBindPose;
            if (E.m_Last.size() != m_SkinMatrices.size()) E.m_Last = m_SkinMatrices;     // (its first frame: no motion of its own)
            (void)E.m_Bones[k].MemoryMapFrameRegion(0, 2 * nBones, [&](void* p)        // (this frame's buffer: the frames in flight read the others)
            {
                std::memcpy(p, m_SkinMatrices.data(), std::size_t(nBones) * sizeof(xmath::fmat4));
                std::memcpy(static_cast<xmath::fmat4*>(p) + nBones, E.m_Last.data(), std::size_t(nBones) * sizeof(xmath::fmat4));
            });
            E.m_Last = m_SkinMatrices;
            if (m_MistTop > -1e29f)      // (a GroundMist in the level: each bone that reaches into it, from its parent to it)
                for (int i = 0; i < nBones; ++i)
                {
                    const int p = int(Bones[std::size_t(i)].m_iParent);
                    if (p < 0 || !E.m_BoundBone[std::size_t(i)] || !E.m_BoundBone[std::size_t(p)]) continue;
                    const auto A = L2W * m_PoseWorlds[std::size_t(p)].ExtractPosition(), B = L2W * m_PoseWorlds[std::size_t(i)].ExtractPosition();
                    if (const float Len = (B - A).Length(); Len > 0.03f && std::min(A.m_Y, B.m_Y) < m_MistTop)
                        m_Scene.m_MistBodies.push_back({ Key * 1024u + std::uint64_t(i), A, B, std::clamp(0.3f * Len, 0.08f, 0.3f) });
                }

            std::shared_ptr<const gi::character_pieces> pPieces;       // (XLION_GI_CHARACTERS)
            if (gi::CharactersInLight()[0] > 0 && m_Scene.m_GI.m_bEnable && !pPlain)
            {
                auto& P = m_GIPieces[pGeom];
                if (!P)      // (its arrays copied here, the cut on a worker, as MeshOf's: until then the character is not in the light)
                {
                    const auto T0 = std::chrono::steady_clock::now();
                    P = std::make_shared<gi::character_load>();
                    std::vector<int> Parents; for (const auto& B : Bones) Parents.push_back(int(B.m_iParent));
                    auto Copy = std::make_shared<gi::geom_skin_copy<xgeom_skin::geom>>(static_cast<const xgeom_skin::geom&>(*pGeom));
                    gi::Scheduler().SubmitLambda(xscheduler::str_v<"GI character">, [P, Copy, Parents = std::move(Parents)]() noexcept { P->m_pPieces = gi::MakeCharacterPieces(*Copy, Parents); P->m_bDone.store(true, std::memory_order_release); });
                    std::printf("GICHARACTER copied in %.2f ms on the main thread\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - T0).count()); std::fflush(stdout);
                }
                if (P->m_bDone.load(std::memory_order_acquire)) pPieces = P->m_pPieces;
            }
            draw D{ .m_Mesh = E.m_Mesh[k], .m_L2W = L2W, .m_UserID = Entity, .m_Instance = std::uint64_t(m_InstanceIds.Of(Key)) | (std::uint64_t(gi_role::RECEIVER) << draw_gi_role_shift_v) };
            const auto Defaults = pGeom->getDefaultMaterialInstances();
            D.m_Materials.resize(std::max<std::size_t>(1, Defaults.size())); if (pPlain) for (auto& M : D.m_Materials) M = PlainMaterial(*pPlain); else
            for (std::size_t i = 0; i < Defaults.size(); ++i)
            {
                const auto* pSlot = Skin.m_bOverrideMaterials && i < Skin.m_Slots.size() ? &Skin.m_Slots[i] : nullptr;
                const std::uint64_t MI = pSlot && pSlot->m_Material.m_Instance.m_Value ? pSlot->m_Material.m_Instance.m_Value : Defaults[i].m_Instance.m_Value;
                D.m_Materials[i] = pSlot ? OverrideOf(Entity, i, MI, pSlot->m_Params) : MaterialOf(MI);
                m_Stats.m_ConstantSlots += !D.m_Materials[i].isValid();
            }
            ++m_Stats.m_Drawn;
            if (pPieces)
            {
                D.m_GIPieceL2W.reserve(pPieces->m_Pieces.size());
                for (const auto& P : pPieces->m_Pieces) D.m_GIPieceL2W.push_back(L2W * m_SkinMatrices[std::size_t(P.m_Bone)]);
                D.m_pGIPieces = std::move(pPieces);
            }
            if (E.m_Margin >= 0)
            {
                xmath::fbbox B{ xmath::fvec3(1e30f), xmath::fvec3(-1e30f) };
                for (int i = 0; i < nBones && i < int(m_PoseWorlds.size()); ++i)
                    if (E.m_BoundBone[std::size_t(i)]) { const auto P = m_PoseWorlds[std::size_t(i)].ExtractPosition(); B.m_Min = xmath::fvec3::Min(B.m_Min, P); B.m_Max = xmath::fvec3::Max(B.m_Max, P); }
                B.m_Min = B.m_Min - xmath::fvec3(E.m_Margin); B.m_Max = B.m_Max + xmath::fvec3(E.m_Margin);
                D.m_Bounds = B.TransformCopy(L2W);
            }
            E.m_Box = E.m_Margin >= 0 ? D.m_Bounds : pGeom->m_BBox.TransformCopy(L2W);
            m_Scene.m_Draws.push_back(std::move(D));
        }
        // XLION_ANIM: who poses the skeletons. new (default): the xAnimation library (K0); old: the code the skin editor shares;
        // check: the library, and every pose compared bit for bit against the old code (ANIMCHECK lines on stderr).
        enum class anim_mode { OLD, NEW, CHECK };
        static anim_mode AnimMode() noexcept
        {
            static const anim_mode M = []{ const char* E = xlionrender::Env("XLION_ANIM"); return !E ? anim_mode::NEW : !std::strcmp(E, "old") ? anim_mode::OLD : !std::strcmp(E, "check") ? anim_mode::CHECK : anim_mode::NEW; }();
            return M;
        }


        // XLION_ANIM_TRACE=<file>: a motion trace for an AI (or a tool) to read - JSON Lines. A header line, one line per skeleton the first
        // time it is drawn (bone parents, name hashes, body roles), then one line per drawn character per frame: the time, the clip and its
        // time, the entity's frame, every bone's WORLD position (the pose as drawn: warps, ground, locks, blends), the feet locked, the events
        // fired, the warp. A reader turns it into numbers (slides, pops) and pictures (onion skins, foot paths).
        // One trace per process, shared by every renderer (the edit world and each Play copy draw through their own renderer): "w" tells
        // the worlds apart, "e" is the entity's handle in its world.
        struct anim_trace { std::mutex m_Lock; std::FILE* m_pFile = nullptr; bool m_bTried = false; std::unordered_map<const void*, int> m_Skeletons; std::unordered_map<std::uint64_t, int> m_Worlds; std::chrono::steady_clock::time_point m_T0; std::uint64_t m_Lines = 0; std::unordered_map<std::uint64_t, double> m_Ahead; };
        static anim_trace& AnimTrace() noexcept { static anim_trace T; return T; }
        // The soles of a skinned mesh (xanimation_sole.h), a list for each foot: its vertices are those that hang most on a foot's bone or on one after it. Found once, for the recordings
        const std::vector<std::vector<xanimation::sole_point>>& SolesOf(const xskeleton::skeleton& Skel, const xgeom_skin::xgpu::geom& Geom)
        {
            auto [It, bNew] = m_Soles.try_emplace(&Geom); if (bNew) It->second = MakeSoles(Skel, Geom); return It->second;
        }
        static std::vector<std::vector<xanimation::sole_point>> MakeSoles(const xskeleton::skeleton& Skel, const xgeom_skin::xgpu::geom& Geom)
        {
            std::vector<std::vector<xanimation::sole_point>> Out;
            const auto Bones = Skel.getBones(); const auto Roles = Skel.getRoles(); const int nB = int(Bones.size()); if (int(Roles.size()) != nB) return Out;
            std::vector<int> FootOf(std::size_t(nB), -1); int nFeet = 0;
            for (int b = 0; b < nB; ++b) if (Roles[std::size_t(b)] == std::uint8_t(xanimation::bone_slot::FOOT)) FootOf[std::size_t(b)] = nFeet++; else if (const int p = Bones[std::size_t(b)].m_iParent; p >= 0 && p < b) FootOf[std::size_t(b)] = FootOf[std::size_t(p)];
            std::vector<xmath::fmat4> Rest; xgpu::tools::editors::ComputeRestBoneWorlds(Skel, Rest); if (int(Rest.size()) < nB) return Out;
            for (int b = 0; b < nB; ++b) Rest[std::size_t(b)] = Rest[std::size_t(b)] * Bones[std::size_t(b)].m_InvBindPose;
            std::vector<std::vector<xanimation::sole_point>> All{ std::size_t(nFeet) }; std::vector<std::vector<xmath::fvec3>> Stand{ std::size_t(nFeet) }; const auto V = Geom.getVertices(); const auto CDs = Geom.getClusterData(); const auto Cs = Geom.getClusters();
            for (std::size_t c = 0; c < Cs.size(); ++c) for (std::uint32_t i = 0; i < Cs[c].m_nVertices; ++i)
            {
                const auto& Vx = V[Cs[c].m_iVertex + i]; const auto W = Vx.getWeights(); const int b0 = int(Geom.getVertexBone(c, Vx, 0)); if (b0 < 0 || b0 >= nB || FootOf[std::size_t(b0)] < 0) continue;
                const auto& S = CDs[c].m_PosScaleAndBaseBoneIndex; const auto& T = CDs[c].m_PosTrasnlationAndWPADDING; const auto N = [](auto v) { return (float(v) + 32768.0f) / 32767.5f - 1.0f; };
                xanimation::sole_point P; P.m_At = xmath::fvec3(N(Vx.m_XPos) * S.m_X + T.m_X, N(Vx.m_YPos) * S.m_Y + T.m_Y, N(Vx.m_ZPos) * S.m_Z + T.m_Z);
                for (int j = 0; j < 4; ++j) if (W[std::size_t(j)] > 0.0005f) { P.m_W[std::size_t(j)] = W[std::size_t(j)]; P.m_Bone[std::size_t(j)] = std::uint16_t(Geom.getVertexBone(c, Vx, j)); }
                const std::size_t f = std::size_t(FootOf[std::size_t(b0)]); Stand[f].push_back(xanimation::SoleAt<xmath::fmat4>(P, Rest)); All[f].push_back(P);
            }
            Out.resize(std::size_t(nFeet)); for (std::size_t f = 0; f < All.size(); ++f) for (const int i : xanimation::PickSole(Stand[f])) { Out[f].push_back(All[f][std::size_t(i)]); Out[f].back().m_Rest = Stand[f][std::size_t(i)].m_Y; }
            return Out;
        }

        void TraceAnimation(std::uint64_t Entity, const xskeleton::skeleton& Skel, const animation& A, const xmath::fmat4& L2W, const xgeom_skin::xgpu::geom* pGeom = nullptr) noexcept
        {
            auto& m_Trace = AnimTrace();
            if (m_Trace.m_bTried && !m_Trace.m_pFile) return;
            std::scoped_lock Lk(m_Trace.m_Lock);
            if (!m_Trace.m_bTried)
            {
                m_Trace.m_bTried = true;
                if (const char* pPath = xlionrender::Env("XLION_ANIM_TRACE"); pPath && *pPath)
                {
                    m_Trace.m_pFile = xlionrender::Open(pPath, "w");
                    m_Trace.m_T0 = xlioncore::test_clock::Now();
                    if (m_Trace.m_pFile) std::fprintf(m_Trace.m_pFile, "{\"format\":\"xlion.animtrace\",\"version\":1,\"up\":\"+Y\",\"units\":\"m\",\"roles\":[\"none\",\"root\",\"hips\",\"spine\",\"neck\",\"head\",\"clavicle\",\"upperarm\",\"lowerarm\",\"hand\",\"thigh\",\"calf\",\"foot\",\"toe\",\"tail\",\"ear\",\"plain\"]}\n");
                }
            }
            if (!m_Trace.m_pFile || m_PoseWorlds.empty()) return;
            auto& F = *m_Trace.m_pFile;
            auto It = m_Trace.m_Skeletons.find(&Skel);
            const auto Bones = Skel.getBones(); const auto Names = Skel.getBoneNames(); const auto Roles = Skel.getRoles();
            if (It == m_Trace.m_Skeletons.end())
            {
                const int Id = int(m_Trace.m_Skeletons.size());
                It = m_Trace.m_Skeletons.emplace(&Skel, Id).first;
                std::fprintf(&F, "{\"skeleton\":%d,\"bones\":%d,\"parents\":[", Id, int(Bones.size()));
                for (std::size_t i = 0; i < Bones.size(); ++i) std::fprintf(&F, i ? ",%d" : "%d", int(Bones[i].m_iParent));
                std::fprintf(&F, "],\"name_hash\":[");
                for (std::size_t i = 0; i < Names.size(); ++i) std::fprintf(&F, i ? ",%u" : "%u", Names[i].m_NameHash);
                std::fprintf(&F, "],\"role\":[");
                for (std::size_t i = 0; i < Bones.size(); ++i) std::fprintf(&F, i ? ",%d" : "%d", Roles.size() == Bones.size() ? int(Roles[i]) : 0);
                std::fprintf(&F, "]}\n");
            }
            // ("t": the time this pose was made for. The wall clock at drawing ran ahead of the pose at every late picture, and a reader saw a jump and its return where there was none (2026-12-27). Each world's game
            // time is laid on the wall clock at its first picture and goes by itself from there; a pose no update made has only the wall clock. "tw": the wall clock, to find late pictures)
            const double Tw = std::chrono::duration<double>(xlioncore::test_clock::Now() - m_Trace.m_T0).count();
            const float  T  = float(m_pUpdated && m_pUpdated->Posed(Entity) ? m_pUpdated->m_GameClock + m_Trace.m_Ahead.try_emplace(m_Serial, Tw - m_pUpdated->m_GameClock).first->second : Tw);
            const auto P = L2W.ExtractPosition(); const auto Q = L2W.ExtractRotation().NormalizeSafeCopy();
            const auto Fwd = Q * xmath::fvec3(0, 0, 1);
            // a world is its renderer's serial number, not its address: the edit world is freed for Play and Play's copy took its address,
            // so both came out as one "w" with shifted handles (2026-12-19, animcheck's gate read the edit world's still characters as Play's
            // frozen ones, 1 run in 6). "pu": 1 = posed by that world's update (K0c), 0 = posed here (no update posed it this frame)
            const bool  bByUpdate = m_pUpdated && m_pUpdated->Posed(Entity);
            const int   World     = m_Trace.m_Worlds.try_emplace(m_Serial, int(m_Trace.m_Worlds.size())).first->second;
            // ("rv": the root motion handed to a game's mover (RootToVelocity, world m/s) - the entity itself stays; a trace reader moves the
            // body by it, as a game would, or a stop that travels reads as feet sliding in place (2026-12-08))
            const auto RV = A.m_bRootToVelocity && A.m_bRootMotion ? A.m_RootVelocity : xmath::fvec3(0, 0, 0);
            std::fprintf(&F, "{\"t\":%.4f,\"w\":%d,\"e\":%llu,\"pu\":%d,\"sk\":%d,\"clip\":%d,\"ct\":%.4f,\"jumps\":%u,\"move\":[%.3f,%.3f],\"rv\":[%.4f,%.4f],\"stride\":%.3f,\"warp\":%.2f,\"back\":%.2f,\"pos\":[%.4f,%.4f,%.4f],\"yaw\":%.2f,\"locked\":["
                , T, World, (unsigned long long)Entity, int(bByUpdate), It->second, A.m_Clip, A.m_Time, A.m_MatchJumps, A.m_Move.m_X, A.m_Move.m_Z, RV.m_X, RV.m_Z, A.m_WarpStride, A.m_WarpAngle * 57.29578f, A.m_WarpBack * 57.29578f
                , P.m_X, P.m_Y, P.m_Z, std::atan2(Fwd.m_X, Fwd.m_Z) * 57.29578f);
            const anim_poser& Src = m_pUpdated && m_pUpdated->Posed(Entity) ? *m_pUpdated : static_cast<const anim_poser&>(*this);      // (K0c: whoever posed it holds its state)
            if (auto TI = Src.m_Tracks.find(Entity); TI != Src.m_Tracks.end()) for (std::size_t i = 0; i < TI->second.m_Lock.m_Legs.size(); ++i) std::fprintf(&F, i ? ",%d" : "%d", int(TI->second.m_Lock.m_Legs[i].m_bLocked));
            std::fprintf(&F, "],\"tw\":%.4f", Tw);
            if (auto TI = Src.m_Tracks.find(Entity); TI != Src.m_Tracks.end() && (TI->second.m_GroundDid[0] != 0 || TI->second.m_GroundDid[1] != 0)) std::fprintf(&F, ",\"gr\":[%.4f,%.4f,%.4f]", TI->second.m_GroundDid[0], TI->second.m_GroundDid[1], TI->second.m_GroundDid[2]);      // (GROUND: the hips' way, what a short leg asked, what it got)
            if (auto TI = Src.m_Tracks.find(Entity); TI != Src.m_Tracks.end() && !TI->second.m_GroundUnder.empty())
            {   // (the ground under each foot: its bone, the height in the world. Without it a reader takes the floor as level, and a horse on a ramp of 15 degrees had its front feet "36 cm in the floor")
                const float Sy = L2W.ExtractScale().m_Y; std::fprintf(&F, ",\"gu\":["); for (std::size_t i = 0; i < TI->second.m_GroundUnder.size(); ++i) std::fprintf(&F, "%s[%d,%.4f]", i ? "," : "", int(TI->second.m_GroundUnder[i][0]), P.m_Y + Sy * TI->second.m_GroundUnder[i][1]); std::fprintf(&F, "]");
            }
            if (auto TI = Src.m_Tracks.find(Entity); TI != Src.m_Tracks.end() && TI->second.m_FeetGo > 0) std::fprintf(&F, ",\"about\":[%.2f,%.2f,%.2f]", TI->second.m_Pivot, TI->second.m_FeetAsk, TI->second.m_FeetGo);      // (an animal comes about: round a point so far ahead of its hips, its feet so fast)
            if (auto TI = Src.m_Tracks.find(Entity); TI != Src.m_Tracks.end() && !TI->second.m_Near.empty())
            {
                std::fprintf(&F, ",\"near\":[");
                for (std::size_t i = 0; i < TI->second.m_Near.size(); ++i) { const auto& n = TI->second.m_Near[i]; std::fprintf(&F, "%s[%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f]", i ? "," : "", int(n[0]), int(n[1]), n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9]); }
                std::fprintf(&F, "]");
            }
            if (auto TI = Src.m_Tracks.find(Entity); TI != Src.m_Tracks.end())
            {   // ("lk" per leg - the pop explainer's signals, 2026-12-20): stepping, settle step, weight, the pose's foot to the pin (cm, ground plane),
                // the release offset still eased (cm), the drawn foot to the pose's foot (cm, 3D), the soft reach; "pose_foot" world (m); "inr": the
                // pose inertializer active and its elapsed time
                const auto& Tk = TI->second;
                std::fprintf(&F, ",\"lk\":[");
                for (std::size_t i = 0; i < Tk.m_Lock.m_Legs.size(); ++i)
                {
                    const auto& Lg = Tk.m_Lock.m_Legs[i];
                    std::fprintf(&F, "%s[%d,%d,%.3f,%.2f,%.2f,%.2f,%.3f,%.4f,%.4f,%.4f]", i ? "," : "", int(Lg.m_bStepping), int(Lg.m_bSettleStep), Lg.m_W
                        , 100 * std::hypot(Lg.m_Last.m_X - Lg.m_Pin.m_X, Lg.m_Last.m_Z - Lg.m_Pin.m_Z), 100 * Lg.m_Off.Length(), 100 * (Lg.m_Drawn - Lg.m_Last).Length(), Lg.m_Soft
                        , Lg.m_Last.m_X, Lg.m_Last.m_Y, Lg.m_Last.m_Z);
                }
                std::fprintf(&F, "],\"inr\":[%d,%.3f]", int(Tk.m_In.m_bActive), Tk.m_In.m_Elapsed);
                for (int k = 0; k < int(Tk.m_MoreOv.size()); ++k) if (const auto& Mo = Tk.m_MoreOv[std::size_t(k)]; Mo.m_Ov.m_bActive) std::fprintf(&F, ",\"ov%d\":[%d,%.3f,%.3f]", k + 1, Mo.m_OvClip, Mo.m_Ov.m_Weight, Mo.m_Ov.m_Time);
                if (Tk.m_Ov.m_bActive) std::fprintf(&F, ",\"ov\":[%d,%.3f,%.3f]", Tk.m_OvClip, Tk.m_Ov.m_Weight, Tk.m_Ov.m_Time);     // (the upper-body layer: its clip, weight and time)
                if (Tk.m_AimSt.m_W > 1e-3f && A.m_AimPoses > 0) std::fprintf(&F, ",\"aim\":[%.2f,%.3f,%.1f,%.1f,%.4f,%.4f,%.4f]", Tk.m_AimOff, Tk.m_AimSt.m_W, Tk.m_AimSt.m_Yaw * 57.29578f, Tk.m_AimSt.m_Pitch * 57.29578f, Tk.m_AimLine.m_X, Tk.m_AimLine.m_Y, Tk.m_AimLine.m_Z);     // (aim poses: deg off the target, weight, the eased angles, the hand's line, world)
            }
            std::fprintf(&F, ",\"ask\":[%.3f,%.3f],\"fo\":%u", A.m_Ask.m_X, A.m_Ask.m_Z, xlionrender::FeelOff());      // (the game's asked move: the input the body answers - feelcheck)
            std::fprintf(&F, ",\"face\":[%.3f,%.3f],\"ctd\":%.3f,\"fm\":%d,\"sw\":[%d,%u]", A.m_Face.m_X, A.m_Face.m_Z, A.m_ClipTurnDt * 57.29578f, int(A.m_FacePlan.m_Mode), int(A.m_LastSwitch), A.m_nSwitches);     // (the facing asked, world; the clip's root turn this frame, deg: animcheck's turn sensors)
            if (A.m_CourseItem >= 0) std::fprintf(&F, ",\"ci\":%d", A.m_CourseItem);      // (the Locomotion.Course item it walks: a turn sensor knows each change's time)
            if (A.m_bRootOff) std::fprintf(&F, ",\"cap\":[%.4f,%.4f]", A.m_RootOffCap.m_X, A.m_RootOffCap.m_Z);     // (the capsule - the player's control - where it is drawn: its response to input is judged, not the body's)
            std::fprintf(&F, ",\"events\":[");
            for (int i = 0; i < A.m_nFired; ++i) std::fprintf(&F, i ? ",[%d,%d,%u]" : "[%d,%d,%u]", int(A.m_Fired[std::size_t(i)].m_Kind), int(A.m_Fired[std::size_t(i)].m_Bone), A.m_Fired[std::size_t(i)].m_NameHash);
            std::fprintf(&F, "]");
            if (auto SI = Src.m_AnimSkeleton.find(&Skel); SI != Src.m_AnimSkeleton.end() && SI->second.m_LookAt.valid() && int(m_PoseWorlds.size()) > SI->second.m_LookAt.m_Head)
            {   // (the head's forward, world: where it looks - the look-at's result; the bones' positions alone do not show a head's turn)
                const auto& C = SI->second.m_LookAt;
                const auto H = (L2W.ExtractRotation().NormalizeSafeCopy() * (m_PoseWorlds[std::size_t(C.m_Head)].ExtractRotation().NormalizeSafeCopy() * C.m_HeadRestInv)) * C.m_Forward;
                std::fprintf(&F, ",\"look\":[%.4f,%.4f,%.4f]", H.m_X, H.m_Y, H.m_Z);
            }
            // (its mood, how much of it is asked, and how much is on its tail now)
            if (const auto Ti = Src.m_Tracks.find(Entity); Ti != Src.m_Tracks.end() && (Ti->second.m_MoodW > 0 || Ti->second.m_TailShape.m_Weight > 0)) std::fprintf(&F, ",\"mood\":[%d,%.3f,%.3f]", int(Ti->second.m_Mood), Ti->second.m_MoodW, Ti->second.m_TailShape.m_Weight);
            // (a hand that uses a thing: the phase (1 goes, 2 on it, 3 back), which hand, how far it has come 0..1, short by (mm), and where its point is from the place, mm - measured on the pose drawn)
            if (const auto Ti = Src.m_Tracks.find(Entity); Ti != Src.m_Tracks.end() && Ti->second.m_ReachOut.m_Hand >= 0)
            {
                const auto& O = Ti->second.m_ReachOut; const auto Ri = Src.m_Reaches.find(Entity); std::fprintf(&F, ",\"use\":[%d,%d,%.3f,%.1f,%.1f]", int(O.m_Phase), O.m_Hand, O.m_W, O.m_Miss * 1000, Ri == Src.m_Reaches.end() || O.m_Bone < 0 || O.m_Bone >= int(m_PoseWorlds.size()) ? -1.0f : (L2W * (m_PoseWorlds[std::size_t(O.m_Bone)].ExtractPosition() + m_PoseWorlds[std::size_t(O.m_Bone)].ExtractRotation().NormalizeSafeCopy() * O.m_Grasp) - Ri->second.m_At.m_At).Length() * 1000);
            }
            // (a hand that carries something: as above, and then where the thing is and how it is turned)
            if (const auto Ti = Src.m_Tracks.find(Entity); Ti != Src.m_Tracks.end() && Ti->second.m_HoldOut.m_Hand >= 0)
            {
                const auto& O = Ti->second.m_HoldOut; const auto Hi = Src.m_Holds.find(Entity); const auto P = Hi == Src.m_Holds.end() ? xmath::fvec3(0, 0, 0) : Hi->second.m_ThingP; const auto Q = Hi == Src.m_Holds.end() ? xmath::fquat(0, 0, 0, 0) : Hi->second.m_ThingQ;
                std::fprintf(&F, ",\"hold\":[%d,%d,%.3f,%.1f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f]", int(O.m_Phase), O.m_Hand, O.m_W, O.m_Miss * 1000, P.m_X, P.m_Y, P.m_Z, Q.m_X, Q.m_Y, Q.m_Z, Q.m_W);
            }
            // (a tail that uses or carries something: the phase, how far it has come, short by (mm), where the bar is from where its bone has it (mm, -1: it carries it), then the thing as in "hold")
            if (const auto Ti = Src.m_Tracks.find(Entity); Ti != Src.m_Tracks.end() && Ti->second.m_TailOut.m_Hand >= 0)
            {
                const auto& O = Ti->second.m_TailOut; const auto Ri = Src.m_TailReaches.find(Entity); const auto Hi = Src.m_TailHolds.find(Entity); const auto P = Hi == Src.m_TailHolds.end() ? xmath::fvec3(0, 0, 0) : Hi->second.m_ThingP; const auto Q = Hi == Src.m_TailHolds.end() ? xmath::fquat(0, 0, 0, 0) : Hi->second.m_ThingQ; const auto b = std::size_t(std::max(0, O.m_Bone));
                std::fprintf(&F, ",\"tail\":[%d,%.3f,%.1f,%.1f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f]", int(O.m_Phase), O.m_W, O.m_Miss * 1000, Hi != Src.m_TailHolds.end() || Ri == Src.m_TailReaches.end() || b >= m_PoseWorlds.size() ? -1.0f : (L2W * (m_PoseWorlds[b].ExtractPosition() + m_PoseWorlds[b].ExtractRotation().NormalizeSafeCopy() * O.m_Grasp) - Ri->second.m_At.m_At).Length() * 1000, P.m_X, P.m_Y, P.m_Z, Q.m_X, Q.m_Y, Q.m_Z, Q.m_W);
            }
            // (a hand or a foot held out of a thing: which limb (two arms, two legs), how far the hand and the elbow are pushed now, and how far the hand's push is from what is asked, mm)
            if (const auto Ti = Src.m_Tracks.find(Entity); Ti != Src.m_Tracks.end() && Ti->second.m_bKeep)
            {
                std::fprintf(&F, ",\"keep\":["); bool bFirst = true;
                for (int h = 0; h < 4; ++h) if (const auto& K = Ti->second.m_Keep[std::size_t(h)]; K.m_Hand.LengthSq() + K.m_Elbow.LengthSq() > 1e-8f) { std::fprintf(&F, "%s[%d,%.1f,%.1f,%.1f]", bFirst ? "" : ",", h, K.m_Hand.Length() * 1000, K.m_Elbow.Length() * 1000, K.m_Late * 1000); bFirst = false; }
                std::fprintf(&F, "]");
            }
            // (per wrist: the degrees the skin there is wrung by - the hand against the last bone before it - and those the forearm is turned about itself; the positions do not show a twist)
            if (auto SI = Src.m_AnimSkeleton.find(&Skel); SI != Src.m_AnimSkeleton.end() && !SI->second.m_Wrists.empty() && m_PoseWorlds.size() == SI->second.m_Parent.size())
            {
                const auto& SD = SI->second; const auto Rot = [&](int b) { return m_PoseWorlds[std::size_t(b)].ExtractRotation().NormalizeSafeCopy(); }; std::fprintf(&F, ",\"wrist\":[");
                for (std::size_t i = 0; i < SD.m_Wrists.size(); ++i)
                {
                    const auto& W = SD.m_Wrists[i]; const std::size_t f = std::size_t(W.m_Forearm); const int p = SD.m_Parent[f];
                    std::fprintf(&F, i ? ",[%.1f,%.1f]" : "[%.1f,%.1f]", xanimation::WristTwistLeft(SD.view(), W, SD.m_Rest, Rot) * 57.29578f, p < 0 ? 0.0f : xanimation::TwistFrom(Rot(p).ConjugateCopy() * Rot(W.m_Forearm), SD.m_Rest.m_Rotation[f], SD.m_Rest.m_Rotation[f] * W.m_Axis) * 57.29578f);
                }
                std::fprintf(&F, "]");
            }
            // (per leg: whether the clip's own Footstep/Contact events say that foot is down now - the ground truth a slide metric needs; a
            // height test also counts a run's swing skimming the ground)
            if (auto SI = Src.m_AnimSkeleton.find(&Skel); SI != Src.m_AnimSkeleton.end() && !A.m_Package.empty())
                if (auto* pPkg = [&] { using namespace xlioncore::resources; return static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, A.m_Package.m_Instance.m_Value)); }();
                    pPkg && A.m_Clip >= 0 && A.m_Clip < int(pPkg->getClips().size()))
                {
                    std::fprintf(&F, ",\"contact\":[");
                    const auto Ev = pPkg->getClipEvents(A.m_Clip);
                    for (std::size_t l = 0; l < SI->second.m_Warp.m_Legs.size(); ++l)
                    {
                        // (played mirrored, the events of the other side's foot are this one's, as the foot lock reads them)
                        const auto& Mir = SI->second.m_Mirror.m_Bones; const int iLeg = SI->second.m_Warp.m_Legs[l].m_Foot;
                        const int iFoot = A.m_bMirror && iLeg >= 0 && std::size_t(iLeg) < Mir.size() && Mir[std::size_t(iLeg)].m_Src >= 0 ? int(Mir[std::size_t(iLeg)].m_Src) : iLeg;
                        bool bDown = false;
                        for (const auto& E : Ev)
                            if (E.m_iBone == iFoot && (E.m_Kind == xanim_package::event_kind::FOOTSTEP || E.m_Kind == xanim_package::event_kind::CONTACT)
                                && A.m_Time >= E.m_Time && A.m_Time <= E.m_Time + E.m_Duration) bDown = true;
                        std::fprintf(&F, l ? ",%d" : "%d", int(bDown));
                    }
                    std::fprintf(&F, "]");
                }
            if (pGeom && m_PoseWorlds.size() >= Bones.size())
            {   // ("sole": the underside of each foot as it is drawn, in the world, in the order of the skeleton's FOOT bones: x, y, z of its points; "sole0": how high each foot's lowest one is in the body as it was made, before its size. A joint says nothing of a heel in the floor)
                const auto& So = SolesOf(Skel, *pGeom); thread_local std::vector<xmath::fmat4> Sm; Sm.resize(Bones.size()); for (const auto& f : So) for (const auto& p : f) for (std::size_t j = 0; j < 4; ++j) if (p.m_W[j] > 0) Sm[p.m_Bone[j]] = m_PoseWorlds[p.m_Bone[j]] * Bones[p.m_Bone[j]].m_InvBindPose;
                if (!So.empty()) { std::fprintf(&F, ",\"sole0\":["); for (std::size_t f = 0; f < So.size(); ++f) { float Low = So[f].empty() ? 0.0f : 1e30f; for (const auto& p : So[f]) Low = std::min(Low, p.m_Rest); std::fprintf(&F, f ? ",%.5f" : "%.5f", Low); } std::fprintf(&F, "],\"sole\":["); for (std::size_t f = 0; f < So.size(); ++f) { std::fprintf(&F, f ? ",[" : "["); for (std::size_t i = 0; i < So[f].size(); ++i) { const auto At = L2W.TransformPosition(xanimation::SoleAt<xmath::fmat4>(So[f][i], Sm)); std::fprintf(&F, "%s%.5f,%.5f,%.5f", i ? "," : "", At.m_X, At.m_Y, At.m_Z); } std::fprintf(&F, "]"); } std::fprintf(&F, "]"); }
            }
            std::fprintf(&F, ",\"b\":[");
            for (std::size_t i = 0; i < m_PoseWorlds.size(); ++i) { const auto W = L2W * m_PoseWorlds[i].ExtractPosition(); std::fprintf(&F, i ? ",%.4f,%.4f,%.4f" : "%.4f,%.4f,%.4f", W.m_X, W.m_Y, W.m_Z); }
            std::fprintf(&F, "]}\n");
            if ((++m_Trace.m_Lines & 63) == 0) std::fflush(&F);
        }


        // The skeleton posed by an active ragdoll's bodies (blended between the last two fixed steps by Alpha), right after PoseWithLibrary
        // (its animated pose: the bones the ragdoll does not own keep it): world rigid frames -> the local pose under this entity -> model space
        void PoseFromRagdoll(const xskeleton::skeleton& Skel, const xlioncore::physics::ragdoll& Rd, float Alpha, const xmath::fmat4& L2W, std::vector<xmath::fmat4>& Out)
        {
            const auto& S = m_AnimSkeleton[&Skel];
            const auto View = S.view(); const auto n = std::size_t(View.count());
            const xanimation::rigid E{ L2W.ExtractPosition(), L2W.ExtractRotation().NormalizeSafeCopy() };
            const float Scale = L2W.ExtractScale().m_X;
            m_RdAnim.resize(n); m_RdOut.resize(n); m_RdScale.resize(n);
            xanimation::RigidBoneWorlds(View, *m_pAnimUsed, E, Scale, m_RdAnim, m_RdScale);
            xlioncore::physics::PoseRagdoll(Rd, View, Alpha, m_RdAnim, m_RdOut);
            m_RdPose = *m_pAnimUsed;
            xanimation::LocalFromRigidWorlds(View, m_RdOut, m_RdScale, E, Scale, m_RdPose);
            Out.resize(n);
            xanimation::ComputeBoneWorlds(View, m_RdPose, Out);
        }

        void ReleaseSkinned(skinned_entity& E) noexcept
        {
            for (auto& M : E.m_Mesh) if (M.isValid()) { m_Renderer.DestroyMesh(M); M = {}; }
            for (auto& B : E.m_Bones) if (B.m_Private) m_pDevice->Destroy(std::move(B));       // (the device frees them once no frame in flight reads them)
            E.m_pGeom = nullptr; E.m_nBones = 0;
        }

        // A light shines along its entity's -Y
        static xmath::fvec3 DownOf(const xmath::fmat4& L2W) noexcept { auto D = L2W.TransformDirection({ 0, -1, 0 }); D.NormalizeSafe(); return D; }

        void AddSun(const light_sun& L, const xmath::fmat4& L2W) noexcept
        {
            if (m_Stats.m_bSun++) return;               // one sun: the first
            m_Scene.m_Sun = { .m_Direction = DownOf(L2W), .m_Color = L.m_Color, .m_Intensity = L.m_Intensity, .m_bCastShadows = L.m_bCastShadows, .m_ShadowTileSize = std::max(L.m_ShadowTileSize, 0.01f), .m_bGI = L.m_bGI, .m_SourceAngle = std::max(L.m_SourceAngle, 0.0f), .m_ShadowLevelBlend = std::clamp(L.m_ShadowLevelBlend, 0.01f, 0.95f), .m_ShadowDetailDistance = std::max(L.m_ShadowDetailDistance, 1.0f) };
        }

        // The air's components (scene::air_settings): the first Fog and Smoke, the first 4 boxes; the rest counted, reported by fillAir
        void AddFog(const fog& F, const xmath::fvec3& Pos) noexcept
        {
            auto& A = m_Scene.m_Air; A.m_bOn = true;
            if (A.m_nFogs++) return;
            A.m_FogDensity = std::max(F.m_Density, 0.0f); A.m_FogHeight = std::max(F.m_HeightFade, 1e-3f); A.m_FogWhite = std::clamp(F.m_Whiteness, 0.0f, 1.0f); A.m_FogGlow = std::clamp(F.m_Glow, 0.0f, 0.9f); A.m_FogSky = std::clamp(F.m_SkyLight, 0.0f, 1.0f);
            A.m_FogFloor = Pos.m_Y; A.m_Far = std::max(F.m_Distance, 1.0f); A.m_bSurfaces = F.m_bShadowsOnSurfaces;
        }
        void AddFogVolume(const fog_volume& V, const xmath::fvec3& Pos) noexcept
        {
            auto& A = m_Scene.m_Air; A.m_bOn = true; ++A.m_nBoxesSeen;
            if (A.m_nBoxes >= air_settings::max_boxes_v) return;
            const xmath::fvec3 H(std::abs(V.m_Size.m_X) * 0.5f, std::abs(V.m_Size.m_Y) * 0.5f, std::abs(V.m_Size.m_Z) * 0.5f);
            A.m_BoxLo[A.m_nBoxes] = Pos - H; A.m_BoxHi[A.m_nBoxes] = Pos + H; A.m_BoxDensity[A.m_nBoxes] = std::max(V.m_Density, 0.0f); ++A.m_nBoxes;
        }
        void AddGroundMist(const ground_mist& M, const xmath::fvec3& Pos) noexcept
        {
            auto& A = m_Scene.m_Air; A.m_bOn = true;
            if (A.m_nMists++) return;
            A.m_bMist = true; A.m_MistGround = Pos.m_Y; A.m_MistDensity = std::max(M.m_Density, 0.0f); A.m_MistHeight = std::max(M.m_Height, 0.02f);
            A.m_MistClose = std::max(M.m_CloseTime, 0.1f); A.m_MistUneven = std::clamp(M.m_Uneven, 0.0f, 1.0f);
        }
        void AddSmoke(const smoke& S, const xmath::fvec3& Pos) noexcept
        {
            auto& A = m_Scene.m_Air; A.m_bOn = true;
            if (A.m_nBalls++) return;
            A.m_bBall = true; A.m_BallAt = Pos; A.m_BallRadius = std::max(S.m_Radius, 0.01f); A.m_BallDensity = std::max(S.m_Density, 0.0f);
            A.m_BallEdge = std::max(S.m_SoftEdge, 1e-3f); A.m_BallWhite = std::clamp(S.m_Whiteness, 0.0f, 1.0f); A.m_GlowRadius = std::max(S.m_GlowRadius, 0.0f);
            A.m_Glow = S.m_GlowColor * std::max(S.m_GlowIntensity, 0.0f);
        }

        // (Handle: the light's entity - its identity across frames)
        void AddPoint(const light_point& L, const xmath::fvec3& Pos, std::uint64_t Handle = 0) noexcept
        {
            ++m_Stats.m_Lights;
            m_Scene.m_LocalLights.push_back({ .m_Type = local_light::type::POINT, .m_Position = Pos, .m_Radius = L.m_Radius, .m_Color = L.m_Color, .m_Intensity = L.m_Intensity, .m_bCastShadows = L.m_bCastShadows, .m_bGI = L.m_bGI, .m_SourceRadius = std::max(L.m_SourceRadius, 0.0f), .m_Handle = Handle });
        }

        void AddSpot(const light_spot& L, const xmath::fmat4& L2W, std::uint64_t Handle = 0) noexcept
        {
            ++m_Stats.m_Lights;
            m_Scene.m_LocalLights.push_back({ .m_Type = local_light::type::SPOT, .m_Position = L2W * xmath::fvec3(0, 0, 0), .m_Direction = DownOf(L2W), .m_Radius = L.m_Radius
                                            , .m_InnerAngle = L.m_InnerAngle, .m_OuterAngle = std::max(L.m_OuterAngle, L.m_InnerAngle), .m_Color = L.m_Color, .m_Intensity = L.m_Intensity, .m_bCastShadows = L.m_bCastShadows, .m_bGI = L.m_bGI, .m_SourceRadius = std::max(L.m_SourceRadius, 0.0f), .m_Handle = Handle });
        }

        void AddProbe(const reflection_probe_component& P, const xmath::fmat4& L2W) noexcept
        {
            const auto Pos = L2W * xmath::fvec3(0, 0, 0);
            const xmath::fvec3 E{ std::max(P.m_Extents.m_X, 0.01f), std::max(P.m_Extents.m_Y, 0.01f), std::max(P.m_Extents.m_Z, 0.01f) };
            m_Scene.m_Probes.push_back({ .m_Position = Pos, .m_BoxMin = Pos - E, .m_BoxMax = Pos + E, .m_Blend = std::max(P.m_Blend, 0.0f) });
        }

        void SetEnvironment(const environment& E) noexcept
        {
            // The post chain's settings: the Level's Environment (the defaults: Tomas, 2026-11-04 - bloom 0.2, auto exposure and TAA on; XLION_BLOOM, XLION_AUTO_EXPOSURE, XLION_TAA override)
            m_Scene.m_Post = { .m_Bloom = E.m_Bloom, .m_BloomThreshold = E.m_BloomThreshold, .m_BloomKnee = E.m_BloomKnee, .m_BloomSpread = E.m_BloomSpread, .m_bAutoExposure = E.m_bAutoExposure
                             , .m_bTAA = E.m_bTAA, .m_TAABlend = E.m_TAABlend, .m_ExposureKey = E.m_ExposureKey, .m_ExposureRate = E.m_ExposureRate, .m_ExposureMin = E.m_ExposureMin, .m_ExposureMax = E.m_ExposureMax };
            m_RenderGraph = E.m_RenderGraph.m_Instance.m_Value;
            m_Scene.m_Sky     = { .m_Zenith = E.m_SkyZenith, .m_Horizon = E.m_SkyHorizon, .m_Ground = E.m_SkyGround, .m_Intensity = E.m_SkyIntensity };
            // (the sky's cube texture as loaded - a compile replaces it; not a cube (a 2D texture picked by mistake): the gradient)
            if (!E.m_SkyCubemap.empty())
                if (auto* pTex = static_cast<const xgpu::texture*>(xlioncore::resources::GetResource(texture_type_guid_v.m_Value, E.m_SkyCubemap.m_Instance.m_Value)); pTex && pTex->isCubemap())
                    m_Scene.m_Sky.m_pCubemap = pTex;
            m_Scene.m_Ambient = E.m_Ambient;
            m_Scene.m_GI      = { .m_bEnable = E.m_bGI, .m_RayBudget = E.m_GIRayBudget, .m_bPerPixel = E.m_bGIPerPixel, .m_Debug = E.m_GIDebug, .m_RaysPerSurfel = E.m_GIRaysPerSurfel, .m_FilterPasses = E.m_GIFilterPasses, .m_bMoments = E.m_bGIMoments, .m_bHalfRes = E.m_bGIHalfRes, .m_EmissiveScale = E.m_GIEmissiveScale, .m_bShowBlend = true, .m_bEmitterLights = E.m_bGIEmitterLights };     // (m_bShowBlend: a game's and an editor's view - never a jump)
            m_Scene.m_ReflectionMaxRoughness = E.m_bGI ? std::max(E.m_ReflectionMaxRoughness, 0.0f) : 0.0f;
            m_Scene.m_ReflectionPlane        = E.m_bReflectionFloor ? xmath::fvec4{ 0, 1, 0, E.m_bReflectionFloorAuto ? std::numeric_limits<float>::quiet_NaN() : -E.m_ReflectionFloorY } : xmath::fvec4{ 0, 0, 0, 0 };
            m_Scene.m_bDebugReflection       = E.m_bReflectionDebug;
            m_Scene.m_bReflectionScreen      = E.m_bReflectionScreen;
            m_Scene.m_ReflectionTextureMaxRoughness = std::max(E.m_ReflectionTextureMaxRoughness, 0.0f);
            m_Scene.m_ReflectionTextureMinReflectance = std::max(E.m_ReflectionTextureMinReflectance, 0.0f);
        }

        // A SkyDome: the sky drawn as the background - its own cube map, else the Environment's (SetEnvironment first)
        void SetSkyDome(const sky_dome& D) noexcept
        {
            const xgpu::texture* pTex = m_Scene.m_Sky.m_pCubemap;
            if (!D.m_Cubemap.empty())
                if (auto* p = static_cast<const xgpu::texture*>(xlioncore::resources::GetResource(texture_type_guid_v.m_Value, D.m_Cubemap.m_Instance.m_Value)); p && p->isCubemap()) pTex = p;
            m_Scene.m_Sky.m_pBackground         = pTex;
            m_Scene.m_Sky.m_BackgroundIntensity = std::max(D.m_Intensity, 0.0f) * m_Scene.m_Sky.m_Intensity;
            m_Scene.m_Sky.m_bVisible            = pTex != nullptr;
        }

        // A new frame's snapshot: no sun unless a LightSun says so, a dim flat ambient unless an Environment says otherwise
        xmath::fvec3 m_GlobalProbe{ 0, 0, 0 }, m_GlobalLo{ 0, 0, 0 }, m_GlobalHi{ 0, 0, 0 };     // (the automatic probe of a level without one: Render)
        bool         m_bGlobalProbe = false;
        float        m_MistTop = -1e30f;      // (below it a bone pushes the GroundMist; -1e30: the level has none)
        xmath::fvec3 m_FrameLo{ 1e30f, 1e30f, 1e30f }, m_FrameHi{ -1e30f, -1e30f, -1e30f };     // (this frame's drawn bounds)
        void RecaptureGlobalProbe() noexcept { m_bGlobalProbe = false; }     // the level's automatic probe anchored again (its bounds now)
        void Begin() noexcept
        {
            m_Scene.m_Draws.clear();
            m_Scene.m_LocalLights.clear();
            m_Scene.m_Probes.clear();
            m_MistTop = m_Scene.m_Air.m_bMist ? m_Scene.m_Air.m_MistGround + 3.0f * m_Scene.m_Air.m_MistHeight : -1e30f;      // (last frame's: the bodies are gathered before the components)
            m_Scene.m_MistBodies.clear();
            m_Scene.m_Air = {};
            m_FrameLo = xmath::fvec3(1e30f); m_FrameHi = xmath::fvec3(-1e30f);
            m_Scene.m_Sun     = { .m_Intensity = 0, .m_bCastShadows = false };
            m_Scene.m_Sky     = {};
            m_Scene.m_Ambient = { 0.15f, 0.15f, 0.17f };
            m_Scene.m_GI      = {};
            m_Scene.m_ReflectionMaxRoughness = 0; m_Scene.m_ReflectionPlane = { 0, 0, 0, 0 }; m_Scene.m_bDebugReflection = false; m_Scene.m_bReflectionScreen = false;
            m_Stats           = {};
            m_InstanceIds.Begin();

            // The Skinned Meshes not drawn for a while (deleted, hidden) let their bones and meshes go
            for (auto It = m_Skinned.begin(); It != m_Skinned.end();)
                if (m_Frame - It->second.m_Frame > 2u * skin_frames_v) { ReleaseSkinned(It->second); It = m_Skinned.erase(It); }
                else ++It;
            // (a geometry nobody draws: its address may be another's later)
            if (!m_GIPieces.empty()) std::erase_if(m_GIPieces, [&](const auto& P) { return std::ranges::none_of(m_Skinned, [&](const auto& S) { return S.second.m_pGeom == P.first; }); });

            // The override slots not drawn last frame let their materials go
            for (auto It = m_OverrideSlots.begin(); It != m_OverrideSlots.end();)
                if (It->second.m_Frame != m_Frame) { m_Overrides.Release(m_Renderer, It->second.m_Slot); It = m_OverrideSlots.erase(It); }
                else ++It;
            ++m_Frame;

            // Something was compiled again (xlioncore::resources::MarkUpdated): a material made from what changed is made again when next asked for
            if (const auto n = xlioncore::resources::UpdateCount(); n != m_UpdateCount)
            {
                m_UpdateCount = n;
                std::vector<const void*> Now;
                for (auto It = m_Materials.begin(); It != m_Materials.end();)
                {
                    if (MaterialSources(It->first, Now, m_SourceTries[It->first] > missing_tries_v) && Now == It->second.m_From) { ++It; continue; }
                    m_Renderer.DestroyMaterial(It->second.m_Id);
                    It = m_Materials.erase(It);
                }
                // (an override slot whose instance was compiled again: a new source key, a new material when next drawn)
                DropReplacedMeshes();
            }
        }

        using overlay_fn = void (*)(xgpu::cmd_buffer& CmdBuffer, void* pUser) noexcept;

        // The snapshot into this world's view (W x H), then the host's overlay over the tone-mapped image with the scene's depth. Records render
        // passes: call while the frame is built, before the UI is rendered; then Blit inside the UI.
        // XLION_GRID_DEFAULT_MATERIAL=1: these material instances drawn as no material (the renderer's constant material, its albedo the
        // world-space editor grid: xlionrender_geom_standard_frag.glsl) - the engine's default grey SliceCube instance, or XLION_GRID_MATERIALS=
        // <hex guid>,<hex guid>... (ponytail: an env list; a per-material flag if this outlives the gym)
        static bool GridMaterial(std::uint64_t Instance) noexcept
        {
            static const std::vector<std::uint64_t> s_List = []
            {
                std::vector<std::uint64_t> L;
                const char* pOn = xlionrender::Env("XLION_GRID_DEFAULT_MATERIAL");
                if (pOn && pOn[0] == '0') return L;     // (on by default, Tomas 2026-12-04 15:27Z; =0 turns it off)
                const char* p = xlionrender::Env("XLION_GRID_MATERIALS");
                for (const char* q = p ? p : "A434C8D6203172CB"; *q; )
                {
                    char* pEnd = nullptr;
                    const std::uint64_t G = std::strtoull(q, &pEnd, 16);
                    if (pEnd == q) break;
                    L.push_back(G);
                    q = *pEnd == ',' ? pEnd + 1 : pEnd;
                }
                return L;
            }();
            // (a loaded reference holds a pointer: its guid through the core)
            using namespace xlioncore::resources;
            const std::uint64_t G = Instance ? GuidOf(material_instance_type_guid_v.m_Value, Instance) : 0;
            return G && std::find(s_List.begin(), s_List.end(), G) != s_List.end();
        }

        void Render(xgpu::window& Window, xgpu::tools::view& Camera, int W, int H, overlay_fn pOverlay, void* pUser) noexcept
        {
            if (!m_bReady || W <= 1 || H <= 1) return;
            if (m_View.m_Width != W || m_View.m_Height != H)
                if (m_Renderer.CreateView(m_View, { .m_Width = W, .m_Height = H })) return;
            m_Stats.m_Materials = int(m_Materials.size());
            // A level with no ReflectionProbe gets one, anchored once (the reference's fixed global capture: divergence ledger #5): at the
            // centre of the level's drawn bounds, its box those bounds; again only when asked (RecaptureGlobalProbe). Captured and
            // re-captured on change as any probe. (It followed the camera: each re-anchor's capture was followed by a 0.3-0.6 s GPU spike)
            if (m_Scene.m_Probes.empty() && !m_Scene.m_Draws.empty() && m_FrameLo.m_X <= m_FrameHi.m_X)
            {
                if (!m_bGlobalProbe)
                {
                    m_GlobalProbe = (m_FrameLo + m_FrameHi) * 0.5f; m_GlobalLo = m_FrameLo; m_GlobalHi = m_FrameHi; m_bGlobalProbe = true;
                    // (XLION_GLOBAL_PROBE_PAD=1: the box grown by max(4 m, a quarter of the bounds' largest extent) each side. The bounds' top is the
                    // highest block's top: a surface on it (the gym's 3.2 m platform) or a character above it was outside the box - lit by the dim sky
                    // alone, not the probe's capture: the platform blue-grey, Lilly dark above a sharp line, item 150)
                    static const bool s_bPad = [] { const char* p = xlionrender::Env("XLION_GLOBAL_PROBE_PAD"); return !(p && p[0] == '0'); }();     // (on by default, Tomas 2026-12-04 15:27Z; =0 turns it off)
                    if (s_bPad)
                    {
                        const xmath::fvec3 E = m_FrameHi - m_FrameLo;
                        const float Pad = std::max(4.0f, 0.25f * std::max(E.m_X, std::max(E.m_Y, E.m_Z)));
                        m_GlobalLo = m_FrameLo - xmath::fvec3(Pad); m_GlobalHi = m_FrameHi + xmath::fvec3(Pad);
                    }
                }
                m_Scene.m_Probes.push_back({ .m_Position = m_GlobalProbe, .m_BoxMin = m_GlobalLo, .m_BoxMax = m_GlobalHi, .m_Blend = 0 });
            }
            // The post chain: the Environment's RenderGraph (the core's resource: a recompile gives a new one at once), else the built-in one.
            // A RenderGraph that does not load (not compiled yet, an old bundle) keeps the chain the view has: last known good
            // (applied when the source changes - another resource, a recompile - so the Post chain view's own edits stay until then)
            {
                const void* pSource = m_RenderGraph ? xlioncore::resources::GetResource(render_graph_type_guid_v.m_Value, m_RenderGraph) : nullptr;
                if (pSource != m_pAppliedPost || m_RenderGraph != m_AppliedRenderGraph)
                {
                    if (pSource)
                    {
                        const auto& B = *static_cast<const xrender_graph::bundle*>(pSource);
                        m_View.m_PostDesc = B.m_Desc;
                        for (std::size_t c = 0; c < m_View.m_PostCustomSpirv.size(); ++c) m_View.m_PostCustomSpirv[c] = c < B.m_Spirv.size() ? B.m_Spirv[c] : std::vector<std::int32_t>{};     // (its custom nodes' shaders: the bundle's shader links)
                        m_View.SetStageDescs(B.m_Stages);       // (the frame stages' descriptions: the plugin's Stages, render graph R3)
                        m_View.m_StagesOff = B.m_StagesOff;      // (and the ones bypassed)
                        m_View.StageParams().clear(); for (const auto& P : B.m_StageParams) m_View.StageParams().emplace_back(P.m_Name, P.Word());      // (and the parameters it sets)
                    }
                    else if (!m_RenderGraph) { m_View.m_PostDesc = xlionrender::post::desc::Default(); m_View.SetStageDescs({}); m_View.m_StagesOff.clear(); m_View.StageParams().clear(); }
                    if (pSource || !m_RenderGraph) { m_pAppliedPost = pSource; m_AppliedRenderGraph = m_RenderGraph; }
                }
            }
            // (no bounced light until its programs are made: seconds on a PC that never met them)
            const bool bGI = std::exchange(m_Scene.m_GI.m_bEnable, m_Scene.m_GI.m_bEnable && m_Renderer.isGIReady(m_Scene));
            m_Renderer.Render(Window, m_Scene, m_View, Camera, [&](xgpu::cmd_buffer& CmdBuffer) { if (pOverlay) pOverlay(CmdBuffer, pUser); });
            m_Scene.m_GI.m_bEnable = bGI;
        }

        std::uint64_t PickPixel(int X, int Y, float* pDistance = nullptr) noexcept { return m_Renderer.PickPixel(m_View, X, Y, pDistance); }

        void Blit(xgpu::cmd_buffer& CmdBuffer) noexcept
        {
            if (m_bReady && m_View.m_Width > 0) m_Renderer.Blit(CmdBuffer, m_View);
        }

        ~scene_renderer() noexcept
        {
            if (!m_bReady) return;
            m_Renderer.DestroyView(m_View);
            m_Overrides.Clear(m_Renderer);
            for (auto& [Key, M] : m_Materials) m_Renderer.DestroyMaterial(M.m_Id);
            for (auto& [Key, P] : m_Plain) { if (P.m_Id.isValid()) m_Renderer.DestroyMaterial(P.m_Id); if (P.m_Texture.m_Private) m_pDevice->Destroy(std::move(P.m_Texture)); }
            for (auto& [Key, M] : m_Meshes)     m_Renderer.DestroyMesh(M.m_Id);
            for (auto& [Key, M] : m_PrimMeshes) m_Renderer.DestroyMesh(M);
            for (auto& [Key, E] : m_Skinned)    ReleaseSkinned(E);
        }
    };
}

#endif

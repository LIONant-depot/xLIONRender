#ifndef XLIONRENDER_SYSTEM_H
#define XLIONRENDER_SYSTEM_H
#pragma once
#include <map>
#include <deque>

// The render system - compiled entirely inside LIONRender.dll (see xlionrender_plugin_entry.cpp, the
// only place RegisterComponents<primitive>()/RegisterSystems<system>() are called). Same reasoning as
// xlioncore::physics::system: xecs::component::type::info_v<T> is per-binary, so registration and
// every query/entity-iteration call for a component have to be compiled into the same binary - this
// one, not xLION.exe. Queries xlioncore::transform for pose (shared with physics); size is
// Transform.Scale. OnUpdate only ever calls
// SubmitInternal (xlionrender_internal.h) - it does not touch xGPU/cmd_buffer at all; the actual draw
// calls happen later, from the host's own turn, via the exported xlionrender::Draw (xlionrender_api.h)
// - see xlionrender_renderer.h's comment.
//
// Collect() (not OnUpdate) is what actually runs the query - called from Draw every frame regardless
// of Play state (see xlionrender_api.cpp). Editor-created entities only become visible to Search/Foreach
// after xecs::archetype::mgr::UpdateStructuralChanges() flushes their pending pool append - the host
// calls that unconditionally each frame too (xlevel_session.h), not just while Playing.
#include "xlionrender_env.h"          // (the environment switches: xlionrender::Env)
#include "xlionrender_view.h"
#include "xlionrender_primitive.h"
#include "xlionrender_text.h"
#include "xlionrender_text_layout.h"
#include "xlionrender_text_renderer.h"
#include "xlionrender_internal.h"
#include "xlionrender_scene_renderer.h"
#include "dependencies/xLIONCore/src/resources/xlioncore_resources_api.h"
#include "dependencies/xGPU/source/xGPU.h"
// LIONCore.dll owns (registers) these components; this DLL only needs their types/reflection, so
// they are read import-only (see xscript_registration.h). Without this, every compiler that runs
// the dynamic initializers of the headers' inline g_AutoReg_* variables (clang/gcc always do; MSVC
// happens to drop the unreferenced ones) gives LIONRender its own registration of transform,
// static_tag, the physics components, ... - a second bit per GUID, and whichever copy sorts last
// wins findComponentTypeInfo, leaving LIONCore's own info_v copies (which its systems query)
// pointing at a bit no entity has (Linux: the ground's static_tag was invisible to physics, so it
// became a kinematic body). The few LIONCore types this DLL queries are synced by GUID in
// XecsPlugin_RegisterSystems (xlionrender_plugin_entry.cpp).
#define XSCRIPT_IMPORT_ONLY
#include "dependencies/xLIONCore/src/transform/xlioncore_transform.h"
#include "dependencies/xLIONCore/src/transform/xlioncore_hierarchy.h"
#include "dependencies/xLIONCore/src/transform/xlioncore_locomotion.h"
#include "dependencies/xLIONCore/src/tags/xlioncore_tags.h"
#include "dependencies/xLIONCore/src/physics/xlioncore_physics.h"
#include "dependencies/xLIONCore/src/game/xlioncore_game.h"
#undef  XSCRIPT_IMPORT_ONLY
#include "plugins/xscript_module.plugin/source/Runtime/xscript_registration.h"   // registering macro back for anything after
#include "dependencies/xeditor_tools/src/xeditor_tools_picking.h"
#include "dependencies/xLIONCore/src/physics/xlioncore_ragdoll_api.h"
#include "dependencies/xAnimation/source/nervous/xanimation_nervous.h"
#include "dependencies/xAnimation/source/motion/xanimation_warp_window.h"
#include "dependencies/xAnimation/source/motion/xanimation_recovery.h"
#include "xlionrender_recovery_vs.h"
#include "dependencies/xAnimation/source/motion/xanimation_distance_match.h"
#include "dependencies/xAnimation/source/physical/xanimation_get_up.h"
#include "dependencies/xAnimation/source/motion/xanimation_reflex_pose.h"
#include "dependencies/xLIONCore/src/physics/xlioncore_physics_api.h"     // CastRayClosest (the feet's ground, K3)
#include "dependencies/xstrtool/source/xstrtool.h"           // (a clip requested by name: its hash, as the compiler makes it)
#include "plugins/xragdoll.plugin/source/xragdoll_body_graph.h"
#include "plugins/xlocomotion.plugin/source/xlocomotion.h"
#include <cstring>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <chrono>
#include <limits>
#include <string>
#include <unordered_map>

namespace xlionrender
{
    // R213: each swinging foot's landing, planned once when it lifts: the clip's next contact for that foot (its frames ahead, the root
    // motion between), the ground there cast at the sole's four bottom corners; a landing whose corners disagree by more than 3 cm (a
    // step's edge, a ramp's side) is moved to the nearest spot (5-20 cm, 8 directions) where they agree; the foot is pinned there when it
    // lands. Until then the leg's ground (G) goes from where it lifted to where it will land, with a hump of half the rise mid-swing so the
    // foot clears the step on its way. ponytail: a looping clip's root motion across its end is taken as two pieces, the turn ignored there
    template<typename T_CAST>
    inline void PlanFootSteps(step_planner& Pl, const std::array<bool, 4>& Down, const xanimation::skeleton_data& S, const animation& A, const xanim_package::anim_package& Pkg
                         , const xanimation::rigid& E, float Scale, const xmath::fmat4& L2W, std::array<xanimation::ground_contact, 4>& G, std::size_t nG
                         , std::span<const float> FeetH, std::span<const std::array<xmath::fvec3, 8>> Soles, const xanimation::pose& Now, float Dt, T_CAST&& CastDown) noexcept
    {
        const auto* pPkg = &Pkg;
        const int nLegs = int(std::min<std::size_t>(S.m_Warp.m_Legs.size(), 4));
        if (A.m_Clip < 0 || A.m_Clip >= int(pPkg->getClips().size())) return;
        const auto& C = pPkg->getClips()[std::size_t(A.m_Clip)];
        const float Len = C.m_FPS > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 0.0f;
        if (Len <= 0) return;
        auto Wrap = [&](float t) { return A.m_bLoop ? t - Len * std::floor(t / Len) : std::clamp(t, 0.0f, Len); };
        auto Root = [&](float t0, float dt) -> xanimation::root_step      // (the root's move over dt from t0, in the frame at t0)
        {
            const float a = Wrap(t0), b = a + dt;
            if (b <= Len || !A.m_bLoop) return xanimation::RootStep(*pPkg, A.m_Clip, a, std::min(b, Len));
            auto r0 = xanimation::RootStep(*pPkg, A.m_Clip, a, Len), r1 = xanimation::RootStep(*pPkg, A.m_Clip, 0, b - Len);
            return { r0.m_Move + r1.m_Move, r0.m_Turn + r1.m_Turn };
        };
        auto Cast = [&](const xmath::fvec3& Pw, float Reach, float& Yw) -> bool { return CastDown(Pw + xmath::fvec3(0, Reach, 0), xmath::fvec3(0, -2.0f * Reach, 0), Yw); };
        const float Reach = 0.9f * Scale;
        for (int l = 0; l < nLegs; ++l)
        {
            const auto i = std::size_t(l);
            if (Down[i]) { Pl.m_bPlanned[i] = false; Pl.m_bValid[i] = false; continue; }        // (landed: the next lift plans again)
            if (!Pl.m_bPlanned[i])
            {   // the lift: find the clip's next contact for this foot
                Pl.m_bPlanned[i] = true; Pl.m_bValid[i] = false; Pl.m_Elapsed[i] = 0; Pl.m_Duration[i] = 0;
                Pl.m_GroundLift[i] = l < int(nG) && G[i].m_bHit ? G[i].m_Height : 0.0f;
                const auto& Lg = S.m_Warp.m_Legs[i]; const float FH = l < int(FeetH.size()) ? FeetH[i] : (i < S.m_FootHeights.size() ? S.m_FootHeights[i] : 0.0f);
                xanimation::pose P, Scratch; xmath::fvec3 Prev{}; bool bPrev = false; const float h = 1.0f / 60.0f, Sp = std::max(0.1f, A.m_Speed);
                for (int k = 2; k <= 60; ++k)       // (up to a second of the clip ahead)
                {
                    const float tau = float(k) * h * Sp;
                    if (!xanimation::SampleClip(S, *pPkg, A.m_Clip, Wrap(A.m_Time + tau), A.m_bMirror, P, Scratch)) break;
                    xanimation::details::rigid_worlds W; xanimation::details::Worlds(S.view(), P, W);
                    const auto R = Root(A.m_Time, tau);
                    const auto Fm = R.m_Move + xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), R.m_Turn) * W.m_P[Lg.m_Foot];     // (model space of now)
                    const float Spd = bPrev ? std::hypot(Fm.m_X - Prev.m_X, Fm.m_Z - Prev.m_Z) / (h * Sp) : 1e9f;
                    Prev = Fm; bPrev = true;
                    if (W.m_P[Lg.m_Foot].m_Y - FH < 0.03f && Spd < 0.35f)
                    {   // the landing: the ground at the sole's bottom corners there, moved where they agree
                        const auto FootW = L2W.TransformPosition(Fm);
                        const auto Rw = E.m_Q * xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), R.m_Turn) * W.m_R[Lg.m_Foot];
                        std::array<xmath::fvec3, 4> Corner{}; int nc = 0;
                        if (i < Soles.size())
                        {   // (the four lowest corners of the foot box, as it lands)
                            std::array<xmath::fvec3, 8> Cw; for (int c = 0; c < 8; ++c) Cw[std::size_t(c)] = Rw * Soles[i][std::size_t(c)] * Scale;
                            std::sort(Cw.begin(), Cw.end(), [](const auto& a, const auto& b) { return a.m_Y < b.m_Y; });
                            for (int c = 0; c < 4; ++c) Corner[std::size_t(c)] = xmath::fvec3(Cw[std::size_t(c)].m_X, 0, Cw[std::size_t(c)].m_Z);
                            nc = 4;
                        }
                        auto Try = [&](const xmath::fvec3& Off, float& Top) -> bool
                        {
                            float Lo = 1e30f, Hi = -1e30f, Y = 0;
                            if (!Cast(FootW + Off, Reach, Y)) return false;
                            Lo = Hi = Y;
                            for (int c = 0; c < nc; ++c) { if (!Cast(FootW + Off + Corner[std::size_t(c)], Reach, Y)) return false; Lo = std::min(Lo, Y); Hi = std::max(Hi, Y); }
                            Top = Hi; return Hi - Lo <= 0.03f * Scale;
                        };
                        float Top = 0; xmath::fvec3 Off(0, 0, 0); bool bOk = Try(Off, Top);
                        for (float r = 0.05f; !bOk && r <= 0.201f; r += 0.05f)
                            for (int d = 0; d < 8 && !bOk; ++d)
                            {
                                const float a = float(d) * 0.7853982f; const xmath::fvec3 O(std::cos(a) * r * Scale, 0, std::sin(a) * r * Scale);
                                if (Try(O, Top)) { bOk = true; Off = O; }
                            }
                        if (!bOk) Try(Off, Top);        // (nowhere flat near: the highest point under it, never into the step)
                        Pl.m_bValid[i] = true; Pl.m_bMoved[i] = Off.m_X != 0 || Off.m_Z != 0;
                        Pl.m_Pin[i] = xmath::fvec3(FootW.m_X + Off.m_X, Top + FH * Scale, FootW.m_Z + Off.m_Z);
                        Pl.m_GroundLand[i] = (Top - E.m_P.m_Y) / Scale;
                        {   // (the highest ground along the way, toe included: a step's front face between lift and landing)
                            xanimation::details::rigid_worlds Wn; xanimation::details::Worlds(S.view(), Now, Wn);
                            const auto Lw = L2W.TransformPosition(Wn.m_P[Lg.m_Foot]), To = Pl.m_Pin[i];
                            xmath::fvec3 Dir(To.m_X - Lw.m_X, 0, To.m_Z - Lw.m_Z); const float dl = Dir.Length(); if (dl > 1e-4f) Dir = Dir * (1.0f / dl);
                            float Path = Top;
                            for (int k = 1; k <= 6; ++k)
                            {
                                const float f = float(k) / 6.0f; float Y = 0;
                                const auto Q = Lw + (xmath::fvec3(To.m_X, Lw.m_Y, To.m_Z) - Lw) * f + Dir * (0.15f * Scale);     // (the toe ahead of the ankle)
                                if (Cast(Q, Reach, Y)) Path = std::max(Path, Y);
                            }
                            Pl.m_GroundPath[i] = (Path - E.m_P.m_Y) / Scale;
                        }
                        static const bool s_StepTrace = [] { const char* e = xlionrender::Env("XLION_ANIM_STEP_TRACE"); return e && *e == '1'; }();
                        if (s_StepTrace) std::printf("[StepPlan] t %.3f leg %d: lands in %.2f s at %.3f %.3f %.3f (moved %.2f %.2f%s), ground lift %.3f land %.3f path %.3f%c", A.m_Time, l, tau / Sp, Pl.m_Pin[i].m_X, Pl.m_Pin[i].m_Y, Pl.m_Pin[i].m_Z, Off.m_X, Off.m_Z, bOk ? "" : ", no flat spot", Pl.m_GroundLift[i], Pl.m_GroundLand[i], Pl.m_GroundPath[i], 10);
                        Pl.m_Duration[i] = tau / Sp;
                        break;
                    }
                }
            }
            if (!Pl.m_bValid[i] || l >= int(nG)) continue;
            // the swing's ground: lift -> landing, with a hump of half the rise mid-swing (the foot over the step's edge)
            Pl.m_Elapsed[i] += Dt;
            const float p = Pl.m_Duration[i] > 0 ? std::clamp(Pl.m_Elapsed[i] / Pl.m_Duration[i], 0.0f, 1.0f) : 1.0f;
            const float a = Pl.m_GroundLift[i], b = Pl.m_GroundLand[i];
            const float Top = std::max(a, b), Lerp = a + (b - a) * p, Over = Pl.m_GroundPath[i] > Top + 0.01f ? Pl.m_GroundPath[i] + 0.03f : Top;      // (3 cm over something higher than both ends on the way; on flat ground no hump - it lifted the swing 3 cm off the clip, the sole sensor)
            G[i].m_bHit = true; G[i].m_Height = Lerp + std::max(0.0f, Over - Lerp) * std::sqrt(std::max(0.0f, std::sin(3.1415927f * p)));     // (a broad hump: high early, down late)
        }
    }


    inline const std::array<xanimation::step_plan, 4>& PlansOf(const step_planner& Pl) noexcept     // (R213: FrameLoop's view of a planner)
    {
        thread_local std::array<xanimation::step_plan, 4> P;
        for (std::size_t i = 0; i < 4; ++i) { P[i].m_bValid = Pl.m_bValid[i]; P[i].m_bMoved = Pl.m_bMoved[i]; P[i].m_Pin = Pl.m_Pin[i]; }
        return P;
    }

    // The Animation system: while the game runs, each playing Animation's time moves on by the frame's game time x its speed - wrapped into its
    // clip when it loops, stopped at an end when it does not (Playing off). The clip's length from its package as loaded (the Animation's, else
    // its Skinned Mesh's geometry's own); not loaded yet: the time just moves. The pose is the renderer's (scene_renderer::AddSkinnedMesh)
    struct animation_system : xecs::system::instance
    {
        constexpr static auto typedef_v = xecs::system::type::update{ .m_pName = "Animation" };
        animation_system(xecs::game_mgr::instance& GameMgr) noexcept : xecs::system::instance(GameMgr) {}

        // K0c: the Animation system owns the pose. After every character's update (time, root motion, matching, warp, ground casts), each
        // skinned character with an Animation is posed once, on game time, in the frame it is drawn at (its world transform as the renderer
        // reads it: hierarchy propagated, fixed-step interpolation); the renderer draws that pose (scene_renderer::m_pUpdated) and poses only
        // what this did not (an active ragdoll, a world that does not update). Before: posed per view, per-entity state on the wall clock.
        anim_poser m_Poser;
        // (Fable 2026-11-23, A/B: XLION_LEAD_DRAWN=1 - an active ragdoll with a Controller is posed too, the drawn pipeline (blend at matching
        // jumps, warp, foot lock), kept here by entity with the update that posed it: the clip tracker's lead instead of the raw clip sample)
        std::unordered_map<std::uint64_t, std::pair<std::uint32_t, std::vector<xmath::fmat4>>> m_LeadDrawn;
        static bool LeadDrawn(void) noexcept { static const bool b = [] { const char* e = xlionrender::Env("XLION_LEAD_DRAWN"); return e && *e == '1'; }(); return b; }
        // K4's budgeted search queue: at most SearchBudget motion matching searches an update (XLION_ANIM_SEARCH_BUDGET, default 64); a character
        // due for a search past it waits for the next update (its clip plays on; one that is ending still searches). A crowd's searches spread
        // over frames instead of piling on one. ponytail: the same entity order every update - past ~6x the budget in characters searching at 10 Hz the
        // last ones would starve; a round-robin start when crowds get there
        int m_Searches = 0, m_SearchWaits = 0;
        std::unordered_set<std::uint64_t> m_Unposed;     // (the entities already said not posed)
        static inline bool s_bNoDevice = false;           // E61: registered without the render system (a windowless editor): this system opens the core's resources
        static int SearchBudget(void) noexcept { static const int B = [] { const char* e = xlionrender::Env("XLION_ANIM_SEARCH_BUDGET"); return e && *e ? std::max(1, std::atoi(e)) : 64; }(); return B; }
        void OnPreUpdate(void) noexcept { m_Searches = 0; }
        void OnPostUpdate(void) noexcept
        {
            if (scene_renderer::AnimMode() != scene_renderer::anim_mode::NEW) return;
            const auto* pGame = xlioncore::game::From(getGameMgr());
            if (pGame == nullptr) return;
            XPROFILE_SCOPE("Animation: pose (update)");
            using namespace xlioncore::resources;
            if (s_bNoDevice) { static xgpu::device s_None; xlioncore::resources::Initialize(s_None, getGameMgr().m_SceneMgr.m_ProjectPath.c_str()); }     // (E61: once - it returns at once after the first)
            xlioncore::PropagateHierarchy(*this);
            ++m_Poser.m_Update; m_Poser.m_GameDt = std::max(0.0f, pGame->m_Time.m_DeltaTime);
            const auto Interpolate = xlioncore::FixedInterpolateOf(getGameMgr());
            xecs::query::instance Query;
            Query.m_Must.AddFromComponents<xlioncore::transform, skinned_mesh, animation>();
            Foreach(Search(Query), [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const skinned_mesh& Skin, const animation& A
                                      , const xecs::component::parent* pParent, const xlioncore::render_transform* pRender, const ragdoll* pRagdoll) noexcept
            {
                const bool bLead = pRagdoll && pRagdoll->m_bActive && LeadDrawn() && !pRagdoll->m_Controller.empty();     // (XLION_LEAD_DRAWN: a clip tracker's lead = this drawn pose)
                if (pRagdoll && pRagdoll->m_bActive && !bLead) return;           // (the renderer poses it from its bodies)
                auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
                auto* pSkel = pGeom ? static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
                if (pGeom == nullptr || pSkel == nullptr || pSkel->getBones().empty())
                {   // (said once per entity: a character that never animates says why - E61 found the windowless editor had no skin geometry)
                    if (m_Unposed.insert(Ent.m_Value).second) { std::printf("[Anim] entity 0x%llX not posed: %s%c", (unsigned long long)Ent.m_Value, pGeom == nullptr ? "its skin geometry is not loaded" : "its skeleton is not loaded", 10); std::fflush(stdout); }
                    return;
                }
                const auto T = xlioncore::WorldOf(Local, pParent, pRender, Interpolate);
                if (!T.m_Scale.isFinite() || T.m_Scale.m_X == 0.0f || T.m_Scale.m_Y == 0.0f || T.m_Scale.m_Z == 0.0f) return;
                xmath::fmat4 L2W; L2W.setupSRT(T.m_Scale, T.m_Rotation, T.m_Position);
                const std::uint64_t Pkg = A.m_Package.empty() ? pGeom->getAnimationRef().m_Instance.m_Value : A.m_Package.m_Instance.m_Value;
                auto* pPkg = Pkg ? static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, Pkg)) : nullptr;
                const bool bClip = pPkg && A.m_Clip >= 0 && A.m_Clip < int(pPkg->getClips().size()) && pPkg->getBoneNameHashes().size() == pSkel->getBones().size();
                if (bLead) { auto& Ld = m_LeadDrawn[Ent.m_Value]; m_Poser.PoseEntity(*pSkel, pPkg, bClip, &A, L2W, Ent.m_Value, Ld.second); Ld.first = m_Poser.m_Update; return; }     // (kept apart: the renderer draws her bodies)
                auto& P = m_Poser.m_Posed[Ent.m_Value];
                m_Poser.PoseEntity(*pSkel, pPkg, bClip, &A, L2W, Ent.m_Value, P.m_Worlds);
                P.m_Local = *m_Poser.m_pAnimUsed; P.m_Update = m_Poser.m_Update; P.m_pSkel = pSkel;
            });
            m_Poser.SweepPosed();
            // K3 sockets: each child with a Socket rides its parent character's bone, as posed just now (its Transform is relative to the parent:
            // the bone's place and turn in the character's frame, then the Offset and Turn in the bone's frame; its Scale stays its own)
            xecs::query::instance QS;
            QS.m_Must.AddFromComponents<xlioncore::transform, socket, xecs::component::parent>();
            Foreach(Search(QS), [&](xlioncore::transform& T, socket& S, const xecs::component::parent& Par) noexcept
            {
                const auto* pP = m_Poser.Posed(Par.m_Value.m_Value);
                if (pP == nullptr || pP->m_pSkel == nullptr) { S.m_iBone = -1; return; }
                if (S.m_pSkel != pP->m_pSkel || S.m_iBone < 0) { S.m_pSkel = pP->m_pSkel; S.m_iBone = S.m_Bone.empty() ? -1 : pP->m_pSkel->findBoneIndex(xstrtool::CRC32(S.m_Bone)); }
                if (S.m_iBone < 0 || S.m_iBone >= int(pP->m_Worlds.size())) return;
                const auto& M = pP->m_Worlds[std::size_t(S.m_iBone)];
                const auto R = M.ExtractRotation().NormalizeSafeCopy();
                auto Axis = [](float x, float y, float z, float Deg) { const float h = 0.5f * Deg * 0.017453293f, s = std::sin(h); return xmath::fquat(x * s, y * s, z * s, std::cos(h)); };
                const auto Turn = Axis(0, 0, 1, S.m_Turn.m_Z) * Axis(0, 1, 0, S.m_Turn.m_Y) * Axis(1, 0, 0, S.m_Turn.m_X);      // (about X, then Y, then Z)
                T.m_Position = M.ExtractPosition() + R * S.m_Offset;
                T.m_Rotation = (R * Turn).NormalizeSafeCopy();
            });
        }

        std::unordered_map<const xskeleton::skeleton*, xanimation::skeleton_data> m_Skeletons;        // (a mirrored clip's root motion: the skeleton's mirror table)
        struct match_db { std::vector<xanimation::matching_clip> m_Clips; xanimation::matching_db m_Db; xanimation::vehicle_limits m_Limits;
                          int m_nPkg = -1, m_SpA = -1, m_SpB = -1, m_SpN = 0; float m_SpOff = 0;
                          std::vector<int> m_MirSrc, m_MirOf; };      // (mirrored entries: entry clip -> its source clip; source clip -> its mirrored entry, -1: none)      // (a motion space: clips SpA..SpB, SpN samples after the package's clips)
        std::unordered_map<const xanim_package::anim_package*, match_db> m_Match;                      // K4: one database per package (ponytail: a reloaded package at the same address keeps its old database until the editor restarts)

        void operator()( const xecs::component::entity& Ent, animation& A, const skinned_mesh* pSkin, xlioncore::transform* pT, const xecs::component::parent* pParent ) noexcept
        {
            A.m_nFired = 0; A.m_bFinished = false;              // this frame's events and result only
            A.m_WarpStride = 1; A.m_WarpAngle = 0;              // (and its warping) A.m_RootVelocity = xmath::fvec3(0, 0, 0);
            const auto* pGame = xlioncore::game::From(getGameMgr());
            if (pGame == nullptr) return;
            using namespace xlioncore::resources;
            std::uint64_t Pkg = A.m_Package.m_Instance.m_Value;
            if (Pkg == 0 && pSkin && !pSkin->m_Geom.empty())
                if (auto* pGeom = static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value))) Pkg = pGeom->getAnimationRef().m_Instance.m_Value;
            auto* pPkg = Pkg ? static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, Pkg)) : nullptr;
            // a request by name (K1 play): a new name switches the clip (from its start; the renderer eases it in); a one-shot remembers the way back
            if (pPkg) OverlayEvents(*pPkg, A, pGame->m_Time.m_DeltaTime);     // (the overlay's events, playing or paused below: the overlay has its own clock)
            if (A.m_ClipName.empty()) A.m_RequestHash = 0;     // (cleared: the same name asked again is a new request)
            if (pPkg && !A.m_ClipName.empty())
                if (const auto H = xstrtool::CRC32(A.m_ClipName); H != A.m_RequestHash)
                {
                    A.m_RequestHash = H;
                    if (const int i = pPkg->findClipIndex(H); i >= 0)
                    {
                        if (A.m_bOneShot) { A.m_ReturnClip = A.m_Clip; A.m_ReturnTime = A.m_Time; }
                        A.m_Clip = i; A.m_Time = A.m_RequestStart; A.m_RequestStart = 0; A.m_bPlaying = true;
                    }
                    else std::printf("[Animation] no clip named '%s' in the package: the request is ignored\n", A.m_ClipName.c_str());
                }
            if (!A.m_bPlaying)                                  // (paused: the feet still stand on the ground under them)
            {
                if ((A.m_bFootIK || A.m_bFullBodyIK) && pT && pSkin && pPkg && A.m_Clip >= 0 && A.m_Clip < int(pPkg->getClips().size()))
                    if (const auto& C = pPkg->getClips()[std::size_t(A.m_Clip)]; C.m_FPS > 0 && C.m_nFrames > 0) GroundFeet(A, *pSkin, *pT, *pPkg, float(C.m_nFrames) / float(C.m_FPS));
                return;
            }
            const float Before = A.m_Time;
            A.m_Time += pGame->m_Time.m_DeltaTime * A.m_Speed * A.m_SyncRate;
            if (pPkg == nullptr || A.m_Clip < 0 || A.m_Clip >= int(pPkg->getClips().size())) return;
            const auto& Clip = pPkg->getClips()[std::size_t(A.m_Clip)];
            const float Length = Clip.m_FPS > 0 ? float(Clip.m_nFrames) / float(Clip.m_FPS) : 0.0f;
            if (Length <= 0) return;
            // phase 2 motion space (A.m_SpaceB >= 0): Clip blended with B at SpaceW at the same phase; B's time from Clip's; the blend's cycle
            // length is lerped, so Clip's clock runs at Length / that; the weight follows the asked speed (eased 0.3 s)
            const bool bSpace = A.m_bMatching && !A.m_bOneShot && A.m_SpaceB >= 0 && A.m_SpaceB < int(pPkg->getClips().size()) && A.m_SpaceB != A.m_Clip;
            if (!bSpace) A.m_SpaceB = -1;
            const float LenB = bSpace ? [&] { const auto& Cb = pPkg->getClips()[std::size_t(A.m_SpaceB)]; return Cb.m_FPS > 0 ? float(Cb.m_nFrames) / float(Cb.m_FPS) : Length; }() : Length;
            auto TimeB = [&](float t) { return t / Length * LenB + A.m_SpaceOff; };
            float SpaceRate = 1.0f;
            if (bSpace)
            {
                const float Va = xanimation::ClipVelocity(*pPkg, A.m_Clip).Length(), Vb = xanimation::ClipVelocity(*pPkg, A.m_SpaceB).Length();
                const float Asked = std::hypot(A.m_Move.m_X, A.m_Move.m_Z) / std::max(1e-6f, A.m_Speed * (pT ? pT->m_Scale.m_X : 1.0f));
                const float Wt = std::clamp((Asked - Va) / (std::fabs(Vb - Va) > 1e-3f ? Vb - Va : 1e-3f), 0.0f, 1.0f);
                A.m_SpaceW += (Wt - A.m_SpaceW) * (1.0f - std::exp(-pGame->m_Time.m_DeltaTime / 0.3f));
                const float Ls = Length + (LenB - Length) * A.m_SpaceW;
                SpaceRate = Length / std::max(1e-4f, Ls); A.m_Time = Before + (A.m_Time - Before) * SpaceRate;
            }
            const xanimation::skeleton_data* pSD = nullptr;        // mirrored: the skeleton's mirror table (events' bones, root motion)
            if (A.m_bMirror && pSkin && !pSkin->m_Geom.empty())
                if (auto* pGeom = static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value)))
                    if (auto* pSkel = static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)); pSkel && pSkel->m_nMirror)
                    {
                        auto& SD = m_Skeletons[pSkel]; if (SD.m_Parent.size() != pSkel->getBones().size()) SD = xanimation::MakeSkeleton(*pSkel);
                        if (!SD.m_Mirror.empty()) pSD = &SD;
                    }
            xlioncore::locomotion* pLoco = nullptr;             // (G0: the game's Locomotion, on this entity or its parent: it says where to go, its feet's velocity goes back)
            if (hasComponents<xlioncore::locomotion>(Ent)) (void)findEntity(Ent, [&](xlioncore::locomotion& L) noexcept { pLoco = &L; });      // (findEntity asserts the entity has them)
            if (!pLoco && pParent && hasComponents<xlioncore::locomotion>(pParent->m_Value)) (void)findEntity(pParent->m_Value, [&](xlioncore::locomotion& L) noexcept { pLoco = &L; });
            if (pLoco)
            {
                A.m_bMoveInWorld = true; A.m_Move = xmath::fvec3(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z); A.m_bRootToVelocity = true;
                if (pLoco->m_Action.empty()) A.m_LocoAction.clear();       // (an action asked once by the game: a one-shot by clip name; asked again after it was cleared)
                else if (pLoco->m_Action != A.m_LocoAction) { A.m_LocoAction = pLoco->m_Action; A.m_ClipName = pLoco->m_Action; A.m_bOneShot = true; A.m_RequestHash = 0; }
                if (pLoco->m_Face.m_X != 0 || pLoco->m_Face.m_Z != 0) { A.m_Face = pLoco->m_Face; A.m_bFaceMove = false; } else { A.m_Face = xmath::fvec3(0, 0, 0); A.m_bFaceMove = true; }
            }
            // The player gym (Tomas 2026-12-03 17:10Z): a force-driven CharacterController on this entity or its parent moves the body; the animation
            // walks at what the body ACTUALLY does relative to the ground under it (Velocity - GroundVelocity: a moving platform carries it, the
            // feet do not walk that part), not at the stick's wish - the capsule's acceleration cap lags the wish, and walking the wish slides the feet
            {
                // (copied inside the callbacks: a component pointer kept past findEntity crashed ~1 run in 3 at Play start - cdb, 2026-12-04)
                struct cc_copy { xmath::fvec3 m_Velocity, m_GroundVelocity, m_GroundSpin, m_GroundCenter, m_GroundCenterVelocity, m_GroundAccel; bool m_bPlayer; bool m_bGrounded; bool m_bSliding; bool m_bCrouched; xmath::fvec3 m_Predict[4]; } CC{}; bool bCC = false;
                const auto Take = [&](const xlioncore::physics::character_controller& C) noexcept { CC = { C.m_Velocity, C.m_GroundVelocity, C.m_GroundAngularVelocity, C.m_GroundCenter, C.m_GroundCenterVelocity, C.m_GroundAccel, C.m_bPlayer, C.m_bGrounded, C.m_bSliding, C.m_bCrouched, { C.m_Predict02, C.m_Predict04, C.m_Predict06, C.m_Predict10 } }; bCC = true; };
                if (hasComponents<xlioncore::physics::character_controller>(Ent)) (void)findEntity(Ent, Take);
                if (!bCC && pParent && hasComponents<xlioncore::physics::character_controller>(pParent->m_Value)) (void)findEntity(pParent->m_Value, Take);
                const auto* pCC = bCC ? &CC : nullptr;
                {   // CROUCH (coordinator 2026-12-04 07:40Z, record item 138): while the capsule is Crouched, the animation plays XLION_ANIM_CROUCH_PACKAGE
                    // (a package of crouched walks - CMU 136_09-12, 77_29-30 retargeted: CMUCrouchOnHumanoid) instead of its own; back on standing up.
                    // The package's instance id is swapped in place (the systems read A.m_Package each frame); the entity's own is kept to restore it
                    static const std::uint64_t s_CrouchPkg = [] { const char* e = xlionrender::Env("XLION_ANIM_CROUCH_PACKAGE"); return e && *e ? std::strtoull(e, nullptr, 16) : 0x5A6838564E757815ull; }();     // (ON by default since Tomas 11:13Z "the crouch should have animations": CMUCrouchDeepOnHumanoid in ws2 SmokeTests; 0 = off. A package that is not loaded leaves the own one playing)
                    static std::unordered_map<std::uint64_t, std::uint64_t> s_Own;     // (entity -> its own package while it is crouched)
                    if (s_CrouchPkg && pCC && [] { using namespace xlioncore::resources; return GetResource(anim_package_type_guid_v.m_Value, s_CrouchPkg) != nullptr; }())     /* (only when that package is there: a project without it keeps its own clips) */
                    {   auto It = s_Own.find(Ent.m_Value);
                        if (pCC->m_bCrouched && It == s_Own.end()) { s_Own[Ent.m_Value] = A.m_Package.m_Instance.m_Value; A.m_Package.m_Instance.m_Value = s_CrouchPkg; A.m_RequestHash = 0; A.m_Clip = 0; A.m_Time = 0; A.m_bPlaying = true; A.m_bOneShot = false; A.m_ClipName.clear(); A.m_MatchSince = 1e9f; A.m_MatchSegFrom = 0;     /* (the re-pick: the old package's clip index meant another clip, or none, in this one - run 2 kept standing hips, item 139) */ std::printf("[Crouch] entity 0x%llX: crouch package on%c", (unsigned long long)Ent.m_Value, 10); }
                        else if (!pCC->m_bCrouched && It != s_Own.end()) { A.m_Package.m_Instance.m_Value = It->second; s_Own.erase(It); A.m_RequestHash = 0; A.m_Clip = 0; A.m_Time = 0; A.m_bPlaying = true; A.m_bOneShot = false; A.m_ClipName.clear(); A.m_MatchSince = 1e9f; A.m_MatchSegFrom = 0; std::printf("[Crouch] entity 0x%llX: own package back%c", (unsigned long long)Ent.m_Value, 10); }
                    }
                }
                A.m_bCarried = pCC != nullptr;
                if (pCC)
                {
                    A.m_bMoveInWorld = true; A.m_bFaceMove = true; A.m_bRootToVelocity = true;
                    A.m_Move = xmath::fvec3(pCC->m_Velocity.m_X - pCC->m_GroundVelocity.m_X, 0, pCC->m_Velocity.m_Z - pCC->m_GroundVelocity.m_Z);
                    if (A.m_Move.Length() < 0.05f) A.m_Move = xmath::fvec3(0, 0, 0);
                    {   // (HOLD STILL, item 201, Tomas 2026-12-06 02:13 UTC+8 'when the player is not moving the keys and the character is on the moving platform,
                        //  it should not be triggered to animate every time the platform changes direction'): a player with no move input stands - the
                        //  capsule's slip against a reversing platform is not a walk. XLION_ANIM_HOLD_STILL=0: off
                        static const bool s_Hold = [] { const char* e = xlionrender::Env("XLION_ANIM_HOLD_STILL"); return !(e && *e == '0'); }();
                        const auto& In = pGame->m_Input;
                        const float Ask = pLoco ? std::hypot(pLoco->m_Move.m_X, pLoco->m_Move.m_Z) : (In.m_bActive ? std::hypot(In.m_MoveWorld[0], In.m_MoveWorld[1]) : 0.0f);     // (the request: the Locomotion component's Move - the input and the lanes both write it)
                        if (s_Hold && pCC->m_bPlayer && Ask < 0.1f) A.m_Move = xmath::fvec3(0, 0, 0); }
                    if (pCC->m_bSliding) A.m_Move = xmath::fvec3(0, 0, 0);
                    A.m_bCarriedSliding = pCC->m_bSliding;
                    A.m_bCarriedCrouched = pCC->m_bCrouched;
                    for (int k = 0; k < 4; ++k) A.m_CarrierPredict[k] = pCC->m_Predict[k]; A.m_bCarrierPredict = true;
                    if (pParent) A.m_CarrierPos = xmath::fvec3(pParent->m_WorldPosition[0], pParent->m_WorldPosition[1], pParent->m_WorldPosition[2]);
                    A.m_CarrierVelocity = pCC->m_Velocity; A.m_GroundV = pCC->m_GroundCenterVelocity; A.m_GroundAccel = pCC->m_GroundAccel; A.m_GroundW = pCC->m_GroundSpin; A.m_GroundC = pCC->m_GroundCenter;
                    { static int s_K = 0; static const bool s_T = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_TRACE_BONES"); return e && *e; }(); if (s_T && (s_K++ % 30) == 0) std::printf("[CarriedState] sliding %d grounded %d move %.2f %.2f vel %.2f %.2f %.2f%c", int(pCC->m_bSliding), int(pCC->m_bGrounded), A.m_Move.m_X, A.m_Move.m_Z, pCC->m_Velocity.m_X, pCC->m_Velocity.m_Y, pCC->m_Velocity.m_Z, 10); }     // (on ground too steep to walk the controller slides: the animation does not walk into it - the gym's 50 deg slope, 2026-12-04)
                    // TAKEOFF (2026-12-04, the gym's jump gap: the run cycle went on through the air): the controller leaving the ground going UP plays
                    // the package's jump action once (XLION_ANIM_JUMP_CLIP, a clip with a NoMatch marker; empty: off). A walk off a ledge (going down) is not a jump.
                    { static const std::string s_Jump = [] { const char* e = xlionrender::Env("XLION_ANIM_JUMP_CLIP"); return std::string(e ? e : ""); }();
                      // (XLION_ANIM_JUMP_PHASED=1, the pack's Platform_JumpAcross: the Jump on takeoff, the air loop while still in the air after it, the Landing on touchdown)
                      static const bool s_Phased = [] { const char* e = xlionrender::Env("XLION_ANIM_JUMP_PHASED"); return e && *e == '1'; }();
                      const auto Ask = [&](const char* Name) { if (A.m_ClipName != Name) { A.m_ClipName = Name; A.m_bOneShot = true; A.m_RequestHash = 0; std::printf("[Carried] %s (vertical %.2f m/s)%c", Name, pCC->m_Velocity.m_Y, 10); } };
                      const bool bTakeoff = A.m_bCarriedGrounded && !pCC->m_bGrounded && pCC->m_Velocity.m_Y > 1.0f;
                      if (s_Phased)
                      {
                          if (bTakeoff) { Ask("Platform_JumpAcross_Jump"); A.m_bCarriedJump = true; }
                          else if (A.m_bCarriedJump && !pCC->m_bGrounded && A.m_ClipName.empty()) Ask("Platform_JumpAcross_InTheAir_Loop");
                          else if (A.m_bCarriedJump && pCC->m_bGrounded && !A.m_bCarriedGrounded) { Ask("Platform_JumpAcross_Landing"); A.m_bCarriedJump = false; }
                      }
                      else if (!s_Jump.empty() && bTakeoff) Ask(s_Jump.c_str());
                      A.m_bCarriedGrounded = pCC->m_bGrounded; }
                    // ORIENT TO MOVEMENT (Unreal CharacterMovement bOrientRotationToMovement, RotationRate; 2026-12-04: with walk/run clips in 8 ways the matcher
                    // played Run_Back for 'go back' - nothing turned the body, our root motion carries no turn and the short turn clips never enter the search):
                    // the carried character turns toward where it goes at XLION_ANIM_TURN_RATE deg/s (0: off - the clips' own way, as before)
                    {   // TURN IN PLACE TRIGGER (item 202, Tomas 02:30 UTC+8 'no way the character is showing a 180 animation'; clip_story.py: a 180 request
                        // from a stand played Motion / Walk_ForwardLeft / Walk_Forward - the query's future says 'moving that way' as soon as the arcade
                        // capsule moves, so the turn clips never win. GAS picks its turn-in-place database by a STATE rule): nearly still (< 0.6 m/s) and
                        // asked > 100 deg away -> the package's turn clip for the side and angle plays as a one-shot; it turns the body itself (CLIP TURN).
                        // XLION_ANIM_TIP_TRIGGER=0: off. Clip names: XLION_ANIM_TIP_CLIPS=left90,right90,left180,right180
                        static const bool s_Tip = [] { const char* e = xlionrender::Env("XLION_ANIM_TIP_TRIGGER"); return !(e && *e == '0'); }();
                        static const std::array<std::string, 4> s_Names = [] { std::array<std::string, 4> v{ "TurnLeft90", "TurnRight90", "TurnLeft180", "TurnRight180" };
                            if (const char* e = xlionrender::Env("XLION_ANIM_TIP_CLIPS"); e && *e) { std::string s(e); for (int k = 0; k < 4; ++k) { const auto c = s.find(','); v[std::size_t(k)] = s.substr(0, c); if (c == std::string::npos) break; s = s.substr(c + 1); } }
                            return v; }();
                        const auto& In = pGame->m_Input;
                        const xmath::fvec3 AskV = pLoco ? xmath::fvec3(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z) : (In.m_bActive ? xmath::fvec3(In.m_MoveWorld[0], 0, In.m_MoveWorld[1]) : xmath::fvec3(0, 0, 0));
                        { static const bool s_TipDbg = [] { const char* e = xlionrender::Env("XLION_ANIM_TIP_DEBUG"); return e && *e == '1'; }(); static int s_k = 0;
                          if (s_TipDbg && pT && AskV.Length() > 0.1f && (s_k++ % 20) == 0) { const auto Fw = pT->m_Rotation * xmath::fvec3(0, 0, 1); std::printf("[TipDbg] ask %.2f %.2f face %.0f sp %.2f oneshot %d%c", AskV.m_X, AskV.m_Z, std::atan2(Fw.m_X, Fw.m_Z) * 57.3f, std::hypot(pCC->m_Velocity.m_X - pCC->m_GroundVelocity.m_X, pCC->m_Velocity.m_Z - pCC->m_GroundVelocity.m_Z), int(A.m_bOneShot), 10); } }
                        {   const float Sp0 = std::hypot(pCC->m_Velocity.m_X - pCC->m_GroundVelocity.m_X, pCC->m_Velocity.m_Z - pCC->m_GroundVelocity.m_Z);
                            A.m_StillFor = Sp0 < 0.25f && AskV.Length() < 0.1f ? A.m_StillFor + pGame->m_Time.m_DeltaTime : (AskV.Length() < 0.1f ? 0.0f : A.m_StillFor); }     // (v2: stood still >= 0.3 s with no request before this one - a quick tap's reversal is a sidestep, not a turn in place)
                        if (s_Tip && pT && AskV.Length() > 0.1f && !A.m_bOneShot && A.m_StillFor >= 0.3f
                            && std::hypot(pCC->m_Velocity.m_X - pCC->m_GroundVelocity.m_X, pCC->m_Velocity.m_Z - pCC->m_GroundVelocity.m_Z) < 0.6f)
                        {   const auto Fw = pT->m_Rotation * xmath::fvec3(0, 0, 1);
                            const float d = std::remainder(std::atan2(AskV.m_X, AskV.m_Z) - std::atan2(Fw.m_X, Fw.m_Z), 6.2831853f);
                            if (std::fabs(d) > 1.047f)     // (v2: from 60 deg - the 90 deg clips for 60-135, the 180s past 135)
                            {   static const bool s_Flip = [] { const char* e = xlionrender::Env("XLION_ANIM_TIP_FLIP"); return e && *e == '1'; }();     // (which yaw sign is 'left')
                                const bool bLeft = (d > 0) != s_Flip; const int k = (std::fabs(d) > 2.356f ? 2 : 0) + (bLeft ? 0 : 1);
                                A.m_ClipName = s_Names[std::size_t(k)]; A.m_bOneShot = true; A.m_RequestHash = 0;
                                std::printf("[TurnInPlace] %s (asked %.0f deg)%c", s_Names[std::size_t(k)].c_str(), d * 57.29578f, 10); A.m_StillFor = 0; }
                        }
                    }
                    {   // STOP TRIGGER (item 219, Tomas 00:45 UTC+8 'when the user stops pressing the key the character should stop moving its feet as soon as
                        //  possible'; tools/stop_slide_split.py: a walk that went straight to Idle slid its feet 17-28 cm (12-15 cm in the TARGET), one that
                        //  the matcher sent through a stop take 2 cm. GAS picks its stop by a STATE rule too): the request released while moving forward
                        //  (> 0.8 m/s, within 45 deg of the facing) -> WalkForwardStop, or RunForwardStop over 2.5 m/s, as a one-shot. XLION_ANIM_STOP_TRIGGER=1: on
                        static const bool s_Stop = [] { const char* e = xlionrender::Env("XLION_ANIM_STOP_TRIGGER"); return e && *e == '1'; }();
                        const xmath::fvec3 AskS = pLoco ? xmath::fvec3(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z) : xmath::fvec3(0, 0, 0);
                        const bool bAsk = AskS.Length() > 0.1f;
                        if (s_Stop && bAsk && A.m_bOneShot && A.m_ClipName.find("Stop") != std::string::npos) { A.m_bOneShot = false; A.m_ClipName.clear(); A.m_RequestHash = 0; }     // (asked again: the stop gives way)
                        if (s_Stop && pT && pLoco && !bAsk && A.m_bAskWas && !A.m_bOneShot)
                        {   const xmath::fvec3 Vg(pCC->m_Velocity.m_X - pCC->m_GroundVelocity.m_X, 0, pCC->m_Velocity.m_Z - pCC->m_GroundVelocity.m_Z); const float Sp = Vg.Length();
                            const auto Fw = pT->m_Rotation * xmath::fvec3(0, 0, 1);
                            if (Sp > 0.8f && (Vg.m_X * Fw.m_X + Vg.m_Z * Fw.m_Z) > 0.7071f * Sp)
                            {   static const std::array<std::string, 2> s_StopNames = [] { std::array<std::string, 2> v{ "WalkForwardStop", "RunForwardStop" }; if (const char* e = xlionrender::Env("XLION_ANIM_STOP_CLIPS"); e && *e) { std::string s(e); const auto c = s.find(','); v[0] = s.substr(0, c); if (c != std::string::npos) v[1] = s.substr(c + 1); } return v; }();     // (XLION_ANIM_STOP_CLIPS=walk,run)
                                A.m_ClipName = Sp > 2.5f ? s_StopNames[1] : s_StopNames[0]; A.m_bOneShot = true; A.m_RequestHash = 0;
                                std::printf("[StopTrigger] %s (%.2f m/s)%c", A.m_ClipName.c_str(), Sp, 10); } }
                        A.m_bAskWas = bAsk; }
                    {   // (TURN FIRST, item 208: a turn in place while the arcade capsule already walks the new way dragged her 1 m in 1.5 s - feet crazy. While a
                        //  turn-in-place clip plays, the request to the controller is held at XLION_ANIM_TIP_MOVE x itself (0.15; 1: off) - she turns, then goes)
                        static const float s_TipMove = [] { const char* e = xlionrender::Env("XLION_ANIM_TIP_MOVE"); return e && *e ? float(std::atof(e)) : 0.15f; }();
                        if (pLoco && A.m_bOneShot && A.m_ClipName.rfind("Turn", 0) == 0 && s_TipMove < 1) pLoco->m_Move = pLoco->m_Move * s_TipMove; }
                    bool bClipTurns = false;
                    {   // (CLIP TURN, item 201, Tomas 02:13 UTC+8 'if we have a 180 turn there should be little blending needed... a 180 with a 180 animation'): the
                        //  playing clip's own root turn turns the body (the turn clips turned in place while orient-to-movement turned the body a second
                        //  time, blended); while the clip turns faster than 30 deg/s the procedural orient waits. XLION_ANIM_CLIP_TURN=0: off
                        static const bool s_ClipTurn = [] { const char* e = xlionrender::Env("XLION_ANIM_CLIP_TURN"); return !(e && *e == '0'); }();
                        const std::uint64_t Pk = A.m_Package.empty() ? 0 : A.m_Package.m_Instance.m_Value;
                        auto* pPk = s_ClipTurn && Pk ? static_cast<xanim_package::anim_package*>(xlioncore::resources::GetResource(anim_package_type_guid_v.m_Value, Pk)) : nullptr;
                        if (pPk && pT && A.m_Clip >= 0 && A.m_Clip < int(pPk->getClips().size()) && A.m_SpaceB < 0)
                        {   if (A.m_RTClip == A.m_Clip && A.m_RTMirror == A.m_bMirror && A.m_Time >= A.m_RTTime && A.m_RTTime >= 0 && pGame->m_Time.m_DeltaTime > 0)
                            {   float d = xanimation::RootTurnAt(*pPk, A.m_Clip, A.m_Time) - xanimation::RootTurnAt(*pPk, A.m_Clip, A.m_RTTime); if (A.m_bMirror) d = -d;
                                if (A.m_bOneShot && A.m_ClipName.rfind("Turn", 0) == 0 && A.m_Time > 0.4f && std::fabs(d) / pGame->m_Time.m_DeltaTime < 0.1745f
                                    && std::fabs(xanimation::RootTurnAt(*pPk, A.m_Clip, A.m_Time) - xanimation::RootTurnAt(*pPk, A.m_Clip, 0)) > 0.85f * std::fabs(xanimation::RootTurnAt(*pPk, A.m_Clip, (float(std::max(1, pPk->getClips()[std::size_t(A.m_Clip)].m_nFrames - 1)) / float(std::max(1, pPk->getClips()[std::size_t(A.m_Clip)].m_FPS)))) - xanimation::RootTurnAt(*pPk, A.m_Clip, 0)))     // (item 208: the turn done (under 10 deg/s after 0.4 s): the clip's 1-2 s standing tail is not played - matching resumes)
                                {   A.m_bOneShot = false; A.m_ClipName.clear(); A.m_RequestHash = 0; }
                                // (IDLE NO TURN, item 218: turn_stand180 - standing with NO input the matcher played clips with their own root turn (two CMU
                                //  'Motion' takes at the stop, then an 'Idle' that turns ~100 deg) and with no request the check below let them turn the
                                //  body: 0 -> 146 deg with no key pressed. No request and no turn one-shot: the clip's turn is undone. XLION_ANIM_IDLE_NO_TURN=0: off)
                                static const bool s_IdleNoTurn = [] { const char* e = xlionrender::Env("XLION_ANIM_IDLE_NO_TURN"); return !(e && *e == '0'); }();
                                const float AskLen = pLoco ? std::hypot(pLoco->m_Move.m_X, pLoco->m_Move.m_Z) : A.m_Move.Length();
                                if (s_IdleNoTurn && !A.m_bOneShot && AskLen <= 0.1f && std::fabs(A.m_GroundW.m_Y) < 0.05f && std::fabs(d) < 1.0f)     /* (not on a spinning ground: turntable pops 5 -> 14 / 19 with it) */ pT->m_Rotation = (xmath::fquat(xmath::fvec3(0, 1, 0), xmath::radian{ -d }) * pT->m_Rotation).NormalizeCopy();
                                else
                                if (std::fabs(d) < 1.0f && std::fabs(d) / pGame->m_Time.m_DeltaTime > 0.5236f)
                                {   // (v3, item 206, Tomas 04:11 UTC+8 'strange 360 spins'; turn_sense yaw_path: asked 90 deg, turned 200-280: a matched clip with its own turn
                                    //  (a CMU take, a pivot) turned AGAINST the request and the orient waited for it. A clip turn toward the request leads; one away from
                                    //  it is cancelled (its root motion's turn undone) and the orient keeps turning)
                                    const xmath::fvec3 Rq = pLoco ? xmath::fvec3(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z) : A.m_Move;
                                    const auto Fq = pT->m_Rotation * xmath::fvec3(0, 0, 1);
                                    const float e = Rq.Length() > 0.1f ? std::remainder(std::atan2(Rq.m_X, Rq.m_Z) - std::atan2(Fq.m_X, Fq.m_Z), 6.2831853f) : 0.0f;
                                    if (A.m_bOneShot || e * d >= 0 || std::fabs(e) < 0.1745f) bClipTurns = true;
                                    else pT->m_Rotation = (xmath::fquat(xmath::fvec3(0, 1, 0), xmath::radian{ -d }) * pT->m_Rotation).NormalizeCopy(); } }
                            A.m_RTClip = A.m_Clip; A.m_RTTime = A.m_Time; A.m_RTMirror = A.m_bMirror;
                        }
                    }
                    { static const float s_Rate = [] { const char* e = xlionrender::Env("XLION_ANIM_TURN_RATE"); return (e && *e ? float(std::atof(e)) : 150.0f) * 0.01745329f; }();     // (default 150 deg/s since 2026-12-05, record 186: people turn at p90 104-148 deg/s (human truth, 35 CMU takes); 360 was 3x human; 0: off)
                      if (pT && s_Rate > 0 && !bClipTurns && A.m_Move.Length() > 0.1f && pGame->m_Time.m_DeltaTime > 0)
                      { const auto Fw = pT->m_Rotation * xmath::fvec3(0, 0, 1); const float Cur = std::atan2(Fw.m_X, Fw.m_Z), Want = std::atan2(A.m_Move.m_X, A.m_Move.m_Z);
                        static const float s_RateIdle = [] { const char* e = xlionrender::Env("XLION_ANIM_TURN_RATE_IDLE"); return (e && *e ? float(std::atof(e)) : 0.0f) * 0.01745329f; }();     // (item 176: from a stand the body turns at most this fast (deg/s; 0: as moving) - at 360 deg/s it out-turned its own turn steps; blended in under 1 m/s)
                        const float Sp = std::hypot(pCC->m_Velocity.m_X, pCC->m_Velocity.m_Z); float Rate = s_RateIdle > 0 ? s_RateIdle + (s_Rate - s_RateIdle) * std::clamp(Sp, 0.0f, 1.0f) : s_Rate;
                        // (TURN HOLD, item 179, Tomas 2026-12-05 03:23 UTC+8 'pressing the left and right buttons quickly': every tap spun the body 180 deg at 360 deg/s and
                        //  the planted foot pivoted 110-125 deg. A new heading more than 45 deg off the last one turns the body only once it has been asked for
                        //  XLION_ANIM_TURN_HOLD s (0: at once) - before that the clips step that way (strafe / back), as a person sidesteps a quick tap)
                        static const float s_Hold = [] { const char* e = xlionrender::Env("XLION_ANIM_TURN_HOLD"); return e && *e ? float(std::atof(e)) : 0.0f; }();
                        if (std::fabs(std::remainder(Want - A.m_TurnAsk, 6.2831853f)) > 0.785f) { A.m_TurnAsk = Want; A.m_TurnAskAge = 0; } else { A.m_TurnAsk = Want; A.m_TurnAskAge += pGame->m_Time.m_DeltaTime; }
                        if (s_Hold > 0 && A.m_TurnAskAge < s_Hold) Rate = 0;
                        const float D = std::remainder(Want - Cur, 6.2831853f), Step = std::clamp(D, -Rate * pGame->m_Time.m_DeltaTime, Rate * pGame->m_Time.m_DeltaTime);
                        pT->m_Rotation = (xmath::fquat(xmath::fvec3(0, 1, 0), xmath::radian{ Step }) * pT->m_Rotation).NormalizeCopy(); } }
                    // (the ground's spin turns the character with it - a turntable carries the planted feet round, as Unreal's base rotation follow;
                    //  the capsule stays rotation-locked: the facing is the animation's, 2026-12-04)
                    { static const bool s_TraceGround = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_TRACE_BONES"); return e && *e; }();     // (the ground under a carried character, every frame it moves: course_score.py measures slide against the ground, not the world)
                      const auto& G = *pCC; if (s_TraceGround && (G.m_GroundCenterVelocity.Length() > 1e-4f || G.m_GroundSpin.Length() > 1e-4f))
                          std::printf("[Ground] v %.4f %.4f %.4f w %.4f %.4f %.4f c %.3f %.3f %.3f%c", G.m_GroundCenterVelocity.m_X, G.m_GroundCenterVelocity.m_Y, G.m_GroundCenterVelocity.m_Z, G.m_GroundSpin.m_X, G.m_GroundSpin.m_Y, G.m_GroundSpin.m_Z, G.m_GroundCenter.m_X, G.m_GroundCenter.m_Y, G.m_GroundCenter.m_Z, 10); }
                    if (pT && pCC->m_GroundSpin.m_Y != 0 && pGame->m_Time.m_DeltaTime > 0)
                    {   pT->m_Rotation = (xmath::fquat(xmath::fvec3(0, 1, 0), xmath::radian{ pCC->m_GroundSpin.m_Y * pGame->m_Time.m_DeltaTime }) * pT->m_Rotation).NormalizeCopy();
                        static const bool s_SpinDbg = [] { const char* e = xlionrender::Env("XLION_SPIN_DBG"); return e && *e == '1'; }();
                        if (s_SpinDbg) { const auto Fw = pT->m_Rotation * xmath::fvec3(0, 0, 1); std::printf("[SpinDbg] spin %.3f yaw-after %.2f move %.3f %.3f vel %.3f %.3f gvel %.3f %.3f gcv %.3f %.3f%c", pCC->m_GroundSpin.m_Y, std::atan2(Fw.m_X, Fw.m_Z) * 57.29578f, A.m_Move.m_X, A.m_Move.m_Z, pCC->m_Velocity.m_X, pCC->m_Velocity.m_Z, pCC->m_GroundVelocity.m_X, pCC->m_GroundVelocity.m_Z, pCC->m_GroundCenterVelocity.m_X, pCC->m_GroundCenterVelocity.m_Z, 10); } }
                }
            }
            if (A.m_bPlayer)                                    // K4: the player's stick is the move (world, camera-relative); it faces where it goes
            {
                const auto& In = pGame->m_Input;
                const float Sp = (In.m_Buttons & xlioncore::game::input::RUN) ? A.m_PlayerRunSpeed : A.m_PlayerSpeed;
                A.m_bMoveInWorld = true; A.m_bFaceMove = true;
                A.m_Move = In.m_bActive ? xmath::fvec3(In.m_MoveWorld[0] * Sp, 0, In.m_MoveWorld[1] * Sp) : xmath::fvec3(0, 0, 0);
            }
            xmath::fvec3 FollowFace(0, 0, 0);                  // G0 FollowParent: the parent's velocity (world) is the move, and where it goes is the facing asked
            if (A.m_bFollowParent && pParent && pGame->m_Time.m_DeltaTime > 0)
            {
                const xmath::fvec3 W(pParent->m_WorldPosition[0], pParent->m_WorldPosition[1], pParent->m_WorldPosition[2]);
                xmath::fvec3 V = A.m_bHasLastWorld ? (W - A.m_LastWorld) * (1.0f / pGame->m_Time.m_DeltaTime) : xmath::fvec3(0, 0, 0);
                // (a physics body's own velocity when the parent has one: the world position the hierarchy last derived is the drawn,
                // fixed-step-interpolated one of the last frame, and its difference jittered the move - SoccerAnim's players churned clips)
                if (hasComponents<xlioncore::physics::physics_dynamics>(pParent->m_Value)) (void)findEntity(pParent->m_Value, [&](const xlioncore::physics::physics_dynamics& D) noexcept { V = D.m_LinearVelocity; });
                V.m_Y = 0; if (V.Length() > 20.0f) V = xmath::fvec3(0, 0, 0);         // (a teleport: no speed)
                A.m_LastWorld = W; A.m_bHasLastWorld = true;
                A.m_bMoveInWorld = true; A.m_bFaceMove = false; A.m_Move = V;
                if (V.Length() > 0.3f) FollowFace = V;
                {   // (where the velocity is heading: matching searched with the velocity now only and the clip lagged the body's starts and
                    // brakes - SoccerAnim feet ~130 cm/s; Fable's order: an acceleration-aware wish first)
                    const float Dt = pGame->m_Time.m_DeltaTime, K = 1.0f - std::exp(-Dt / 0.1f);
                    const auto Ac = A.m_bHasLastWorld ? (V - A.m_LastVel) * (1.0f / Dt) : xmath::fvec3(0, 0, 0);
                    A.m_Accel = A.m_Accel + (Ac - A.m_Accel) * K; A.m_LastVel = V;
                    auto Ahead = V + A.m_Accel * 0.5f; Ahead.m_Y = 0;
                    if (const float L = Ahead.Length(); L > 6.0f) Ahead = Ahead * (6.0f / L);
                    A.m_MoveAhead = Ahead;
                }
            }
            // Smart Primitive step 5: an interaction asked (Interact): an accepted entry chosen, walked to by locomotion (Move/Face, world), its
            // take then the interaction clip played as one-shots chained through the one-shot's way back; never a snap. ponytail: the nearest entry,
            // a straight way checked, no path planned around a blocker (blocked: declined)
            if (A.m_Interact.empty())                    // (cleared: what the request drove stops - its walk, its face, its warp)
            {
                if (A.m_InteractPhase >= 1 && A.m_InteractPhase <= 3) { A.m_Move = xmath::fvec3(0, 0, 0); A.m_Face = xmath::fvec3(0, 0, 0); A.m_bWarp = false; }
                A.m_InteractHash = 0; A.m_InteractPhase = 0;
            }
            else if (pPkg && pT)
            {
                const float Dt = pGame->m_Time.m_DeltaTime;
                const auto Ies = pPkg->getInteractions();
                if (const auto H = xstrtool::CRC32(A.m_Interact); H != A.m_InteractHash)       // a new request: choose the nearest accepted entry
                {
                    A.m_InteractHash = H; A.m_InteractPhase = 5; A.m_InteractReason = 1; A.m_iInteractEntry = -1; A.m_InteractClock = 0; A.m_InteractIn = 0;
                    const float Py = A.m_InteractYaw * 0.017453293f, c = std::cos(Py), s = std::sin(Py); float Best = 1e30f; bool bAny = false;
                    // the straight way there at knee height must be clear (from past its own capsule to the start): a wall or the prop in between = blocked
                    auto Clear = [&](float dx, float dz) { const float L = std::hypot(dx, dz), Skip = 0.35f * pT->m_Scale.m_X; if (L <= Skip) return true;
                        const xmath::fvec3 U(dx / L, 0, dz / L), O = pT->m_Position + xmath::fvec3(0, 0.5f * pT->m_Scale.m_Y, 0) + U * Skip;
                        return !xlioncore::physics::CastRayClosest(getGameMgr(), O, U * (L - Skip)).m_bHit; };
                    for (int e = 0; e < int(Ies.size()); ++e)
                    {
                        const auto& E = Ies[std::size_t(e)];
                        if (E.m_NameHash != H || E.m_iTake < 0 || E.m_iClip < 0 || E.m_iTake >= int(pPkg->getClips().size()) || E.m_iClip >= int(pPkg->getClips().size())) continue;
                        const float dx = A.m_InteractAt.m_X + c * E.m_X + s * E.m_Z - pT->m_Position.m_X, dz = A.m_InteractAt.m_Z - s * E.m_X + c * E.m_Z - pT->m_Position.m_Z;
                        bAny = true;
                        if (const float d = std::hypot(dx, dz); d < Best && Clear(dx, dz)) { Best = d; A.m_iInteractEntry = std::int16_t(e); }
                    }
                    if (A.m_iInteractEntry >= 0) { A.m_InteractPhase = 1; A.m_InteractReason = 0; A.m_InteractBudget = Best / 0.7f + 6.0f; }
                    else if (bAny) A.m_InteractReason = 3;

                    std::printf("[Animation] Interact '%s': %s\n", A.m_Interact.c_str(), A.m_iInteractEntry >= 0 ? std::format("entry {} chosen, {:.2f} m away", A.m_iInteractEntry, Best).c_str() : bAny ? "declined - approach blocked" : "declined - no accepted entry");
                }
                const auto* pE = A.m_iInteractEntry >= 0 && A.m_iInteractEntry < int(Ies.size()) ? &Ies[std::size_t(A.m_iInteractEntry)] : nullptr;
                if (A.m_InteractPhase == 1 && pE)            // approach: walk to the entry's start, face its heading when near
                {
                    const float Py = A.m_InteractYaw * 0.017453293f, c = std::cos(Py), s = std::sin(Py), Hs = Py + pE->m_Yaw * 0.017453293f;
                    xmath::fvec3 D(A.m_InteractAt.m_X + c * pE->m_X + s * pE->m_Z - pT->m_Position.m_X, 0, A.m_InteractAt.m_Z - s * pE->m_X + c * pE->m_Z - pT->m_Position.m_Z);
                    const float Dist = D.Length() / std::max(pT->m_Scale.m_X, 1e-6f);
                    const auto Fw = pT->m_Rotation * xmath::fvec3(0, 0, 1);
                    float dYaw = std::atan2(Fw.m_X, Fw.m_Z) - Hs; dYaw = std::abs(std::remainder(dYaw, 6.2831853f)) * 57.29578f;
                    A.m_bMoveInWorld = true;
                    A.m_Move = Dist > 0.08f ? D * (std::min(1.4f, 1.2f * Dist) / std::max(D.Length(), 1e-6f)) * pT->m_Scale.m_X : xmath::fvec3(0, 0, 0);
                    if (Dist < 1.0f) { A.m_Face = xmath::fvec3(std::sin(Hs), 0, std::cos(Hs)); A.m_bFaceMove = false; } else { A.m_Face = xmath::fvec3(0, 0, 0); A.m_bFaceMove = true; }
                    A.m_InteractClock += Dt; A.m_InteractIn = (Dist <= 0.15f && dYaw <= 15.0f) ? A.m_InteractIn + Dt : 0.0f;
                    if (A.m_InteractIn >= 0.3f)               // settled inside the entry's tolerance: the take, then the interaction (the one-shot's way back)
                    {
                        A.m_iInteractLoco = A.m_Clip; A.m_ReturnClip = pE->m_iClip; A.m_ReturnTime = 0;
                        A.m_Clip = pE->m_iTake; A.m_Time = 0; A.m_bOneShot = true; A.m_bPlaying = true; A.m_SpaceB = -1; A.m_bMirror = false;
                        A.m_InteractPhase = 2; A.m_Move = xmath::fvec3(0, 0, 0); A.m_Face = xmath::fvec3(0, 0, 0); A.m_bFaceMove = false;
                        // the take bent (S6 warp window) onto where it ends from the EXACT entry: the tolerance's error is taken out over the take, no snap
                        if (const auto& Ct = pPkg->getClips()[std::size_t(pE->m_iTake)]; Ct.m_FPS > 0 && Ct.m_nFrames > 1)
                        {
                            const float Lt = float(Ct.m_nFrames) / float(Ct.m_FPS); const auto R = xanimation::RootStep(*pPkg, pE->m_iTake, 0, Lt);
                            const auto Mw = xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), Hs) * xmath::fvec3(R.m_Move.m_X * pT->m_Scale.m_X, 0, R.m_Move.m_Z * pT->m_Scale.m_Z);
                            A.m_WarpTarget = xmath::fvec3(pT->m_Position.m_X + D.m_X + Mw.m_X, pT->m_Position.m_Y, pT->m_Position.m_Z + D.m_Z + Mw.m_Z);
                            A.m_WarpYaw = (Hs + R.m_Turn) * 57.29578f; A.m_WarpFrom = 0; A.m_WarpTo = Lt; A.m_bWarpTurn = true; A.m_bWarpHeight = false; A.m_bWarp = true;
                        }
                        std::printf("[Animation] Interact '%s': at entry %d (%.1f cm, %.1f deg off) - take, then the interaction\n", A.m_Interact.c_str(), int(A.m_iInteractEntry), Dist * 100.0f, dYaw);
                    }
                    else if (A.m_InteractClock > A.m_InteractBudget)
                    {
                        A.m_InteractPhase = 5; A.m_InteractReason = 2; A.m_Move = xmath::fvec3(0, 0, 0); A.m_Face = xmath::fvec3(0, 0, 0);
                        std::printf("[Animation] Interact '%s': declined - outside entry tolerance after %.1f s (%.1f cm, %.1f deg off)\n", A.m_Interact.c_str(), A.m_InteractClock, Dist * 100.0f, dYaw);
                    }
                }
                else if (A.m_InteractPhase == 2 || A.m_InteractPhase == 3)
                {
                    A.m_bMoveInWorld = true; A.m_Move = xmath::fvec3(0, 0, 0); A.m_Face = xmath::fvec3(0, 0, 0); A.m_bFaceMove = false;
                    if (!A.m_bOneShot && A.m_InteractPhase == 2) { A.m_bWarp = false; A.m_ReturnClip = A.m_iInteractLoco; A.m_ReturnTime = 0; A.m_bOneShot = true; A.m_InteractPhase = 3; }     // (the take ended on the interaction's first frame: it plays once, locomotion after)
                    else if (!A.m_bOneShot && A.m_InteractPhase == 3) { A.m_InteractPhase = 4; std::printf("[Animation] Interact '%s': done\n", A.m_Interact.c_str()); }
                }
            }
            const xmath::fvec3 MoveAsked = A.m_Move;              // (MoveInWorld: turned into the entity's frame for this frame's work, given back after)
            if (A.m_bMoveInWorld && pT) A.m_Move = pT->m_Rotation.ConjugateCopy() * A.m_Move;
            struct restore_move { animation& A; xmath::fvec3 M; ~restore_move() { A.m_Move = M; } } RestoreMove{ A, MoveAsked };
            if (A.m_bStartStand && pGame)
            {   // (XLION_LEAD_STARTSTAND, Fable 2026-11-23, R114: a clip tracker activated standing - the move asked builds from rest at the clips'
                // measured acceleration (MeasureVehicleLimits) for this frame's whole work: matching's wish, the warp, the slide. Matching picks the start)
                static const float s_StartAcc = [] { const char* e = xlionrender::Env("XLION_LEAD_STARTACCEL"); return e && *e ? float(std::atof(e)) : 0.0f; }();     // (m/s2; unset: the clips' measured limit)
                float Acc = 5.0f; if (s_StartAcc > 0) Acc = s_StartAcc; else if (pPkg) if (const auto It = m_Match.find(pPkg); It != m_Match.end() && It->second.m_Limits.m_Accel > 0) Acc = It->second.m_Limits.m_Accel;
                const float Mv = std::hypot(A.m_Move.m_X, A.m_Move.m_Z), Sv = std::min(Mv, A.m_StartVel.m_X + Acc * (pT ? pT->m_Scale.m_X : 1.0f) * pGame->m_Time.m_DeltaTime);
                A.m_StartVel.m_X = Sv; if (Sv >= Mv) A.m_bStartStand = false; else if (Mv > 1e-6f) A.m_Move = A.m_Move * (Sv / Mv);     // (m_StartVel.m_X: the speed so far)
            }
            // Collide: the move the world lets through (a probe of the asked move through the mover: into a wall, only its part along it) is what
            // warping and matching fit the clip to - asked as it was, the wall walker kept walking into the wall and her feet slid 115-125 cm/s
            // (motion trace) while the capsule slid along it (as Unreal's anim graph reads the movement component's velocity after collision)
            if (A.m_bCollide && !A.m_bCarried && pT && (A.m_Move.m_X != 0 || A.m_Move.m_Z != 0) && pGame->m_Time.m_DeltaTime > 0)
            {
                const float Dt = pGame->m_Time.m_DeltaTime;
                auto Out = Collide(Ent.m_Value, A, *pT, pT->m_Rotation * (A.m_Move * Dt), true) * (1.0f / Dt);
                Out = pT->m_Rotation.ConjugateCopy() * Out; A.m_Move = xmath::fvec3(Out.m_X, 0, Out.m_Z);
            }
            // stride and orientation warping (K2): the game asks a velocity (Move), the clip walks at its own; the clip's time runs at the Rate,
            // its root motion turns by the Angle and stretches by the Stride, and the renderer warps the pose the same way (the feet stay planted)
            xanimation::warp_params Wp;
            xmath::fvec3 ClipDir(0, 0, 0);                      // (the clip's travel, unit, before the turn: the eased turn is applied to it below)
            if (pT && (A.m_bRootMotion || A.m_bFollowParent) && A.m_Speed > 0 && Clip.m_RootMotionMode != xanim_package::root_motion_mode::NONE && (A.m_Move.m_X != 0 || A.m_Move.m_Z != 0))
            {
                auto CV = (A.m_bMatching ? (bSpace ? xanimation::ClipVelocityAt(*pPkg, A.m_Clip, Before) * (1 - A.m_SpaceW) + xanimation::ClipVelocityAt(*pPkg, A.m_SpaceB, TimeB(Before)) * A.m_SpaceW : xanimation::ClipVelocityAt(*pPkg, A.m_Clip, Before)) : xanimation::ClipVelocity(*pPkg, A.m_Clip)) * (A.m_Speed * pT->m_Scale.m_X);      // (matching: around the frame playing - starts and stops do not walk evenly)      // ponytail: a uniform scale (X) for the clip's world speed
                if (pSD) { const auto N = xanimation::ClipMirrorNormal(*pSD, *pPkg, A.m_Clip); CV = CV - N * (2.0f * CV.Dot(N)); }
                Wp = xanimation::WarpFor(CV, A.m_Move);
                { static const bool s_NoWarp = [] { const char* e = xlionrender::Env("XLION_ANIM_NO_STRIDE_WARP"); return e && *e == '1'; }();     // (A/B 2026-12-04: stride warping off - the clip at its own stride, its rate still matched)
                  if (s_NoWarp) Wp.m_Stride = 1.0f; }
                if (const float L = CV.Length(); L > 1e-4f) ClipDir = CV * (1.0f / L);
                A.m_Time = Before + pGame->m_Time.m_DeltaTime * A.m_Speed * A.m_SyncRate * Wp.m_Rate * SpaceRate;
            }
            // (eased, not snapped: a matching jump changes the clip's travel and with it the angle - up to 90 deg in a frame swung the legs:
            // the AnimDemo pops, seen in the motion trace. The pose and the root motion both take the eased values)
            {
                const float K = A.m_bWarpEased ? 1.0f - std::exp(-pGame->m_Time.m_DeltaTime / 0.15f) : 1.0f;
                float d = Wp.m_Angle - A.m_WarpAngleEased; while (d > 3.14159265f) d -= 6.2831853f; while (d < -3.14159265f) d += 6.2831853f;
                A.m_WarpAngleEased += d * K; A.m_WarpStrideEased += (Wp.m_Stride - A.m_WarpStrideEased) * K; A.m_bWarpEased = true;
                Wp.m_Angle = A.m_WarpAngleEased; Wp.m_Stride = A.m_WarpStrideEased;
                // (the stride's direction turned by the EASED angle, as the legs and the root motion are: from the target angle, during every turn
                // the feet were stretched along one direction while they travelled along another - SoccerAnim's feet slid 250 cm/s at warp 15-75 deg)
                if (ClipDir.LengthSq() > 0) Wp.m_Dir = xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), Wp.m_Angle) * ClipDir;
                A.m_WarpStride = Wp.m_Stride; A.m_WarpAngle = Wp.m_Angle; A.m_WarpDir = Wp.m_Dir;
            }
            // U1 distance matching (motion/xanimation_distance_match.h): the time where the clip's root has as far left to go (a stop) or has gone
            // as far (a start) as the body has to or from Target, on the ground plane; the clip's root motion is the distance curve
            if (A.m_bDist && pT && Length > 0)
            {
                auto Off = A.m_DistTarget - pT->m_Position; Off.m_Y = 0;
                const float Have = Off.Length() / std::max(pT->m_Scale.m_X, 1e-6f);        // ponytail: a uniform scale (X), as the clip's world speed above
                // ponytail: the straight distance between the two times, not the path length: a start/stop is straight; a curved one needs the path summed
                const auto Flat = [&](float a, float b) { const auto M = xanimation::RootStep(*pPkg, A.m_Clip, a, b).m_Move; return std::sqrt(M.m_X * M.m_X + M.m_Z * M.m_Z); };
                A.m_Time = A.m_bDistStop ? xanimation::DistanceMatchStop(std::clamp(Before, 0.0f, Length), xanimation::DistanceMatchTime([&](float t) { return Flat(t, Length); }, Have, 0.0f, Length))
                                         : xanimation::DistanceMatchTime([&](float t) { return Flat(0.0f, t); }, Have, 0.0f, Length);
                if (A.m_DistLogAt < 0 || std::fabs(A.m_Time - A.m_DistLogAt) >= 0.1f || (A.m_Time >= Length && A.m_DistLogAt < Length))
                {
                    A.m_DistLogAt = A.m_Time;
                    std::printf("[AnimDistance] entity 0x%llX: %s, clip %.3f s of %.3f: the clip's root has %.1f cm %s, the body %.1f cm (the clip %.1f cm in all)%c", (unsigned long long)Ent.m_Value, A.m_bDistStop ? "stop" : "start"
                        , A.m_Time, Length, 100 * (A.m_bDistStop ? Flat(A.m_Time, Length) : Flat(0.0f, A.m_Time)) * pT->m_Scale.m_X, A.m_bDistStop ? "left" : "gone", 100 * Have * pT->m_Scale.m_X, 100 * Flat(0.0f, Length) * pT->m_Scale.m_X, 10);
                    std::fflush(stdout);
                }
            }
            FireEvents(*pPkg, A, Before, Length, pSD ? &pSD->m_Mirror : nullptr);
            if (A.m_bPushOnContact && pT && pSkin && A.m_nFired) PushOnContact(A, *pSkin, *pT, *pPkg, Length);
            // root motion (K2, plan 13.7): the entity goes where the clip walks - the step the clip's root took this frame, in the entity's frame
            // (its rotation and scale; a child's Transform is its parent's frame); mirrored: reflected through the skeleton's plane
            if (pT && A.m_bRootMotion && Clip.m_RootMotionMode != xanim_package::root_motion_mode::NONE)
            {
                auto Step = xanimation::RootStep(*pPkg, A.m_Clip, Before, A.m_bLoop ? A.m_Time : std::clamp(A.m_Time, 0.0f, Length));
                if (bSpace) { const auto Sb = xanimation::RootStep(*pPkg, A.m_SpaceB, TimeB(Before), TimeB(A.m_Time)); Step.m_Move = Step.m_Move + (Sb.m_Move - Step.m_Move) * A.m_SpaceW; Step.m_Turn += (Sb.m_Turn - Step.m_Turn) * A.m_SpaceW; }
                auto D = Step.m_Move; float Turn = Step.m_Turn;        // (the move in the character's frame now, the turn: a turning clip turns the entity)
                if (pSD)
                {
                    const auto N = xanimation::ClipMirrorNormal(*pSD, *pPkg, A.m_Clip);      // (the plane turned with the clip's facing, as the pose)
                    D = D - N * (2.0f * D.Dot(N));
                    Turn = -Turn;                                   // (a vertical mirror turns the other way)
                }
                if (Wp.active()) D = xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), Wp.m_Angle) * D * Wp.m_Stride;
                static const bool s_NoSlide = [] { const char* e = xlionrender::Env("XLION_ANIM_NOSLIDE"); return e && *e == '1'; }();   // (Tomas 2026-11-20 15:16Z: the intent follows the body, never the body slid to the intent)
                if (!A.m_bRootToVelocity && !s_NoSlide) D = D + Wp.m_Slide * (pGame->m_Time.m_DeltaTime / std::max(1e-6f, pT->m_Scale.m_X));       // (past the warp's limits: still where the game asks; Move is world units, D is scaled below)      // (RootToVelocity: the feet only - the body goes where they go, never faster)
                auto WD = pT->m_Rotation * xmath::fvec3(D.m_X * pT->m_Scale.m_X, D.m_Y * pT->m_Scale.m_Y, D.m_Z * pT->m_Scale.m_Z);
                // S6 warp window: inside Warp.From..To (clip seconds) the root motion is bent so the entity stands on Warp.Target (and faces
                // Warp.Yaw) when the clip reaches To (motion/xanimation_warp_window.h); a target moved meanwhile is still met
                if (A.m_bWarp && Before < A.m_WarpTo && A.m_Time > A.m_WarpFrom && A.m_Speed > 0)
                {
                    const float End = A.m_WarpTo;
                    const auto Rest = xanimation::RootStep(*pPkg, A.m_Clip, std::min(A.m_Time, End), End);
                    const auto RestW = pT->m_Rotation * xmath::fvec3(Rest.m_Move.m_X * pT->m_Scale.m_X, Rest.m_Move.m_Y * pT->m_Scale.m_Y, Rest.m_Move.m_Z * pT->m_Scale.m_Z);
                    const auto F = pT->m_Rotation * xmath::fvec3(0, 0, 1);
                    const float Yaw = std::atan2(F.m_X, F.m_Z), Dt = pGame->m_Time.m_DeltaTime;
                    const float TimeLeft = (End - Before) / A.m_Speed;
                    auto ToTarget = A.m_WarpTarget - pT->m_Position; ToTarget.m_Y = A.m_bWarpHeight ? ToTarget.m_Y : WD.m_Y + RestW.m_Y;
                    const auto W = xanimation::WarpWindowStep(WD, Turn, RestW, Rest.m_Turn, ToTarget, A.m_WarpYaw * 0.017453293f - Yaw, Dt, TimeLeft, A.m_bWarpTurn);
                    WD = W.m_Move; Turn = W.m_Turn;
                    if (A.m_Time >= End)
                    {
                        std::printf("[AnimWarp] entity 0x%llX: window ends at clip %.2f s, %.1f cm from the target\n", (unsigned long long)Ent.m_Value, End, 100 * (pT->m_Position + WD - A.m_WarpTarget).Length());
                        std::fflush(stdout);
                    }
                }
                if (A.m_bRootToVelocity)                     // (G0 (b): the game moves its body with it; the entity itself stays where its parent puts it)
                    A.m_RootVelocity = pGame->m_Time.m_DeltaTime > 0 ? WD * (1.0f / pGame->m_Time.m_DeltaTime) : xmath::fvec3(0, 0, 0);
                    {   // (inertialized as the pose is: at a matching jump the new clip's velocity would move the body at once while the drawn
                        // pose still blends from the old clip, and the planted foot dragged - SoccerAnim: 141 cm/s near jumps, 7 away from them)
                        const float Dt = pGame->m_Time.m_DeltaTime, Half = std::max(1e-3f, A.m_BlendTime * 0.25f);
                        if (A.m_MatchJumps != A.m_RootVelJumps) { A.m_RootVelOffset = A.m_RootVelLast - A.m_RootVelocity; A.m_RootVelJumps = A.m_MatchJumps; }
                        else A.m_RootVelOffset = A.m_RootVelOffset * std::exp(-0.69314718f * Dt / Half);
                        A.m_RootVelocity = A.m_RootVelocity + A.m_RootVelOffset; A.m_RootVelLast = A.m_RootVelocity;
                    }
                if (A.m_bRootToVelocity && pLoco) pLoco->m_FeetVelocity = A.m_RootVelocity;
                else
                {
                    { static const bool s_RootFeet = [] { const char* e = xlionrender::Env("XLION_ANIM_ROOT_FROM_FEET"); return e && *e == '1'; }();
                      if (s_RootFeet && A.m_bFullBodyIK) { WD = WD + A.m_RootFix; A.m_RootFix = xmath::fvec3(0, 0, 0); } }     // (R214: the root from the planted feet)
                    if (A.m_bCollide) WD = Collide(Ent.m_Value, A, *pT, WD);
                    pT->m_Position = pT->m_Position + WD;
                    if (A.m_LoopDistance > 0)
                    {   // (the Walking Gym's lanes loop: back to where Play started once it walked LoopDistance)
                        if (!A.m_bLoopStart) { A.m_LoopStart = pT->m_Position - WD; A.m_bLoopStart = true; }
                        const auto Dv = pT->m_Position - A.m_LoopStart;
                        if (std::sqrt(Dv.m_X * Dv.m_X + Dv.m_Z * Dv.m_Z) > A.m_LoopDistance) { pT->m_Position = A.m_LoopStart; ++A.m_LoopCount; A.m_FallSpeed = 0; }
                    }
                    static const bool s_NoFall = [] { const char* e = xlionrender::Env("XLION_ANIM_NO_FALL"); return e && *e == '1'; }();
                    if (A.m_bCollide && pParent == nullptr && !s_NoFall)
                    {   // (2026-12-03 night: without FullBodyIK too - the stairs course left the capsule 25 cm up in the air after the stairs: nothing took it
                        // down, and up a step only the mover's planes nudged it. There the capsule carries the clip up a step as well (Unreal's floor find
                        // with MaxStepHeight: the floor within a step above or below is stood on); the foot placement fits each foot to its own ground)
                       // R211 (Tomas 2026-12-02 "why are they not falling when they walk off the floor?"): the capsule has gravity - the ground under
                        // it within a step below: it goes down onto it (off a kerb); none: it falls at 9.8 m/s/s until something is under it. Up a
                        // step is the IK's and the mover's (the entity stays; the feet and hips climb). ponytail: one ray at the capsule's centre
                        const float Dt = pGame->m_Time.m_DeltaTime, Step = 0.35f * pT->m_Scale.m_Y;
                        A.m_FallSpeed += 9.81f * Dt;
                        const float Down = std::max(Step, A.m_FallSpeed * Dt) + 0.02f, Up = A.m_bFullBodyIK ? 0.0f : Step;
                        const auto H = xlioncore::physics::CastGroundClosest(getGameMgr(), pT->m_Position + xmath::fvec3(0, 0.05f + Up, 0), xmath::fvec3(0, -(Down + 0.05f + Up), 0));
                        if (H.m_bHit && H.m_Point.m_Y <= pT->m_Position.m_Y + Up + 0.001f && pT->m_Position.m_Y - H.m_Point.m_Y <= Step) { pT->m_Position.m_Y = H.m_Point.m_Y; A.m_FallSpeed = 0; }
                        else if (H.m_bHit && H.m_Point.m_Y <= pT->m_Position.m_Y) { pT->m_Position.m_Y = std::max(H.m_Point.m_Y, pT->m_Position.m_Y - A.m_FallSpeed * Dt); if (pT->m_Position.m_Y <= H.m_Point.m_Y + 1e-4f) A.m_FallSpeed = 0; }
                        else if (!H.m_bHit) pT->m_Position.m_Y -= A.m_FallSpeed * Dt;
                        else A.m_FallSpeed = 0;
                    }
                }
                if (Turn != 0) pT->m_Rotation = (pT->m_Rotation * xmath::fquat(0.0f, std::sin(0.5f * Turn), 0.0f, std::cos(0.5f * Turn))).NormalizeSafeCopy();     // (after the move: the move is in the facing it had)
            }
            struct restore_face { animation& A; xmath::fvec3 F; bool b; ~restore_face() { if (b) A.m_Face = F; } } RestoreFace{ A, A.m_Face, FollowFace.LengthSq() > 0 };
            if (FollowFace.LengthSq() > 0) A.m_Face = FollowFace;  // (FollowParent: it turns toward where it goes, as Face; given back after the frame)
            if (pT && (A.m_Face.m_X != 0 || A.m_Face.m_Z != 0))      // Face: what the clips' turn did not do, in place (at most 180 deg/s)
            {
                const auto F = pT->m_Rotation.ConjugateCopy() * A.m_Face;
                const float Err = std::atan2(F.m_X, F.m_Z), Max = 3.14159265f * pGame->m_Time.m_DeltaTime;
                const float Turn = std::clamp(Err, -Max, Max);
                if (std::abs(Turn) > 1e-5f) pT->m_Rotation = (pT->m_Rotation * xmath::fquat(0.0f, std::sin(0.5f * Turn), 0.0f, std::cos(0.5f * Turn))).NormalizeSafeCopy();
            }
            if (A.m_bMatching && pT && pSkin && !A.m_bOneShot) Match(A, *pSkin, *pPkg, pT);     // (an action requested as a one-shot plays out; matching resumes after)
            if ((A.m_bFootIK || A.m_bFullBodyIK) && pT && pSkin) GroundFeet(A, *pSkin, *pT, *pPkg, Length);
            else A.m_nGround = 0;
            if (A.m_bOneShot && A.m_ReturnClip >= 0)            // a one-shot: at its end the clip before it comes back where it was (Finished this frame)
            {
                if (A.m_Time >= Length || A.m_Time < 0)
                {
                    A.m_Clip = A.m_ReturnClip; A.m_Time = A.m_ReturnTime; A.m_ReturnClip = -1;
                    A.m_bOneShot = false; A.m_ClipName.clear(); A.m_RequestHash = 0; A.m_bFinished = true;
                }
                return;
            }
            if (A.m_bLoop)
            {
                const float Prev = A.m_Time;
                A.m_Time = std::fmod(A.m_Time, Length); if (A.m_Time < 0) A.m_Time += Length;
                if (A.m_bResetPushed && A.m_nPushed && A.m_Time < Prev - 0.5f * Length)       // (the clip started again: a drill's pushed bodies go back)
                {
                    for (int k = 0; k < A.m_nPushed; ++k)
                        { xecs::component::entity E; E.m_Value = A.m_Pushed[std::size_t(k)].m_Entity; xlioncore::physics::TeleportDynamicBody(getGameMgr(), E, A.m_Pushed[std::size_t(k)].m_Position, A.m_Pushed[std::size_t(k)].m_Rotation); }
                    A.m_nPushed = 0;
                }
            }
            else if (A.m_Time >= Length || A.m_Time < 0) { A.m_Time = std::clamp(A.m_Time, 0.0f, Length); A.m_bPlaying = false; }
        }

        // Collide (plan 13.4): the root motion's world step through Box3D's character mover (LIONCore MoveCapsule), with the other colliding
        // characters as planes (their capsules where they stood last; a vertical-axis pair: the plane between them).
        // ponytail: other characters by a list under a lock, all against all; a grid when crowds collide
        struct mover_info { xmath::fvec3 m_Pos; float m_Radius; std::chrono::steady_clock::time_point m_T; };
        std::mutex                                       m_MoversLock;
        std::unordered_map<std::uint64_t, mover_info> m_Movers;      // (by entity: the component handed to operator() may not keep its address)
        xmath::fvec3 Collide(std::uint64_t Entity, const animation& A, const xlioncore::transform& T, const xmath::fvec3& Step, bool bProbe = false) noexcept      // (bProbe: only asks, nothing recorded)
        {
            const auto Now = std::chrono::steady_clock::now();
            std::vector<xlioncore::physics::mover_plane> Planes;
            {
                std::scoped_lock Lk(m_MoversLock);
                for (auto It = m_Movers.begin(); It != m_Movers.end(); )
                {
                    if (Now - It->second.m_T > std::chrono::milliseconds(500)) { It = m_Movers.erase(It); continue; }       // (gone, or stopped colliding)
                    if (It->first != Entity)
                    {
                        xmath::fvec3 N(T.m_Position.m_X - It->second.m_Pos.m_X, 0, T.m_Position.m_Z - It->second.m_Pos.m_Z);
                        const float D = N.Length(), Reach = A.m_CapsuleRadius + It->second.m_Radius;
                        if (D > 1e-4f && D < Reach + Step.Length() + 0.1f) Planes.push_back({ N * (1.0f / D), Reach - D });      // (normal . move >= overlap)
                    }
                    ++It;
                }
            }
            const auto Out = xlioncore::physics::MoveCapsule(getGameMgr(), T.m_Position, A.m_CapsuleRadius, A.m_CapsuleHeight, 0.35f, Step, Planes);
            if (bProbe) return Out;
            std::scoped_lock Lk(m_MoversLock);
            static const bool bDbg = xlionrender::Env("XLION_ANIM_MOVER_DEBUG") != nullptr;
            if (bDbg) std::printf("[AnimMover] %llu at (%.2f %.2f) step (%.3f %.3f) -> (%.3f %.3f), %zu others, %zu planes\n", (unsigned long long)Entity, T.m_Position.m_X, T.m_Position.m_Z, Step.m_X, Step.m_Z, Out.m_X, Out.m_Z, m_Movers.size(), Planes.size());
            m_Movers[Entity] = { T.m_Position + Out, A.m_CapsuleRadius, Now };
            return Out;
        }

        // Motion matching (K4): the package's database (every clip, built the first time), a search every 0.1 s with the wish from Move (in the
        // character's frame: the skeleton's rest forward is its +Z), a jump sets Clip and Time (and counts: the renderer eases it in).
        // ponytail: the wish keeps the rest's facing (no root rotation in our root motion yet); the velocity now is the last Move asked
        void Match(animation& A, const skinned_mesh& Skin, const xanim_package::anim_package& Pkg, const xlioncore::transform* pT) noexcept
        {
            using namespace xlioncore::resources;
            auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            if (!pSkel || Pkg.m_nBones != pSkel->getBones().size()) return;
            auto& SD = m_Skeletons[pSkel]; if (SD.m_Parent.size() != pSkel->getBones().size()) SD = xanimation::MakeSkeleton(*pSkel);
            if (!SD.m_Warp.valid()) return;
            auto& M = m_Match[&Pkg];
            if (M.m_nPkg != int(Pkg.m_nClips))
            {
                M.m_Clips.clear();
                for (int c = 0; c < int(Pkg.m_nClips); ++c)
                {
                    const auto& C = Pkg.getClips()[std::size_t(c)];
                    xanimation::matching_clip Mc;
                    Mc.m_Fps = float(std::max<int>(1, C.m_FPS)); Mc.m_Length = float(C.m_nFrames) / Mc.m_Fps; Mc.m_bLoop = C.m_bLoop;
                    {   // (a clip with a "NoMatch" marker is an action, played on request - a kick, a dive - never a matching candidate: no entries)
                        static const std::uint32_t NoMatch = xstrtool::CRC32("NoMatch");
                        for (const auto& E : Pkg.getClipEvents(c)) if (E.m_Kind == xanim_package::event_kind::MARKER && E.m_NameHash == NoMatch) Mc.m_Length = 0;
                        {   // (item 202: the turn-in-place clips are actions too - picked by the TURN IN PLACE TRIGGER's state rule, as GAS's chooser does; in the
                            //  search they won every stop (near-zero trajectory), turning her 90 deg as she stopped. XLION_ANIM_TIP_NOMATCH=0: they stay candidates)
                            static const bool s_TipNoMatch = [] { const char* e = xlionrender::Env("XLION_ANIM_TIP_NOMATCH"); return !(e && *e == '0'); }();
                            static const std::array<std::uint32_t, 7> s_Tip = { xstrtool::CRC32("TurnLeft90"), xstrtool::CRC32("TurnRight90"), xstrtool::CRC32("TurnLeft180"), xstrtool::CRC32("TurnRight180"), xstrtool::CRC32("Turn_Left90"), xstrtool::CRC32("Turn_Right90"), xstrtool::CRC32("Turn_180") };
                            if (s_TipNoMatch && std::find(s_Tip.begin(), s_Tip.end(), Pkg.getClips()[std::size_t(c)].m_NameHash) != s_Tip.end()) Mc.m_Length = 0; }
                    }
                    Mc.m_Sample = [pPkg = &Pkg, c, pS = &SD](float t, xanimation::pose& P) { xanimation::pose Scr; xanimation::SampleClip(*pS, *pPkg, c, t, false, P, Scr); };
                    if (C.m_RootMotionMode != xanim_package::root_motion_mode::NONE) Mc.m_Root = [pPkg = &Pkg, c](float t) { return xanimation::RootMotionAt(*pPkg, c, t); };      // (none: the trajectory from the hips)
                    Mc.m_Turn = [pPkg = &Pkg, c](float t) { return xanimation::RootTurnAt(*pPkg, c, t); };
                    M.m_Clips.push_back(std::move(Mc));
                }
                M.m_nPkg = int(Pkg.m_nClips);
                {   // phase 2 motion space (motion_space_with_matching_2026-11-25.md), first runtime slice: XLION_ANIM_SPACE="a:b:n" (two loops of the package,
                    // n samples as matching entries); the authored asset comes later
                    static const char* s_Space = xlionrender::Env("XLION_ANIM_SPACE");
                    int a = -1, b = -1, n = 0;
                    if (!(s_Space && std::sscanf(s_Space, "%d:%d:%d", &a, &b, &n) == 3))      // (the package's own space: a clip's SpaceWith, R165 phase 2; the env still overrides)
                        for (int c = 0; c < M.m_nPkg && a < 0; ++c) if (const auto& Cl = Pkg.getClips()[std::size_t(c)]; Cl.m_SpaceWith >= 0) { a = c; b = Cl.m_SpaceWith; n = Cl.m_SpaceSamples; }      // ponytail: one space per package (M keeps one); a list when a package needs two
                    if (n >= 2 && a >= 0 && b >= 0 && a < M.m_nPkg && b < M.m_nPkg && M.m_Clips[std::size_t(a)].m_bLoop && M.m_Clips[std::size_t(b)].m_bLoop)
                    {
                        auto FirstStep = [&](int c) { for (const auto& E : Pkg.getClipEvents(c)) if (E.m_Kind == xanim_package::event_kind::FOOTSTEP && E.m_iBone == SD.m_Warp.m_Legs.front().m_Foot) return E.m_Time; return 0.0f; };
                        M.m_SpA = a; M.m_SpB = b; M.m_SpN = n; M.m_SpOff = FirstStep(b) - FirstStep(a) * M.m_Clips[std::size_t(b)].m_Length / M.m_Clips[std::size_t(a)].m_Length;
                        for (int i = 0; i < n; ++i) M.m_Clips.push_back(xanimation::BlendLoops(M.m_Clips[std::size_t(a)], M.m_Clips[std::size_t(b)], float(i) / float(n - 1), M.m_SpOff)); M.m_Clips.back().m_Group = 1;
                        std::printf("[AnimMatch] motion space: clips %d <-> %d, %d samples\n", a, b, n);
                    }
                }
                {   // the mirror map (Tomas 2026-11-25 20:14Z): every matching clip without a "NoMirror" marker (its Mirrorable tick) also enters the
                    // database MIRRORED through the skeleton's table - one authored side covers both (mm_accept MM-26). A clip and its mirror share a
                    // matching group: no jump between them
                    static const std::uint32_t NoMirror = xstrtool::CRC32("NoMirror");
                    M.m_MirSrc.assign(M.m_Clips.size(), -1); M.m_MirOf.assign(std::size_t(M.m_nPkg), -1);
                    if (!SD.m_Mirror.empty())
                        for (int c = 0; c < M.m_nPkg; ++c)
                        {
                            if (M.m_Clips[std::size_t(c)].m_Length <= 0) continue;
                            static const bool s_NoMirrorAll = [] { const char* e = xlionrender::Env("XLION_ANIM_NO_MIRROR"); return e && *e == '1'; }();     // (A/B 2026-12-04: no mirrored entries at all)
                            bool bNo = s_NoMirrorAll; for (const auto& E : Pkg.getClipEvents(c)) bNo |= E.m_Kind == xanim_package::event_kind::MARKER && E.m_NameHash == NoMirror;
                            if (bNo) continue;
                            xanimation::matching_clip Mc = M.m_Clips[std::size_t(c)];
                            const auto N = xanimation::ClipMirrorNormal(SD, Pkg, c);
                            Mc.m_Sample = [pPkg = &Pkg, c, pS = &SD](float t, xanimation::pose& P) { xanimation::pose Scr; xanimation::SampleClip(*pS, *pPkg, c, t, true, P, Scr); };
                            if (M.m_Clips[std::size_t(c)].m_Root) Mc.m_Root = [pPkg = &Pkg, c, N](float t) { const auto Rm = xanimation::RootMotionAt(*pPkg, c, t); return Rm - N * (2.0f * Rm.Dot(N)); };
                            Mc.m_Turn = [pPkg = &Pkg, c](float t) { return -xanimation::RootTurnAt(*pPkg, c, t); };
                            Mc.m_Group = 100 + c; M.m_Clips[std::size_t(c)].m_Group = 100 + c;
                            M.m_MirOf[std::size_t(c)] = int(M.m_Clips.size()); M.m_Clips.push_back(std::move(Mc)); M.m_MirSrc.push_back(c);
                        }
                }
                static const xanimation::matching_weights s_MW = [] { xanimation::matching_weights W;     // (XLION_ANIM_MATCH_WEIGHTS=feetpos,feetvel,hipsvel,trajpos,trajdir: an A/B of the database's weights, 2026-12-04 - the 23-clip traversal package's choices)
                    if (const char* e = xlionrender::Env("XLION_ANIM_MATCH_WEIGHTS"); e && *e) std::sscanf(e, "%f,%f,%f,%f,%f", &W.m_FeetPos, &W.m_FeetVel, &W.m_HipsVel, &W.m_TrajPos, &W.m_TrajDir);
                    return W; }();
                M.m_Db = xanimation::BuildMatchingDb(SD.view(), SD.m_Warp, SD.m_Rest, M.m_Clips, s_MW);
                M.m_Limits = xanimation::MeasureVehicleLimits(Pkg);
                std::printf("[AnimMatch] limits (R114): top speed %.2f m/s, acceleration %.2f m/s2, turn %.0f deg/s\n", M.m_Limits.m_Speed, M.m_Limits.m_Accel, M.m_Limits.m_Turn * 57.29578f);
                std::printf("[AnimMatch] database: %zu entries of %d floats from %d clips; travel directions (deg@m/s):", M.m_Db.m_Entries.size(), M.m_Db.m_Dim, int(Pkg.m_nClips));
                for (std::size_t i = 0; i < M.m_Db.m_TravelYaws.size(); ++i) std::printf(" %.0f@%.2f", M.m_Db.m_TravelYaws[i] * 57.29578f, M.m_Db.m_TravelSpeeds[i]);
                std::printf("\n");
                for (int c = 0; c < int(Pkg.m_nClips); ++c) { const auto& C = Pkg.getClips()[std::size_t(c)]; std::printf("[AnimMatch]   clip %d: %.2f m/s at %.0f deg, turning %.0f deg/s, %.2f s%s\n", c, C.m_Speed, C.m_Direction, C.m_TurnRate, float(C.m_nFrames) / float(std::max<int>(1, C.m_FPS)), C.m_bLoop ? " loop" : ""); }
            }
            if (M.m_Db.m_Entries.empty()) return;
            const auto* pGame = xlioncore::game::From(getGameMgr());
            const float Dt = pGame ? pGame->m_Time.m_DeltaTime * std::max(0.0f, A.m_Speed) : 0.0f;
            const float Yaw0 = xanimation::details::Yaw(M.m_Db.m_RestForward);
            // the wish is the speed asked, straight ahead: the direction is orientation warping's (up to 90 deg) - our root motion carries no
            // turn yet, so a turning clip cannot turn the entity
            // FaceMove: the whole move in the character's frame and a facing asked toward it (the turn clips win; their root turn turns it)
            xmath::fvec3 Wish(0, 0, std::hypot(A.m_Move.m_X, A.m_Move.m_Z));
            float YawAsked = 0;
            if (A.m_bFaceMove && Wish.m_Z > 1e-3f)
            {
                const auto M = xanimation::details::TurnY(A.m_Move, -Yaw0); Wish = xmath::fvec3(M.m_X, 0, M.m_Z);
                YawAsked = std::atan2(M.m_X, M.m_Z);
            }
            if (pT && (A.m_Face.m_X != 0 || A.m_Face.m_Z != 0))     // Face wins: the move as it is in the character's frame, the facing asked
            {
                const auto M = xanimation::details::TurnY(A.m_Move, -Yaw0); Wish = xmath::fvec3(M.m_X, 0, M.m_Z);
                const auto F = xanimation::details::TurnY(pT->m_Rotation.ConjugateCopy() * A.m_Face, -Yaw0);
                YawAsked = std::atan2(F.m_X, F.m_Z);
            }
            xmath::fvec3 WishNow = Wish;                            // (FollowParent: the velocity now, and the wish where it is heading)
            if (A.m_bFollowParent && pT)
            {
                const auto Ah = xanimation::details::TurnY(pT->m_Rotation.ConjugateCopy() * A.m_MoveAhead, -Yaw0);
                Wish = xmath::fvec3(Ah.m_X, 0, Ah.m_Z);
                WishNow = xanimation::ReachableWish(M.m_Db, WishNow);
            }
            {   // R114 (XLION_ANIM_VEHICLE=1): the request held to what the body can do, from where it goes now - the intent follows the body
                static const bool s_Vehicle = [] { const char* e = xlionrender::Env("XLION_ANIM_VEHICLE"); return e && *e == '1'; }();
                if (s_Vehicle) { const auto Sc = pT ? pT->m_Scale.m_X : 1.0f; xanimation::LimitWish(M.m_Limits.m_Speed * xanimation::warp_limits{}.m_MaxStride * Sc, M.m_Limits.m_Accel * Sc, M.m_Limits.m_Turn, WishNow, Wish, YawAsked); }
            }
            Wish = xanimation::ReachableWish(M.m_Db, Wish);        // (toward a direction the clips walk; warping turns them the rest)
            if (!A.m_bFollowParent) WishNow = Wish;
            const bool bInSpace = A.m_SpaceB >= 0 && M.m_SpN > 0 && A.m_Clip == M.m_SpA && A.m_SpaceB == M.m_SpB;
            const float LsA = M.m_Clips[std::size_t(std::clamp(A.m_Clip, 0, M.m_nPkg - 1))].m_Length;
            const int iSample = bInSpace ? M.m_nPkg + int(std::lround(A.m_SpaceW * float(M.m_SpN - 1))) : -1;
            const int iMir = !bInSpace && A.m_bMirror && A.m_Clip >= 0 && A.m_Clip < int(M.m_MirOf.size()) ? M.m_MirOf[std::size_t(A.m_Clip)] : -1;     // (playing mirrored: the matcher sees its mirrored entry)
            xanimation::matching_state St; St.m_Clip = bInSpace ? iSample : iMir >= 0 ? iMir : A.m_Clip; St.m_Time = bInSpace ? A.m_Time / std::max(1e-4f, LsA) * M.m_Clips[std::size_t(iSample)].m_Length : A.m_Time; St.m_Since = A.m_MatchSince + Dt; St.m_SinceJump = A.m_MatchSinceJump + Dt; St.m_Jumps = int(A.m_MatchJumps);
            for (std::size_t g = 0; g < St.m_Played.size(); ++g) St.m_Played[g] = { int(A.m_MatchPlayed[g][0]), A.m_MatchPlayed[g][1], A.m_MatchPlayed[g][2], A.m_MatchPlayed[g][3] };
            St.m_SegFrom = A.m_MatchSegFrom;
            xanimation::matching_params Pm;
            {   // (experiments: XLION_ANIM_CLIPCHANGE / XLION_ANIM_MINGAP override the jump cost and the shortest time between jumps)
                static const float CC = [] { const char* e = xlionrender::Env("XLION_ANIM_CLIPCHANGE"); return e && *e ? float(std::atof(e)) : -1.0f; }();
                static const float MG = [] { const char* e = xlionrender::Env("XLION_ANIM_MINGAP"); return e && *e ? float(std::atof(e)) : -1.0f; }();
                if (CC >= 0) Pm.m_ClipChange = CC;
                if (MG >= 0) Pm.m_MinGap = MG;
                static const float ER = [] { const char* e = xlionrender::Env("XLION_ANIM_ENTRYRATIO"); return e && *e ? float(std::atof(e)) : -1.0f; }();   // (E71: the entry check, R112)
                if (ER >= 0) Pm.m_EntryRatio = ER;
            }
            if (m_Searches >= SearchBudget()) { Pm.m_Interval = 1e9f; ++m_SearchWaits; }       // (over the budget: no search unless the clip is ending)
            auto QWish = xanimation::PredictWish(WishNow, Wish, YawAsked);
            {   // ONE TRAJECTORY (locomotion roadmap item 1, locomotion_roadmap_2026-12-05.md; Unreal CMC / GAS,
                // o3de): a carried character's query future is the CONTROLLER's own 1 s plan (Predict02..10: its drive, its acceleration cap, its turn),
                // not the wish run through a 0.2 s spring of our own - two predictors disagreed and the matcher jumped between them. The facing
                // along it turns toward each point's travel at most the turn rate x t. XLION_ANIM_QUERY_PLAN=1
                static const bool s_Plan = [] { const char* e = xlionrender::Env("XLION_ANIM_QUERY_PLAN"); return e && *e == '1'; }();
                static const float s_Rate = [] { const char* e = xlionrender::Env("XLION_ANIM_TURN_RATE"); return (e && *e ? float(std::atof(e)) : 150.0f) * 0.01745329f; }();
                if (s_Plan && A.m_bCarried && A.m_bCarrierPredict && pT)
                {   const float Ts[5] = { 0.0f, 0.2f, 0.4f, 0.6f, 1.0f }; const xmath::fvec3 Ps[5] = { A.m_CarrierPos, A.m_CarrierPredict[0], A.m_CarrierPredict[1], A.m_CarrierPredict[2], A.m_CarrierPredict[3] };
                    const auto At = [&](float t) { int k = 0; while (k < 3 && t > Ts[k + 1]) ++k; const float a = std::clamp((t - Ts[k]) / (Ts[k + 1] - Ts[k]), 0.0f, 1.0f); return Ps[k] + (Ps[k + 1] - Ps[k]) * a; };
                    const auto Fw = pT->m_Rotation * xmath::fvec3(0, 0, 1); const float Face = std::atan2(Fw.m_X, Fw.m_Z);
                    for (int i = 0; i < xanimation::matching_db::traj_count_v; ++i)
                    {   const float t = xanimation::matching_db::traj_times_v[i]; const auto D = At(t) - A.m_CarrierPos;
                        const auto Dm = xanimation::details::TurnY(pT->m_Rotation.ConjugateCopy() * xmath::fvec3(D.m_X, 0, D.m_Z), -Yaw0);
                        QWish.m_Pos[i] = xmath::fvec3(Dm.m_X, 0, Dm.m_Z);
                        const auto V = At(std::min(1.0f, t + 0.1f)) - At(std::max(0.0f, t - 0.1f));
                        if (std::hypot(V.m_X, V.m_Z) > 0.02f) { const float d = std::remainder(std::atan2(V.m_X, V.m_Z) - Face, 6.2831853f); QWish.m_Yaw[i] = std::clamp(d, -s_Rate * t, s_Rate * t); }
                        else QWish.m_Yaw[i] = i ? QWish.m_Yaw[i - 1] : 0.0f;
                    }
                }
            }
            bool bJumped = xanimation::UpdateMatching(M.m_Db, M.m_Clips, St, QWish, 0, Pm);
            A.m_PlantAge += pGame ? pGame->m_Time.m_DeltaTime : 0.0f;
            {   // STEP COMMIT (queue item 2, Tomas's outside review 14:46Z 'phase-dependent commitment; replanning has a cost'; record item 171: every
                // >10 cm jump of a pose already sent to physics came within 2 frames of a clip switch). XLION_ANIM_STEP_COMMIT = s: a new match is taken
                // only within s of a foot coming down (the step's end) - mid-step it waits for the next plant. Not while no foot plants for 0.8 s (a
                // stand, a start): then it switches at once. 0: off
                static const float s_StepCommit = [] { const char* e = xlionrender::Env("XLION_ANIM_STEP_COMMIT"); return e && *e ? float(std::atof(e)) : 0.1f; }();     // (ON, 0.1 s, since 2026-12-05 record 187: leg jerks 36 -> 14 / 24 -> 14 over two runs, hip error inside run-to-run noise)
                if (bJumped && s_StepCommit > 0 && A.m_PlantAge > s_StepCommit && A.m_PlantAge < 0.8f)
                {   static unsigned s_nDeferred = 0; if ((++s_nDeferred % 50) == 1) std::printf("[StepCommit] %u matches deferred to the next plant%c", s_nDeferred, 10);
                    A.m_MatchSince = St.m_Since; bJumped = false; goto StepCommitDeferred; }
            }
            if (St.m_Since == 0) ++m_Searches;
            if (bJumped)
            {
                static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
                const int FromClip = A.m_Clip; const float FromTime = A.m_Time;
                if (St.m_Clip < int(M.m_MirSrc.size()) && M.m_MirSrc[std::size_t(St.m_Clip)] >= 0)      // (a mirrored entry: its source clip, played mirrored)
                { A.m_Clip = M.m_MirSrc[std::size_t(St.m_Clip)]; A.m_Time = St.m_Time; A.m_SpaceB = -1; A.m_bMirror = true; }
                else if (St.m_Clip >= M.m_nPkg && M.m_SpN > 0)       // (a space sample: its first loop plays, the second blended at the sample's weight)
                {
                    const float W = float(St.m_Clip - M.m_nPkg) / float(M.m_SpN - 1), Ls = M.m_Clips[std::size_t(St.m_Clip)].m_Length;
                    A.m_Clip = M.m_SpA; A.m_SpaceB = M.m_SpB; A.m_SpaceW = W; A.m_SpaceOff = M.m_SpOff; A.m_bMirror = false;
                    A.m_Time = St.m_Time / std::max(1e-4f, Ls) * M.m_Clips[std::size_t(M.m_SpA)].m_Length;
                }
                else { A.m_Clip = St.m_Clip; A.m_Time = St.m_Time; A.m_SpaceB = -1; A.m_bMirror = false; }
                A.m_bPlaying = true;
                if (bLog) std::printf("[AnimMatchName] %08X%c", A.m_Clip >= 0 && A.m_Clip < int(Pkg.getClips().size()) ? Pkg.getClips()[std::size_t(A.m_Clip)].m_NameHash : 0u, 10);     // (item 202: which clip by name - the CRC32 of its compiled name)
                if (bLog) std::printf("[AnimMatch] jump %d: clip %d at %.2f s -> clip %d at %.2f s%s\n", St.m_Jumps, FromClip, FromTime, St.m_Clip, St.m_Time
                                     , A.m_SpaceB >= 0 ? std::format(" (motion space: clip {} <-> {} at weight {:.2f})", A.m_Clip, A.m_SpaceB, A.m_SpaceW).c_str() : A.m_bMirror ? " (mirrored)" : "");      // (design item 6: the space and its coordinate inspectable)
            }
            A.m_MatchSince = St.m_Since; A.m_MatchSinceJump = St.m_SinceJump; A.m_MatchJumps = std::uint32_t(St.m_Jumps);
            for (std::size_t g = 0; g < St.m_Played.size(); ++g) A.m_MatchPlayed[g] = { float(St.m_Played[g].m_Clip), St.m_Played[g].m_From, St.m_Played[g].m_To, St.m_Played[g].m_Age };
            A.m_MatchSegFrom = St.m_SegFrom;
            StepCommitDeferred:
            static const bool bDbg = xlionrender::Env("XLION_ANIM_MATCH_DEBUG") != nullptr;      // (each search: the wish and every clip's best cost)
            if (bDbg && St.m_Since == 0)
            {
                std::vector<float> Q(std::size_t(M.m_Db.m_Dim));
                xanimation::MakeQuery(M.m_Db, xanimation::PlayingEntry(M.m_Db, St), xanimation::PredictWish(WishNow, Wish, YawAsked), Q.data());
                std::string S; char B[64];
                for (int c = 0; c + 1 < int(M.m_Db.m_ClipFirst.size()); ++c)
                {
                    float Bc = 1e30f, Bp = 0, Bt = 0;      // (the best entry's cost: pose part + trajectory part)
                    for (int i = M.m_Db.m_ClipFirst[std::size_t(c)]; i < M.m_Db.m_ClipFirst[std::size_t(c) + 1]; ++i)
                    {
                        float Cp = 0, Ct = 0;
                        for (int d = 0; d < M.m_Db.m_Dim; ++d) { const float x = M.m_Db.At(i)[d] - Q[std::size_t(d)]; (d < M.m_Db.TrajPos() ? Cp : Ct) += x * x; }
                        if (Cp + Ct < Bc) { Bc = Cp + Ct; Bp = Cp; Bt = Ct; }
                    }
                    std::snprintf(B, sizeof(B), " %d:%.1f+%.1f", c, Bp, Bt); S += B;
                }
                std::printf("[AnimMatchDbg] at (%.1f %.1f) clip %d t %.2f wish (%.2f %.2f) yaw %.0f costs (pose+trajectory)%s\n", pT ? pT->m_Position.m_X : 0.0f, pT ? pT->m_Position.m_Z : 0.0f, A.m_Clip, A.m_Time, Wish.m_X, Wish.m_Z, YawAsked * 57.29578f, S.c_str());
            }
        }

        // Contact events push (a kick): for each Contact event with a bone fired this frame, the bone's world position and velocity (the clip
        // sampled now and 1/60 s before, in the entity's frame) push the dynamic bodies within 15 cm (LIONCore PushBodies) at 1.1x its speed.
        // ponytail: the entity's own motion is not added to the bone's (a kick from standing); the entity's Transform as its world (a root entity)
        void PushOnContact(animation& A, const skinned_mesh& Skin, const xlioncore::transform& T, const xanim_package::anim_package& Pkg, float Length) noexcept
        {
            using namespace xlioncore::resources;
            auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            if (!pSkel || Pkg.m_nBones != pSkel->getBones().size()) return;
            auto& SD = m_Skeletons[pSkel]; if (SD.m_Parent.size() != pSkel->getBones().size()) SD = xanimation::MakeSkeleton(*pSkel);
            thread_local xanimation::pose P0, P1, Scratch; thread_local xanimation::details::rigid_worlds W0, W1;
            const float Dt = 1.0f / 60.0f;
            auto Wrap = [&](float t) { return A.m_bLoop ? t - Length * std::floor(t / Length) : std::clamp(t, 0.0f, Length); };
            static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
            for (int i = 0; i < A.m_nFired; ++i)
            {
                const auto& F = A.m_Fired[std::size_t(i)];
                if (F.m_Kind != std::uint8_t(xanim_package::event_kind::CONTACT) || F.m_Bone < 0 || F.m_Bone >= int(SD.m_Parent.size())) continue;
                if (!xanimation::SampleClip(SD, Pkg, A.m_Clip, Wrap(F.m_Time), A.m_bMirror, P1, Scratch) || !xanimation::SampleClip(SD, Pkg, A.m_Clip, Wrap(F.m_Time - Dt), A.m_bMirror, P0, Scratch)) continue;
                xanimation::details::Worlds(SD.view(), P1, W1); xanimation::details::Worlds(SD.view(), P0, W0);
                const auto& Sc = T.m_Scale;
                auto ToWorld = [&](const xmath::fvec3& M) { return T.m_Position + T.m_Rotation * xmath::fvec3(M.m_X * Sc.m_X, M.m_Y * Sc.m_Y, M.m_Z * Sc.m_Z); };
                const auto P = ToWorld(W1.m_P[std::size_t(F.m_Bone)]), V = (P - ToWorld(W0.m_P[std::size_t(F.m_Bone)])) * (1.0f / Dt);
                xlioncore::physics::pushed_body Got[4];
                const int n = xlioncore::physics::PushBodies(getGameMgr(), P, 0.15f * Sc.m_X, V * 1.1f, Got, 4);
                for (int k = 0; k < std::min(n, 4) && A.m_bResetPushed; ++k)       // (a drill remembers where they were, the first time)
                    if (std::none_of(A.m_Pushed.begin(), A.m_Pushed.begin() + A.m_nPushed, [&](const auto& B) { return B.m_Entity == Got[k].m_Entity; }) && A.m_nPushed < A.m_Pushed.size())
                        A.m_Pushed[A.m_nPushed++] = Got[k];
                if (bLog) std::printf("[AnimPush] contact at %.2f s: bone %d at (%.2f %.2f %.2f) moving %.2f units/s pushed %d bodies\n", F.m_Time, F.m_Bone, P.m_X, P.m_Y, P.m_Z, V.Length(), n);
            }
        }

        // The ground under each foot (K3): the pose this frame (the clip at its time, mirrored and warped as the renderer will draw it), a ray
        // down at each foot from half the hips' height above it (Box3D, the game's physics world), the hit's height and normal in the
        // character's frame, eased in over ~0.05 s (a foot crossing a step's edge does not pop). The renderer fits the legs to it (FitGround).
        // ponytail: the entity's Transform is taken as its world (a root entity); a child entity's parents are not applied
        void GroundFeet(animation& A, const skinned_mesh& Skin, const xlioncore::transform& T, const xanim_package::anim_package& Pkg, float Length) noexcept
        {
            using namespace xlioncore::resources;
            auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            if (!pSkel || Pkg.m_nBones != pSkel->getBones().size()) { A.m_nGround = 0; return; }
            auto& SD = m_Skeletons[pSkel]; if (SD.m_Parent.size() != pSkel->getBones().size()) SD = xanimation::MakeSkeleton(*pSkel);
            const auto& Rig = SD.m_Warp;
            if (!Rig.valid() || Rig.m_Legs.size() > A.m_Ground.size()) { A.m_nGround = 0; return; }
            thread_local xanimation::pose P, Scratch;
            const float t = A.m_bLoop ? A.m_Time - Length * std::floor(A.m_Time / Length) : std::clamp(A.m_Time, 0.0f, Length);
            if (!xanimation::SampleClip(SD, Pkg, A.m_Clip, t, A.m_bMirror, P, Scratch)) { A.m_nGround = 0; return; }
            xanimation::warp_params Wp; Wp.m_Stride = A.m_WarpStride; Wp.m_Angle = A.m_WarpAngle; Wp.m_Dir = A.m_WarpDir;
            xanimation::WarpPose(SD.view(), Rig, P, Wp);
            std::array<xanimation::ground_contact, 4> Now;
            xanimation::details::rigid_worlds W; xanimation::details::Worlds(SD.view(), P, W);
            xanimation::CastFeet(SD.view(), Rig, P, T.m_Position, T.m_Rotation, T.m_Scale, (A.m_bFullBodyIK ? 1.0f : 0.5f) * W.m_P[Rig.m_Hips].m_Y * T.m_Scale.m_Y      /* (R211: the frame loop looks from the hips' height - from half of it a ramp rising past the knee was missed and the feet were put into it) */
                , [&](const xmath::fvec3& O, const xmath::fvec3& D, xmath::fvec3& Hit, xmath::fvec3& N)
                  { static const float s_R = [] { const char* e = xlionrender::Env("XLION_ANIM_GROUND_SPHERE"); return e && *e ? float(std::atof(e)) : 0.0f; }();
                    const auto H = A.m_bFullBodyIK && s_R > 0 ? xlioncore::physics::CastGroundSphere(getGameMgr(), O, s_R, D) : xlioncore::physics::CastGroundClosest(getGameMgr(), O, D); Hit = H.m_Point; N = H.m_Normal; return H.m_bHit; }
                , std::span<xanimation::ground_contact>(Now.data(), Rig.m_Legs.size()));
            const auto* pGame = xlioncore::game::From(getGameMgr());
            const float Dt = pGame ? pGame->m_Time.m_DeltaTime : 0.0f, Ease = A.m_nGround ? 1.0f - std::exp(-Dt / 0.05f) : 1.0f;
            for (std::size_t i = 0; i < Rig.m_Legs.size(); ++i)        // eased in (a foot crossing a step's edge does not pop)
            {
                auto& G = A.m_Ground[i]; const auto& C = Now[i];
                if (!C.m_bHit) { G.m_bHit = false; continue; }
                if (!G.m_bHit) { G.m_Height = C.m_Height; G.m_Normal = C.m_Normal; }
                else { G.m_Height += (C.m_Height - G.m_Height) * Ease; G.m_Normal = (G.m_Normal + (C.m_Normal - G.m_Normal) * Ease).NormalizeSafeCopy(); }
                G.m_bHit = true;
            }
            A.m_nGround = std::uint8_t(Rig.m_Legs.size());
            static const bool s_Plan = [] { const char* e = xlionrender::Env("XLION_ANIM_STEP_PLAN"); return e && *e == '1'; }();
            if (s_Plan && A.m_bFullBodyIK && A.m_FlStamp != A.m_FlSeen)
            {
                A.m_FlSeen = A.m_FlStamp;   // R213 for a character without a ragdoll (the IK alone): the same planned landings; the swing's ground and the pins ride on A.m_Ground
                std::array<xanimation::ground_contact, 4> Gc;
                for (std::size_t i = 0; i < Rig.m_Legs.size(); ++i) Gc[i] = { A.m_Ground[i].m_bHit, A.m_Ground[i].m_Height, A.m_Ground[i].m_Normal };
                xmath::fmat4 L2W; L2W.setupSRT(T.m_Scale, T.m_Rotation, T.m_Position);
                PlanFootSteps(A.m_Steps, A.m_FlDown, SD, A, Pkg, xanimation::rigid{ T.m_Position, T.m_Rotation }, T.m_Scale.m_Y, L2W, Gc, Rig.m_Legs.size(), std::span<const float>(SD.m_FootHeights), {}, P, Dt
                    , [&](const xmath::fvec3& O, const xmath::fvec3& Dv, float& Y) { const auto H = xlioncore::physics::CastGroundClosest(getGameMgr(), O, Dv); if (H.m_bHit) Y = H.m_Point.m_Y; return H.m_bHit; });
                for (std::size_t i = 0; i < Rig.m_Legs.size(); ++i) { A.m_Ground[i].m_bHit = Gc[i].m_bHit; A.m_Ground[i].m_Height = Gc[i].m_Height; A.m_Ground[i].m_bPlan = A.m_Steps.m_bValid[i]; A.m_Ground[i].m_bPlanMoved = A.m_Steps.m_bMoved[i]; A.m_Ground[i].m_Pin = A.m_Steps.m_Pin[i]; }
            }
            static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
            if (thread_local int n = 0; bLog && (n++ % 30) == 0)
            {
                std::printf("[AnimGround] legs %u:", unsigned(A.m_nGround));
                for (std::size_t i = 0; i < A.m_nGround; ++i) std::printf(" %s %.3f (n %.2f %.2f %.2f)", A.m_Ground[i].m_bHit ? "hit" : "none", A.m_Ground[i].m_Height, A.m_Ground[i].m_Normal.m_X, A.m_Ground[i].m_Normal.m_Y, A.m_Ground[i].m_Normal.m_Z);
                std::printf("\n");
            }
        }

        // The clip's events (T5) crossed by this frame's time step (Before, after], once each (xanimation::Advance: a loop fires once per pass,
        // backwards fires nothing): listed on the Animation for this frame (m_Fired: a game system reads them after this one - a footstep
        // sound at the foot), counted (m_nEvents, m_LastEvent) and, with XLION_ANIM_EVENTS=1, logged ([AnimEvent]). Mirrored: the mirror bone.
        void FireEvents(const xanim_package::anim_package& Pkg, animation& A, float Before, float Length, const xanimation::mirror_table* pMirror = nullptr) noexcept
        {
            FireClipEvents(Pkg, A, A.m_Clip, Before, A.m_Time, Length, A.m_bLoop, pMirror);
        }
        // S1's overlay (superset: Unreal's montage slot notifies): its clip's events fire as the base clip's do, on its own clock - started by a new
        // Overlay.Play, at the overlay's speed, once per pass when it loops, until its end otherwise. ponytail: the poser keeps the overlay's blend
        // clock and this one its events' (both on game time, started by the same Play): one shared clock if they are ever seen to drift
        void OverlayEvents(const xanim_package::anim_package& Pkg, animation& A, float Dt) noexcept
        {
            if (A.m_OverlayPlay != A.m_OvEventPlay) { A.m_OvEventPlay = A.m_OverlayPlay; A.m_OvEventTime = -1e-6f; A.m_bOvEventOn = A.m_OverlayClip >= 0; A.m_OvEventClip = A.m_OverlayClip; }     // (just before 0: an event at the start fires)
            if (!A.m_bOvEventOn || A.m_OverlayClip != A.m_OvEventClip || A.m_OverlayClip < 0 || A.m_OverlayClip >= int(Pkg.getClips().size())) { A.m_bOvEventOn = false; return; }
            const auto& C = Pkg.getClips()[std::size_t(A.m_OverlayClip)];
            const float Len = C.m_FPS > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 0.0f;
            if (Len <= 0) { A.m_bOvEventOn = false; return; }
            const float Before = A.m_OvEventTime;
            A.m_OvEventTime += Dt * std::max(0.0f, A.m_OverlaySpeed);
            if (!A.m_bOverlayLoop && A.m_OvEventTime >= Len) { A.m_OvEventTime = Len; A.m_bOvEventOn = false; }
            FireClipEvents(Pkg, A, A.m_OverlayClip, Before, A.m_OvEventTime, Len, A.m_bOverlayLoop, nullptr);
        }
        void FireClipEvents(const xanim_package::anim_package& Pkg, animation& A, int iClip, float Before, float After, float Length, bool bLoop, const xanimation::mirror_table* pMirror) noexcept
        {
            const auto Ev = Pkg.getClipEvents(iClip);
            if (Ev.empty()) return;
            thread_local std::vector<xanimation::event_def> Defs; thread_local std::vector<xanimation::event_fire> Fired;
            Defs.clear(); Fired.clear();
            for (std::uint32_t i = 0; i < Ev.size(); ++i) Defs.push_back({ i, Ev[i].m_Time });
            xanimation::event_cursor C; C.Seek(Before);
            xanimation::Advance(C, xanimation::event_track{ Defs, Length, bLoop }, After, Fired);
            static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
            for (const auto& F : Fired)
            {
                const auto& E = Ev[F.m_Id];
                ++A.m_nEvents; A.m_LastEvent = E.m_NameHash;
                const std::int16_t Bone = (pMirror && E.m_iBone >= 0 && std::size_t(E.m_iBone) < pMirror->m_Bones.size()) ? std::int16_t(pMirror->m_Bones[std::size_t(E.m_iBone)].m_Src) : E.m_iBone;
                if (A.m_nFired < A.m_Fired.size()) A.m_Fired[A.m_nFired++] = { E.m_NameHash, std::uint8_t(E.m_Kind), Bone, E.m_Time, E.m_Duration };
                if (bLog) std::printf("[AnimEvent] clip %d%s at %.3f s: kind %d name %08X bone %d%s\n", iClip, iClip == A.m_Clip ? "" : " (overlay)", E.m_Time, int(E.m_Kind), E.m_NameHash, Bone, pMirror ? " (mirrored: the mirror bone)" : "");
            }
        }
    };

    // The Ragdoll system (ragdoll design v2 section 8, R4 in Play): an Active Ragdoll gets its bodies at the animated pose of this frame, with
    // the motion of the last fixed step (the clip sampled one fixed step back); the bodies live in the game's physics world (LIONCore owns
    // Box3D) and are captured after every step; the renderer poses the skeleton from them (scene_renderer::AddSkinnedMesh). The entity follows
    // the root body (the hips) across the ground (x, z; its height and rotation stay). Inactive: the bodies go, the Animation poses it again.
    // Log: [Ragdoll] lines on activation and a summary 4 s after (the R4 gate's numbers: anchors, energy, time to rest)
    struct ragdoll_system : xecs::system::instance
    {
        constexpr static auto typedef_v = xecs::system::type::update{ .m_pName = "Ragdoll" };
        ragdoll_system(xecs::game_mgr::instance& GameMgr) noexcept : xecs::system::instance(GameMgr) {}
        std::uint64_t m_nPushes = 0;      // (the inspector's shoves so far: each one's hit id)
        // v2 recovery, per character (runtime; kept here, not in the Ragdoll component: its layout is shared with code built elsewhere - growing it
        // blew up every ragdoll's physics in JointTest): the last two takes played (name CRC, top bit mirrored), the pick's seed, and the
        // Animation's Speed / Mirror before the take, put back at its end
        struct recover_state { std::uint32_t m_Recent[2] = {}; std::uint32_t m_Seed = 0x9E3779B9u; float m_SpeedWas = 1, m_SpeedGo = 1, m_ReactLeft = 0, m_Start = 0; bool m_bMirrorWas = false, m_bRestore = false; };
        std::unordered_map<std::uint64_t, recover_state> m_Recover;

        struct graph_entry { xragdoll::runtime_graph m_G; std::vector<xanimation::rigid> m_Rest; };
        struct entity_state
        {
            bool                m_bPoseRefused = false; // (Controller: refused once, said once)
            std::deque<std::pair<float, std::vector<xanimation::rigid>>> m_Lead;     // (clip tracker: the lead - the Animation's world bone frames, by time)
            float               m_LeadT = 0;
            bool                m_bClipFallen = false, m_bBlowLogged = false;
            float               m_NextTrackLog = 0;      // (clip tracker diagnosis: the next periodic line, s of m_Age)
            struct lead_meta { float m_T = 0; int m_Clip = -1; float m_ClipT = 0; std::uint32_t m_Jumps = 0; float m_Stride = 1, m_Angle = 0, m_Dt = 0; };
            std::deque<lead_meta> m_LeadMeta;     // (XLION_LEAD_DUMP: lead time -> the Animation when recorded: clip/time, matching jumps, warp stride/angle, the frame's DeltaTime)
            int                 m_DumpSeg = -1, m_DumpN = 0, m_nLeadClamp = 0, m_nLeadDrawn = 0; float m_DumpT = 0;     // (XLION_LEAD_DUMP: this activation's file, rows written, next body time)
            float               m_LeadBase = 0;          // (the lead time the body is at now)
            double              m_TimeErrSum = 0; float m_TimeErrMax = 0; int m_nTimeErr = 0, m_nFalls = 0;     // (Tomas 2026-11-23: the timing - |the lead time her body matches best - the lead time she is at|)     // (clip tracker: fell - off until the ragdoll is activated again)
            std::vector<xanimation::rigid> m_LeadNow;     // (the reference the body is at now: the scorecard's)
            bool                m_bWalkRef = false;     // Walk (gait mode): the entity follows the body - its frame when the gait began
            float               m_WalkH0 = 0;
            xmath::fquat        m_WalkRot0;
            xmath::fvec3        m_WalkOff{ 0, 0, 0 };
            xmath::fvec3        m_Offset;               // entity - hips (x, z) at the switch
            xanimation::rigid   m_E;                    // the entity's frame and scale at the switch: where the tracked animation is played (R1)
            float               m_Scale = 1;
            float               m_T = 0, m_KE0 = 0, m_Y0 = 0, m_Mass = 0, m_WorstEnergy = 0, m_RestAt = -1, m_Sleep = 0;
            std::vector<float>  m_Anchor;
            bool                m_bReported = false;
            std::vector<std::pair<int, double>> m_BodyErr; int m_nBodyErr = 0; double m_DriftSum = 0; float m_DriftMax = 0; double m_GSum = 0, m_RSum = 0; float m_GMax = 0;     // (XLION_RAGDOLL_BODYERR: each body's squared error, by bone)
            double              m_TrackSum = 0, m_TrackSumW = 0;    // R1: the joints' (and the bodies' world) rotation from the animation (deg, squared, summed); the joints' worst
            int                 m_nTrack = 0;
            float               m_TrackMax = 0;
            float               m_Age = 0, m_HitAt = 0, m_Settled = 0, m_LastE = 1e9f, m_MinE = 1e9f, m_MinAt = 0;
            std::vector<xmath::fquat> m_BodyQ;  float m_Spin = 0;      // C91: every body's last rotation; the fastest body's turn rate this frame (deg/s)
            float               m_Supported = 0;            // the assistance ledger: seconds its root was held (kinematic, supported tracking)
            float               m_GhostT = -1;      // (2026-12-03 night: the ghost frame's last clip time - unheld hips)
            float               m_PelvisOff = 0, m_PelvisVel = 0, m_PelvisWant = 0, m_FloorPrev = 0; bool m_bFloorPrev = false;     // (2026-12-03 night: the pelvis offset, Unreal FootPlacement's)
            bool                m_bForced = false;          //  and a return forced by the time limit    // R3b': time since activation, of the last hit, settled for; the last tracking error
            const xanimation::body_graph* m_pGraph = nullptr;       // (the graph it was activated with: m_Graphs keeps it)
            std::vector<std::uint64_t>    m_Hits;                   // the hit events this activation took
            xanimation::frame_loop_state  m_Fl;                     // R211: FullBodyIK - the frame loop whose answer the ragdoll follows
            step_planner                  m_Steps;                  // R213: the swinging feet's planned landings
            float                         m_FlLog = 0;              // (the next [RagdollIK] line, by age)
            bool                          m_bFellLimp = false;      // (R211: the capsule fell: the body went limp, it no longer follows the IK)
            std::vector<float>            m_LegTone;                // (R211 experiment: XLION_RAGDOLL_LEG_TONE per graph joint)
            std::vector<float>            m_FlFeet;                 // R211: per leg, the foot bone's height over the lowest point of its body's shapes (rest pose)
            std::vector<std::array<xmath::fvec3, 8>> m_FlSoles;     // R211: per leg, the foot body's box corners in the foot bone's frame (empty: not a box)
            std::vector<std::vector<std::pair<xmath::fvec3, float>>> m_FlBalls;
            std::vector<std::vector<std::pair<xmath::fvec3, float>>> m_FlToes;
            int                                              m_Pivot = -1;                  // (option A: the one loaded foot held, KINEMATION's single pivot; -1 none)
            std::array<xanimation::rigid, 4>                 m_PivotPin{};                  // (where its foot body was when it was loaded, world)
            std::array<float, 4>                             m_PivotW{};
            xmath::fvec3                                     m_PinPrev{}; bool m_bPinPrev = false;
            std::vector<xanimation::rigid>                   m_W1Frame;
            xmath::fvec3                                     m_EPrev{}; bool m_bEPrev = false;
            xmath::fvec3 m_ROff{ 0, 0, 0 }, m_RCapPrev{ 0, 0, 0 }; float m_RClipT = 0; int m_RClip = -1; bool m_bRO = false;     // (ROOT OFFSET, roadmap item 2)
            std::vector<std::array<xmath::fvec3, 3>>         m_StepB, m_StepT;              // (R218 step meter: per body its last three step positions and the targets those steps were given)
            std::vector<xmath::fvec3>                        m_StepTgtSet;                  // (the targets set for the coming step)
            std::uint64_t                                    m_nStepAcc = 0, m_nStepShake = 0, m_nStepShake5 = 0; double m_StepAccSum = 0; float m_StepAccMax = 0; std::array<xmath::fvec3, 2> m_KneeAx{}, m_KneeLong{}; int m_KneeN = 0; int m_StepAccBone = -1; float m_StepAccAge = 0; std::array<std::uint32_t, 20> m_StepShakeHist{}; std::array<std::uint32_t, 64> m_ShakeBone{}, m_ShakeBoneC{}, m_TgtJolt{};     // (step time 3: the capsule's frame last frame)                     // (R218 step time: the last frame's animated pose, unrewound)     // (PuppetMaster pin: the hips target last frame - the animation's velocity)                    // (each foot's eased hold weight)     // (gate 4b: per leg, the toe body's contact points in the toe bone's frame - box bottom corners r 0, spheres)     // (gate 4a: per leg, the foot body's other colliding round shapes - sole spheres, capsule ends - centre in the foot bone's frame, radius)
            float                         m_ReflexAt = -1;          // D2: when the reflex pose started (-1: none) and where the threat is (world)
            xmath::fvec3                  m_Threat{ 0, 0, 0 };
            float                         m_HandStart = -1, m_HandMin = 0;
            bool                          m_bAssistLogged = false;
            // D4 catch fall (the limbs' reflex set): the hips' last position (their velocity), the reflex weight now and a step back, where the
            // hands reach (the predicted landing, world), and its measure: when a hand and the head first reached the ground, the head's speed then
            xmath::fvec3                  m_PrevHips{ 0, 0, 0 }, m_PrevHead{ 0, 0, 0 }, m_Landing{ 0, 0, 0 };
            const xanimation::skeleton_data* m_pSD = nullptr;       // (its skeleton, as the system keeps it)
            float                         m_HipsUp = -1;            // the hips' height above the stand plane at the switch (its standing height)
            float                         m_DownStill = 0;          // KD5: seconds fallen (hips more than half down) and still
            bool                          m_bPrevHips = false, m_bFallLogged = false, m_bGaveUpLogged = false;
            float                         m_FallW = 0, m_FallWPrev = 0, m_FallAt = -1, m_HandDownAt = -1, m_HeadLow = 1e9f, m_HeadFall = 0, m_HandLow = 1e9f;
        };
        std::unordered_map<const void*, graph_entry>                m_Graphs;       // per Ragdoll resource as loaded
        std::unordered_map<const void*, xanimation::skeleton_data>  m_Skeletons;
        std::unordered_map<std::uint64_t, entity_state>             m_State;
        xanimation::pose                                            m_P0, m_P1;
        struct target_inert { xanimation::pose m_Last; std::vector<xmath::fquat> m_OffQ; std::vector<xmath::fvec3> m_OffP; int m_Clip = -1; std::uint32_t m_Jumps = 0; bool m_bMirror = false, m_bActive = false; std::chrono::steady_clock::time_point m_At{}; std::uint64_t m_nJumps = 0; };
        std::unordered_map<const animation*, target_inert>       m_TargetInert;
        std::unordered_map<const animation*, std::pair<xmath::fquat, bool>> m_TargetTurn;     // (item 146: the frame the ragdoll's targets are placed with, turn-capped)     // (item 144: the ragdoll's targets eased across clip jumps, as the drawn pose is)
        float                                                       m_PelvisOff = 0;     // (2026-12-03 night: the entity's eased pelvis offset, m; AnimatedWorlds lowers (raises) the whole pose by it; 0 outside its tracking)
        float                                                       m_PelvisNeed = 0; bool m_bPelvisMeasure = false;     // (the lowest down foot's need from the frame's own pose, out of the foot placement)
        float                                                       m_TimeShift = 0;     // (R135: AnimatedWorlds samples this far from the clock)
        struct reflex_now { xmath::fvec3 m_Threat; float m_Weight = 0, m_WeightPrev = 0; xanimation::reflex_pose_params m_Params; };
        const reflex_now*                                           m_pReflex = nullptr;
        struct foot_ease { float m_LandPrev = 0, m_LandOff = 0; bool m_bLandInit = false;     /* (LAND FADE, item 214) */ xmath::fvec3 m_LastShift{ 0, 0, 0 };     /* (item 183: the held foot's offset from the clip's, last frame - the hips' centre of mass) */ bool m_bGlued = false; float m_Step = -1, m_StepDur = 0.3f, m_GlueYawE = 0, m_FromYaw = 0, m_RelW = 0, m_RelYaw = 0; xmath::fvec3 m_GlueP{ 0, 0, 0 }, m_FromOff{ 0, 0, 0 }, m_RelOff{ 0, 0, 0 };     /* (TURN GLUE, item 173) */
                           bool m_bPlantWas = false;     /* (item 2: planted last frame) */ float m_CommitG = 0; bool m_bCommit = false; int m_nReplan = 0;     /* (COMMIT, item 166: the landing ground decided at lift-off) */
                           float m_Gf = 0, m_Gv = 0, m_Wf = 0, m_Wv = 0, m_dG = 0, m_Gp = 0, m_Goff = 0, m_AimG = 0, m_AimGp = 0; xmath::fvec3 m_AimNext{ 0, 0, 0 }, m_Aim{ 0, 0, 0 }; bool m_bInit = false, m_bPlanted = false, m_bDownWas = true; float m_PlanG1 = 0, m_PlanG0 = 0; bool m_bPlan1 = false, m_bPlan0 = false; };     // (2026-12-03 night: per character, per leg - the eased ground height and sole-flat weight)
        std::unordered_map<const animation*, std::array<foot_ease, 4>> m_FootEase;
        struct graw_memo { int m_Clip = -1; bool m_bP1 = false; float m_T = 0, m_G = 0, m_X = 0, m_Z = 0; int m_Seen = 0; };
        std::unordered_map<const animation*, int> m_GrawMemoFrame;
        std::unordered_map<const animation*, std::array<std::vector<graw_memo>, 4>> m_GrawMemo;     // (item 217: each planned sample's ground, by anim time)
        struct com_state { xmath::fvec3 m_Off{ 0, 0, 0 }, m_V{ 0, 0, 0 }; };     // (HIPS OVER THE FEET, item 183)
        std::unordered_map<const animation*, com_state> m_Com;
        struct lean_state { xmath::fvec3 m_V{ 0, 0, 0 }, m_A{ 0, 0, 0 }; float m_P = 0, m_R = 0, m_Pv = 0, m_Rv = 0; bool m_bInit = false; };     // (LEAN, item 174)
        std::unordered_map<const animation*, lean_state> m_Lean;
        xmath::fvec3 m_Eye{ 0, 0, 0 }; bool m_bEye = false;     // (the last rendered camera's position: the animation LOD's distance)
        // THE ANIMATION LOD WEIGHT (R209, Tomas 2026-12-01 "the animation LOD system of its systems"; 2026-12-03 01:43Z "the feet planer should be on... it is an LOD
        // thing" / "even the physics goes off with distance"): 1 near the camera, fading to 0 between near and far, by which the detail layers (here the step
        // planner; next the physics, the IK) give way to the plain animation. One weight for every layer, not a cutoff per feature. XLION_ANIM_LOD=near,far m
        // (default 15,30; 0,0: always 1). ponytail: distance only - the budget scheduler of the LOD tiers proposal (screen size, importance) replaces it later
        float AnimLodWeight(const xmath::fvec3& At) const noexcept
        {
            static const std::array<float, 2> s_Lod = [] { std::array<float, 2> v{ 15, 30 }; if (const char* e = xlionrender::Env("XLION_ANIM_LOD"); e && *e) std::sscanf(e, "%f,%f", &v[0], &v[1]); return v; }();
            if (!m_bEye || s_Lod[1] <= 0) return 1.0f;
            const float d = (At - m_Eye).Length();
            return std::clamp((s_Lod[1] - d) / std::max(1e-3f, s_Lod[1] - s_Lod[0]), 0.0f, 1.0f);
        }
        std::map<std::pair<const void*, int>, std::array<std::vector<float>, 4>> m_ClipLandings;     // (2026-12-03 night: per package and clip, per leg, the times its foot lands - from the clip's own sole heights when it has no events)
        struct leg_sole { xmath::fvec3 m_Heel{}, m_Ball{}; int m_Toe = -1; xmath::fquat m_RestQ = xmath::fquat::fromIdentity(); };     // (m_RestQ: the foot's rest world turn - its box's sole face is the one facing down at rest)
        std::unordered_map<const xskeleton::skeleton*, std::vector<leg_sole>> m_LegSoles;      // (gate 4a: per skeleton, per leg)
        std::unordered_map<const animation*, std::array<float, 4>>          m_LegSwing;
        std::unordered_map<const animation*, std::array<float, 4>>          m_FootPress;     // (2026-12-03: per character, per leg: how deep its foot body is pressed into the ground, eased - the foot placement raises that leg's target by it)      // (gate 4a: per character, per leg: the eased swing share of the clearance)
        xanimation::frame_loop_state*                               m_pFrameLoop = nullptr; // (R211: set around AnimatedWorlds while a FullBodyIK character's ragdoll tracks)
        std::span<const float>                                      m_FlFeet;               // (R211: its feet's standing heights from the ragdoll's own foot shapes)
        std::span<const std::array<xmath::fvec3, 8>>                m_FlSoles;              // (R211: its foot boxes' corners, foot bone frame)
        std::span<const std::vector<std::pair<xmath::fvec3, float>>> m_FlBalls;             // (gate 4a: its feet's round shapes)
        std::span<const std::vector<std::pair<xmath::fvec3, float>>> m_FlToes;              // (gate 4b: its toes' contact points)
        float                                                       m_FlDt = 0;
        step_planner*                                               m_pPlanner = nullptr;   // (R213: set around AnimatedWorlds with m_pFrameLoop)
        std::array<float, 4>                                        m_FlFootTurn{};         // (R211 trace: how far the loop turned each foot from the clip's, world, deg)             // (R211: the game frame's time since the frame loop's last answer)    // (set around AnimatedWorlds while a reflex pose plays)
        struct reflex_rig_entry { xanimation::reflex_rig m_Rig; bool m_bInit = false; };
        std::unordered_map<const void*, reflex_rig_entry>           m_ReflexRigs;
        std::vector<xlioncore::physics::impact>                     m_Impacts;      // this frame's solid hits (TakeImpacts, read once per update)
        struct nerves { xanimation::nervous::drive_state m_Drives; xanimation::nervous::reflex m_Running = xanimation::nervous::reflex::NONE, m_RunningLimbs = xanimation::nervous::reflex::NONE; std::uint64_t m_Tick = 0; };
        std::unordered_map<std::uint64_t, nerves>                   m_Nerves;       // the nervous system of each character with a Ragdoll that reacts (its drives outlive an activation)

        void OnPreUpdate(void) noexcept
        {
            m_Impacts.resize(256);
            const int n = xlioncore::physics::TakeImpacts(getGameMgr(), m_Impacts.data(), int(m_Impacts.size()));
            m_Impacts.resize(std::size_t(std::min(n, 256)));
        }

        void operator()( const xecs::component::entity& Ent, ragdoll& R, const skinned_mesh& Skin, animation* pAnim, xlioncore::transform& T, const xecs::component::parent* pParent ) noexcept
        {
            auto& GameMgr = getGameMgr();
            const auto* pGame = xlioncore::game::From(GameMgr);
            if (pGame == nullptr) return;
            if (R.m_bGettingUp && !R.m_bActive && (pAnim == nullptr || !pAnim->m_bOneShot))      // (the get-up clip played out)
            {
                R.m_bGettingUp = false;
                // a body that balances itself (Balance, unsupported tracking) is physical again once it stands (Tomas 2026-11-19: "when she gets up
                // again her ragdoll/collision seems to be gone")
                if ((R.m_Balance > 0 || !R.m_Controller.empty()) && !R.m_bSupported && R.m_Tracking > 0) { R.m_bActive = true;     /* (a learned controller too: it stayed an animation after its first get-up - one fall at most, no scorecard) */ std::printf("[GetUp] entity 0x%llX stands: physical again (it balances)%c", (unsigned long long)Ent.m_Value, 10); std::fflush(stdout); }
            }
            if (auto It = m_Recover.find(Ent.m_Value); It != m_Recover.end() && It->second.m_ReactLeft > 0 && pAnim)        // (the reaction delay ends: the step plays)
                if ((It->second.m_ReactLeft -= pGame->m_Time.m_DeltaTime) <= 0) { It->second.m_ReactLeft = 0; pAnim->m_Speed = It->second.m_SpeedGo; }
            if (auto It = m_Recover.find(Ent.m_Value); It != m_Recover.end() && It->second.m_bRestore && (pAnim == nullptr || !pAnim->m_bOneShot)) { auto& Rs = It->second; Rs.m_bRestore = false; if (pAnim) { pAnim->m_Speed = Rs.m_SpeedWas; pAnim->m_bMirror = Rs.m_bMirrorWas; pAnim->m_RecoverArms = 0; } }     // (the recovery take played out)
            // R3b' (G0 stage 2): a solid hit on this entity or on its parent (a player's capsule) becomes this character's Hit: one event per side
            // of each impact (the impact's id, A or B), pushed away from the other along the contact normal
            // The nervous system decides (plan 3.5, contract 5.7; nervous/xanimation_nervous.h): every jolt raises the character's drives (surprise,
            // pain), and the hit reaction is a reflex chosen by utility scoring with hysteresis; ReactSpeed sets how big a jolt surprises it enough
            auto& Nv = m_Nerves[Ent.m_Value];
            // a shove this frame: the inspector's Push, or (Recover on) a solid hit such as a FireBox box - both answered the same way below
            bool bShove = false; xmath::fvec3 ShoveDir(0, 0, 0), ShovePoint(0, 0, 0), ShoveImpulse(0, 0, 0); float ShoveSpeed = 0; std::uint64_t ShoveId = 0;
            if (R.m_ReactSpeed > 0)
            {
                xanimation::nervous::drive_params NP; NP.m_SurprisePerMps = 0.5f / R.m_ReactSpeed;
                Nv.m_Drives.Decay(NP, pGame->m_Time.m_DeltaTime);
                const xlioncore::physics::impact* pJolt = nullptr; float Jolt = 0; int JoltSide = -1;
                for (const auto& I : m_Impacts)
                {
                    const std::uint64_t Me = Ent.m_Value, Up = pParent ? pParent->m_Value.m_Value : 0;
                    const int Side = (I.m_A == Me || (Up && I.m_A == Up)) ? 0 : (I.m_B == Me || (Up && I.m_B == Up)) ? 1 : -1;
                    if (Side < 0) continue;
                    // the speed change this side gets in a perfectly inelastic hit, mu v / m_own (mu: the reduced mass; a static or kinematic
                    // other: v): a ball barely moves a player
                    const float Mo0 = Side == 0 ? I.m_MassA : I.m_MassB, Mt = Side == 0 ? I.m_MassB : I.m_MassA;
                    const float Mo = Mo0 > 0 ? Mo0 : R.m_pHitShapes ? 60.0f : 0.0f;      // (its kinematic hit shapes have no mass: the body's, about)
                    const float Dv = Mo <= 0 ? 0.0f : Mt <= 0 ? I.m_Speed : I.m_Speed * Mt / (Mo + Mt);
                    Nv.m_Drives.Impact(NP, Dv);
                    if (Dv > Jolt) { Jolt = Dv; pJolt = &I; JoltSide = Side; }
                }
                static const auto s_Reflexes = xanimation::nervous::DefaultReflexes();
                xanimation::nervous::percepts Pc; Pc.m_Impact = Jolt; Pc.m_Support = R.m_bSupported ? 1.0f : 0.0f;
                const auto D = xanimation::nervous::Choose(s_Reflexes, Nv.m_Drives, Pc, Nv.m_Running, ++Nv.m_Tick);
                if (D.m_bNew)
                {
                    std::printf("[Nervous] entity 0x%llX: surprise %.2f pain %.2f -> %s (scores:", (unsigned long long)Ent.m_Value, D.m_Drives[xanimation::nervous::SURPRISE], D.m_Drives[xanimation::nervous::PAIN], xanimation::nervous::reflex_names_v[int(D.m_Chosen)]);
                    for (const auto& [Rx, Sc] : D.m_Scores) std::printf(" %s %.2f", xanimation::nervous::reflex_names_v[int(Rx)], Sc);
                    std::printf(")%c", 10); std::fflush(stdout);
                }
                const bool bReact = D.m_bNew && D.m_Chosen == xanimation::nervous::reflex::HIT_REACTION;
                // KN3: a jolt the body takes without a reaction (under ReactSpeed, a ball) flinches its spine with the push: 8 deg per m/s, at most 15
                if (pAnim && pJolt && Jolt > 0.2f && !bReact && !R.m_bActive)
                {
                    const float Sg = JoltSide == 0 ? -1.0f : 1.0f;
                    auto Dir = pJolt->m_Normal * Sg; Dir.m_Y = 0;
                    if (const float Ln = Dir.Length(); Ln > 1e-4f)
                    {
                        pAnim->m_FlinchDir = Dir * (1.0f / Ln); pAnim->m_FlinchAngle = std::min(0.26f, 0.14f * Jolt); ++pAnim->m_FlinchSerial;
                        std::printf("[Flinch] entity 0x%llX: a %.2f m/s jolt with no hit reaction - the spine flinches %.1f deg with it%c", (unsigned long long)Ent.m_Value, Jolt, pAnim->m_FlinchAngle * 57.29578f, 10);
                        std::fflush(stdout);
                    }
                }
                Nv.m_Running = D.m_Chosen;
                R.m_NvSurprise = Nv.m_Drives.m_Value[xanimation::nervous::SURPRISE]; R.m_NvPain = Nv.m_Drives.m_Value[xanimation::nervous::PAIN];
                R.m_pNvBody = xanimation::nervous::reflex_names_v[int(D.m_Chosen)];
                if (bReact && pJolt && R.m_HitEventId == R.m_LastHitId)
                {
                    const auto& I = *pJolt; const int Side = JoltSide; const float Dv = Jolt;
                    R.m_HitEventId = I.m_Id * 2 + std::uint64_t(Side); R.m_HitPoint = I.m_Point;
                    float RagMass = 60.0f;
                    if (auto* pRag = R.m_Ragdoll.empty() ? nullptr : static_cast<const xragdoll::ragdoll*>(xlioncore::resources::GetResource(ragdoll_type_guid_v.m_Value, R.m_Ragdoll.m_Instance.m_Value))) RagMass = pRag->m_TotalMass;
                    R.m_HitImpulse = I.m_Normal * ((Side == 0 ? -1.0f : 1.0f) * R.m_ImpactGain * RagMass * Dv);
                    if (auto Hd = xmath::fvec3(R.m_HitImpulse.m_X, 0, R.m_HitImpulse.m_Z); R.m_bRecover && pAnim && !R.m_bActive && Hd.Length() > 1e-4f)
                    {   // R68 (Tomas 2026-11-19, boxes shot at her): a character that recovers by animation answers a solid hit as it answers Push -
                        // the hit's horizontal speed change plans the recovery; only a fall (or no take) stays the physical hit
                        bShove = true; ShoveDir = Hd * (1.0f / Hd.Length()); ShoveSpeed = R.m_ImpactGain * Dv; ShovePoint = R.m_HitPoint; ShoveImpulse = R.m_HitImpulse; ShoveId = R.m_HitEventId;
                        R.m_HitEventId = R.m_LastHitId;     // (not a physical hit unless the plan says so)
                    }
                    std::printf("[Ragdoll] entity 0x%llX: impact %llu at %.1f m/s becomes hit %llu (side %c, masses %.0f/%.0f kg: speed change %.2f m/s on its %.0f kg, impulse %.0f N s)\n", (unsigned long long)Ent.m_Value, (unsigned long long)I.m_Id, I.m_Speed, (unsigned long long)R.m_HitEventId, Side == 0 ? 'A' : 'B', I.m_MassA, I.m_MassB, Dv, RagMass, R.m_HitImpulse.Length());
                    std::fflush(stdout);
                }
            }
            // R3b' slice 1: a new hit (a HitEventId not seen yet) promotes a tracking character to physics; it returns when settled
            if (R.m_Push != R.m_PushSeen)        // (a shove from the inspector: the character's facing and mass make it a hit)
            {
                R.m_PushSeen = R.m_Push;
                float Mass = 60.0f;
                if (auto* pRag = R.m_Ragdoll.empty() ? nullptr : static_cast<const xragdoll::ragdoll*>(xlioncore::resources::GetResource(ragdoll_type_guid_v.m_Value, R.m_Ragdoll.m_Instance.m_Value))) Mass = pRag->m_TotalMass;
                auto Fw = T.m_Rotation * xmath::fvec3(0, 0, 1); Fw.m_Y = 0; Fw = Fw.NormalizeSafeCopy();
                const float a = R.m_PushDir * 0.017453293f;
                ShoveDir = (Fw * std::cos(a) + xmath::fvec3(Fw.m_Z, 0, -Fw.m_X) * std::sin(a)).NormalizeSafeCopy(); ShoveSpeed = R.m_PushSpeed; bShove = true;
                ShovePoint = T.m_Position + xmath::fvec3(0, R.m_PushHeight, 0) - ShoveDir * 0.15f; ShoveImpulse = ShoveDir * (R.m_PushSpeed * Mass); ShoveId = 0x7055000000000000ull + ++m_nPushes;
                std::printf("[Push] entity 0x%llX: %.2f m/s at %.0f deg (%.0f N s on %.0f kg)%c", (unsigned long long)Ent.m_Value, R.m_PushSpeed, R.m_PushDir, R.m_PushSpeed * Mass, Mass, 10); std::fflush(stdout);
            }
            if (bShove)
            {
                const auto& Dir = ShoveDir;
                auto Fw = T.m_Rotation * xmath::fvec3(0, 0, 1); Fw.m_Y = 0; Fw = Fw.NormalizeSafeCopy();
                bool bAnimated = false;
                if (R.m_bRecover && pAnim && !R.m_bActive)        // R68: answered by animation (stage 1: a standing character - its feet beside it, its COM above)
                {
                    const float S = T.m_Scale.m_Y; const xmath::fvec3 Sd(Fw.m_Z, 0, -Fw.m_X);
                    const xmath::fvec3 Feet[2] = { T.m_Position + Sd * (0.125f * S), T.m_Position - Sd * (0.125f * S) };
                    const auto Plan = xlionrender::RecoveryPlan(Ent.m_Value, T.m_Position + xmath::fvec3(0, 0.95f * S, 0), Dir * ShoveSpeed, T.m_Position.m_Y, Feet, xmath::fvec3(0.05f * S, 0, 0.12f * S), Fw, 0.85f * S);      // (xanimation::PlanRecovery, or its Visual Script graph: xlionrender_recovery_vs.h)
                    static constexpr const char* Kinds[] = { "sway", "one step", "stagger", "fall" }; static constexpr char Bands[] = { 'F', 'B', 'L', 'R' };
                    const char Band = Bands[int(Plan.m_Dir)];
                    // v2 stage 1 (push_recovery_v2_continuous_2026-11-18.md; Tomas: a recovery is conditional to the degree of unbalance, and not the
                    // same animation again and again): every listed take of the push's band, and every take mirrored (L serves R, F a second F), is
                    // measured by its own root travel; the one nearest the travel this push needs wins - at random among the near-best, never one
                    // of the last two played
                    const std::uint64_t Pk = pAnim->m_Package.m_Instance.m_Value;
                    auto* pPkg = Pk ? static_cast<xanim_package::anim_package*>(xlioncore::resources::GetResource(anim_package_type_guid_v.m_Value, Pk)) : nullptr;
                    const xmath::fvec3 Lf(Fw.m_Z, 0, -Fw.m_X);
                    xmath::fvec3 Want(0, 0, 0);       // (the travel needed, her frame: x to her left, z ahead - the step's rest point; a sway: none)
                    if (Plan.m_Foot >= 0 && Plan.m_Kind != xanimation::recovery_kind::SWAY)
                    {
                        const auto& St = Feet[Plan.m_Foot == 0 ? 1 : 0]; const xmath::fvec3 D((Plan.m_Land.m_X + St.m_X) * 0.5f - T.m_Position.m_X, 0, (Plan.m_Land.m_Z + St.m_Z) * 0.5f - T.m_Position.m_Z);
                        Want = xmath::fvec3(D.Dot(Lf), 0, D.Dot(Fw)) * (1.0f / std::max(S, 1e-3f));
                    }
                    auto& Rs = m_Recover[Ent.m_Value];
                    struct cand { std::string m_Name; int m_iClip; bool m_bMirror; float m_Err; float m_Travel; };
                    std::vector<cand> Cands;
                    if (pPkg)
                    {
                        const auto& L = R.m_RecoverClips; std::size_t i = 0;
                        while (i < L.size())
                        {
                            const auto j = std::min(L.find(',', i), L.size()); const auto e = L.find('=', i);
                            if (e != std::string::npos && e < j && e > i)
                            {
                                std::string V = L.substr(e + 1, j - e - 1); while (!V.empty() && V.back() == ' ') V.pop_back();
                                const char K = char(std::toupper(static_cast<unsigned char>(L[i])));
                                const char Km = K == 'L' ? 'R' : K == 'R' ? 'L' : K;          // (its band mirrored)
                                const int c = V.empty() ? -1 : pPkg->findClipIndex(xstrtool::CRC32(V));
                                const auto RM = c >= 0 ? pPkg->getClipRootMotion(c) : std::span<xmath::fvec3>{};
                                const xmath::fvec3 Tr = RM.size() > 1 ? RM.back() - RM.front() : xmath::fvec3(0, 0, 0);
                                for (int m = 0; m < 2 && c >= 0; ++m)
                                {
                                    if ((m ? Km : K) != Band) continue;
                                    const xmath::fvec3 Own(m ? -Tr.m_X : Tr.m_X, 0, Tr.m_Z);
                                    Cands.push_back({ V, c, m == 1, std::hypot(Own.m_X - Want.m_X, Own.m_Z - Want.m_Z), std::hypot(Own.m_X, Own.m_Z) });
                                }
                            }
                            i = j + 1; while (i < L.size() && L[i] == ' ') ++i;
                        }
                    }
                    std::string Clip; int iClip = -1; bool bMirror = false; float Own = 0; int nNear = 0;
                    {
                        const auto Key = [](const cand& C) { return (std::uint32_t(xstrtool::CRC32(C.m_Name)) & 0x7FFFFFFFu) | (C.m_bMirror ? 0x80000000u : 0u); };
                        const auto Fresh = [&](const cand& C) { return Key(C) != Rs.m_Recent[0] && Key(C) != Rs.m_Recent[1]; };
                        float Best = 1e30f;
                        for (const auto& C : Cands) if (Fresh(C)) Best = std::min(Best, C.m_Err);
                        const bool bAll = Best >= 1e30f;      // (fewer than three takes: repeats allowed)
                        if (bAll) for (const auto& C : Cands) Best = std::min(Best, C.m_Err);
                        std::vector<const cand*> Near;       // ponytail: near-best = within 6 cm of the best fit; tune with the dense ladder (stage 4)
                        for (const auto& C : Cands) if (C.m_Err <= Best + 0.06f && (bAll || Fresh(C))) Near.push_back(&C);
                        nNear = int(Near.size());
                        if (!Near.empty())
                        {
                            Rs.m_Seed ^= Rs.m_Seed << 13; Rs.m_Seed ^= Rs.m_Seed >> 17; Rs.m_Seed ^= Rs.m_Seed << 5;
                            const auto& C = *Near[Rs.m_Seed % Near.size()];
                            Clip = C.m_Name; iClip = C.m_iClip; bMirror = C.m_bMirror; Own = C.m_Travel;
                            Rs.m_Recent[1] = Rs.m_Recent[0]; Rs.m_Recent[0] = Key(C);
                        }
                    }
                    if ((Plan.m_Kind == xanimation::recovery_kind::STEP1 || Plan.m_Kind == xanimation::recovery_kind::STAGGER || Plan.m_Kind == xanimation::recovery_kind::SWAY) && iClip >= 0)
                    {
                        if (!Rs.m_bRestore) { Rs.m_SpeedWas = pAnim->m_Speed; Rs.m_bMirrorWas = pAnim->m_bMirror; Rs.m_bRestore = true; }
                        pAnim->m_ClipName = Clip; pAnim->m_RequestHash = 0; pAnim->m_bOneShot = true; pAnim->m_bPlaying = true; pAnim->m_bMirror = bMirror;
                        {   // the take starts where its body starts to move (Tomas 2026-11-19: "she gets hit... then her body reacts after a while... like the hit and
                            // the reaction are not connected" - the takes stand still 0.13-0.4 s before the push shows): the root's first 1.5 cm of travel, less 0.05 s
                            const auto RM = pPkg->getClipRootMotion(iClip); const auto& C = pPkg->getClips()[std::size_t(iClip)];
                            float Start = 0;
                            for (std::size_t f = 1; f < RM.size(); ++f) if (std::hypot(RM[f].m_X - RM[0].m_X, RM[f].m_Z - RM[0].m_Z) > 0.015f) { Start = std::max(0.0f, float(f) / std::max(float(C.m_FPS), 1.0f) - 0.05f); break; }
                            pAnim->m_RequestStart = Start; Rs.m_Start = Start;
                        }
                        {   // a big imbalance plays a little faster (0.9 calm .. 1.15 past one reach): fast motions are for extreme cases
                            const float u = std::clamp((Plan.m_Imbalance - 0.7f) / 0.6f, 0.0f, 1.0f);
                            pAnim->m_Speed = Rs.m_SpeedWas * (0.9f + 0.25f * u * u * (3 - 2 * u));
                            if (R.m_PushReaction > 0) { Rs.m_SpeedGo = pAnim->m_Speed; Rs.m_ReactLeft = R.m_PushReaction; pAnim->m_Speed = 0; }     // (recipe v1 demo: the step waits, the flinch does not)
                        }
                        bAnimated = true;
                        // the torso gives at the hit (KN3's flinch on the spine chain, over the clip): a small bend with the push, scaled by its speed
                        pAnim->m_FlinchDir = Dir; pAnim->m_FlinchAngle = std::min(0.45f, 0.157f + 0.30f * Plan.m_Imbalance);   /* recipe v1 (1257 real pushes at the shoulder): the trunk gives 9 + 17 I deg */ pAnim->m_RecoverArms = xanimation::RecoveryArmsWeight(Plan.m_Imbalance); pAnim->m_RecoverArmRate = xanimation::RecoveryArmRate(Plan.m_Imbalance); pAnim->m_RecoverFall = Dir; ++pAnim->m_FlinchSerial;
                        // stage 2: aimed - the clip's travel (root motion, from the hips) bent so that by its end the root stands between the stance
                        // foot and the planned landing (the S6 warp window over the whole clip)
                        if (Plan.m_Foot >= 0 && Plan.m_Kind != xanimation::recovery_kind::SWAY)
                        {
                            const auto& C = pPkg->getClips()[std::size_t(iClip)];
                            const auto& Stance = Feet[Plan.m_Foot == 0 ? 1 : 0];
                            pAnim->m_bRootMotion = true;
                            pAnim->m_WarpTarget = xmath::fvec3((Plan.m_Land.m_X + Stance.m_X) * 0.5f, T.m_Position.m_Y, (Plan.m_Land.m_Z + Stance.m_Z) * 0.5f);
                            pAnim->m_WarpFrom = Rs.m_Start; pAnim->m_WarpTo = C.m_FPS > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 1.0f;
                            pAnim->m_bWarpTurn = false; pAnim->m_bWarpHeight = false; pAnim->m_bWarp = true;
                            std::printf("[Recover] entity 0x%llX: aimed - the root to %.2f %.2f by %.2f s (the clip's own travel bent there)%c", (unsigned long long)Ent.m_Value, pAnim->m_WarpTarget.m_X, pAnim->m_WarpTarget.m_Z, pAnim->m_WarpTo, 10); std::fflush(stdout);
                        }
                    }
                    std::printf("[Recover] entity 0x%llX: imbalance %.2f, travel wanted %.2f -> '%s' (own %.2f, mirrored %d, rate %.2f), %d near of %d takes%c", (unsigned long long)Ent.m_Value, Plan.m_Imbalance, std::hypot(Want.m_X, Want.m_Z), Clip.c_str(), Own, int(bMirror), bAnimated ? pAnim->m_Speed : 0.0f, nNear, int(Cands.size()), 10);
                    std::printf("[Recover] entity 0x%llX: %s toward %c, %d step(s), land %.2f %.2f; %s%c", (unsigned long long)Ent.m_Value, Kinds[int(Plan.m_Kind)], Band, Plan.m_Steps, Plan.m_Land.m_X, Plan.m_Land.m_Z
                        , bAnimated ? ("clip '" + Clip + "'").c_str() : Clip.empty() ? "no clip for that direction: the physical hit" : iClip < 0 ? ("no clip '" + Clip + "' in its package: the physical hit").c_str() : "a fall: the physical hit", 10);
                    std::fflush(stdout);
                }
                if (!bAnimated) { R.m_HitPoint = ShovePoint; R.m_HitImpulse = ShoveImpulse; R.m_HitEventId = ShoveId; }
            }
            const bool bHit = R.m_HitEventId != 0 && R.m_HitEventId != R.m_LastHitId;
            if (bHit && !R.m_bActive && R.m_Tracking > 0) { R.m_bActive = true; R.m_bReaction = true; }
            if (!R.m_bActive)
            {
                if (R.m_pRuntime)
                {
                    // the assistance ledger (contract 2.6 req. 5, 2.8; v0: logged per activation): how long its root was held by the animation
                    // (supported tracking is assistance, never hidden) and whether it was sent back to the animation by the time limit
                    if (auto It = m_State.find(Ent.m_Value); It != m_State.end() && !It->second.m_bAssistLogged && (It->second.m_Supported > 0 || It->second.m_bForced))
                    {
                        std::printf("[Assist] entity 0x%llX: root held by the animation %.2f s of %.2f s active%s\n", (unsigned long long)Ent.m_Value, It->second.m_Supported, It->second.m_Age
                            , It->second.m_bForced ? "; sent back to its animation by the time limit (not settled)" : "");
                        std::fflush(stdout);
                    }
                    // (the state is NOT erased: the next Activate resets it but keeps the scorecard, its clock and the falls - erasing it here
                    // after every get-up made each run's scorecard the last activation only, and "falls" never above 1)
                    xlioncore::physics::DeactivateRagdoll(GameMgr, R.m_pRuntime); R.m_pRuntime = nullptr;
                }
                // hit shapes (ragdoll design v2; R68, Tomas 2026-11-19: boxes went through an animated Lilly): a character that answers hits by
                // animation (Recover, ReactSpeed) keeps its ragdoll's shapes as kinematic bodies on its animated pose, so a box bounces off it
                // and the hit reaches the recovery above
                if (R.m_bRecover && R.m_ReactSpeed > 0 && pAnim && !R.m_bHitShapesFailed)
                {
                    if (R.m_pHitShapes == nullptr)
                    {
                        if (Activate(Ent, R, Skin, pAnim, T, pParent, *pGame))
                        {
                            R.m_pHitShapes = R.m_pRuntime; R.m_pRuntime = nullptr; m_State.erase(Ent.m_Value);
                            xlioncore::physics::MakeRagdollHitShapes(*R.m_pHitShapes, Ent.m_Value);
                            std::printf("[Ragdoll] entity 0x%llX: hit shapes on (animated; Recover)%c", (unsigned long long)Ent.m_Value, 10); std::fflush(stdout);
                        }
                        else R.m_bHitShapesFailed = true;
                    }
                    if (R.m_pHitShapes)
                    {
                        float Scale = 1; const auto EW = WorldFrame(T, pParent, Scale); std::vector<xanimation::rigid> W0, W1;
                        if (AnimatedWorlds(Skin, pAnim, EW, Scale, pGame->m_Time.m_FixedDeltaTime, W0, W1)) xlioncore::physics::MoveRagdollHitShapes(*R.m_pHitShapes, W1, pGame->m_Time.m_DeltaTime);
                    }
                }
                else if (R.m_pHitShapes) { xlioncore::physics::DeactivateRagdoll(GameMgr, R.m_pHitShapes); R.m_pHitShapes = nullptr; }
                return;
            }
            if (R.m_pHitShapes) { xlioncore::physics::DeactivateRagdoll(GameMgr, R.m_pHitShapes); R.m_pHitShapes = nullptr; }     // (the real ragdoll takes over)
            if (R.m_pRuntime && pAnim && pAnim->m_LoopCount != R.m_LoopSeen)
            {   // (its Animation looped back to the lane's start: the bodies start afresh there - carried, they would be yanked across the level)
                R.m_LoopSeen = pAnim->m_LoopCount; xlioncore::physics::DeactivateRagdoll(GameMgr, R.m_pRuntime); R.m_pRuntime = nullptr;
                std::printf("[Ragdoll] entity 0x%llX: loop %u - back at the start, the ragdoll starts afresh%c", (unsigned long long)Ent.m_Value, pAnim->m_LoopCount, 10);
            }
            if (R.m_pRuntime == nullptr && !Activate(Ent, R, Skin, pAnim, T, pParent, *pGame)) { R.m_bActive = false; return; }

            auto& St = m_State[Ent.m_Value];
            St.m_Age += pGame->m_Time.m_DeltaTime;
            if (pParent) { St.m_E = WorldFrame(T, pParent, St.m_Scale);       // (a child: the animation is played where its parent carries it now)
            {   // ROOT OFFSET (locomotion roadmap item 2, R228 'GAS way': the capsule stays arcade-fast; the body follows the CLIP's root motion and lags
                // the capsule, the gap decaying with a half-life and capped - Unreal OffsetRootBone. Record 191: a start reached speed in 0.45 s (human
                // 1.1-1.4 s) because the hips were held to the capsule, so no start or stop clip could play. XLION_ANIM_ROOT_OFFSET=half-life s,cap m (0: off)
                static const std::array<float, 2> s_RO = [] { std::array<float, 2> v{ 0.3f, 0.3f }; if (const char* e = xlionrender::Env("XLION_ANIM_ROOT_OFFSET"); e && *e) std::sscanf(e, "%f,%f", &v[0], &v[1]); return v; }();
                if (s_RO[0] > 0 && pParent && pAnim && pAnim->m_bCarried && pGame->m_Time.m_DeltaTime > 0)
                {   const float dt = pGame->m_Time.m_DeltaTime; const auto Cap = St.m_E.m_P;
                    xmath::fvec3 Clip(0, 0, 0); bool bClip = false;
                    if (St.m_bRO && pAnim->m_Clip == St.m_RClip && pAnim->m_Time >= St.m_RClipT && pAnim->m_bRootMotion)
                    {   const std::uint64_t Pk = pAnim->m_Package.empty() ? 0 : pAnim->m_Package.m_Instance.m_Value;
                        auto* pPkg = Pk ? static_cast<xanim_package::anim_package*>(xlioncore::resources::GetResource(anim_package_type_guid_v.m_Value, Pk)) : nullptr;
                        if (pPkg && pAnim->m_Clip >= 0 && pAnim->m_Clip < int(pPkg->getClips().size()))
                        {   auto D = xanimation::RootMotionDelta(*pPkg, pAnim->m_Clip, St.m_RClipT, pAnim->m_Time); D.m_Y = 0;
                            if (D.Length() < 0.5f) { Clip = St.m_E.m_Q * (D * St.m_Scale); Clip.m_Y = 0; bClip = true; }
                            if (pAnim->m_bOneShot && pAnim->m_ClipName.rfind("Turn", 0) == 0) Clip = xmath::fvec3(0, 0, 0);     // (item 208: the turn-in-place clips' 'root motion' is the pelvis sway - 0.2 m/s for 2.7 s (the pack's own root does not move): a turn in place does not travel)
                        }
                    }
                    if (St.m_bRO)
                    {   // (v2, Tomas 2026-12-06 00:20 UTC+8 'the moving platform... whenever the platform stops': the platform's own carry is not the
                        //  body's walk - the capsule's travel WITH its ground passes straight through; only what it walks against the ground is offset)
                        const auto Gv = pAnim->m_GroundV + pAnim->m_GroundW.Cross(Cap - pAnim->m_GroundC);
                        const auto CapD = (Cap - St.m_RCapPrev) - xmath::fvec3(Gv.m_X, 0, Gv.m_Z) * dt;
                        St.m_ROff = St.m_ROff + (bClip ? Clip : xmath::fvec3(CapD.m_X, 0, CapD.m_Z)) - xmath::fvec3(CapD.m_X, 0, CapD.m_Z);
                        {   // (v3, item 200, Tomas 00:45 UTC+8 'when the user stops pressing the key... the feet slide and do strange steps': the catch-up
                            //  dragged the planted body to the stopped capsule - 30-114 cm of foot glide, 3-5 steps after letting go. Unreal OffsetRootBone's
                            //  velocity clamp: the gap closes at most at XLION_ANIM_ROOT_CATCHUP x the capsule's own speed against its ground (0.5; 0: no clamp)
                            static const float s_Catch = [] { const char* e = xlionrender::Env("XLION_ANIM_ROOT_CATCHUP"); return e && *e ? float(std::atof(e)) : 0.5f; }();
                            const auto Want = St.m_ROff * (1.0f - std::exp(-0.69314718f * dt / s_RO[0]));
                            const float Mx = s_Catch > 0 ? s_Catch * std::hypot(CapD.m_X, CapD.m_Z) : 1e9f, Lw = Want.Length();
                            St.m_ROff = St.m_ROff - (Lw > Mx ? Want * (Mx / Lw) : Want); }
                        const float L = St.m_ROff.Length(); if (L > s_RO[1]) St.m_ROff = St.m_ROff * (s_RO[1] / L);
                    }
                    St.m_bRO = true; St.m_RCapPrev = Cap; St.m_RClip = pAnim->m_Clip; St.m_RClipT = pAnim->m_Time;
                    St.m_E.m_P = Cap + St.m_ROff;
                    { static const bool s_Dbg = [] { const char* e = xlionrender::Env("XLION_ROOT_OFFSET_TRACE"); return e && *e == '1'; }(); if (s_Dbg) std::printf("[RootOffset] t %.3f off %.3f %.3f cap %.3f %.3f gv %.3f %.3f%c", St.m_Age, St.m_ROff.m_X, St.m_ROff.m_Z, Cap.m_X, Cap.m_Z, pAnim->m_GroundV.m_X, pAnim->m_GroundV.m_Z, 10); }
                }
            } }
            else if (pAnim && (pAnim->m_bFullBodyIK || pAnim->m_bCollide) && R.m_bSupported) St.m_E = xanimation::rigid{ T.m_Position, T.m_Rotation };     // (locomotion gate 3: the capsule leads too - Collide moves the root by the clip's root motion, no IK)     // (R211: the hips are held to the animation - it walks on by its root motion and the bodies follow it there)
            else if (pAnim && pAnim->m_bCollide && !R.m_bSupported && pAnim->m_bPlaying && pAnim->m_bRootMotion)
            {   // GHOST FRAME (2026-12-03 night; PuppetMaster's target character): with the hips NOT held the body moves the entity, so the animation needs
                // a frame of its own to walk on - St.m_E carried by the clip's root motion and stood on the ground under it, the bodies pinned to the pose
                // played there. Without it the unheld character walked on the spot (0.0 m in 6 s). XLION_RAGDOLL_GHOST=0: off
                static const bool s_Ghost = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_GHOST"); return !(e && *e == '0'); }();
                const std::uint64_t Pk = pAnim->m_Package.empty() ? 0 : pAnim->m_Package.m_Instance.m_Value;
                auto* pPk = Pk ? static_cast<xanim_package::anim_package*>(xlioncore::resources::GetResource(anim_package_type_guid_v.m_Value, Pk)) : nullptr;
                if (s_Ghost && pPk && pAnim->m_Clip >= 0 && pAnim->m_Clip < int(pPk->getClips().size()))
                {
                    if (St.m_GhostT >= 0)
                    {
                        auto D = xanimation::RootMotionDelta(*pPk, pAnim->m_Clip, St.m_GhostT, pAnim->m_Time); D.m_Y = 0;
                        if (D.Length() < 0.5f) St.m_E.m_P = St.m_E.m_P + St.m_E.m_Q * (D * St.m_Scale);     // (a loop's wrap: that frame's step skipped)
                        // (its floor: the MEDIAN of 5 rays across +-20 cm along the facing - a 3-8 cm rubble block narrower than that is not a floor to stand the
                        // whole frame on (the single ray snapped it onto every block: rubble pops 11.8 -> 16.9 per step vs held hips), a slope or a real step is)
                        auto Fw = St.m_E.m_Q * xmath::fvec3(0, 0, 1); Fw.m_Y = 0; Fw = Fw.NormalizeSafeCopy();
                        std::array<float, 5> Gy; int nG = 0;
                        for (int q = -2; q <= 2; ++q) { const auto H = xlioncore::physics::CastGroundClosest(getGameMgr(), St.m_E.m_P + Fw * (0.1f * float(q)) + xmath::fvec3(0, 0.35f, 0), xmath::fvec3(0, -0.75f, 0)); if (H.m_bHit) Gy[std::size_t(nG++)] = H.m_Point.m_Y; }
                        if (nG > 0) { std::sort(Gy.begin(), Gy.begin() + nG); St.m_E.m_P.m_Y = Gy[std::size_t(nG / 2)]; }
                    }
                    St.m_GhostT = pAnim->m_Time;
                }
            }
            struct pelvis_scope { float& r; ~pelvis_scope() { r = 0; } } PelvisScope{ m_PelvisOff };
            // (item 215: the stair pops - the capsule that carries her steps a riser in one tick, and this block was skipped for every carried
            //  character (!pParent), so the whole pose jumped with it. XLION_ANIM_PELVIS_CARRIED=1: the pelvis spring runs for a carried one too)
            static const bool s_PelCar = [] { const char* e = xlionrender::Env("XLION_ANIM_PELVIS_CARRIED"); return e && *e == '1'; }();
            if (pAnim && pAnim->m_bCollide && !pAnim->m_bFullBodyIK && (!pParent || (s_PelCar && pAnim->m_bCarried)))
            {   // PELVIS (2026-12-03 night; Unreal FootPlacement's pelvis offset and CharacterMovement's mesh smoothing): a capsule step up or down moves
                // the floor at once - the whole pose stays where it was (offset by the jump) and eases back; and while a down foot's ground is lower
                // than the capsule's floor (one foot still on the floor below a step), the pelvis goes down so that leg reaches it. A critically damped
                // spring, Unreal's LinearStiffness 350 (XLION_ANIM_PELVIS=stiffness, 0: off), the offset within +-0.5 m
                static const float s_K = [] { const char* e = xlionrender::Env("XLION_ANIM_PELVIS"); return e && *e ? float(std::atof(e)) : 350.0f; }();
                const float Dt = std::min(pGame->m_Time.m_DeltaTime, 0.05f);
                if (s_K > 0)
                {
                    if (St.m_bFloorPrev) St.m_PelvisOff -= St.m_E.m_P.m_Y - St.m_FloorPrev;
                    St.m_FloorPrev = St.m_E.m_P.m_Y; St.m_bFloorPrev = true;
                    // (CROUCH, INTERIM - record item 140, the Manager 07:56Z: no clip walks low enough for the 1.20 m tunnel (item 139), so while the
                    //  carrier is crouched the pelvis also goes down by XLION_ANIM_CROUCH_PELVIS m (0: off) on top of the crouch clip. To be replaced
                    //  by a real deeper crouch-walk clip - open item for Tomas)
                    static const float s_CrouchDrop = [] { const char* e = xlionrender::Env("XLION_ANIM_CROUCH_PELVIS"); return e && *e ? float(std::atof(e)) : 0.0f; }();
                    const float Want = std::clamp(std::min(St.m_PelvisWant, pAnim->m_bCarriedCrouched && s_CrouchDrop > 0 ? -s_CrouchDrop : 0.0f), -0.35f, 0.0f);
                    {   // (SHOCK DIP, item 201, Tomas 02:13 UTC+8 'I would expect the character to take in the shock by moving down a bit'): the ground's
                        //  horizontal jolt (CharacterController.GroundAccel) kicks the pelvis spring downward by XLION_ANIM_SHOCK_DIP x the ground's speed
                        //  change - the knees give and come back. 0: off
                        static const float s_Dip = [] { const char* e = xlionrender::Env("XLION_ANIM_SHOCK_DIP"); return e && *e ? float(std::atof(e)) : 0.5f; }();
                        if (s_Dip > 0 && pAnim->m_bCarried) St.m_PelvisVel -= s_Dip * std::hypot(pAnim->m_GroundAccel.m_X, pAnim->m_GroundAccel.m_Z) * Dt; }
                    St.m_PelvisVel += (s_K * (Want - St.m_PelvisOff) - 2 * std::sqrt(s_K) * St.m_PelvisVel) * Dt; St.m_PelvisOff += St.m_PelvisVel * Dt;
                    St.m_PelvisOff = std::clamp(St.m_PelvisOff, -0.5f, 0.5f);
                    m_PelvisOff = St.m_PelvisOff;
                    { static const bool s_FT = [] { const char* e = xlionrender::Env("XLION_STEP_LIST_TRACE"); return e && *e == '1'; }();     // (item 215: the shared per-frame state next to each [StepList])
                      if (s_FT) std::printf("[Floor] %.4f %.4f %.4f %.4f" "\n", St.m_E.m_P.m_Y, St.m_PelvisOff, St.m_PelvisWant, St.m_E.m_P.m_Y + St.m_PelvisOff); if (s_FT) std::fflush(stdout); }
                }
            }
            {   // STAGGER (Manager 2026-12-04 07:27Z, record item 137): the thrown props' impulse her bodies took, its horizontal part x XLION_RAGDOLL_HIT_STAGGER
                // (her share: ragdoll mass / (ragdoll + capsule), ~0.4), goes to the capsule she rides (CharacterController.Impulse; its feet then stop
                // driving for HitStagger s) - so the capsule and the held hips give together. 0: off
                static const float s_Stagger = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_HIT_STAGGER"); return e && *e ? float(std::atof(e)) : 0.0f; }();
                xmath::fvec3 Ih;
                if (R.m_pRuntime && xlioncore::physics::RagdollTakeHitImpulse(*R.m_pRuntime, Ih) && s_Stagger > 0 && pParent && hasComponents<xlioncore::physics::character_controller>(pParent->m_Value))
                {   Ih.m_Y = 0; Ih = Ih * s_Stagger;
                    (void)findEntity(pParent->m_Value, [&](xlioncore::physics::character_controller& C) noexcept { C.m_Impulse = C.m_Impulse + Ih; });
                    std::printf("[Stagger] %.2f N s to the capsule (%.2f %.2f)%c", Ih.Length(), Ih.m_X, Ih.m_Z, 10); std::fflush(stdout); }
            }
            if (bHit)       // (the impulse: LIONCore applies it right before the next step, once per event id - its ledger)
            {
                xlioncore::physics::HitRagdoll(GameMgr, *R.m_pRuntime, R.m_HitEventId, R.m_HitPoint, R.m_HitImpulse);
                if (std::find(St.m_Hits.begin(), St.m_Hits.end(), R.m_HitEventId) == St.m_Hits.end())
                {
                    St.m_Hits.push_back(R.m_HitEventId); St.m_HitAt = St.m_Age; St.m_Settled = 0; St.m_MinE = 1e9f; St.m_MinAt = St.m_Age;
                    // D2: the body protects itself from where the push came (0.5 m back along it from the point) and turns its head away
                    const float Il = R.m_HitImpulse.Length();
                    if (R.m_bReflexes && Il > 1e-4f) { St.m_ReflexAt = St.m_Age; St.m_Threat = R.m_HitPoint - R.m_HitImpulse * (0.5f / Il); }
                }   // (a repeat does not restart the settling)
                R.m_LastHitId = R.m_HitEventId;
            }
            // D4 (superset: delirium's catch fall): the limbs' reflex set decides from how fast the hips go down and whether the body is held up;
            // a catch reaches both hands for where the fall will land (the hips' ballistic arc to the ground) and turns the head away from it
            if (R.m_Tracking > 0)       // (perceived even with Reflexes off: the [Fall] measure compares)
            {
                const auto Hips = xlioncore::physics::RagdollRootBody(*R.m_pRuntime, 1.0f).m_P;
                const float Dt = std::max(pGame->m_Time.m_DeltaTime, 1e-4f);
                const auto Vel = St.m_bPrevHips ? (Hips - St.m_PrevHips) * (1.0f / Dt) : xmath::fvec3(0, 0, 0);
                St.m_PrevHips = Hips; St.m_bPrevHips = true;
                if (St.m_HipsUp < 0) St.m_HipsUp = std::max(Hips.m_Y - St.m_E.m_P.m_Y, 1e-3f);
                xanimation::nervous::percepts Pc; Pc.m_Support = R.m_bSupported ? 1.0f : 0.0f; Pc.m_Fall = std::max(0.0f, -Vel.m_Y);
                Pc.m_Drop = std::clamp(1.0f - (Hips.m_Y - St.m_E.m_P.m_Y) / St.m_HipsUp, 0.0f, 1.0f);
                const bool bGaveUp = xlioncore::physics::RagdollBalanceGaveUp(*R.m_pRuntime);      // (its balance gave the fall up: catch it now - Tomas 2026-11-19)
                if (bGaveUp && !St.m_bGaveUpLogged) { Pc.m_Fall = std::max(Pc.m_Fall, 1.2f); Pc.m_Drop = std::max(Pc.m_Drop, 0.2f); }      // (once: the catch starts; the real fall then holds it, and her stillness later lets her get up)
                if (bGaveUp && !St.m_bGaveUpLogged) { St.m_bGaveUpLogged = true; std::printf("[Balance] entity 0x%llX gave the fall up (her centre dropped 15 %%): the fall reflexes take over%c", (unsigned long long)Ent.m_Value, 10); std::fflush(stdout); }
                static const auto s_Limbs = xanimation::nervous::LimbReflexes();
                const auto D = xanimation::nervous::Choose(s_Limbs, Nv.m_Drives, Pc, Nv.m_RunningLimbs, ++Nv.m_Tick);
                if (D.m_bNew)
                {
                    std::printf("[Nervous] entity 0x%llX limbs: falling %.2f m/s, hips %.0f %% down, %s -> %s (scores:", (unsigned long long)Ent.m_Value, Pc.m_Fall, 100 * Pc.m_Drop, R.m_bSupported ? "held up" : "unsupported", xanimation::nervous::reflex_names_v[int(D.m_Chosen)]);
                    for (const auto& [Rf, Sc] : D.m_Scores) std::printf(" %s %.2f", xanimation::nervous::reflex_names_v[int(Rf)], Sc);
                    std::printf(")%c", 10); std::fflush(stdout);
                    if (D.m_Chosen == xanimation::nervous::reflex::CATCH_FALL && St.m_FallAt < 0) St.m_FallAt = St.m_Age;
                }
                Nv.m_RunningLimbs = D.m_Chosen;
                R.m_pNvLimbs = xanimation::nervous::reflex_names_v[int(D.m_Chosen)]; R.m_NvFall = Pc.m_Fall; R.m_NvDrop = Pc.m_Drop;
                const bool bCatch = D.m_Chosen == xanimation::nervous::reflex::CATCH_FALL;
                // ponytail: the ground is the plane the character stood on at the switch; a ray down (CastRayClosest, filtered off its own bodies) for ledges and slopes
                if (bCatch) St.m_Landing = xanimation::PredictLanding(Hips, Vel, St.m_E.m_P.m_Y);
                St.m_FallWPrev = St.m_FallW;
                St.m_FallW = bCatch && R.m_bReflexes ? std::min(1.0f, St.m_FallW + Dt / 0.12f) : std::max(0.0f, St.m_FallW - Dt / 0.5f);     // (fast in, slower out)
            }
            // R1 supported tracking: the joints pull toward the animation as it plays on, where the character was at the switch
            if (R.m_Tracking > 0)
            {
                std::vector<xanimation::rigid> W0, W1;
                reflex_now Rx;
                if (St.m_ReflexAt >= 0)
                {
                    const xanimation::reflex_pose_params Rp;
                    Rx.m_Threat = St.m_Threat; Rx.m_Weight = xanimation::ReflexEnvelope(Rp, St.m_Age - St.m_ReflexAt);
                    Rx.m_WeightPrev = xanimation::ReflexEnvelope(Rp, St.m_Age - St.m_ReflexAt - pGame->m_Time.m_FixedDeltaTime);
                    if (Rx.m_Weight > 0) m_pReflex = &Rx;
                    if (St.m_Age - St.m_ReflexAt > Rp.m_In + Rp.m_Hold + Rp.m_Out) St.m_ReflexAt = -1;
                }
                if (St.m_FallW > 0 && St.m_FallW >= Rx.m_Weight)      // D4: the catch outweighs the hit's protect: the hands go to the landing instead
                {
                    Rx.m_Threat = St.m_Landing; Rx.m_Weight = St.m_FallW; Rx.m_WeightPrev = St.m_FallWPrev;
                    Rx.m_Params.m_Reach = 1.0f; Rx.m_Params.m_Flinch = 0.6f;
                    m_pReflex = &Rx;
                }
                const bool bReflexOn = m_pReflex != nullptr;
                m_pFrameLoop = pAnim && pAnim->m_bFullBodyIK ? &St.m_Fl : nullptr; m_FlDt = pGame->m_Time.m_DeltaTime;
                m_pPlanner = m_pFrameLoop ? &St.m_Steps : nullptr;
                if (m_pFrameLoop || (pAnim && pAnim->m_bCollide)) FootShapes(St, Ent.m_Value);
                m_FlFeet = St.m_FlFeet;
                m_FlSoles = St.m_FlSoles.size() == St.m_FlFeet.size() ? std::span<const std::array<xmath::fvec3, 8>>(St.m_FlSoles) : std::span<const std::array<xmath::fvec3, 8>>();
                m_FlBalls = std::span<const std::vector<std::pair<xmath::fvec3, float>>>(St.m_FlBalls);
                m_FlToes = std::span<const std::vector<std::pair<xmath::fvec3, float>>>(St.m_FlToes);
                static const int s_StepTime0 = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_STEP_TIME"); return e && *e ? std::atoi(e) : 3; }();     // (default 3 since 2026-12-02: halved the step shake)
                float Ahead = 0, RootLead = 0; auto Eahead = St.m_E; xmath::fvec3 CapV(0, 0, 0);
                if (s_StepTime0 == 3 && pAnim && pAnim->m_bPlaying)
                {   // (3: the next physics step's pose SAMPLED, not extrapolated - physics steps before this system, so the targets set now are read by the
                    // step that ends (fixed dt - accumulator) from now; the clip is sampled there and the capsule carried on at its frame velocity)
                    Ahead = std::max(0.0f, pGame->m_Time.m_FixedDeltaTime - pGame->m_Time.m_FixedAccumulator);
                    const float Dt = pGame->m_Time.m_DeltaTime;
                    if (St.m_bEPrev && Dt > 1e-5f) CapV = (St.m_E.m_P - St.m_EPrev) * (1.0f / Dt);
                    // (STEP CLOCK, item 170: the trace showed the step poses' root placed by this frame difference jumping -6.2..+2.5 m/s from one tick to
                    //  the next - the editor draws ~4 frames per physics tick and differentiates interpolated positions. XLION_RAGDOLL_STEP_CLOCK=1: a
                    //  carried character's root moves on at the carrier's own physics velocity instead)
                    { static const bool s_Clock = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_STEP_CLOCK"); return e && *e == '1'; }();
                      if (s_Clock && pAnim->m_bCarried) CapV = pAnim->m_CarrierVelocity;
                      // (item 170, the trace: the carried root St.m_E is the capsule at the LAST tick - constant across the ~4 frames of a tick - but it was
                      //  moved on by Ahead (time from NOW), so the next tick's root target slid back a tick's travel over those frames and physics read
                      //  whichever was sent last: a lag of 0..1 tick, random per tick. On the physics clock the root moves on from the last tick)
                      if (s_Clock) RootLead = pGame->m_Time.m_FixedAccumulator; }
                    if (pAnim->m_bRootMotion)
                    {   // (the capsule's coming motion from the CLIP's root motion: the frame difference was 0 on the first frame, so the steps of a slow
                        // second frame were aimed at a capsule standing still - the hips then caught up 12 cm in one step and the head swung 15 deg)
                        const std::uint64_t Pk = pAnim->m_Package.empty() ? 0 : pAnim->m_Package.m_Instance.m_Value;
                        auto* pPkg = Pk ? static_cast<xanim_package::anim_package*>(xlioncore::resources::GetResource(anim_package_type_guid_v.m_Value, Pk)) : nullptr;
                        const float h = pGame->m_Time.m_FixedDeltaTime;
                        if (pPkg && pAnim->m_Clip >= 0 && pAnim->m_Clip < int(pPkg->getClips().size()) && h > 0)
                        {
                            auto D = xanimation::RootMotionDelta(*pPkg, pAnim->m_Clip, pAnim->m_Time, pAnim->m_Time + h * pAnim->m_Speed); D.m_Y = 0;
                            if (D.Length() < 0.5f) CapV = St.m_E.m_Q * (D * (St.m_Scale / h));
                        }
                    }
                    { static const bool s_RootCar = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_ROOT_FROM_CARRIER"); return e && *e == '1'; }();     // (item 171: the root's coming travel from the capsule's own velocity, not the clip's root motion - the capsule does not follow the clip exactly (drive, collisions): the next list's root disagreed 2 mm a tick, up to 17 cm)
                      if (s_RootCar && pAnim->m_bCarried) CapV = pAnim->m_CarrierVelocity; }
                    Eahead.m_P = St.m_E.m_P + CapV * (Ahead + RootLead);
                    St.m_EPrev = St.m_E.m_P; St.m_bEPrev = true;
                }
                m_TimeShift += Ahead * (pAnim ? pAnim->m_Speed : 1.0f);
                m_bPelvisMeasure = true; m_PelvisNeed = 0;
                const bool bGot = AnimatedWorlds(Skin, pAnim, Eahead, St.m_Scale, pGame->m_Time.m_FixedDeltaTime, W0, W1);
                if (m_bPelvisMeasure) St.m_PelvisWant = m_PelvisNeed; m_bPelvisMeasure = false;
                m_TimeShift -= Ahead * (pAnim ? pAnim->m_Speed : 1.0f);
                static const int s_StepTime = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_STEP_TIME"); return e && *e ? std::atoi(e) : 3; }();     // (1: back to this frame's step; 2: ahead to the next step - if the physics step runs before this system)
                if (bGot && s_StepTime && s_StepTime != 3)
                {   // R218 (2026-12-02): the drives' targets at the TIME OF THE PHYSICS STEP, not of the frame. Frames (~250/s) and steps (60/s) do not line
                    // up, so the frame that sets a step's targets lands anywhere up to one frame after the step's time: the targets zig-zagged step to step
                    // (the hips' target flipped direction on 191 of 421 steps) and the bodies shook with them. Each bone is rewound along its own frame motion
                    // (capsule travel included) by the time the accumulator says the step is behind this frame. XLION_RAGDOLL_STEP_TIME=0: the old way.
                    const float Dt = pGame->m_Time.m_DeltaTime, Acc = pGame->m_Time.m_FixedAccumulator;
                    if (St.m_W1Frame.size() == W1.size() && Dt > 1e-5f)
                    {
                        const float a = s_StepTime == 2 ? std::clamp(1.0f + (pGame->m_Time.m_FixedDeltaTime - Acc) / Dt, 1.0f, 6.0f) : std::clamp(1.0f - Acc / Dt, 0.0f, 1.0f);
                        auto Now = W1; St.m_W1Frame.swap(Now);       // (m_W1Frame keeps the frame's own pose for the next frame; Now = last frame's)
                        for (std::size_t b = 0; b < W1.size(); ++b)
                        {
                            const auto P0 = W1[b].m_P; const auto Q0 = W1[b].m_Q;
                            W1[b].m_P = Now[b].m_P + (W1[b].m_P - Now[b].m_P) * a; W1[b].m_Q = xmath::fquat::SlerpUnclamped(Now[b].m_Q, W1[b].m_Q, a);
                            if (b < W0.size()) { W0[b].m_P = W0[b].m_P + (W1[b].m_P - P0); W0[b].m_Q = ((W1[b].m_Q * Q0.InverseCopy()) * W0[b].m_Q).NormalizeCopy(); }     // (the pose one step back moves with it: the drives' target velocity stays consistent)
                        }
                    }
                    else St.m_W1Frame = W1;
                }
                m_pReflex = nullptr; m_pFrameLoop = nullptr; m_pPlanner = nullptr;
                // D2's measure: how close the ragdoll's hands came to the threat during the reflex, against where they were when it started
                if (St.m_pGraph && (bReflexOn || St.m_HandStart >= 0))
                {
                    float D = 1e9f;
                    for (std::size_t i = 0; i < St.m_pGraph->m_Bodies.size(); ++i)
                    {
                        const int b = St.m_pGraph->m_Bodies[i].m_Bone; bool bHand = false;
                        for (const auto& [K, Rg] : m_ReflexRigs) for (int a = 0; a < Rg.m_Rig.m_nArms; ++a) bHand = bHand || Rg.m_Rig.m_Arms[std::size_t(a)].m_Hand == b;
                        xanimation::rigid F;
                        if (bHand && xlioncore::physics::RagdollBodyFrame(*R.m_pRuntime, int(i), F)) D = std::min(D, (F.m_P - St.m_Threat).Length());
                    }
                    if (D < 1e8f)
                    {
                        if (St.m_HandStart < 0) { St.m_HandStart = D; St.m_HandMin = D; }
                        St.m_HandMin = std::min(St.m_HandMin, D);
                        if (!bReflexOn)
                        {
                            std::printf("[Reflex] entity 0x%llX: protect + flinch done; the nearer hand came from %.0f to %.0f cm of the threat%c", (unsigned long long)Ent.m_Value, 100 * St.m_HandStart, 100 * St.m_HandMin, 10);
                            std::fflush(stdout); St.m_HandStart = -1;
                        }
                    }
                }
                // D4's measure over the fall: when a hand first came within 12 cm of the ground (the stand plane), the head's lowest height and its
                // fastest speed down; logged 2.5 s after it first chose to catch. A good catch: a hand down first, the head kept up and slow
                if (St.m_FallAt >= 0 && !St.m_bFallLogged && St.m_pGraph)
                {
                    const float G = St.m_E.m_P.m_Y, Dt = std::max(pGame->m_Time.m_DeltaTime, 1e-4f);
                    auto Sk = m_Skeletons.end();
                    for (auto It = m_Skeletons.begin(); It != m_Skeletons.end(); ++It) if (It->second.m_LookAt.valid() && It->second.m_Parent.size() == W1.size()) Sk = It;
                    for (std::size_t i = 0; i < St.m_pGraph->m_Bodies.size(); ++i)
                    {
                        const int b = St.m_pGraph->m_Bodies[i].m_Bone; bool bHand = false;
                        for (const auto& [K, Rg] : m_ReflexRigs) for (int a = 0; a < Rg.m_Rig.m_nArms; ++a) bHand = bHand || Rg.m_Rig.m_Arms[std::size_t(a)].m_Hand == b;
                        const bool bHead = Sk != m_Skeletons.end() && Sk->second.m_LookAt.m_Head == b;
                        xanimation::rigid F;
                        if (!(bHand || bHead) || !xlioncore::physics::RagdollBodyFrame(*R.m_pRuntime, int(i), F)) continue;
                        if (bHand && St.m_HandDownAt < 0 && F.m_P.m_Y - G < 0.12f) St.m_HandDownAt = St.m_Age;
                        if (bHand) St.m_HandLow = std::min(St.m_HandLow, F.m_P.m_Y - G);
                        if (bHead)
                        {
                            if (St.m_HeadLow < 1e8f) St.m_HeadFall = std::max(St.m_HeadFall, (St.m_PrevHead.m_Y - F.m_P.m_Y) / Dt);
                            St.m_HeadLow = std::min(St.m_HeadLow, F.m_P.m_Y - G); St.m_PrevHead = F.m_P;
                        }
                    }
                    if (St.m_Age - St.m_FallAt > 2.5f)       // (the whole fall, also for a body that catches more than once)
                    {
                        std::printf("[Fall] entity 0x%llX: catch %s; a hand reached the ground %s%.2f s after the fall started; the hands' lowest %.0f cm; the head's lowest %.0f cm, fastest down %.2f m/s%c", (unsigned long long)Ent.m_Value
                            , R.m_bReflexes ? "on" : "off", St.m_HandDownAt < 0 ? "never " : "", St.m_HandDownAt < 0 ? 0.0f : St.m_HandDownAt - St.m_FallAt, 100 * St.m_HandLow, 100 * St.m_HeadLow, St.m_HeadFall, 10);
                        std::fflush(stdout); St.m_bFallLogged = true;
                    }
                }
                if (bGot)
                {
                    xlioncore::physics::ragdoll_tracking P; P.m_Gain = R.m_Tracking;
                    { static const float s_Damp = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_DAMPING"); return e && *e ? float(std::atof(e)) : 0.0f; }(); if (s_Damp > 0) P.m_Damping = s_Damp; }     // (Tomas 2026-12-02 12:03Z "we don't want it to have bounce at all": the tracking springs' damping ratio; > 1 overdamped)
                    // (2026-12-03: these four sat at the end of the comment above since 67e9de9 - the component's FeedForward, Supported, Balance and RootAssist were ignored, FF stayed 0.3)
                    P.m_bSupported = R.m_bSupported; P.m_FeedForward = R.m_FeedForward; P.m_GravityFF = R.m_bSupported ? 0.0f : R.m_Balance; P.m_RootAssist = R.m_RootAssist;
                    if (R.m_bSupported) St.m_Supported += pGame->m_Time.m_DeltaTime;
                    static const float s_MuscleCap = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_MUSCLE_CAP"); return e && *e ? float(std::atof(e)) : 0.0f; }();
                    if (pAnim && (pAnim->m_bFullBodyIK || pAnim->m_bCollide)) P.m_MuscleCap = s_MuscleCap;
                    static const float s_SpringCap = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_SPRING_CAP"); return e && *e ? float(std::atof(e)) : 0.0f; }();
                    if (pAnim && (pAnim->m_bFullBodyIK || pAnim->m_bCollide)) P.m_SpringCap = s_SpringCap;      // (R211: capped springs - nothing through geometry)
                    // R211: a supported body following the IK does not collide with itself - its shapes are fatter than the mesh, and the clip's own
                    // poses put them through each other (a hand past the thigh, a foot past the other leg): free-air walk 7.6 deg off with it, 2.8 without
                    if (pAnim && (pAnim->m_bFullBodyIK || pAnim->m_bCollide)) P.m_bNoSelf = true;     // (also with the hips unheld, 2026-12-03 night: PuppetMaster's internal collisions are off by default - pinned hips + self contacts made the hands pop on the thighs, 64 of the flat walk's jolts)
                    static const std::array<float, 3> s_PelvisPull = [] { std::array<float, 3> v{ 0, 0, 0 }; if (const char* e = xlionrender::Env("XLION_RAGDOLL_PELVIS_PULL"); e && *e) std::sscanf(e, "%f,%f,%f", &v[0], &v[1], &v[2]); return v; }();
                    if (s_PelvisPull[0] > 0 && pAnim && (pAnim->m_bFullBodyIK || pAnim->m_bCollide) && R.m_bSupported) { P.m_bSupported = false; P.m_GravityFF = 0; }     // (option A, 2026-12-02: the capsule path too - the hips pulled, capped, not held)
                    if (pAnim && pAnim->m_bFullBodyIK && R.m_bSupported && (St.m_bFellLimp || pAnim->m_FallSpeed > 2.5f))
                    {   // R211 (Tomas 2026-12-02: they must fall): falling faster than 2.5 m/s (about 30 cm dropped) the body is let go - no support, the
                        // muscles at 3% (a limp fall, its joints keep a little shape); it stays limp after the fall (getting up: next)
                        if (!St.m_bFellLimp) { St.m_bFellLimp = true; std::printf("[RagdollIK] entity 0x%llX: falling - the body is let go%c", (unsigned long long)Ent.m_Value, 10); std::fflush(stdout); }
                        P.m_bSupported = false; P.m_GravityFF = 0; P.m_Gain *= 0.03f; P.m_FeedForward = 0;
                    }     // (R211 slice 2: the pelvis is PULLED to the animation, capped, not held - a wall or a step can push it back)      // (R211 experiment: the joints as capped muscles)
                    static const float s_LegTone = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_LEG_TONE"); return e && *e ? float(std::atof(e)) : 1.0f; }();
                    if (s_LegTone != 1.0f && pAnim && pAnim->m_bFullBodyIK && St.m_pGraph && St.m_pSD && St.m_pSD->m_Warp.valid())
                    {   // (R211 experiment, Tomas 15:30Z "the springs to work harder": the legs' joints this many times stiffer, the rest as Tracking says)
                        if (St.m_LegTone.size() != St.m_pGraph->m_Joints.size())
                        {
                            St.m_LegTone.assign(St.m_pGraph->m_Joints.size(), 1.0f);
                            for (std::size_t j = 0; j < St.m_LegTone.size(); ++j)
                                for (const auto& Lg : St.m_pSD->m_Warp.m_Legs) { const int b = St.m_pGraph->m_Joints[j].m_Bone; if (b == Lg.m_Thigh || b == Lg.m_Calf || b == Lg.m_Foot) St.m_LegTone[j] = s_LegTone; }
                        }
                        P.m_JointTone = St.m_LegTone;
                    }
                    if (!R.m_Controller.empty() && !R.m_bSupported && !St.m_bPoseRefused)
                    {   // the learned controller (slice 1, R132): the Animation's pose as its goal every 0.3 s; TrackRagdoll then leaves the drives to it
                        std::string Why; bool bOk = false;
                        if (auto* pC = static_cast<const xlocomotion::controller*>(xlioncore::resources::GetResource(xrsc::locomotion_controller_type_guid_v.m_Value, R.m_Controller.m_Instance.m_Value)))
                        {
                            const auto Key = std::format("controller {:X}", R.m_Controller.m_Instance.m_Value);
                            const xlioncore::physics::pose_reader Read = [pC](const char* pName, std::string& Out) { return pC->Read(pName, Out); };
                            if (pC->Kind() == xlocomotion::controller::kind::CLIP_TRACKER)
                            {   // the clip tracker follows a LEAD (PHC / ProtoMotions' online tracking): the Animation as it plays now - motion matching,
                                // Move, root motion: the entity's frame NOW, not the switch frame - recorded each frame; the body follows it lead_lag_v
                                // late, so its window (0.5 s ahead) is frames that already happened. The reference's soles are lifted onto the ground by
                                // the bundle's training floor (the clip's soles sit there below its origin, as the bench puts the floor under them).
                                if (!St.m_bClipFallen && !St.m_Lead.empty() && xlioncore::physics::RagdollRootBody(*R.m_pRuntime, 1.0f).m_P.m_Y - WorldFrame(T, pParent, St.m_Scale).m_P.m_Y < 0.45f)
                                {   // a fall (the trainer's rule: hips below 0.45 m): the tracker lets go - she settles, the get-up (Ragdoll Hit/GetUp*) takes over, and
                                    // the lead starts again from where she stands when the ragdoll is activated next
                                    {   // (when, and where the lead was: Play time, time since the activation, the lead's clip/time, the hips' horizontal offset from the lead's)
                                        const auto Hp = xlioncore::physics::RagdollRootBody(*R.m_pRuntime, 1.0f).m_P; float Off = -1;
                                        if (!St.m_LeadNow.empty() && St.m_pGraph && std::size_t(St.m_pGraph->m_Bodies[0].m_Bone) < St.m_LeadNow.size()) { const auto& L = St.m_LeadNow[std::size_t(St.m_pGraph->m_Bodies[0].m_Bone)].m_P; Off = std::hypot(Hp.m_X - L.m_X, Hp.m_Z - L.m_Z); }
                                        std::printf("[ClipTrack] entity 0x%llX fell: tracker off, get-up; fall %d at play %.2f s, %.2f s after activation, lead clip %d time %.2f, hips-lead offset %.2f m\n", (unsigned long long)Ent.m_Value
                                            , St.m_nFalls + 1, pGame->m_Time.m_Time, St.m_Age, pAnim ? pAnim->m_Clip : -1, pAnim ? pAnim->m_Time : 0.0f, Off); std::fflush(stdout);
                                    }
                                    St.m_bClipFallen = true; ++St.m_nFalls; xlioncore::physics::RagdollPoseGoalOff(*R.m_pRuntime); St.m_Lead.clear(); St.m_LeadNow.clear();
                                }
                                if (St.m_bClipFallen) bOk = true; else {
                                static const float lead_lag_v = [] { const char* e = xlionrender::Env("XLION_LEAD_LAG"); return e && *e ? float(std::atof(e)) : 0.6f; }(); const float lead_keep_v = lead_lag_v + 0.6f;     // (XLION_LEAD_LAG: the A/B of the lag margin - the window reaches 0.5 s ahead)
                                float BundleFloor = 0; { std::string J; if (pC->Read("policy.json", J)) if (const auto p = J.find("\"floor\":"); p != std::string::npos) BundleFloor = float(std::atof(J.c_str() + p + 8)); }
                                float Sc = 1; auto En = WorldFrame(T, pParent, Sc); En.m_P.m_Y -= BundleFloor * Sc;
                                std::vector<xanimation::rigid> A0, Now; St.m_LeadT += pGame->m_Time.m_DeltaTime;
                                bool bLeadNow = false;
                                if (animation_system::LeadDrawn())     // (XLION_LEAD_DRAWN: the drawn pose - model space - in the lowered entity frame)
                                    if (auto* pAS = findSystem<animation_system>())
                                        if (const auto It = pAS->m_LeadDrawn.find(Ent.m_Value); It != pAS->m_LeadDrawn.end() && It->second.first == pAS->m_Poser.m_Update && !It->second.second.empty())
                                        {
                                            Now.resize(It->second.second.size());
                                            for (std::size_t b = 0; b < Now.size(); ++b) { const auto& M = It->second.second[b]; Now[b] = xanimation::rigid{ En.m_P + En.m_Q * (M.ExtractPosition() * Sc), (En.m_Q * M.ExtractRotation().NormalizeSafeCopy()).NormalizeCopy() }; }
                                            bLeadNow = true; ++St.m_nLeadDrawn;
                                        }
                                if (!bLeadNow) bLeadNow = AnimatedWorlds(Skin, pAnim, En, Sc, pGame->m_Time.m_FixedDeltaTime, A0, Now);
                                if (bLeadNow) { St.m_Lead.push_back({ St.m_LeadT, std::move(Now) }); St.m_LeadMeta.push_back({ St.m_LeadT, pAnim ? pAnim->m_Clip : -1, pAnim ? pAnim->m_Time : 0.0f, pAnim ? pAnim->m_MatchJumps : 0u, pAnim ? pAnim->m_WarpStride : 1.0f, pAnim ? pAnim->m_WarpAngle : 0.0f, pGame->m_Time.m_DeltaTime }); }
                                while (St.m_Lead.size() > 2 && St.m_Lead[1].first < St.m_LeadT - lead_keep_v) St.m_Lead.pop_front();
                                while (St.m_LeadMeta.size() > 2 && St.m_LeadMeta[1].m_T < St.m_LeadT - lead_keep_v) St.m_LeadMeta.pop_front();
                                if (St.m_Lead.empty()) bOk = true;     // (no lead yet: she tracks as before)
                                else
                                {   // the reference at (now - lag + s), interpolated between the recorded frames (a slow frame records few)
                                    auto Lead = std::make_shared<std::deque<std::pair<float, std::vector<xanimation::rigid>>>>(St.m_Lead); const float Base = std::max(St.m_LeadT - lead_lag_v, St.m_Lead.front().first); St.m_LeadBase = Base; if (St.m_Lead.size() >= 2 && Base > St.m_Lead.front().first && Base + 0.5f > St.m_Lead.back().first + 1e-4f) ++St.m_nLeadClamp;     // (the window past the last recorded frame: its future clamped to that frame) (until the lead is lead_lag_v long she holds its first frame: no other tracking in between)
                                    const auto RefAt = [Lead, Base](float s, std::vector<xanimation::rigid>& Out)
                                    {
                                        if (Lead->size() < 2) { Out = Lead->front().second; return true; } const float t = Base + s; std::size_t i = 1; while (i + 1 < Lead->size() && (*Lead)[i].first < t) ++i;
                                        const auto& [ta, A] = (*Lead)[i - 1]; const auto& [tb, B] = (*Lead)[i];
                                        const float w = tb > ta ? std::clamp((t - ta) / (tb - ta), 0.0f, 1.0f) : 1.0f; Out.resize(A.size());
                                        for (std::size_t k = 0; k < A.size() && k < B.size(); ++k)
                                        {
                                            Out[k].m_P = A[k].m_P + (B[k].m_P - A[k].m_P) * w;
                                            auto qb = B[k].m_Q; if (A[k].m_Q.m_X * qb.m_X + A[k].m_Q.m_Y * qb.m_Y + A[k].m_Q.m_Z * qb.m_Z + A[k].m_Q.m_W * qb.m_W < 0) { qb.m_X = -qb.m_X; qb.m_Y = -qb.m_Y; qb.m_Z = -qb.m_Z; qb.m_W = -qb.m_W; }
                                            xmath::fquat q; q.m_X = A[k].m_Q.m_X + (qb.m_X - A[k].m_Q.m_X) * w; q.m_Y = A[k].m_Q.m_Y + (qb.m_Y - A[k].m_Q.m_Y) * w; q.m_Z = A[k].m_Q.m_Z + (qb.m_Z - A[k].m_Q.m_Z) * w; q.m_W = A[k].m_Q.m_W + (qb.m_W - A[k].m_Q.m_W) * w;
                                            Out[k].m_Q = q.NormalizeCopy();
                                        }
                                        return true;
                                    };
                                    bOk = xlioncore::physics::RagdollClipTrack(*R.m_pRuntime, Key.c_str(), &Read, RefAt, En.m_P.m_Y + BundleFloor * Sc, &Why);     // (the ground: where the entity stands)
                                    if (const char* pDump = xlionrender::Env("XLION_LEAD_DUMP"); pDump && *pDump && St.m_pGraph)
                                    {   // (diagnosis, Fable 2026-11-23: the lead AS PLAY GIVES IT - the reference at the body's time on a 60 Hz grid, body frames, in
                                        // refexport's ref_<n>.csv layout (y above the clip's origin = the lowered entity frame), one file per tracking segment
                                        // (activation); meta_<n>.csv: Play time and the Animation clip/time recorded with that lead frame)
                                        static int s_nSeg = 0; if (St.m_DumpSeg < 0) { St.m_DumpSeg = s_nSeg++; St.m_DumpT = Base; }
                                        char Fn[700]; std::snprintf(Fn, sizeof Fn, "%s/ref_%d.csv", pDump, St.m_DumpSeg); const bool bNew = St.m_DumpN == 0;
                                        char Fm[700]; std::snprintf(Fm, sizeof Fm, "%s/meta_%d.csv", pDump, St.m_DumpSeg);
                                        FILE* f = std::fopen(Fn, bNew ? "w" : "a"); FILE* m = std::fopen(Fm, bNew ? "w" : "a");
                                        if (f && m)
                                        {
                                            if (bNew) { std::fprintf(f, "# %d 60 0 0\n", St.m_DumpSeg); std::fprintf(m, "# t,play_s,clip,clip_t,lead_t,match_jumps,warp_stride,warp_angle,frame_dt\n"); }
                                            std::vector<xanimation::rigid> Bn;
                                            for (; St.m_DumpT <= Base + 1e-5f; St.m_DumpT += 1.0f / 60.0f, ++St.m_DumpN)
                                            {
                                                RefAt(St.m_DumpT - Base, Bn); const float t = float(St.m_DumpN) / 60.0f;
                                                std::fprintf(f, "%.4f", t);
                                                for (const auto& Bd : St.m_pGraph->m_Bodies)
                                                {
                                                    if (std::size_t(Bd.m_Bone) >= Bn.size()) { std::fprintf(f, ",0,0,0,1,0,0,0"); continue; }
                                                    const auto Bo = xanimation::BodyFromBone(Bn[std::size_t(Bd.m_Bone)], Bd);
                                                    std::fprintf(f, ",%.5f,%.5f,%.5f,%.6f,%.6f,%.6f,%.6f", Bo.m_P.m_X, Bo.m_P.m_Y - En.m_P.m_Y, Bo.m_P.m_Z, Bo.m_Q.m_W, Bo.m_Q.m_X, Bo.m_Q.m_Y, Bo.m_Q.m_Z);
                                                }
                                                std::fprintf(f, "\n");
                                                entity_state::lead_meta Mt; for (const auto& x : St.m_LeadMeta) if (x.m_T <= St.m_DumpT + 1e-5f) Mt = x;     // (the Animation when that lead frame was recorded)
                                                std::fprintf(m, "%.4f,%.3f,%d,%.4f,%.4f,%u,%.4f,%.4f,%.4f\n", t, pGame->m_Time.m_Time - double(St.m_LeadT - St.m_DumpT), Mt.m_Clip, Mt.m_ClipT, St.m_DumpT, Mt.m_Jumps, Mt.m_Stride, Mt.m_Angle, Mt.m_Dt);
                                            }
                                        }
                                        if (f) std::fclose(f); if (m) std::fclose(m);
                                    }
                                    { std::size_t i = 0; while (i + 1 < Lead->size() && (*Lead)[i + 1].first <= Base) ++i; St.m_LeadNow = (*Lead)[i].second; }     // (the reference she is at now, for the scorecard)
                                    {   // (diagnosis, every 10 s and once at a blow-up - a body faster than 15 m/s: Play time, the lead's clip/time, the hips' offset from the lead)
                                        xlioncore::physics::ragdoll_stats Sx; xlioncore::physics::RagdollStats(*R.m_pRuntime, Sx); const bool bBlow = Sx.m_MaxSpeed > 15 && !St.m_bBlowLogged;
                                        if (bBlow || St.m_Age >= St.m_NextTrackLog)
                                        {
                                            const auto Hp = xlioncore::physics::RagdollRootBody(*R.m_pRuntime, 1.0f).m_P; float Off = -1;
                                            if (St.m_pGraph && std::size_t(St.m_pGraph->m_Bodies[0].m_Bone) < St.m_LeadNow.size()) { const auto& L = St.m_LeadNow[std::size_t(St.m_pGraph->m_Bodies[0].m_Bone)].m_P; Off = std::hypot(Hp.m_X - L.m_X, Hp.m_Z - L.m_Z); }
                                            std::printf("[ClipTrack] entity 0x%llX %s play %.2f s, %.2f s after activation, lead clip %d time %.2f, hips y %.2f, hips-lead offset %.2f m, fastest body %d %.1f m/s, window clamped %d frames, drawn lead frames %d, pose distance from the lead %.3f\n", (unsigned long long)Ent.m_Value
                                                , bBlow ? "BLOW-UP" : "tracking", pGame->m_Time.m_Time, St.m_Age, pAnim ? pAnim->m_Clip : -1, pAnim ? pAnim->m_Time : 0.0f, Hp.m_Y, Off, Sx.m_iFastest, Sx.m_MaxSpeed, St.m_nLeadClamp, St.m_nLeadDrawn, St.m_LeadNow.empty() ? -1.0f : xlioncore::physics::RagdollPoseDistance(*R.m_pRuntime, St.m_LeadNow)); std::fflush(stdout);
                                            if (bBlow) St.m_bBlowLogged = true; else St.m_NextTrackLog = St.m_Age + 10;
                                        }
                                    }
                                }
                                }
                            }
                            else bOk = xlioncore::physics::RagdollPoseFollow(*R.m_pRuntime, Key.c_str(), &Read, W1, 0.3f, &Why);
                        }
                        else bOk = true;     // (not loaded yet, or not compiled: asked again next frame; meanwhile she tracks as before)
                        if (!bOk) { St.m_bPoseRefused = true; std::printf("[PoseGoal] entity 0x%llX: off - %s\n", (unsigned long long)Ent.m_Value, Why.c_str()); std::fflush(stdout); }
                    }
                    if (R.m_bWalk && !R.m_bSupported && pAnim)
                    {   // gait mode: the Animation's request as the walk's - Move (the entity's frame) turned to the world, Face (world) or, with FaceMove,
                        // the way it moves; neither: NaN, it keeps its own heading. ponytail: Move is not scaled with the entity
                        const auto Vw = T.m_Rotation * pAnim->m_Move;
                        float H = std::numeric_limits<float>::quiet_NaN();
                        if (pAnim->m_Face.m_X != 0 || pAnim->m_Face.m_Z != 0) H = std::atan2(pAnim->m_Face.m_X, pAnim->m_Face.m_Z);
                        else if (pAnim->m_bFaceMove && std::hypot(Vw.m_X, Vw.m_Z) > 0.05f) H = std::atan2(Vw.m_X, Vw.m_Z);
                        xlioncore::physics::RagdollWalk(*R.m_pRuntime, H, Vw);
                        // R114, the intent follows the body: the entity is carried by the walking body - the hips' x z, the gait's heading - so the
                        // Animation's Move / FaceMove ask from where she really is (a free-running kinematic character kept turning at its own rate:
                        // the asked heading ran away from the walked one, wrapped past 180 deg and the turn flipped; she fell in 7-15 s)
                        float Hg = 0;
                        if (xlioncore::physics::RagdollWalkHeading(*R.m_pRuntime, Hg))
                        {
                            const auto Hips = xlioncore::physics::RagdollRootBody(*R.m_pRuntime, 1.0f).m_P;
                            if (!St.m_bWalkRef) { St.m_bWalkRef = true; St.m_WalkH0 = Hg; St.m_WalkRot0 = T.m_Rotation; St.m_WalkOff = xmath::fvec3(T.m_Position.m_X - Hips.m_X, 0, T.m_Position.m_Z - Hips.m_Z); }
                            T.m_Rotation = (xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), Hg - St.m_WalkH0) * St.m_WalkRot0).NormalizeCopy();
                            T.m_Position.m_X = Hips.m_X + St.m_WalkOff.m_X; T.m_Position.m_Z = Hips.m_Z + St.m_WalkOff.m_Z;
                        }
                    }
                    if (R.m_bPhaseSync && pAnim && pAnim->m_bPlaying)
                    {   // R135: the animation time whose pose is nearest the body's (7 tries, +-0.15 s), its lead or lag a rate, pulled back to 1 (0.5 s),
                        // smoothed (0.2 s); written to the Animation for its next step. ponytail: 7 pose samples a frame a character
                        float Best = 1e9f, BestD = 0; std::vector<xanimation::rigid> A0, A1;
                        for (int k = -3; k <= 3; ++k)
                        {
                            m_TimeShift = 0.05f * float(k) * pAnim->m_Speed;
                            if (!AnimatedWorlds(Skin, pAnim, St.m_E, St.m_Scale, pGame->m_Time.m_FixedDeltaTime, A0, A1)) break;
                            const float d = xlioncore::physics::RagdollPoseDistance(*R.m_pRuntime, A1); if (d < Best) { Best = d; BestD = 0.05f * float(k); }
                        }
                        m_TimeShift = 0;
                        const float Want = std::clamp(1.0f + BestD / 0.5f, 0.5f, 1.5f), Dt = pGame->m_Time.m_DeltaTime;
                        auto& Rate = const_cast<animation*>(pAnim)->m_SyncRate;     // ponytail: the Ragdoll system writes the Animation's rate (read on its next step)
                        Rate += (Want - Rate) * std::min(1.0f, Dt / 0.2f);
                        if (int(St.m_Age) != int(St.m_Age - Dt)) { std::printf("[PhaseSync] entity 0x%llX: body nearest the animation at %+.2f s (%.3f rad), rate %.2f\n", (unsigned long long)Ent.m_Value, BestD, Best, Rate); std::fflush(stdout); }
                    }
                    if (xlionrender::Env("XLION_RAGDOLL_BODYERR") && !St.m_bClipFallen)     // (diagnosis: where the distance from the animation lives, per body; a fallen clip tracker is not scored - she lies there while the Animation walks on)
                    {
                        const bool bClip = !St.m_LeadNow.empty(); const auto& Wc = St.m_LeadNow;
                        const auto& WS = bClip ? Wc : W1;
                        if (bClip)
                        {   // the TIMING: the recorded lead frame (within 0.3 s) her body matches best, against the one she is at
                            float Bd = 1e9f, Bt = 0;
                            for (const auto& [t, F] : St.m_Lead) if (std::fabs(t - St.m_LeadBase) <= 0.3f) { const float d = xlioncore::physics::RagdollPoseDistance(*R.m_pRuntime, F); if (d < Bd) { Bd = d; Bt = t - St.m_LeadBase; } }
                            if (Bd < 1e8f) { St.m_TimeErrSum += std::fabs(Bt); St.m_TimeErrMax = std::max(St.m_TimeErrMax, std::fabs(Bt)); ++St.m_nTimeErr; }
                        }     // (a clip tracker: the lead it follows - lag 0.6 s; its frame at the body's time; ponytail: the nearest recorded frame, not interpolated)
                        std::vector<std::pair<int, float>> PB; float Drift = 0; xlioncore::physics::RagdollPoseDistance(*R.m_pRuntime, WS, &PB, &Drift);
                        St.m_DriftSum += Drift; St.m_DriftMax = std::max(St.m_DriftMax, Drift);
                        float Gl = 0, Rr = 0; if (xlioncore::physics::RagdollMpjpe(*R.m_pRuntime, WS, Gl, Rr)) { St.m_GSum += Gl; St.m_RSum += Rr; St.m_GMax = std::max(St.m_GMax, Gl); }
                        if (St.m_BodyErr.size() < PB.size()) St.m_BodyErr.resize(PB.size(), { 0, 0.0 });
                        for (std::size_t i = 0; i < PB.size(); ++i) { St.m_BodyErr[i].first = PB[i].first; St.m_BodyErr[i].second += double(PB[i].second) * PB[i].second; } ++St.m_nBodyErr;
                    }
                    if (St.m_pGraph && xlionrender::Env("XLION_RAGDOLL_BODYERR"))
                    {   // R218 step meter (Tomas 2026-12-02 "your sensors should be able to detect"): in PHYSICS-STEP time, so the frame rate cannot change it -
                        // each body's acceleration over its last three steps minus its targets' (the pose each step was aimed at); > 2 mm per step^2 counts
                        const std::size_t nb = St.m_pGraph->m_Bodies.size();
                        if (St.m_StepB.size() != nb) { St.m_StepB.assign(nb, {}); St.m_StepT.assign(nb, {}); St.m_StepTgtSet.clear(); }
                        if (pGame->m_Time.m_FixedSteps > 0 && St.m_StepTgtSet.size() == nb)
                        {
                            for (std::size_t i = 0; i < nb; ++i)
                            {
                                xanimation::rigid F; if (!xlioncore::physics::RagdollBodyFrame(*R.m_pRuntime, int(i), F)) continue;
                                auto& B = St.m_StepB[i]; auto& Tq = St.m_StepT[i]; B = { B[1], B[2], F.m_P }; Tq = { Tq[1], Tq[2], St.m_StepTgtSet[i] };
                                if (St.m_nStepAcc / nb < 3) continue;
                                const float d = ((B[2] - B[1] * 2.0f + B[0]) - (Tq[2] - Tq[1] * 2.0f + Tq[0])).Length();
                                St.m_StepAccSum += d; if (d > St.m_StepAccMax) { St.m_StepAccMax = d; St.m_StepAccBone = St.m_pGraph->m_Bodies[i].m_Bone; St.m_StepAccAge = St.m_Age; }
                                if (d > 0.005f) ++St.m_StepShakeHist[std::min<std::size_t>(19, std::size_t(St.m_Age / 0.5f))];
                                if (const float dt2 = (Tq[2] - Tq[1] * 2.0f + Tq[0]).Length(); dt2 > 0.03f) { const int bo = St.m_pGraph->m_Bodies[i].m_Bone; if (bo >= 0 && bo < 64) ++St.m_TgtJolt[std::size_t(bo)]; }     // (2026-12-03 night: the TARGET's own jolts, > 3 cm/step^2 - a clip's fast swing stays under ~2 cm; a target that jumps at an edge does not)
                                if (d > 0.005f) { const int bo = St.m_pGraph->m_Bodies[i].m_Bone; float Ni = 0, Sp = 0; if (bo >= 0 && bo < 64) { ++St.m_ShakeBone[std::size_t(bo)]; if (xlioncore::physics::RagdollBodyContacts(*R.m_pRuntime, int(i), Ni, Sp) > 0) ++St.m_ShakeBoneC[std::size_t(bo)]; } }     // (2026-12-03 night: which bodies jolt, and how many while touching something)
                                if (d > 0.002f) ++St.m_nStepShake; if (d > 0.005f) ++St.m_nStepShake5;
                            }
                            St.m_nStepAcc += nb;
                        }
                        St.m_StepTgtSet.resize(nb);
                        for (std::size_t i = 0; i < nb; ++i) { const auto b = std::size_t(St.m_pGraph->m_Bodies[i].m_Bone); if (b < W1.size()) St.m_StepTgtSet[i] = xanimation::BodyFromBone(W1[b], St.m_pGraph->m_Bodies[i]).m_P; }
                    }
                    if (xlionrender::Env("XLION_KNEE_AXIS") && St.m_pSD && St.m_pSD->m_Warp.valid())
                    {   // (2026-12-03: each knee's bend axis as the clip uses it, in the shin bone's own frame - for the skeleton's joint frame, x the long axis, z the hinge)
                        const auto& SD = *St.m_pSD;
                        for (std::size_t lg = 0; lg < 2 && lg < SD.m_Warp.m_Legs.size(); ++lg)
                        {
                            const int f = SD.m_Warp.m_Legs[lg].m_Foot; const int sh = f >= 0 ? SD.m_Parent[std::size_t(f)] : -1; const int th = sh >= 0 ? SD.m_Parent[std::size_t(sh)] : -1;
                            if (th < 0 || std::size_t(f) >= W1.size()) continue;
                            const auto A = W1[std::size_t(sh)].m_P - W1[std::size_t(th)].m_P, Bv = W1[std::size_t(f)].m_P - W1[std::size_t(sh)].m_P;
                            const auto Ax = A.Cross(Bv);     // (|A x B| grows with the bend: straight legs weigh nothing)
                            const auto Inv = W1[std::size_t(sh)].m_Q.InverseCopy();
                            St.m_KneeAx[lg] = St.m_KneeAx[lg] + Inv * Ax; St.m_KneeLong[lg] = St.m_KneeLong[lg] + Inv * Bv;
                        }
                        ++St.m_KneeN;
                    }
                    float EW = 0;
                    const float E = xlioncore::physics::TrackRagdoll(*R.m_pRuntime, W0, W1, pGame->m_Time.m_FixedDeltaTime, P, &EW);
                    if (pAnim && St.m_pGraph && St.m_pSD && St.m_pSD->m_Warp.valid())
                    {   // FOOT PRESS (Tomas's slab, 2026-12-03): a foot that caught an edge turned ~90 deg and the held hips pressed the straight leg's box
                        // 6-8 cm into the floor - wedged, the ankle could not turn it back and the leg trailed for good. The depth (contact separation) is
                        // fed back to the foot placement, which raises that leg's target by it (FinalIK Grounder's idea): the knee bends, the press lets go
                        auto& Fp = m_FootPress[pAnim]; const float Dt = pGame->m_Time.m_DeltaTime;
                        for (std::size_t lg = 0; lg < St.m_pSD->m_Warp.m_Legs.size() && lg < 4; ++lg)
                        {
                            float Deep = 0;
                            for (std::size_t i = 0; i < St.m_pGraph->m_Bodies.size(); ++i) if (St.m_pGraph->m_Bodies[i].m_Bone == St.m_pSD->m_Warp.m_Legs[lg].m_Foot)
                            {   // (only a WEDGED foot - turned > 30 deg off its target: a normal stance reads 2-6 cm of separation too, and relieving
                                // it there cost the flat walk 4.5 -> 5.3 deg)
                                float Ni = 0, Sep = 0; xanimation::rigid F; const auto b = std::size_t(St.m_pGraph->m_Bodies[i].m_Bone);
                                if (b < W1.size() && xlioncore::physics::RagdollBodyFrame(*R.m_pRuntime, int(i), F) && xlioncore::physics::RagdollBodyContacts(*R.m_pRuntime, int(i), Ni, Sep) > 0)
                                {
                                    const auto Tg = xanimation::BodyFromBone(W1[b], St.m_pGraph->m_Bodies[i]);
                                    const float Turn = 2.0f * std::acos(std::min(1.0f, std::abs(xmath::fquat::Dot(F.m_Q, Tg.m_Q))));
                                    if (Turn > 0.52f) Deep = std::max(0.0f, -Sep - 0.005f);
                                    static const float s_Riser = [] { const char* e = xlionrender::Env("XLION_ANIM_RISER_PRESS"); return e && *e ? float(std::atof(e)) : 0.0f; }();     // (A/B 2026-12-04, record item 121: m of extra lift)
                                    // (RISER: the steps' deep frames are a foot held at the riser while its target is already 5-15 cm past the edge (item 118) - the drive
                                    //  pushes it into the riser. A foot in contact, sunk > 0.5 cm, and behind its target by > 4 cm horizontally gets its leg's target raised by
                                    //  the depth + this lift, so it climbs out instead of being pushed in)
                                    if (s_Riser > 0 && Sep < -0.005f) { const float dx = Tg.m_P.m_X - F.m_P.m_X, dz = Tg.m_P.m_Z - F.m_P.m_Z; if (dx * dx + dz * dz > 0.04f * 0.04f) Deep = std::max(Deep, -Sep + s_Riser); }
                                }
                            }
                            Fp[lg] = Deep > Fp[lg] ? Deep : Fp[lg] + (Deep - Fp[lg]) * (1.0f - std::exp(-Dt / 0.2f));
                        }
                    }
                    static const bool s_ToeLift = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_TOE_LIFT"); return !(e && *e == '0'); }();
                    if (s_ToeLift && St.m_pSD && St.m_pSD->m_Warp.valid())
                    {   // (the ground under each toe, for the drawn toe's lift in PoseRagdoll - Tomas 18:12Z "our feet our under the floor")
                        std::array<std::pair<int, float>, 4> Tg; std::size_t nT = 0; const auto& SD = *St.m_pSD;
                        for (const auto& Lg : SD.m_Warp.m_Legs)
                        {
                            int t = -1; for (int b = Lg.m_Foot + 1; b < int(SD.m_Parent.size()); ++b) if (SD.m_Parent[std::size_t(b)] == Lg.m_Foot) { t = b; break; }
                            if (t < 0 || std::size_t(t) >= W1.size() || nT >= Tg.size()) continue;
                            const auto H = xlioncore::physics::CastGroundClosest(getGameMgr(), W1[std::size_t(t)].m_P + xmath::fvec3(0, 0.5f, 0), xmath::fvec3(0, -1.5f, 0));
                            if (H.m_bHit) Tg[nT++] = { t, H.m_Point.m_Y };
                        }
                        xlioncore::physics::SetRagdollToeGround(*R.m_pRuntime, std::span<const std::pair<int, float>>(Tg.data(), nT));
                    }
                    static const int s_StepPoses = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_STEP_POSES"); return e && *e ? std::atoi(e) : 16; }();     // (16: the accumulator holds at most 0.25 s = 15 steps - a slow frame past the queue fell back to a stale pose and jolted; ponytail: 16 samples a frame, sample only the steps a frame can need if it costs) (2026-12-03: every body 4.9-5.0 deg rms vs 5.8 with one pose per frame; the bug that broke it was the feed-forward Prev)
                    if (s_StepTime0 == 3 && s_StepPoses > 0 && pAnim && pAnim->m_bPlaying && !pAnim->m_bFullBodyIK)
                    {   // (2026-12-03, R218/R219: one pose per coming physics step, each sampled at that step's own time - a slow frame runs several steps,
                        // and each must pull toward its own moment of the clip, not all toward one; LIONCore takes one per step, TrackRagdoll's stays the fallback)
                        thread_local std::vector<std::vector<xanimation::rigid>> Steps; Steps.resize(std::size_t(s_StepPoses) + 1);
                        const float h = pGame->m_Time.m_FixedDeltaTime; bool bOk = true;
                        const auto KeepP0 = m_P0, KeepP1 = m_P1;     // (AnimatedWorlds leaves its poses in m_P0/m_P1 for others this frame: the step poses must not)
                        for (int i = 0; i <= s_StepPoses && bOk; ++i)
                        {
                            const float A = Ahead + float(i - 1) * h; auto Ei = St.m_E; Ei.m_P = St.m_E.m_P + CapV * (A + RootLead);
                            m_TimeShift += A * pAnim->m_Speed;
                            std::vector<xanimation::rigid> V0; bOk = AnimatedWorlds(Skin, pAnim, Ei, St.m_Scale, h, V0, Steps[std::size_t(i)]);
                            m_TimeShift -= A * pAnim->m_Speed;
                        }
                        m_P0 = KeepP0; m_P1 = KeepP1;
                        { static const bool s_Tr = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_STREAM_TRACE"); return e && *e == '1'; }();     // (item 170: per frame, what the first coming tick is given - its tick, the clip time sampled, the entity place used; on the physics clock both rise by exactly h x speed / v h a tick)
                          if (s_Tr && bOk) std::printf("[StreamTrace] tick %llu frame dt %.4f ahead %.4f clip %d t %.4f speed %.3f E %.4f %.4f %.4f capv %.3f %.3f%c", (unsigned long long)xlioncore::physics::RagdollNextTick(*R.m_pRuntime), pGame->m_Time.m_DeltaTime, Ahead, pAnim->m_Clip, pAnim->m_Time + Ahead * pAnim->m_Speed, pAnim->m_Speed, St.m_E.m_P.m_X + CapV.m_X * (Ahead + RootLead), St.m_E.m_P.m_Y, St.m_E.m_P.m_Z + CapV.m_Z * (Ahead + RootLead), CapV.m_X, CapV.m_Z, 10); if (s_Tr) std::fflush(stdout); }
                        {   // TURN SENSOR (Tomas 2026-12-05 01:05 UTC+8 'add proper sensors to detect all the issues before trying to solve the problems'; record item 172):
                            // XLION_TURN_SENSOR=1 - per frame, the facing, the asked move, the clip, and every DRAWN body (the ragdoll's) as position + yaw / pitch /
                            // roll (deg); tools/turn_sense.py finds the feet, the pelvis and the chest and measures facing error, turn rate, planted-foot pivot, leg
                            // twist, lean against acceleration and which clip plays while turning
                            static const bool s_Turn = [] { const char* e = xlionrender::Env("XLION_TURN_SENSOR"); return e && *e == '1'; }();
                            if (s_Turn && St.m_pGraph)
                            {   const auto Fw = St.m_E.m_Q * xmath::fvec3(0, 0, 1);
                                std::printf("[TurnSense] t %.4f face %.2f move %.3f %.3f clip %d ct %.3f gv %.3f %.3f gw %.3f gc %.3f %.3f |", St.m_Age, std::atan2(Fw.m_X, Fw.m_Z) * 57.29578f, pAnim->m_Move.m_X, pAnim->m_Move.m_Z, pAnim->m_Clip, pAnim->m_Time, pAnim->m_GroundV.m_X, pAnim->m_GroundV.m_Z, pAnim->m_GroundW.m_Y, pAnim->m_GroundC.m_X, pAnim->m_GroundC.m_Z);
                                for (std::size_t i = 0; i < St.m_pGraph->m_Bodies.size(); ++i)
                                {   xanimation::rigid F; if (!xlioncore::physics::RagdollBodyFrame(*R.m_pRuntime, int(i), F)) continue;
                                    const auto f = F.m_Q * xmath::fvec3(0, 0, 1), r = F.m_Q * xmath::fvec3(1, 0, 0);
                                    std::printf(" %zu %.3f %.3f %.3f %.1f %.1f %.1f", i, F.m_P.m_X, F.m_P.m_Y, F.m_P.m_Z, std::atan2(f.m_X, f.m_Z) * 57.29578f, std::asin(std::clamp(-f.m_Y, -1.0f, 1.0f)) * 57.29578f, std::asin(std::clamp(r.m_Y, -1.0f, 1.0f)) * 57.29578f); }
                                std::printf("%c", 10); } }
                        if (bOk) xlioncore::physics::SetRagdollStepTargets(*R.m_pRuntime, Steps);
                    }      // (a balancing body's controller runs each physics step in LIONCore: E66)
                    if (E >= 0) { St.m_TrackSum += double(E) * E; St.m_TrackSumW += double(EW) * EW; ++St.m_nTrack; St.m_TrackMax = std::max(St.m_TrackMax, E); }
                    static const std::array<float, 3> s_FootPull = [] { std::array<float, 3> v{ 0, 0, 0 }; if (const char* e = xlionrender::Env("XLION_RAGDOLL_FOOT_PULL"); e && *e) std::sscanf(e, "%f,%f,%f", &v[0], &v[1], &v[2]); return v; }();
                    if ((s_FootPull[0] > 0 || s_PelvisPull[0] > 0) && pAnim && (pAnim->m_bFullBodyIK || pAnim->m_bCollide) && St.m_pGraph && St.m_pSD && St.m_pSD->m_Warp.valid())
                    {   // (R211 idea: each foot pulled to where the IK put it - world space, force and torque CAPPED so the floor or a wall wins over it;
                        // XLION_RAGDOLL_FOOT_PULL=hertz,force (x the ragdoll's weight),torque (N m))
                        std::array<xlioncore::physics::ragdoll_effector, 4> Ef; std::size_t nE = 0;
                        const float Wt = xlioncore::physics::RagdollMass(*R.m_pRuntime) * 9.81f;
                        static const bool s_StanceOnly = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_FOOT_PULL_STANCE"); return e && *e == '1'; }();
                        std::array<xlioncore::physics::ragdoll_effector, 1> Ep; std::size_t nP = 0;
                        static const std::array<float, 3> s_Pin = [] { std::array<float, 3> v{ 0, 0, 5 }; if (const char* e = xlionrender::Env("XLION_RAGDOLL_PIN"); e && *e) std::sscanf(e, "%f,%f,%f", &v[0], &v[1], &v[2]); return v; }();     // (seconds to close the gap, hips cap x weight, distance falloff per m^2)
                        if (s_PelvisPull[0] > 0 && R.m_bSupported && !St.m_pGraph->m_Bodies.empty())
                        {   // (XLION_RAGDOLL_PELVIS_PULL=hertz,force (x her weight),torque (x her weight x 1 m): the root body to the animation's)
                            auto& e = Ep[nP++]; const int rb = St.m_pGraph->m_Bodies[0].m_Bone;
                            e.m_Body = 0; e.m_Target = W1[std::size_t(rb)] * St.m_pGraph->m_Bodies[0].m_BoneToBody;
                            e.m_Hertz = s_PelvisPull[0]; e.m_MaxForce = s_PelvisPull[1] * Wt; e.m_MaxTorque = s_PelvisPull[2] * Wt;
                            if (s_Pin[0] > 0)
                            {   // PuppetMaster's pin (Muscle.cs Pin, 2026-12-02): no spring - drive the hips' velocity to the animation's own velocity plus what
                                // closes the gap in s_Pin[0] seconds, the force capped and fading with the distance (1 + d^2 falloff) so a wall or a push wins
                                const float Dt = std::max(1e-4f, pGame->m_Time.m_DeltaTime); xanimation::rigid F{};
                                const bool bF = xlioncore::physics::RagdollBodyFrame(*R.m_pRuntime, 0, F);
                                const auto Av = St.m_bPinPrev ? (e.m_Target.m_P - St.m_PinPrev) * (1.0f / Dt) : xmath::fvec3(0, 0, 0);
                                St.m_PinPrev = e.m_Target.m_P; St.m_bPinPrev = true;
                                const auto Off = bF ? e.m_Target.m_P - F.m_P : xmath::fvec3(0, 0, 0);
                                e.m_Velocity = Av + Off * (1.0f / s_Pin[0]); e.m_MaxVelocityForce = s_Pin[1] * Wt / (1.0f + Off.Dot(Off) * s_Pin[2]);
                                if (bF)
                                {   // (angular pinning, PuppetMaster's angularPinning: the hips' spin driven to close the turn to the animation's in s_Pin[0] s, capped
                                    // at the force cap x 1 m - a spring on the pelvis' own small inertia was ~400 N m/rad, too soft to keep the torso up: she pitched 60-100 deg)
                                    auto Dq = e.m_Target.m_Q * F.m_Q.InverseCopy(); if (Dq.m_W < 0) { Dq.m_X = -Dq.m_X; Dq.m_Y = -Dq.m_Y; Dq.m_Z = -Dq.m_Z; Dq.m_W = -Dq.m_W; }
                                    const xmath::fvec3 V(Dq.m_X, Dq.m_Y, Dq.m_Z); const float Sn = V.Length();
                                    const auto Rv = Sn > 1e-6f ? V * (2.0f * std::atan2(Sn, Dq.m_W) / Sn) : xmath::fvec3(0, 0, 0);
                                    e.m_AngularVelocity = Rv * (1.0f / s_Pin[0]); e.m_MaxVelocityTorque = e.m_MaxVelocityForce * 1.0f;
                                }
                            }
                        }
                        if (s_FootPull[0] > 0 && !pAnim->m_bFullBodyIK)
                        {   // Option A (Tomas 2026-12-02 12:22Z "try it"; KINEMATION FootPinningModifierJob): ONE loaded foot at a time is held where its body
                            // was when it became loaded - a foot counts as loaded when the clip has it flat (within 8 deg of its rest pitch) and at its
                            // standing height (within 2 cm); both feet down = double support, neither held; the hold eases in and out (~0.1 s), never snaps
                            const auto& SD = *St.m_pSD; const auto& Lgs = SD.m_Warp.m_Legs; const std::size_t nL = std::min<std::size_t>(Lgs.size(), 2);
                            xanimation::details::rigid_worlds Wr; xanimation::details::Worlds(SD.view(), SD.m_Rest, Wr);
                            std::array<bool, 2> Down{};
                            for (std::size_t lg = 0; lg < nL; ++lg)
                            {
                                const int f = Lgs[lg].m_Foot; int t = -1; for (int b = f + 1; b < int(SD.m_Parent.size()); ++b) if (SD.m_Parent[std::size_t(b)] == f) { t = b; break; }
                                if (t < 0 || lg >= St.m_FlFeet.size()) continue;
                                const auto Fw = W1[std::size_t(f)].m_P, Tw = W1[std::size_t(t)].m_P;
                                const auto H = xlioncore::physics::CastGroundClosest(getGameMgr(), Fw + xmath::fvec3(0, 0.5f, 0), xmath::fvec3(0, -1.5f, 0));
                                if (!H.m_bHit) continue;
                                auto Pitch = [](xmath::fvec3 D) { return std::atan2(D.m_Y, std::hypot(D.m_X, D.m_Z)); };
                                const float dP = std::fabs(Pitch(Tw - Fw) - Pitch(Wr.m_P[std::size_t(t)] - Wr.m_P[std::size_t(f)]));
                                Down[lg] = dP < 8.0f * 0.0174533f && Fw.m_Y - H.m_Point.m_Y - St.m_FlFeet[lg] < 0.02f;
                            }
                            if (St.m_Pivot >= 0 && !Down[std::size_t(St.m_Pivot)]) St.m_Pivot = -1;
                            if (Down[0] && Down[1]) St.m_Pivot = -1;
                            else if (St.m_Pivot < 0)
                                for (std::size_t lg = 0; lg < nL; ++lg) if (Down[lg])
                                {
                                    for (std::size_t i = 0; i < St.m_pGraph->m_Bodies.size(); ++i) if (St.m_pGraph->m_Bodies[i].m_Bone == Lgs[lg].m_Foot) { xanimation::rigid F; if (xlioncore::physics::RagdollBodyFrame(*R.m_pRuntime, int(i), F)) St.m_PivotPin[lg] = F; }
                                    St.m_Pivot = int(lg); break;
                                }
                            const float Ease = 1.0f - std::exp(-pGame->m_Time.m_DeltaTime / 0.1f);
                            for (std::size_t lg = 0; lg < nL; ++lg)
                            {
                                St.m_PivotW[lg] += ((St.m_Pivot == int(lg) ? 1.0f : 0.0f) - St.m_PivotW[lg]) * Ease;
                                if (St.m_PivotW[lg] < 0.02f) continue;
                                for (std::size_t i = 0; i < St.m_pGraph->m_Bodies.size() && nE < Ef.size(); ++i) if (St.m_pGraph->m_Bodies[i].m_Bone == Lgs[lg].m_Foot)
                                {
                                    auto& e = Ef[nE++]; e.m_Body = int(i);
                                    const auto Tgt = W1[std::size_t(Lgs[lg].m_Foot)] * St.m_pGraph->m_Bodies[i].m_BoneToBody;
                                    e.m_Target = Tgt; e.m_Target.m_P = St.m_PivotPin[lg].m_P * St.m_PivotW[lg] + Tgt.m_P * (1.0f - St.m_PivotW[lg]);     // (the place: the pin, eased; the turn: the clip's)
                                    e.m_Hertz = s_FootPull[0]; e.m_MaxForce = s_FootPull[1] * Wt * St.m_PivotW[lg]; e.m_MaxTorque = s_FootPull[2];
                                    xanimation::rigid F{};
                                    if (s_Pin[0] > 0 && xlioncore::physics::RagdollBodyFrame(*R.m_pRuntime, int(i), F))
                                    {   // (the held foot, PuppetMaster's way: its velocity driven to close the gap to its pin, capped, fading with the distance)
                                        const auto Off = e.m_Target.m_P - F.m_P;
                                        e.m_Velocity = Off * (1.0f / s_Pin[0]); e.m_MaxVelocityForce = s_FootPull[1] * Wt * St.m_PivotW[lg] / (1.0f + Off.Dot(Off) * s_Pin[2]);
                                    }
                                }
                            }
                        }
                        if (s_FootPull[0] > 0 && pAnim->m_bFullBodyIK)
                        for (std::size_t lg = 0; lg < St.m_pSD->m_Warp.m_Legs.size(); ++lg)
                            for (std::size_t i = 0; i < St.m_pGraph->m_Bodies.size() && nE < Ef.size(); ++i)
                                if (const auto& Lg = St.m_pSD->m_Warp.m_Legs[lg]; St.m_pGraph->m_Bodies[i].m_Bone == Lg.m_Foot
                                    && (!s_StanceOnly || (lg < 4 && St.m_Fl.m_bDown[lg] && !St.m_Fl.m_bLetGo[lg])))      // (=1: only while the IK pins that foot - the grip a weightless foot does not have)
                                {
                                    auto& e = Ef[nE++]; e.m_Body = int(i); e.m_Target = W1[std::size_t(Lg.m_Foot)] * St.m_pGraph->m_Bodies[i].m_BoneToBody;
                                    e.m_Hertz = s_FootPull[0]; e.m_MaxForce = s_FootPull[1] * Wt; e.m_MaxTorque = s_FootPull[2];
                                }
                        if (nP && nE < Ef.size()) Ef[nE++] = Ep[0];
                        else if (nP) Ef[nE - 1] = Ep[0];
                        xlioncore::physics::SetRagdollEffectors(*R.m_pRuntime, std::span<const xlioncore::physics::ragdoll_effector>(Ef.data(), nE));
                    }
                    static const std::vector<int> s_TraceBones = [] { std::vector<int> v; if (const char* e = xlionrender::Env("XLION_RAGDOLL_TRACE_BONES"); e && *e) for (const char* c = e; *c; ) { v.push_back(std::atoi(c)); while (*c && *c != ',') ++c; if (*c) ++c; } return v; }();
                    if (!s_TraceBones.empty() && pAnim && (pAnim->m_bFullBodyIK || pAnim->m_bCollide) && St.m_pGraph)
                    {   // (R211 diagnosis: the named bones' bodies, world centre, against where the target puts them - the wall test)
                        std::printf("[BoneTrace] %.3f dt %.4f steps %d", St.m_Age, pGame->m_Time.m_DeltaTime, pGame->m_Time.m_FixedSteps);
                        for (const int b : s_TraceBones)
                            for (std::size_t i = 0; i < St.m_pGraph->m_Bodies.size(); ++i) if (St.m_pGraph->m_Bodies[i].m_Bone == b)
                            {
                                xanimation::rigid F; if (!xlioncore::physics::RagdollBodyFrame(*R.m_pRuntime, int(i), F)) continue;
                                const auto Tg = W1[std::size_t(b)] * St.m_pGraph->m_Bodies[i].m_BoneToBody;
                                std::printf(" | bone %d: body %.3f %.3f %.3f target %.3f %.3f %.3f turn off %.1f", b, F.m_P.m_X, F.m_P.m_Y, F.m_P.m_Z, Tg.m_P.m_X, Tg.m_P.m_Y, Tg.m_P.m_Z, 2.0f * std::acos(std::min(1.0f, std::abs(xmath::fquat::Dot(F.m_Q, Tg.m_Q)))) * 57.29578f);
                                { auto Er = (F.m_Q * Tg.m_Q.ConjugateCopy()).NormalizeCopy(); if (Er.m_W < 0) Er = xmath::fquat(-Er.m_X, -Er.m_Y, -Er.m_Z, -Er.m_W);     // (2026-12-03 night: which way the body is turned off, world x/y/z deg)
                                  const float a = 2.0f * std::acos(std::min(1.0f, Er.m_W)), sn = std::sqrt(std::max(1e-12f, 1.0f - Er.m_W * Er.m_W)), k = a / sn * 57.29578f;
                                  std::printf(" err %.1f %.1f %.1f", Er.m_X * k, Er.m_Y * k, Er.m_Z * k); }
                                xmath::fvec3 Lo, Hi; if (xlioncore::physics::RagdollBodyColliderBox(*R.m_pRuntime, int(i), Lo, Hi)) std::printf(" box %.3f %.3f %.3f %.3f %.3f %.3f", Lo.m_X, Lo.m_Y, Lo.m_Z, Hi.m_X, Hi.m_Y, Hi.m_Z);
                                { float Ni = 0, Sep = 0; const int nC = xlioncore::physics::RagdollBodyContacts(*R.m_pRuntime, int(i), Ni, Sep); std::printf(" contacts %d impulse %.3f sep %.4f", nC, Ni, nC ? Sep : 0.0f); }
                            }
                        { int Js = -1; const float Sx = xlioncore::physics::RagdollMaxJointStretch(*R.m_pRuntime, Js); std::printf(" | stretch %.4f j %d bone %d", Sx, Js, (Js >= 0 && St.m_pGraph && Js < int(St.m_pGraph->m_Joints.size())) ? St.m_pGraph->m_Joints[std::size_t(Js)].m_Bone : -1); }     // (the joint projection gate: the largest point-constraint stretch, m)
                        std::printf("%c", 10);
                    }
                    static const bool s_FootTrace = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_FOOT_TRACE"); return e && *e == '1'; }();
                    if (s_FootTrace && pAnim && pAnim->m_bFullBodyIK && St.m_pGraph && St.m_pSD && St.m_pSD->m_Warp.valid())
                    {   // (R211 diagnosis, each frame: per foot, the lowest box corner of the target and of the body over y 0, the turn between them)
                        std::printf("[FootTrace] %.3f ik-turn %.0f %.0f", St.m_Age, m_FlFootTurn[0], m_FlFootTurn[1]);
                        for (const auto& Lg : St.m_pSD->m_Warp.m_Legs)
                            for (std::size_t i = 0; i < St.m_pGraph->m_Bodies.size(); ++i)
                            {
                                const auto& B = St.m_pGraph->m_Bodies[i]; if (B.m_Bone != Lg.m_Foot || B.m_Shapes.empty()) continue;
                                xanimation::rigid F; if (!xlioncore::physics::RagdollBodyFrame(*R.m_pRuntime, int(i), F)) continue;
                                const auto Tg = W1[std::size_t(Lg.m_Foot)] * B.m_BoneToBody;
                                float LoT = 1e30f, LoB = 1e30f;     // (over the shapes that touch: a box's corners, a sphere's bottom)
                                for (const auto& Sh : B.m_Shapes) if (Sh.m_bCollide)
                                {
                                    if (Sh.m_Kind != xanimation::shape_kind::BOX)      // (a sphere: its centre; a capsule: its two cap centres - less the radius)
                                    {
                                        for (int c = -1; c <= 1; c += 2)
                                        {
                                            const auto v = Sh.m_Local.m_P + Sh.m_Local.m_Q * xmath::fvec3(0, Sh.m_Kind == xanimation::shape_kind::CAPSULE ? c * Sh.m_HalfSegment : 0.0f, 0);
                                            LoT = std::min(LoT, (Tg.m_P + Tg.m_Q * v).m_Y - Sh.m_Radius); LoB = std::min(LoB, (F.m_P + F.m_Q * v).m_Y - Sh.m_Radius);
                                        }
                                        continue;
                                    }
                                    for (int c = 0; c < 8; ++c)
                                    {
                                        const auto v = Sh.m_Local.m_P + Sh.m_Local.m_Q * xmath::fvec3((c & 1 ? 1 : -1) * Sh.m_HalfExtents.m_X, (c & 2 ? 1 : -1) * Sh.m_HalfExtents.m_Y, (c & 4 ? 1 : -1) * Sh.m_HalfExtents.m_Z);
                                        LoT = std::min(LoT, (Tg.m_P + Tg.m_Q * v).m_Y); LoB = std::min(LoB, (F.m_P + F.m_Q * v).m_Y);
                                    }
                                }
                                const float a = 2.0f * std::acos(std::min(1.0f, std::abs(xmath::fquat::Dot(F.m_Q, Tg.m_Q)))) * 57.29578f;
                                std::printf(" | foot %d: target low %.3f body low %.3f, body y %.3f target y %.3f, off %.0f deg, body xz %.3f %.3f", Lg.m_Foot, LoT, LoB, F.m_P.m_Y, Tg.m_P.m_Y, a, F.m_P.m_X, F.m_P.m_Z);
                            }
                        std::printf("\n");
                    }
                    if (pAnim && pAnim->m_bFullBodyIK && E >= 0 && (s_FootTrace || St.m_Age >= St.m_FlLog) && St.m_pGraph)
                    {   // (R211: the drive mode and how hard the muscles pull, per joint - the share of frames at the cap is read from these over the run)
                        std::vector<float> Ld; xlioncore::physics::RagdollDriveLoad(*R.m_pRuntime, Ld);
                        int nCap = 0, nSpring = 0;
                        for (std::size_t j = 0; j < Ld.size(); ++j) { if (Ld[j] < 0) ++nSpring; else ++nCap; }
                        std::printf("[RagdollDrive] entity 0x%llX: %.3f s, %d capped muscles, %d uncapped springs; load", (unsigned long long)Ent.m_Value, St.m_Age, nCap, nSpring);
                        for (std::size_t j = 0; j < Ld.size() && j < St.m_pGraph->m_Joints.size(); ++j) if (Ld[j] >= 0) std::printf(" %d:%.2f", St.m_pGraph->m_Joints[j].m_Bone, Ld[j]);
                        std::printf("%c", 10);
                    }
                    if (pAnim && pAnim->m_bFullBodyIK && E >= 0 && St.m_Age >= St.m_FlLog)
                    {   // R211's meter: how far the bodies are from the IK's answer (joint rms, world rms down the limbs, degrees)
                        St.m_FlLog = St.m_Age + 1.0f;
                        std::printf("[RagdollIK] entity 0x%llX: %.2f s, the bodies off the IK target %.1f deg (joints rms), %.1f deg (world rms)\n", (unsigned long long)Ent.m_Value, St.m_Age, E, EW); std::fflush(stdout);
                    }

                    // R3b' return to cheap (contract 2.4 demotion): settled = joints within ReturnBelow of the animation for 0.3 s (from 0.3 s
                    // after the hit), or 2 s at most; then the Animation poses it again. The pose jump at the switch is measured (AN10)
                    if (R.m_bReaction && St.m_Age - St.m_HitAt > 0.3f)
                    {
                        if (E >= 0) { St.m_LastE = E; if (E < 0.95f * St.m_MinE) { St.m_MinE = E; St.m_MinAt = St.m_Age; } }
                        // settled: under ReturnBelow for 0.3 s, or on a plateau - no new low (by 5 %) for 0.3 s and near the lowest it reached since
                        // the hit (a running clip never gets under ReturnBelow: its tracking floor is higher)
                        const bool bPlateau = St.m_MinE < 1e8f && St.m_Age - St.m_MinAt > 0.3f && St.m_LastE < 1.25f * St.m_MinE;     // (a measured error first)
                        St.m_Settled = St.m_LastE < R.m_ReturnBelow ? St.m_Settled + pGame->m_Time.m_DeltaTime : bPlateau ? 0.3f : 0.0f;
                        // C91: settled also means calm. The pose test alone handed over on a plateau while a limb still whipped through it
                        // (551-1784 deg/s carried into the animation); real limbs in push recovery turn under 422 deg/s for 95 % of people
                        // (1260 DeCIMo trials, tools/mocap_limb_spin.py) - the hand-over waits for every body to be that calm (the 2 s
                        // limit still ends it)
                        St.m_Spin = 0;
                        if (St.m_pGraph)
                        {
                            const std::size_t nb = St.m_pGraph->m_Bodies.size();
                            const bool bPrev = St.m_BodyQ.size() == nb && pGame->m_Time.m_DeltaTime > 0;
                            St.m_BodyQ.resize(nb);
                            for (std::size_t i = 0; i < nb; ++i)
                            {
                                xanimation::rigid F;
                                if (!xlioncore::physics::RagdollBodyFrame(*R.m_pRuntime, int(i), F)) continue;
                                if (bPrev) St.m_Spin = std::max(St.m_Spin, 2 * std::acos(std::min(1.0f, std::abs(F.m_Q.Dot(St.m_BodyQ[i])))) * 57.29578f / pGame->m_Time.m_DeltaTime);
                                St.m_BodyQ[i] = F.m_Q;
                            }
                        }
                        constexpr float CalmDeg = 422.0f;
                        if ((St.m_Settled >= 0.3f && St.m_Spin < CalmDeg) || St.m_Age - St.m_HitAt > 2.0f)
                        {
                            float Pop = 0;
                            if (St.m_pGraph)
                                for (std::size_t i = 0; i < St.m_pGraph->m_Bodies.size(); ++i)
                                {
                                    xanimation::rigid F;
                                    const auto b = std::size_t(St.m_pGraph->m_Bodies[i].m_Bone);
                                    if (b < W1.size() && xlioncore::physics::RagdollBodyFrame(*R.m_pRuntime, int(i), F))
                                        Pop = std::max(Pop, (F.m_P - xanimation::BodyFromBone(W1[b], St.m_pGraph->m_Bodies[i]).m_P).Length());
                                }
                            std::printf("[Ragdoll] entity 0x%llX returns to its animation %.2f s after its last new hit (%zu hits; %s; joints %.1f deg from it): pose jump %.1f cm\n"
                                , (unsigned long long)Ent.m_Value, St.m_Age - St.m_HitAt, St.m_Hits.size(), St.m_Settled >= 0.3f ? "settled" : "time limit", St.m_LastE, 100 * Pop);
                            std::fflush(stdout);
                            St.m_bForced = St.m_Settled < 0.3f;
                            // (the ledger line now, in the frame of the return: the deactivation comes a frame later, and a game stopped in between lost it)
                            std::printf("[Assist] entity 0x%llX: root held by the animation %.2f s of %.2f s active%s%c", (unsigned long long)Ent.m_Value, St.m_Supported, St.m_Age
                                , St.m_bForced ? "; sent back to its animation by the time limit (not settled)" : "", 10);
                            std::fflush(stdout); St.m_bAssistLogged = true;
                            HandOverToAnimation(Ent, R, Skin, T, pParent, W1);
                            R.m_bActive = false; R.m_bReaction = false;
                        }
                    }
                }
            }

            // KD5 get-up (contract v2 7.8; physical/xanimation_get_up.h): fallen (hips more than half down) and still for 0.5 s, with a get-up clip
            // for how it lies: the character is laid along the body, the ragdoll hands over to the clip (blended) and it plays once
            if (pAnim && pParent == nullptr && (!R.m_GetUpFaceDown.empty() || !R.m_GetUpFaceUp.empty()) && R.m_NvDrop > 0.5f && St.m_pSD && St.m_pSD->m_LookAt.valid())
            {
                St.m_DownStill = R.m_NvFall < 0.15f ? St.m_DownStill + pGame->m_Time.m_DeltaTime : 0.0f;
                if (St.m_DownStill >= 0.5f && TryGetUp(Ent, R, Skin, *pAnim, T, St)) return;
            }
            // the entity follows the hips across the ground
            const auto Hips = xlioncore::physics::RagdollRootBody(*R.m_pRuntime, 1.0f);
            if (pParent == nullptr && St.m_Lead.empty() && !(pAnim && (pAnim->m_bFullBodyIK || pAnim->m_bCollide) && R.m_bSupported && !St.m_bFellLimp)) { T.m_Position.m_X = Hips.m_P.m_X + St.m_Offset.m_X; T.m_Position.m_Z = Hips.m_P.m_Z + St.m_Offset.m_Z; }

            // the gate's numbers over the first 4 s
            if (St.m_bReported) return;
            St.m_T += pGame->m_Time.m_DeltaTime;
            xlioncore::physics::ragdoll_stats S; xlioncore::physics::RagdollStats(*R.m_pRuntime, S);
            St.m_Anchor.push_back(S.m_MaxAnchor);
            // no energy made: KE <= (at the switch + the drop's m g h) + 10 % + 1 J (test_ragdoll_runtime.cpp's bound: the 1 J keeps a still start's
            // millijoules from reading as a ratio)
            const float Bound = 1.1f * (St.m_KE0 + St.m_Mass * 9.81f * (St.m_Y0 - S.m_ComY)) + 1.0f;
            if (S.m_KE > Bound && St.m_WorstEnergy <= 1.0f && R.m_Tracking <= 0)      // (a tracking ragdoll is powered: the bound is a limp one's)      // the moment it first makes energy: when, how much, which body
                std::printf("[Ragdoll] entity 0x%llX makes energy at %.3f s: KE %.1f J > bound %.1f J, fastest body %d at %.2f m/s, anchors %.1f mm\n"
                    , (unsigned long long)Ent.m_Value, St.m_T, S.m_KE, Bound, S.m_iFastest, S.m_MaxSpeed, 1000 * S.m_MaxAnchor), std::fflush(stdout);
            St.m_WorstEnergy = std::max(St.m_WorstEnergy, S.m_KE / Bound);
            const bool bRest = S.m_nAwake == 0 || S.m_MaxSpeed < 2 * St.m_Sleep;
            if (bRest && St.m_RestAt < 0) St.m_RestAt = St.m_T;
            if (!bRest && S.m_MaxSpeed > 4 * St.m_Sleep) St.m_RestAt = -1;
            static const float s_SummaryS = xlionrender::Env("XLION_RAGDOLL_SUMMARY_S") ? float(std::atof(xlionrender::Env("XLION_RAGDOLL_SUMMARY_S"))) : 4.0f;     // (when the summary and scorecard are printed)
            if (St.m_T >= s_SummaryS)
            {
                auto A = St.m_Anchor; std::sort(A.begin(), A.end());
                std::printf("[Ragdoll] summary entity 0x%llX: anchors p95 %.2f mm max %.2f mm (%zu frames); energy <= %.2f of the bound (KE0 + m g h + 10 %% + 1 J); at rest %s%.2f s; awake %d/%d\n"
                    , (unsigned long long)Ent.m_Value, 1000 * A[std::min(A.size() - 1, A.size() * 95 / 100)], 1000 * A.back(), A.size(), St.m_WorstEnergy
                    , St.m_RestAt < 0 ? "NOT " : "", St.m_RestAt < 0 ? St.m_T : St.m_RestAt, S.m_nAwake, S.m_nBodies);
                if (St.m_nTrack) std::printf("[Ragdoll] tracking entity 0x%llX: gain %.1f, %s, joints from the animation rms %.2f deg, worst %.2f deg; bodies in the world rms %.2f deg (%d frames); root assist %.2f, used %.3f x M g\n"
                    , (unsigned long long)Ent.m_Value, R.m_Tracking, R.m_bSupported ? "supported" : "unsupported", std::sqrt(St.m_TrackSum / St.m_nTrack), St.m_TrackMax, std::sqrt(St.m_TrackSumW / St.m_nTrack), St.m_nTrack
                    , R.m_RootAssist, R.m_pRuntime ? xlioncore::physics::RagdollRootAssistUsed(*R.m_pRuntime) : 0.0f);
                std::fflush(stdout);
                if (St.m_nBodyErr)
                {
                    auto V = St.m_BodyErr; std::sort(V.begin(), V.end(), [](auto& a, auto& b) { return a.second > b.second; });
                    std::printf("[Ragdoll] body error entity 0x%llX (rms deg vs the animation, relative to the hips):", (unsigned long long)Ent.m_Value);
                    for (const auto& [Bone, S2] : V) std::printf(" bone%d %.1f", Bone, std::sqrt(S2 / St.m_nBodyErr) * 57.29578);
                    double All = 0; for (const auto& e : V) All += e.second; All = std::sqrt(All / (double(V.size()) * St.m_nBodyErr)) * 57.29578;
                    std::printf("\n[Ragdoll] scorecard entity 0x%llX: every body %.1f deg rms, worst bone%d %.1f deg; hips drift mean %.2f m, max %.2f m (%d frames); G-MPJPE %.0f mm, MPJPE %.0f mm, worst G %.0f mm - %s (PHC: fails above 500 mm)\n"
                        , (unsigned long long)Ent.m_Value, All, V.empty() ? -1 : V[0].first, V.empty() ? 0.0 : std::sqrt(V[0].second / St.m_nBodyErr) * 57.29578, St.m_DriftSum / St.m_nBodyErr, St.m_DriftMax, St.m_nBodyErr
                        , 1000 * St.m_GSum / St.m_nBodyErr, 1000 * St.m_RSum / St.m_nBodyErr, 1000 * St.m_GMax, St.m_GMax > 0.5f ? "FAILED" : "success");
                    if (St.m_KneeN) for (int lg = 0; lg < 2; ++lg) { auto a = St.m_KneeAx[lg]; a.Normalize(); auto l = St.m_KneeLong[lg]; l.Normalize(); std::printf("[Ragdoll] knee %d axis in the shin's frame %.3f %.3f %.3f, long axis %.3f %.3f %.3f\n", lg, a.m_X, a.m_Y, a.m_Z, l.m_X, l.m_Y, l.m_Z); }
                    if (St.m_nStepAcc) std::printf("[Ragdoll] step shake entity 0x%llX: body-steps with acceleration off its target's > 2 mm/step^2 %.0f/1000, > 5 mm %.1f/1000; mean %.2f mm, worst %.1f mm (bone %d at %.2f s); > 5 mm per half second:", (unsigned long long)Ent.m_Value, 1000.0 * double(St.m_nStepShake) / double(St.m_nStepAcc), 1000.0 * double(St.m_nStepShake5) / double(St.m_nStepAcc), 1000.0 * St.m_StepAccSum / double(St.m_nStepAcc), 1000.0 * St.m_StepAccMax, St.m_StepAccBone, St.m_StepAccAge); if (St.m_nStepAcc) { for (auto h : St.m_StepShakeHist) std::printf(" %u", h); std::printf("; by bone (touching):"); for (int bo = 0; bo < 64; ++bo) if (St.m_ShakeBone[std::size_t(bo)]) std::printf(" %d:%u(%u)", bo, St.m_ShakeBone[std::size_t(bo)], St.m_ShakeBoneC[std::size_t(bo)]); std::printf("; target jolts > 3 cm/step^2 by bone:"); for (int bo = 0; bo < 64; ++bo) if (St.m_TgtJolt[std::size_t(bo)]) std::printf(" %d:%u", bo, St.m_TgtJolt[std::size_t(bo)]); std::printf("\n"); }
                    if (St.m_nTimeErr) std::printf("[Ragdoll] timing entity 0x%llX: body vs the animation's time mean %.0f ms, max %.0f ms; falls %d\n", (unsigned long long)Ent.m_Value, 1000 * St.m_TimeErrSum / St.m_nTimeErr, 1000 * St.m_TimeErrMax, St.m_nFalls);
                    std::fflush(stdout);
                }
                St.m_bReported = true;
            }
        }

        // KD5: the clip for how the body lies, the character laid along it (its hips under the ragdoll's, turned so the clip's first pose's
        // hips->head lies along the body's), the ragdoll handed over to the clip and the clip requested once. False: no clip for it (it stays down)
        bool TryGetUp( const xecs::component::entity& Ent, ragdoll& R, const skinned_mesh& Skin, animation& A, xlioncore::transform& T, entity_state& St ) noexcept
        {
            using namespace xlioncore::resources;
            const auto& S = *St.m_pSD; const int nB = int(S.m_Parent.size());
            std::vector<xanimation::rigid> Now(static_cast<std::size_t>(nB)), Fill(static_cast<std::size_t>(nB), St.m_E);      // (not size_t(nB): that declares a function)
            xlioncore::physics::PoseRagdoll(*R.m_pRuntime, S.view(), 1.0f, Fill, Now);
            const int Hb = S.m_Warp.m_Hips >= 0 ? S.m_Warp.m_Hips : 0, Hd = S.m_LookAt.m_Head;
            // the body's front: the rest forward carried by the hips' rotation since the rest
            xanimation::details::rigid_worlds Wr; xanimation::details::Worlds(S.view(), S.m_Rest, Wr);
            const auto Front = Now[std::size_t(Hb)].m_Q * (Wr.m_R[std::size_t(Hb)].ConjugateCopy() * S.m_LookAt.m_Forward);
            const bool bDown = xanimation::IsFaceDown(Front);
            const std::string& Name = bDown ? R.m_GetUpFaceDown : R.m_GetUpFaceUp;
            if (Name.empty()) return false;
            const std::uint64_t Pkg = A.m_Package.m_Instance.m_Value;
            auto* pPkg = Pkg ? static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, Pkg)) : nullptr;
            const int iClip = pPkg ? pPkg->findClipIndex(xstrtool::CRC32(Name)) : -1;
            if (iClip < 0) { std::printf("[GetUp] entity 0x%llX: no clip '%s' in its Animation's package: it stays down%c", (unsigned long long)Ent.m_Value, Name.c_str(), 10); std::fflush(stdout); St.m_DownStill = -1e9f; return false; }
            xanimation::pose P0, Scratch;
            if (!xanimation::SampleClip(S, *pPkg, iClip, 0.0f, false, P0, Scratch)) return false;
            xanimation::details::rigid_worlds Wc; xanimation::details::Worlds(S.view(), P0, Wc);
            const float Yaw = xanimation::GetUpYaw(Now[std::size_t(Hd)].m_P - Now[std::size_t(Hb)].m_P, Wc.m_P[std::size_t(Hd)] - Wc.m_P[std::size_t(Hb)]);
            const xmath::fquat Q(0.0f, std::sin(0.5f * Yaw), 0.0f, std::cos(0.5f * Yaw));
            const auto ClipHips = Q * (Wc.m_P[std::size_t(Hb)] * St.m_Scale);
            T.m_Rotation = Q;
            T.m_Position = xmath::fvec3(Now[std::size_t(Hb)].m_P.m_X - ClipHips.m_X, St.m_E.m_P.m_Y, Now[std::size_t(Hb)].m_P.m_Z - ClipHips.m_Z);
            std::printf("[GetUp] entity 0x%llX: down %.1f s, face %s: '%s' (clip %d), turned %.0f deg%c", (unsigned long long)Ent.m_Value, St.m_DownStill, bDown ? "down" : "up", Name.c_str(), iClip, Yaw * 57.29578f, 10);
            std::fflush(stdout);
            std::vector<xanimation::rigid> W0, W1;
            if (AnimatedWorlds(Skin, &A, xanimation::rigid{ T.m_Position, T.m_Rotation }, St.m_Scale, 0, W0, W1)) HandOverToAnimation(Ent, R, Skin, T, nullptr, W1);
            A.m_ClipName = Name; A.m_RequestHash = 0; A.m_bOneShot = true; A.m_bPlaying = true;
            R.m_bActive = false; R.m_bReaction = false; R.m_bGettingUp = true;
            return true;
        }

        // The entity's world frame and scale: its Transform for a root, the pose the transform system left in its Parent for a child
        static xanimation::rigid WorldFrame( const xlioncore::transform& T, const xecs::component::parent* pParent, float& Scale ) noexcept
        {
            if (pParent == nullptr) { Scale = T.m_Scale.m_X; return { T.m_Position, T.m_Rotation }; }
            Scale = pParent->m_WorldScale[0];
            return { xmath::fvec3(pParent->m_WorldPosition[0], pParent->m_WorldPosition[1], pParent->m_WorldPosition[2])
                   , xmath::fquat(pParent->m_WorldRotation[0], pParent->m_WorldRotation[1], pParent->m_WorldRotation[2], pParent->m_WorldRotation[3]) };
        }

        // R3b' return to cheap without a pop: the ragdoll's last two captures as local poses become the Animation's starting point, which then
        // eases into the clip over 0.3 s (the poser's inertialization: anim_poser::HandOver). Animated: this frame's animated world rigid frames
        // (the bones the ragdoll does not own keep them).
        void HandOverToAnimation( const xecs::component::entity& Ent, const ragdoll& R, const skinned_mesh& Skin, const xlioncore::transform& T, const xecs::component::parent* pParent, std::span<const xanimation::rigid> Animated ) noexcept
        {
            using namespace xlioncore::resources;
            auto* pAnimSys = findSystem<animation_system>();
            auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<const xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            const auto* pGame = xlioncore::game::From(getGameMgr());
            if (pAnimSys == nullptr || pSkel == nullptr || pGame == nullptr || R.m_pRuntime == nullptr) return;
            auto& S = m_Skeletons[pSkel];
            const auto n = std::size_t(S.m_Parent.size());
            if (n == 0 || Animated.size() != n) return;
            float Es = 1; const auto E = WorldFrame(T, pParent, Es);
            std::vector<xanimation::rigid> W(n); std::vector<float> Sc(n, Es);
            xanimation::pose Cur = m_P1, Prev = m_P1;       // (the scales: the animation's)
            if (Cur.count() != int(n)) return;
            xlioncore::physics::PoseRagdoll(*R.m_pRuntime, S.view(), 1.0f, Animated, W); xanimation::LocalFromRigidWorlds(S.view(), W, Sc, E, Es, Cur);
            const std::vector<xanimation::rigid> W1 = W;
            xlioncore::physics::PoseRagdoll(*R.m_pRuntime, S.view(), 0.0f, Animated, W); xanimation::LocalFromRigidWorlds(S.view(), W, Sc, E, Es, Prev);
            {   // C91: the fastest-turning bones over the last physics step - world rate, local rate (what the hand-over carries), the parent's world rate
                const float Inv = 57.29578f / std::max( pGame->m_Time.m_FixedDeltaTime, 1e-4f );
                auto Ang = []( const xmath::fquat& A, const xmath::fquat& B ) { return 2 * std::acos( std::min( 1.0f, std::abs( A.Dot( B ) ) ) ); };
                int Top[3] = { -1, -1, -1 }; float TopL[3] = { 0, 0, 0 };
                for( int b = 0; b < int( n ); ++b )
                {
                    const float l = Ang( Cur.m_Rotation[b], Prev.m_Rotation[b] );
                    for( int k = 0; k < 3; ++k ) if( l > TopL[k] ) { for( int q = 2; q > k; --q ) { TopL[q] = TopL[q - 1]; Top[q] = Top[q - 1]; } TopL[k] = l; Top[k] = b; break; }
                }
                for( int k = 0; k < 3 && Top[k] >= 0; ++k )
                {
                    const int b = Top[k], p = S.m_Parent[std::size_t( b )];
                    std::printf( "[HandOverSpin] entity 0x%llX: bone %d (parent %d): local %.0f deg/s, world %.0f deg/s, parent world %.0f deg/s%c", (unsigned long long)Ent.m_Value, b, p,
                                 TopL[k] * Inv, Ang( W1[std::size_t( b )].m_Q, W[std::size_t( b )].m_Q ) * Inv, p >= 0 ? Ang( W1[std::size_t( p )].m_Q, W[std::size_t( p )].m_Q ) * Inv : 0.0f, 10 );
                }
                std::fflush( stdout );
            }
            pAnimSys->m_Poser.HandOver(Ent.m_Value, pSkel, Cur, Prev, pGame->m_Time.m_FixedDeltaTime, 0.3f);
        }

        // The animated world rigid bone frames of a character played at E (its frame) and Scale: now (W1) and Dtb back (W0); the rest pose
        // when it has no clip. False: its skin or skeleton is not loaded.
        void PlanSteps(const xanimation::skeleton_data& S, const animation& A, const xanimation::rigid& E, float Scale, const xmath::fmat4& L2W
                      , std::array<xanimation::ground_contact, 4>& G, std::size_t nG) noexcept
        {
            const std::uint64_t PkgId = A.m_Package.empty() ? 0 : A.m_Package.m_Instance.m_Value;
            auto* pPkg = PkgId ? static_cast<xanim_package::anim_package*>(xlioncore::resources::GetResource(anim_package_type_guid_v.m_Value, PkgId)) : nullptr;
            if (pPkg == nullptr) return;
            PlanFootSteps(*m_pPlanner, m_pFrameLoop->m_bDown, S, A, *pPkg, E, Scale, L2W, G, nG, m_FlFeet, m_FlSoles, m_P1, m_FlDt
                , [&](const xmath::fvec3& O, const xmath::fvec3& Dv, float& Y) { const auto H = xlioncore::physics::CastGroundClosest(getGameMgr(), O, Dv); if (H.m_bHit) Y = H.m_Point.m_Y; return H.m_bHit; });
        }

        static const xanimation::frame_loop_params& FlParams(void) noexcept     // (R211: the frame loop's knobs, as the Animation's FullBodyIK reads them - XLION_ANIM_MUSCLE_DEGS)
        {
            static const xanimation::frame_loop_params P = [] { xanimation::frame_loop_params p; if (const char* e = xlionrender::Env("XLION_ANIM_MUSCLE_DEGS"); e && *e) p.m_MuscleDegS = float(std::atof(e)); if (const char* e = xlionrender::Env("XLION_ANIM_FLAT_STANCE"); e && *e) p.m_FlatStance = float(std::atof(e)); if (const char* e = xlionrender::Env("XLION_ANIM_FL_TRACE"); e && *e == '1') p.m_bTrace = true; if (const char* e = xlionrender::Env("XLION_ANIM_PELVIS_PLAN"); e && *e == '1') p.m_bPelvisPlan = true; if (const char* e = xlionrender::Env("XLION_ANIM_HOLD_PLANTED"); e && *e == '1') p.m_bHoldPlanted = true; return p; }();
            return P;
        }
        // (R211: the IK's feet from the ragdoll's own foot shapes - per leg the foot's height over its shapes' lowest point, the foot box's corners,
        // its round shapes, its toes' points. Shared by the tracking frame and the activation: the first pose must stand on them too - 2026-12-03 night)
        void FootShapes( entity_state& St, std::uint64_t EntV ) noexcept
        {
            if (!St.m_FlFeet.empty() || !St.m_pGraph || !St.m_pSD || !St.m_pSD->m_Warp.valid()) return;
            {   // R211: the IK stands the feet where the RAGDOLL's feet stand - the lowest point of the foot body's collision shapes, not the
                // mesh's sole (the mesh's height put the foot box ~into the floor: the floor flipped the feet 75 deg off the animation)
                const auto& SD = *St.m_pSD; const auto& G = *St.m_pGraph;
                xanimation::details::rigid_worlds Wr; xanimation::details::Worlds(SD.view(), SD.m_Rest, Wr);
                for (std::size_t l = 0; l < SD.m_Warp.m_Legs.size(); ++l)
                {
                    const int f = SD.m_Warp.m_Legs[l].m_Foot; float Low = 1e30f;
                    for (const auto& B : G.m_Bodies) if (B.m_Bone == f)
                    {
                        const xanimation::rigid Bw{ Wr.m_P[f], Wr.m_R[f] }; const auto Body = Bw * B.m_BoneToBody;
                        for (const auto& Sh : B.m_Shapes)     // (the soles: the foot box even when only spheres touch - its hull holds them)
                        {
                            const auto Lr = Body * Sh.m_Local;
                            struct { xanimation::rigid R; xmath::fvec3 Apply(const xmath::fvec3& v) const noexcept { return R.m_P + R.m_Q * v; } } L{ Lr };
                            if (Sh.m_Kind == xanimation::shape_kind::BOX && St.m_FlSoles.size() == l)     // ponytail: the first box of the foot body; capsule/sphere feet keep the rest height
                            {
                                const auto Bl = B.m_BoneToBody * Sh.m_Local; std::array<xmath::fvec3, 8> C;
                                for (int c = 0; c < 8; ++c) C[std::size_t(c)] = Bl.m_P + Bl.m_Q * xmath::fvec3((c & 1 ? 1 : -1) * Sh.m_HalfExtents.m_X, (c & 2 ? 1 : -1) * Sh.m_HalfExtents.m_Y, (c & 4 ? 1 : -1) * Sh.m_HalfExtents.m_Z);
                                St.m_FlSoles.push_back(C);
                            }
                            if (!Sh.m_bCollide) continue;
                            if (St.m_FlBalls.size() <= l) St.m_FlBalls.resize(l + 1);
                            if (Sh.m_Kind != xanimation::shape_kind::BOX)
                            {   const auto Bl = B.m_BoneToBody * Sh.m_Local; for (int c = -1; c <= 1; c += 2) St.m_FlBalls[l].push_back({ Bl.m_P + Bl.m_Q * xmath::fvec3(0, c * Sh.m_HalfSegment, 0), Sh.m_Radius }); }
                            if (Sh.m_Kind == xanimation::shape_kind::BOX)
                                for (int c = 0; c < 8; ++c) Low = std::min(Low, L.Apply(xmath::fvec3((c & 1 ? 1 : -1) * Sh.m_HalfExtents.m_X, (c & 2 ? 1 : -1) * Sh.m_HalfExtents.m_Y, (c & 4 ? 1 : -1) * Sh.m_HalfExtents.m_Z)).m_Y);
                            else for (int c = -1; c <= 1; c += 2) Low = std::min(Low, L.Apply(xmath::fvec3(0, c * Sh.m_HalfSegment, 0)).m_Y - Sh.m_Radius);
                        }
                    }
                    St.m_FlFeet.push_back(Low < 1e29f ? Wr.m_P[f].m_Y - Low : (l < SD.m_FootHeights.size() ? SD.m_FootHeights[l] : 0.0f));
                    if (St.m_FlToes.size() <= l) St.m_FlToes.resize(l + 1);
                    for (const auto& B : G.m_Bodies) if (B.m_Bone > f && SD.m_Parent[std::size_t(B.m_Bone)] == f)      // (the toe body: a body on a child of the foot)
                        for (const auto& Sh : B.m_Shapes)
                        {
                            if (!Sh.m_bCollide) continue;
                            const auto Bl = B.m_BoneToBody * Sh.m_Local;
                            if (Sh.m_Kind == xanimation::shape_kind::BOX) for (int c = 0; c < 8; ++c) St.m_FlToes[l].push_back({ Bl.m_P + Bl.m_Q * xmath::fvec3((c & 1 ? 1 : -1) * Sh.m_HalfExtents.m_X, (c & 2 ? 1 : -1) * Sh.m_HalfExtents.m_Y, (c & 4 ? 1 : -1) * Sh.m_HalfExtents.m_Z), 0.0f });
                            else for (int c = -1; c <= 1; c += 2) St.m_FlToes[l].push_back({ Bl.m_P + Bl.m_Q * xmath::fvec3(0, c * Sh.m_HalfSegment, 0), Sh.m_Radius });
                        }
                    std::printf("[RagdollIK] entity 0x%llX leg %zu: foot stands %.3f over its ragdoll shape's lowest point (the mesh's sole: %.3f)\n", (unsigned long long)EntV, l, St.m_FlFeet.back(), l < SD.m_FootHeights.size() ? SD.m_FootHeights[l] : -1.0f);
                }
            }
        }

        bool AnimatedWorlds( const skinned_mesh& Skin, const animation* pAnim, const xanimation::rigid& Ein, float Scale, float Dtb
                           , std::vector<xanimation::rigid>& W0, std::vector<xanimation::rigid>& W1 ) noexcept
        {
            using namespace xlioncore::resources;
            auto E = Ein; E.m_P.m_Y += m_PelvisOff;     // (the pelvis offset: the whole pose, the foot placement then fits each foot to its ground)
            // ROOT TURN CAP (record item 146): the ragdoll's targets are placed with the character's frame; at a reversal it turned up to 180 deg in a step
            // and every body's target swung 20-95 cm at once (item 145). The frame the targets use turns at most XLION_ANIM_TARGET_TURN deg/s toward the
            // character's (0: off) - a turn is spread over steps instead of yanking the whole body. Logged when it holds back more than 20 deg.
            {   static const float s_Turn = [] { const char* e = xlionrender::Env("XLION_ANIM_TARGET_TURN"); return e && *e ? float(std::atof(e)) : 0.0f; }();
                if (s_Turn > 0 && pAnim)
                {   auto& Tq = m_TargetTurn[pAnim];
                    if (!Tq.second) { Tq.first = E.m_Q; Tq.second = true; }
                    else
                    {   const float Dot = std::min(1.0f, std::fabs(xmath::fquat::Dot(Tq.first, E.m_Q))), Ang = 2.0f * std::acos(Dot), Mx = s_Turn * 3.14159265f / 180.0f * std::max(Dtb, 1e-4f);
                        if (Ang > Mx) { if (Ang - Mx > 0.35f) std::printf("[TargetTurn] the frame turned %.0f deg in a step: held to %.1f%c", Ang * 57.2958f, Mx * 57.2958f, 10); Tq.first = Tq.first.Slerp(E.m_Q, Mx / Ang).NormalizeSafeCopy(); }
                        else Tq.first = E.m_Q;
                    }
                    E.m_Q = Tq.first;
                }
            }
            const float Floor0 = Ein.m_P.m_Y;           // (the capsule's own floor)
            auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<const xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            if (pSkel == nullptr) return false;
            const int nB = int(pSkel->getBones().size());
            auto& S = m_Skeletons[pSkel];
            if (int(S.m_Parent.size()) != nB) S = xanimation::MakeSkeleton(*pSkel);
            auto Sample = [&](float Back, xanimation::pose& P)
            {
                const std::uint64_t Pkg = pAnim == nullptr ? 0 : pAnim->m_Package.empty() ? pGeom->getAnimationRef().m_Instance.m_Value : pAnim->m_Package.m_Instance.m_Value;
                auto* pPkg = Pkg ? static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, Pkg)) : nullptr;
                if (pPkg && pAnim->m_Clip >= 0 && pAnim->m_Clip < int(pPkg->getClips().size()) && int(pPkg->getBoneNameHashes().size()) == nB)
                {
                    const auto& C = pPkg->getClips()[std::size_t(pAnim->m_Clip)];
                    const float Len = C.m_FPS > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 0.0f;
                    float t = pAnim->m_Time + m_TimeShift - (pAnim->m_bPlaying ? Back * pAnim->m_Speed : 0.0f);     // (m_TimeShift: R135's search around the clock)
                    if (Len > 0) t = pAnim->m_bLoop ? t - Len * std::floor(t / Len) : std::clamp(t, 0.0f, Len);
                    xanimation::pose Scratch;
                    if (xanimation::SampleClip(S, *pPkg, pAnim->m_Clip, t, pAnim->m_bMirror, P, Scratch)) return;
                }
                P = S.m_Rest;
            };
            Sample(Dtb, m_P0); Sample(0, m_P1);
            // TARGET INERTIALIZATION (Tomas 2026-12-04 08:31Z 'fast twitching'; record item 144): the ragdoll tracked the RAW clip - at a motion-matching
            // jump (a new clip, or a new time in it) its targets popped 20-95 cm in one physics step (the target cap's log: 150-300 clips a lane) while
            // the drawn pose eases in over 0.3 s. The same hand-over here: at a jump, the offset from the pose the ragdoll was given to the new one, per
            // bone (rotation and position), fading out over XLION_ANIM_TARGET_INERT s (smootherstep; 0: off) - the targets never jump.
            {   static const float s_Inert = [] { const char* e = xlionrender::Env("XLION_ANIM_TARGET_INERT"); return e && *e ? float(std::atof(e)) : 0.5f; }();     // (ON, 0.5 s, record 203-204: target pops on flat 68 -> 0-8 a minute, buzz 45 -> 6-9)
                if (s_Inert > 0 && pAnim && m_P1.count() == nB && m_P0.count() == nB)
                {   auto& In = m_TargetInert[pAnim];
                    const auto Now = std::chrono::steady_clock::now();
                    // (v2, item 203: the jump is measured on the frame's OWN pose only (m_bPelvisMeasure) - the 16 step poses of a frame each overwrote m_Last, so
                    //  the offset was taken against a pose 16 ticks ahead; and each call fades by its own sample time (now + m_TimeShift), not the wall clock)
                    const bool bMain = m_bPelvisMeasure;
                    const bool bJump = bMain && In.m_Last.count() == nB && (pAnim->m_Clip != In.m_Clip || pAnim->m_MatchJumps != In.m_Jumps || pAnim->m_bMirror != In.m_bMirror);
                    if (bJump)
                    {   In.m_OffQ.resize(std::size_t(nB)); In.m_OffP.resize(std::size_t(nB));
                        for (int i = 0; i < nB; ++i) { In.m_OffQ[std::size_t(i)] = (In.m_Last.m_Rotation[std::size_t(i)] * m_P1.m_Rotation[std::size_t(i)].ConjugateCopy()).NormalizeSafeCopy(); In.m_OffP[std::size_t(i)] = In.m_Last.m_Position[std::size_t(i)] - m_P1.m_Position[std::size_t(i)]; }
                        In.m_At = Now; In.m_bActive = true; ++In.m_nJumps;
                    }
                    if (bMain) { In.m_Clip = pAnim->m_Clip; In.m_Jumps = pAnim->m_MatchJumps; In.m_bMirror = pAnim->m_bMirror; }
                    if (In.m_bActive)
                    {   const float Tsamp = std::chrono::duration<float>(Now - In.m_At).count() + m_TimeShift / std::max(0.05f, pAnim->m_Speed);
                        const float u = std::clamp(Tsamp / s_Inert, 0.0f, 1.0f), w = 1.0f - u * u * u * (u * (u * 6.0f - 15.0f) + 10.0f);
                        if (bMain && std::chrono::duration<float>(Now - In.m_At).count() >= s_Inert) In.m_bActive = false;
                        else for (auto* pP : { &m_P0, &m_P1 })
                            for (int i = 0; i < nB; ++i)
                            {   pP->m_Rotation[std::size_t(i)] = (xmath::fquat::fromIdentity().Slerp(In.m_OffQ[std::size_t(i)], w) * pP->m_Rotation[std::size_t(i)]).NormalizeSafeCopy();
                                pP->m_Position[std::size_t(i)] = pP->m_Position[std::size_t(i)] + In.m_OffP[std::size_t(i)] * w; }
                    }
                    if (bMain) In.m_Last = m_P1;
                }
            }
            {   // LEAN (Tomas 2026-12-05 01:04 UTC+8 'have the needed leanings... probably procedural'; record item 174; iStep's move leaning, Legs Animator's
                // stability tilt): the spine leans INTO the carrier's acceleration - forward/back when it speeds up or brakes, sideways into a turn (v x turn
                // rate is that same acceleration). The turn sensor read chest roll against lateral acceleration at correlation ~0: none. The capsule's
                // physics velocity, differentiated and smoothed (0.15 s), x XLION_ANIM_LEAN deg per m/s^2 (=k,max deg; 0: off), through a critically damped
                // spring (0.12 s), shared over the SPINE bones (each turns its share; the chest gets the sum). Before the legs: the feet stay where they are
                static const std::array<float, 2> s_Lean = [] { std::array<float, 2> v{ 15.0f, 20 }; if (const char* e = xlionrender::Env("XLION_ANIM_LEAN"); e && *e) std::sscanf(e, "%f,%f", &v[0], &v[1]); return v; }();
                if (s_Lean[0] > 0 && pAnim && pAnim->m_bCarried && m_P1.count() == nB && m_P0.count() == nB)
                {   auto& Ln = m_Lean[pAnim];
                    if (m_bPelvisMeasure)
                    {   const float dt = std::clamp(m_FlDt, 1e-4f, 0.05f); const auto V = pAnim->m_CarrierVelocity;
                        if (!Ln.m_bInit) { Ln.m_V = V; Ln.m_bInit = true; }
                        const auto Araw = (V - Ln.m_V) * (1.0f / dt); Ln.m_V = V;
                        const float a = 1.0f - std::exp(-dt / 0.15f); Ln.m_A = Ln.m_A + (xmath::fvec3(Araw.m_X, 0, Araw.m_Z) - Ln.m_A) * a;
                        const auto Am = E.m_Q.ConjugateCopy() * Ln.m_A;     // (model frame: +Z forward, +X right)
                        const float Mx = s_Lean[1] * 0.01745329f, Pw = std::clamp(Am.m_Z * s_Lean[0] * 0.01745329f, -Mx, Mx), Rw = std::clamp(Am.m_X * s_Lean[0] * 0.01745329f, -Mx, Mx);
                        const float w = 2.0f / 0.12f;
                        Ln.m_Pv += (w * w * (Pw - Ln.m_P) - 2 * w * Ln.m_Pv) * dt; Ln.m_P += Ln.m_Pv * dt;
                        Ln.m_Rv += (w * w * (Rw - Ln.m_R) - 2 * w * Ln.m_Rv) * dt; Ln.m_R += Ln.m_Rv * dt;
                    }
                    if (std::fabs(Ln.m_P) + std::fabs(Ln.m_R) > 1e-4f)
                    {   const auto Ro = pSkel->getRoles(); std::vector<int> Sp;
                        if (int(Ro.size()) == nB) for (int i = 0; i < nB; ++i) if (Ro[std::size_t(i)] == std::uint8_t(xanimation::bone_slot::SPINE)) Sp.push_back(i);
                        if (!Sp.empty())
                        {   const float f = 1.0f / float(Sp.size());
                            const auto Dq = (xmath::fquat(xmath::fvec3(1, 0, 0), xmath::radian{ Ln.m_P * f }) * xmath::fquat(xmath::fvec3(0, 0, 1), xmath::radian{ -Ln.m_R * f })).NormalizeCopy();
                            for (auto* pP : { &m_P0, &m_P1 })
                            {   xanimation::details::rigid_worlds Wl; xanimation::details::Worlds(S.view(), *pP, Wl);
                                auto Cum = xmath::fquat::fromIdentity();
                                for (const int i : Sp)     // (the role order is the skeleton's: parents first)
                                {   const int pa = S.m_Parent[i]; const auto ParNew = pa >= 0 ? (Cum * Wl.m_R[std::size_t(pa)]).NormalizeCopy() : xmath::fquat::fromIdentity();
                                    const auto New = (Dq * Cum * Wl.m_R[std::size_t(i)]).NormalizeCopy();
                                    pP->m_Rotation[std::size_t(i)] = (ParNew.ConjugateCopy() * New).NormalizeCopy(); Cum = (Dq * Cum).NormalizeCopy(); }
                            }
                        }
                    }
                }
            }
            if (m_pReflex && m_pReflex->m_Weight > 0)     // D2: a reflex pose on the animation the ragdoll tracks (protect, flinch)
            {
                auto& Rig = m_ReflexRigs[pSkel];
                if (!Rig.m_bInit) { Rig.m_bInit = true; if (const auto Ro = pSkel->getRoles(); int(Ro.size()) == nB) Rig.m_Rig = xanimation::FindReflexRig(S.view(), Ro); }
                const auto ThreatModel = E.Inverse().m_Q * (m_pReflex->m_Threat - E.m_P) * (1.0f / std::max(Scale, 1e-6f));
                xanimation::look_at_state L0, L1;
                xanimation::ApplyReflexPose(S.view(), Rig.m_Rig, S.m_LookAt, m_P0, ThreatModel, m_pReflex->m_WeightPrev, m_pReflex->m_Params, L0);
                xanimation::ApplyReflexPose(S.view(), Rig.m_Rig, S.m_LookAt, m_P1, ThreatModel, m_pReflex->m_Weight, m_pReflex->m_Params, L1);
            }
            static const bool s_RawTarget = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_IK_RAW"); return e && *e == '1'; }();     // (R211's control run: the raw clip as the target)
            // Locomotion gate 4a (Tomas 2026-12-02 "it is dragging his feet"): with the capsule leading and no frame loop, the raw clip's soles dip into
            // the floor; the floor then rolled the foot box onto an edge (feet 70-80 deg off, dragged 30-55 cm). Limb-local, exact: each leg's ankle
            // is raised by what its lowest sole point (heel or ball) would sink under the ground below it, the thigh and shin reach it (two-bone),
            // the foot keeps the clip's turn. Nothing else moves: no pins, no pelvis, no root.
            static const int s_LegMode = [] { const char* e = xlionrender::Env("XLION_ANIM_LEG_SOLVE"); return e && *e ? std::atoi(e) : 3; }();
            static const bool s_LegSolve = s_LegMode == 1 || s_LegMode == 2;     // (the old lift: 1, 2 debug - it lifted the foot box and the feet floated)
            {   // HIPS OVER THE FEET (Legs Animator study item 7, its 'StabilizeCenterOfMass 0.45'; record item 183): the hips move by the mean offset of the
                // held feet from the clip's feet (x 0.45; x 0.5 while moving), smoothed by a critically damped spring (0.25 s) - the body stands over
                // where its feet really are, not where the clip put them. XLION_ANIM_HIPS_COM = share (0: off)
                static const float s_Com = [] { const char* e = xlionrender::Env("XLION_ANIM_HIPS_COM"); return e && *e ? float(std::atof(e)) : 0.0f; }();
                if (s_Com > 0 && pAnim && S.m_Warp.valid() && m_P1.count() == nB && m_P0.count() == nB)
                {   auto& C = m_Com[pAnim];
                    if (m_bPelvisMeasure)
                    {   const float dt = std::clamp(m_FlDt, 1e-4f, 0.05f); xmath::fvec3 Sum(0, 0, 0); int n = 0;
                        if (auto It = m_FootEase.find(pAnim); It != m_FootEase.end()) for (const auto& Fq : It->second) if (Fq.m_LastShift.LengthSq() > 0) { Sum = Sum + Fq.m_LastShift; ++n; }
                        const float Mv = pAnim->m_Move.Length() > 0.1f ? 0.5f : 1.0f;
                        const xmath::fvec3 Want = n ? Sum * (s_Com * Mv / float(n)) : xmath::fvec3(0, 0, 0);
                        const float w = 2.0f / 0.25f; C.m_V = C.m_V + ((Want - C.m_Off) * (w * w) - C.m_V * (2 * w)) * dt; C.m_Off = C.m_Off + C.m_V * dt;
                    }
                    if (C.m_Off.LengthSq() > 1e-8f)
                    {   const auto Dm = E.m_Q.ConjugateCopy() * (C.m_Off * (1.0f / std::max(Scale, 1e-6f)));     // (world -> model)
                        const int h = S.m_Warp.m_Hips; const int ph = S.m_Parent[h];
                        for (auto* pP : { &m_P0, &m_P1 })
                        {   xanimation::details::rigid_worlds Wh; xanimation::details::Worlds(S.view(), *pP, Wh);
                            const auto ParR = ph >= 0 ? Wh.m_R[std::size_t(ph)] : xmath::fquat::fromIdentity();
                            pP->m_Position[std::size_t(h)] = pP->m_Position[std::size_t(h)] + ParR.ConjugateCopy() * xmath::fvec3(Dm.m_X, 0, Dm.m_Z); }
                    }
                }
            }
            if (!m_pFrameLoop && s_LegMode == 3 && pAnim && pAnim->m_bCollide && S.m_Warp.valid() && !s_RawTarget)
            {   // FOOT PLACEMENT (Tomas 2026-12-02 17:46Z "it should make sure that the feet lands flat on top of whatever place it is"): the clip
                // walks on the capsule's floor (y of the capsule's feet). Each foot is moved by how far the ground under IT is from that floor -
                // the highest of the ground under its heel and under its ball, so it never sinks into an edge - and, while the clip has the foot
                // down, its sole is turned flat onto the ground's slope. On a flat floor nothing changes: the clip as it is (no clearance tricks).
                const xmath::fmat4 L2W(xmath::fvec3(Scale, Scale, Scale), E.m_Q, E.m_P); const auto W2Lm = L2W.InverseSRT();
                auto& Soles = m_LegSoles[pSkel];
                if (Soles.empty())
                {
                    xanimation::details::rigid_worlds Wr; xanimation::details::Worlds(S.view(), S.m_Rest, Wr);
                    float Lo = 1e30f; for (const auto& p : Wr.m_P) Lo = std::min(Lo, p.m_Y);
                    for (const auto& Lg : S.m_Warp.m_Legs)
                    {
                        leg_sole Ls; const int f = Lg.m_Foot; Ls.m_RestQ = Wr.m_R[f]; Ls.m_Heel = Wr.m_R[f].ConjugateCopy() * xmath::fvec3(0, Lo - Wr.m_P[f].m_Y, 0);
                        for (int b = f + 1; b < nB; ++b) if (S.m_Parent[b] == f) { Ls.m_Toe = b; Ls.m_Ball = Wr.m_R[b].ConjugateCopy() * xmath::fvec3(0, Lo - Wr.m_P[b].m_Y, 0); break; }
                        Soles.push_back(Ls);
                    }
                }
                const float Floor = E.m_P.m_Y;
                for (auto* pP : { &m_P0, &m_P1 })     // (both poses: the one a step back too - else the raise reads as an upward speed at activation and in the feed-forward)
                for (std::size_t l = 0; l < S.m_Warp.m_Legs.size() && l < Soles.size(); ++l)
                {
                    auto& P = *pP; xanimation::details::rigid_worlds W; xanimation::details::Worlds(S.view(), P, W);
                    const auto& Lg = S.m_Warp.m_Legs[l]; const auto& Ls = Soles[l];
                    const auto Heel = L2W.TransformPosition(W.m_P[Lg.m_Foot] + W.m_R[Lg.m_Foot] * Ls.m_Heel);
                    const auto Ball = Ls.m_Toe >= 0 ? L2W.TransformPosition(W.m_P[Ls.m_Toe] + W.m_R[Ls.m_Toe] * Ls.m_Ball) : Heel;
                    const auto Up = xmath::fvec3(0, 0.6f * Scale, 0), Down = xmath::fvec3(0, -1.2f * Scale, 0);
                    static const float s_GroundSphere = [] { const char* e = xlionrender::Env("XLION_ANIM_GROUND_SPHERE"); return e && *e ? float(std::atof(e)) : 0.0f; }();
                    auto Smooth = [&](const xmath::fvec3& P, xlioncore::physics::ray_hit H) noexcept
                    {   // GROUND SPHERE (2026-12-03 night; Unreal FootPlacement sweeps a sphere, SweepRadius 5 cm): the ground height is where a ball of radius r rolling
                        // under the point would sit (its centre at the hit minus r) - it rises over an edge across r instead of jumping a step height in one
                        // frame (the target foot jumped 13-20 cm at step edges). The rays keep the normals. XLION_ANIM_GROUND_SPHERE=r m (0: off; 2026-12-03 night: 0.05 no gain - it rounds only the last r of an edge, a 15 cm step still jumps 10 cm, and reads 5 mm low)
                        if (s_GroundSphere <= 0) return H;
                        const float r = s_GroundSphere * Scale; const auto Hs = xlioncore::physics::CastGroundSphere(getGameMgr(), P + Up, r, Down);
                        if (Hs.m_bHit) { H.m_bHit = true; H.m_Point.m_Y = (P + Up).m_Y + Down.m_Y * Hs.m_Fraction - r; }
                        return H;
                    };
                    // WALKABLE (2026-12-04, the player gym's 50 deg slope: the legs pushed 13 cm into ground the capsule refuses): a hit steeper than the
                    // walkable angle is a wall, not ground - the foot is not stood on it (Unreal's CharacterMovement WalkableFloorAngle). XLION_ANIM_WALKABLE_DEG (46: the
                    // controller's 45 deg SlopeLimit + 1; 90: off)
                    static const float s_WalkCos = [] { const char* e = xlionrender::Env("XLION_ANIM_WALKABLE_DEG"); return std::cos((e && *e ? float(std::atof(e)) : 46.0f) * 0.01745329f); }();
                    xmath::fvec3 WallPush(0, 0, 0);     // (WALL PUSH, XLION_ANIM_WALL_PUSH=1: a sole point under an unwalkable surface is moved out of it, along the surface's level normal - the gym's 50 deg slope: feet 15 cm in it, 2026-12-04)
                    static const bool s_WallPush = [] { const char* e = xlionrender::Env("XLION_ANIM_WALL_PUSH"); return e && *e == '1'; }();
                    static const bool s_SlideFeet = [] { const char* e = xlionrender::Env("XLION_ANIM_SLIDE_FEET"); return !(e && *e == '0'); }();     // (sliding on a too-steep slope: the feet stand on it - else they sink into it, the gym's 50 deg slope 15 cm; 2026-12-04)
                    const bool bAnyGround = s_SlideFeet && pAnim && pAnim->m_bCarriedSliding;
                    const auto Walk = [&](xlioncore::physics::ray_hit H, const xmath::fvec3& Sole) noexcept {
                        if (H.m_bHit && H.m_Normal.m_Y < s_WalkCos && !bAnyGround)
                        {
                            const float h = H.m_Point.m_Y - Sole.m_Y, nxz = std::hypot(H.m_Normal.m_X, H.m_Normal.m_Z);
                            if (s_WallPush && h > 0 && nxz > 1e-3f) { const float d = h * H.m_Normal.m_Y / nxz + 0.01f * Scale; const xmath::fvec3 P(H.m_Normal.m_X / nxz * d, 0, H.m_Normal.m_Z / nxz * d); if (P.LengthSq() > WallPush.LengthSq()) WallPush = P; }
                            H.m_bHit = false;
                        }
                        return H; };
                    const auto Hh = Smooth(Heel, Walk(xlioncore::physics::CastGroundClosest(getGameMgr(), Heel + Up, Down), Heel)), Hb = Smooth(Ball, Walk(xlioncore::physics::CastGroundClosest(getGameMgr(), Ball + Up, Down), Ball));
                    if (!Hh.m_bHit && !Hb.m_bHit) continue;     // (ponytail: no ground under it, no press relief either)
                    static const int s_GrawMode = [] { const char* e = xlionrender::Env("XLION_ANIM_GRAW_MODE"); return e && *e ? std::atoi(e) : 0; }();     // (item 216, stair flips: 0 max of heel/ball; 1 the heel's when it hit; 2 their mean when both hit)
                    float Graw = s_GrawMode == 1 && Hh.m_bHit ? Hh.m_Point.m_Y : s_GrawMode == 2 && Hh.m_bHit && Hb.m_bHit ? 0.5f * (Hh.m_Point.m_Y + Hb.m_Point.m_Y) : std::max(Hh.m_bHit ? Hh.m_Point.m_Y : -1e9f, Hb.m_bHit ? Hb.m_Point.m_Y : -1e9f);
                    int MemoState = -1;     // (the GRAW MEMO's answer for the trace: 0 hit, 1 moved, 2 miss)
                    {   // (GRAW MEMO, item 217: tools/leg_sample_flips.py - the stair flips were the ground HIT itself (249 of 249), the sample's heel moved
                        //  under 1 cm and its ball ray crossed a tread edge. A sample of the same anim time as one an earlier frame planned keeps that
                        //  ground unless the foot moved more than XLION_ANIM_GRAW_MEMO cm (0: off): once planned, a tick stays on its tread)
                        static const float s_Memo = [] { const char* e = xlionrender::Env("XLION_ANIM_GRAW_MEMO"); return e && *e ? float(std::atof(e)) * 0.01f : 0.0f; }();     // (cm the planned heel may drift before its ground is cast again; 0: off)
                        if (s_Memo > 0 && pAnim && Graw > -1e8f)
                        {   auto& V = m_GrawMemo[pAnim][std::min<std::size_t>(l, 3)]; const float Tk = pAnim->m_Time + m_TimeShift;
                            if (m_bPelvisMeasure && pP == &m_P1)     // (pruned on the frame's own pose only: the samples move m_Time themselves)
                            {   int& Fr = m_GrawMemoFrame[pAnim]; if (l == 0) ++Fr;
                                V.erase(std::remove_if(V.begin(), V.end(), [&](const graw_memo& M) { return M.m_Seen < Fr - 8; }), V.end()); }
                            if (V.size() >= 4096) V.clear();
                            graw_memo* pM = nullptr; float Best = 0.001f; for (auto& M : V) if (M.m_Clip == pAnim->m_Clip && M.m_bP1 == (pP == &m_P1) && std::fabs(M.m_T - Tk) < Best) { pM = &M; Best = std::fabs(M.m_T - Tk); }
                            { static int s_N[3] = {}; ++s_N[pM ? (std::hypot(Heel.m_X - pM->m_X, Heel.m_Z - pM->m_Z) < s_Memo * Scale ? 0 : 1) : 2]; if ((s_N[0] + s_N[1] + s_N[2]) % 20000 == 0) std::printf("[GrawMemo] hit %d moved %d miss %d size %zu anim %p" "\n", s_N[0], s_N[1], s_N[2], V.size(), (const void*)pAnim); }
                            MemoState = pM ? (std::hypot(Heel.m_X - pM->m_X, Heel.m_Z - pM->m_Z) < s_Memo * Scale ? 0 : 1) : 2;
                            if (pM && std::hypot(Heel.m_X - pM->m_X, Heel.m_Z - pM->m_Z) < s_Memo * Scale) { Graw = pM->m_G; pM->m_Seen = m_GrawMemoFrame[pAnim]; }
                            else if (pM) { pM->m_Seen = m_GrawMemoFrame[pAnim]; pM->m_G = Graw; pM->m_X = Heel.m_X; pM->m_Z = Heel.m_Z; }
                            else V.push_back({ pAnim->m_Clip, pP == &m_P1, Tk, Graw, Heel.m_X, Heel.m_Z, m_GrawMemoFrame[pAnim] });
                        }
                    }
                    float G = Graw, Wd = std::clamp(1.0f - (std::min(Heel.m_Y, Ball.m_Y) - Floor) / (0.04f * Scale), 0.0f, 1.0f);
                    xmath::fvec3 AimShift(0, 0, 0);     // (LAND AIM: the foot moved along the facing onto one surface)
                    static const bool s_LandAimOn = [] { const char* e = xlionrender::Env("XLION_ANIM_LAND_AIM"); return !(e && *e == '0'); }();     // (ON by default, Tomas 2026-12-03 01:43Z; within the planner's LOD below)
                    static const std::array<float, 2> s_Ease = [] { std::array<float, 2> v{ 0, 0 };     /* (OFF: measured 2026-12-03 night - ground eased down at 3000 cut stairs pops 33 -> 23 per step and step20 in-floor 6.0 -> 2.6 cm, but rubble got worse on 3 repeats (wedged 63 -> 102, slide 8 -> 19.5); at 1000 short kerbs got worse; easing up sank targets into steps; easing the turn sank the flat walk; swing-only did not help. XLION_ANIM_FOOT_EASE=3000,0 to try) */ if (const char* e = xlionrender::Env("XLION_ANIM_FOOT_EASE"); e && *e) std::sscanf(e, "%f,%f", &v[0], &v[1]); return v; }();
                    static const bool s_SwingLandOn = [] { const char* e = xlionrender::Env("XLION_ANIM_SWING_LAND"); return !(e && *e == '0'); }();     // (ON by default: Tomas 2026-12-03 01:43Z "the feet planer should be on... but it is an LOD thing")
                    const float wPlan = s_SwingLandOn ? AnimLodWeight(E.m_P) : 0.0f;     // (the step planner's share: the animation LOD weight)
                    const bool s_SwingLand = wPlan > 0;
                    { static int s_Said = 0; if (s_Said < 3 && m_bPelvisMeasure && pP == &m_P1) { ++s_Said; std::printf("[StepPlanner] weight %.2f: camera %.1f m away%c", wPlan, m_bEye ? (E.m_P - m_Eye).Length() : -1.0f, 10); } }     // (coverage: is it on in this run)
                    if (s_SwingLand && pAnim && Wd < 0.5f && !(pAnim->m_bCarried && std::hypot(pAnim->m_Move.m_X, pAnim->m_Move.m_Z) < 0.1f))     // (a carried character standing still: its paused clip may hold a heel up - no swing to plan, 2026-12-04)
                    {   // SWING TO THE LANDING (2026-12-03 night; Unreal FootPlacement plans the plant ahead, FinalIK Grounder blends): a swinging foot's ground
                        // goes from the ground it lifted off to the ground under where the clip lands it (its next FOOTSTEP event, the capsule carried there
                        // by the clip's root motion), smoothstep over the swing - not the ground under it NOW, which jumped a whole step height when its heel
                        // ray crossed an edge (the target foot jumped 13-20 cm in one physics step). Never under the ground it is over. XLION_ANIM_SWING_LAND=1
                        const std::uint64_t Pk = pAnim->m_Package.empty() ? 0 : pAnim->m_Package.m_Instance.m_Value;
                        auto* pPk = Pk ? static_cast<xanim_package::anim_package*>(xlioncore::resources::GetResource(anim_package_type_guid_v.m_Value, Pk)) : nullptr;
                        auto& Fe = m_FootEase[pAnim][std::min<std::size_t>(l, 3)];
                        if (pPk && pAnim->m_Clip >= 0 && pAnim->m_Clip < int(pPk->getClips().size()) && int(pPk->getBoneNameHashes().size()) == nB)
                        {
                            const auto& Cl = pPk->getClips()[std::size_t(pAnim->m_Clip)];
                            const float Len = Cl.m_FPS > 0 ? float(Cl.m_nFrames) / float(Cl.m_FPS) : 0.0f;
                            const float tU = pAnim->m_Time + m_TimeShift - (pP == &m_P0 && pAnim->m_bPlaying ? Dtb * pAnim->m_Speed : 0.0f);     // (unwrapped, as Sample)
                            const float tw = Len > 0 && pAnim->m_bLoop ? tU - Len * std::floor(tU / Len) : tU;
                            float tLand = -1, tOther = -1;     // (this foot's next landing; the other foot's last one: about when this foot lifted)
                            auto& Lands = m_ClipLandings[{ pPk, pAnim->m_Clip }];
                            if (Lands[0].empty() && Lands[1].empty() && Len > 0)
                            {   // (the package has no FOOTSTEP events: the landings from the clip itself - 120 samples over the loop, a foot is down while its
                                // lowest sole point is within 2 cm of its lowest over the clip; a landing is where it comes down)
                                const int nS = 120; std::array<std::vector<float>, 4> Hs;
                                for (int k = 0; k < nS; ++k)
                                {
                                    xanimation::pose Pk2, Sc2; if (!xanimation::SampleClip(S, *pPk, pAnim->m_Clip, Len * float(k) / float(nS), false, Pk2, Sc2)) break;
                                    xanimation::details::rigid_worlds Wk; xanimation::details::Worlds(S.view(), Pk2, Wk);
                                    for (std::size_t q = 0; q < S.m_Warp.m_Legs.size() && q < 4 && q < Soles.size(); ++q)
                                    {
                                        const auto& Lq = S.m_Warp.m_Legs[q]; const auto& Sq = Soles[q];
                                        const float hh = (Wk.m_P[Lq.m_Foot] + Wk.m_R[Lq.m_Foot] * Sq.m_Heel).m_Y, hb = Sq.m_Toe >= 0 ? (Wk.m_P[Sq.m_Toe] + Wk.m_R[Sq.m_Toe] * Sq.m_Ball).m_Y : hh;
                                        Hs[q].push_back(std::min(hh, hb));
                                    }
                                }
                                for (std::size_t q = 0; q < 4; ++q)
                                {
                                    if (Hs[q].size() != std::size_t(nS)) continue;
                                    const float Lo = *std::min_element(Hs[q].begin(), Hs[q].end());
                                    for (int k = 0; k < nS; ++k) if (Hs[q][std::size_t(k)] - Lo < 0.02f && Hs[q][std::size_t((k + nS - 1) % nS)] - Lo >= 0.02f) Lands[q].push_back(Len * float(k) / float(nS));
                                    {   // (a foot that touches down twice within 0.25 s is one landing - the run clips' left foot flickered over the 2 cm line: 3 'landings'
                                        //  in 0.77 s, the swing target spiked 26 cm up and back once a cycle, 2026-12-04)
                                        auto& V = Lands[q]; std::vector<float> Keep;
                                        for (const float T : V) { const float Gap = Keep.empty() ? 1e9f : std::min(std::fabs(T - Keep.back()), Len - std::fabs(T - Keep.back())); if (Gap >= 0.25f) Keep.push_back(T); }
                                        if (Keep.size() >= 2 && std::min(std::fabs(Keep.front() - Keep.back()), Len - std::fabs(Keep.front() - Keep.back())) < 0.25f) Keep.pop_back();
                                        V = Keep; }
                                    std::printf("[SwingLand] clip %d leg %zu: %zu landings over %.2f s%c", pAnim->m_Clip, q, Lands[q].size(), Len, 10);
                                }
                            }
                            for (std::size_t q = 0; q < 4; ++q)
                                for (const float Tq : Lands[q])
                                {
                                    if (q == l) { float d = Tq - tw; if (d <= 0) d += Len; if (tLand < 0 || d < tLand) tLand = d; }
                                    else { float d = tw - Tq; if (d < 0) d += Len; if (tOther < 0 || d < tOther) tOther = d; }
                                }
                            static const float s_SwingMax = [] { const char* e = xlionrender::Env("XLION_ANIM_SWING_MAX_S"); return e && *e ? float(std::atof(e)) : 0.6f; }();     // (a landing further than a swing lasts is the NEXT stride's: the foot is still down - planning to it put the target 1.6 m up a ramp for a frame, 2026-12-04; 0: no limit)
                            if (tLand > 0 && Len > 0 && (s_SwingMax <= 0 || tLand <= s_SwingMax))
                            {
                                xanimation::pose Pl, Scr;
                                const float tl = tw + tLand - (tw + tLand >= Len ? Len : 0.0f);
                                if (xanimation::SampleClip(S, *pPk, pAnim->m_Clip, tl, pAnim->m_bMirror, Pl, Scr))
                                {
                                    xanimation::details::rigid_worlds Wl; xanimation::details::Worlds(S.view(), Pl, Wl);
                                    auto Dl = xanimation::RootMotionDelta(*pPk, pAnim->m_Clip, tU, tU + tLand); Dl.m_Y = 0;
                                    // (a carried character goes where its CAPSULE goes, not where the clip's root motion would: a run clip predicted landings
                                    //  2-3 m up a ramp the body climbs at 1 m/s - the swing target spiked 20-32 cm up and back, 2026-12-04)
                                    // (LOOK-AHEAD, Tomas 08:33Z 'look ahead ... is going to be an important element'; record item 169: XLION_ANIM_LOOKAHEAD=1 - a carried
                                    //  character's landing comes from the carrier's OWN prediction of where it will be at tLand (CharacterController.Predict02..10,
                                    //  its drive model run ahead: it knows the acceleration, the turn, the slope) instead of today's Move x tLand straight line)
                                    static const bool s_Look = [] { const char* e = xlionrender::Env("XLION_ANIM_LOOKAHEAD"); return e && *e == '1'; }();
                                    xmath::fvec3 Travel = pAnim->m_bCarried ? xmath::fvec3(pAnim->m_Move.m_X, 0, pAnim->m_Move.m_Z) * tLand : E.m_Q * (Dl * Scale);
                                    if (s_Look && pAnim->m_bCarried && pAnim->m_bCarrierPredict && tLand > 0)
                                    {   const float Ts[5] = { 0.0f, 0.2f, 0.4f, 0.6f, 1.0f }; xmath::fvec3 Ps[5] = { E.m_P, pAnim->m_CarrierPredict[0], pAnim->m_CarrierPredict[1], pAnim->m_CarrierPredict[2], pAnim->m_CarrierPredict[3] };
                                        const float tq = std::min(tLand, 1.0f); int k = 0; while (k < 3 && tq > Ts[k + 1]) ++k;
                                        const float a = (tq - Ts[k]) / (Ts[k + 1] - Ts[k]); const xmath::fvec3 P = Ps[k] + (Ps[k + 1] - Ps[k]) * a;
                                        Travel = xmath::fvec3(P.m_X - E.m_P.m_X, 0, P.m_Z - E.m_P.m_Z);
                                    }
                                    const xmath::fmat4 L2Wl(xmath::fvec3(Scale, Scale, Scale), E.m_Q, E.m_P + Travel);
                                    const auto HeelL = L2Wl.TransformPosition(Wl.m_P[Lg.m_Foot] + Wl.m_R[Lg.m_Foot] * Ls.m_Heel);
                                    const auto BallL = Ls.m_Toe >= 0 ? L2Wl.TransformPosition(Wl.m_P[Ls.m_Toe] + Wl.m_R[Ls.m_Toe] * Ls.m_Ball) : HeelL;
                                    const auto Ah = xlioncore::physics::CastGroundClosest(getGameMgr(), HeelL + Up, Down), Ab = xlioncore::physics::CastGroundClosest(getGameMgr(), BallL + Up, Down);
                                    if (Ah.m_bHit || Ab.m_bHit)
                                    {
                                        float Gland = std::max(Ah.m_bHit ? Ah.m_Point.m_Y : -1e9f, Ab.m_bHit ? Ab.m_Point.m_Y : -1e9f);
                                        // (COMMIT - Tomas 13:56Z 'limbs move like a mathematical algorithm trying to solve it... it should be how an animal makes its
                                        //  next move'; record item 166): the swing's landing ground is decided once, at lift-off, and HELD for the swing - the
                                        //  re-solved one changed every frame (another frame, another prediction) and the leg kept correcting mid-air. Re-planned
                                        //  only on a real change: the new prediction off by more than XLION_ANIM_COMMIT cm for 3 frames running (a turn, an edge
                                        //  that moved under the foot's path). 0: off (re-solved every frame, as before)
                                        {   static const float s_Commit = [] { const char* e = xlionrender::Env("XLION_ANIM_COMMIT"); return e && *e ? float(std::atof(e)) * 0.01f : 0.0f; }();
                                            if (s_Commit > 0)
                                            {   if (!Fe.m_bCommit) { if (pP == &m_P1) { Fe.m_CommitG = Gland; Fe.m_bCommit = true; Fe.m_nReplan = 0; } }
                                                else if (std::fabs(Gland - Fe.m_CommitG) > s_Commit * Scale) { if (pP == &m_P1 && ++Fe.m_nReplan >= 3) { Fe.m_CommitG = Gland; Fe.m_nReplan = 0; } else Gland = Fe.m_CommitG; }
                                                else { if (pP == &m_P1) Fe.m_nReplan = 0; Gland = Fe.m_CommitG; }
                                            }
                                        }
                                        {   // (LAND FADE, item 214; record 213: on stairs the swing's landing tread flipped from one frame's plan to the next for
                                            //  ticks already planned - a riser (16-18 cm) in one physics tick, the stair pops. A change of the landing ground over 5 cm
                                            //  becomes an offset that fades over XLION_ANIM_LAND_FADE s (0: off) instead of a jump; the commit (166) held the first
                                            //  decision and stood on the wrong tread)
                                            static const float s_Fade = [] { const char* e = xlionrender::Env("XLION_ANIM_LAND_FADE"); return e && *e ? float(std::atof(e)) : 0.0f; }();
                                            if (s_Fade > 0)
                                            {   if (m_bPelvisMeasure && pP == &m_P1)
                                                {   const float dt = std::clamp(m_FlDt, 0.0f, 0.05f);
                                                    Fe.m_LandOff *= std::exp(-dt / s_Fade);
                                                    if (Fe.m_bLandInit && std::fabs(Gland - Fe.m_LandPrev) > 0.05f * Scale) Fe.m_LandOff += Fe.m_LandPrev - Gland;
                                                    Fe.m_LandPrev = Gland; Fe.m_bLandInit = true; }
                                                Gland += Fe.m_LandOff;
                                            }
                                        }
                                        const float Lift = (tOther >= 0 && tOther < 0.5f * Len) ? std::max(0.0f, tOther - 0.1f) : 0.0f;     /* (the other foot's landing more than half a cycle ago is the NEXT one coming: this foot has not lifted yet - toe-off read as 1 s into the swing, the target jumped 63 % of the way to the landing, 2026-12-04) */     // (time since this foot left: ~0.1 s after the other landed)
                                        static const float s_UpLead = [] { const char* e = xlionrender::Env("XLION_ANIM_SWING_UP_LEAD"); return e && *e ? float(std::atof(e)) : 1.0f; }();     // (A/B 2026-12-04: a swing UP onto higher ground rises this much sooner - u x lead; 1: as before)
                                        static const bool s_UpStep = [] { const char* e = xlionrender::Env("XLION_ANIM_SWING_UP_STEP"); return e && *e == '1'; }();     // (A/B 2026-12-04 night: the up-lead only where the rise is a STEP - the ground halfway along the swing is near either end's height, not halfway as on a ramp (item 98: the lead helped steps, hurt ramp10))
                                        bool bStepUp = Gland > Fe.m_Goff + 0.02f * Scale;
                                        if (bStepUp && s_UpStep && Gland - Graw > 0.04f * Scale) { const auto Am = xlioncore::physics::CastGroundClosest(getGameMgr(), (Heel + HeelL) * 0.5f + Up, Down); const float f = Am.m_bHit ? (Am.m_Point.m_Y - Graw) / (Gland - Graw) : 0.5f; bStepUp = f < 0.25f || f > 0.75f; }
                                        float uR = 1.0f;     // (RISER, record item 123: where along the swing the ground first reaches the landing height - 1 at the end on a ramp, early on a step)
                                        { static const bool s_Riser = [] { const char* e = xlionrender::Env("XLION_ANIM_SWING_RISER"); return e && *e == '1'; }();
                                          if (s_Riser && Gland > Graw + 0.05f * Scale)
                                              for (int k = 1; k <= 6; ++k) { const float f = k / 7.0f; const auto Ak = xlioncore::physics::CastGroundClosest(getGameMgr(), Heel + (HeelL - Heel) * f + Up, Down);
                                                  if (Ak.m_bHit && Ak.m_Point.m_Y >= Gland - 0.01f * Scale) { uR = f; break; } } }
                                        const float u0 = std::clamp(Lift / std::max(1e-3f, Lift + tLand), 0.0f, 1.0f), u = uR < 1.0f ? std::min(1.0f, u0 / std::max(0.1f, uR - 0.15f)) : (bStepUp ? std::min(1.0f, u0 * s_UpLead) : u0), sm = u * u * (3 - 2 * u);     // (with a riser at uR, the rise is done 15 % of the swing before the foot gets there)
                                        static const float s_LandMin = [] { const char* e = xlionrender::Env("XLION_ANIM_SWING_LAND_MIN"); return e && *e ? float(std::atof(e)) : 0.09f; }();     // (m: only a swing between grounds this far apart - a step, not uneven ground; 0.09 measured 2026-12-03 night)
                                        const float wStep = s_LandMin > 0 ? std::clamp((std::fabs(Gland - Fe.m_Goff) / Scale - 0.5f * s_LandMin) / (0.8f * s_LandMin), 0.0f, 1.0f) : 1.0f;     // (a soft gate: 0 under half the step height, 1 from 1.3 x it - a cut at 9 cm flipped on and off on the 10 cm step)
                                        // (DOWN: a swing toward LOWER ground plans nothing - the interpolation from the take-off height held a foot running down a 30 deg
                                        //  ramp up to 0.5 m over the ramp under it, and the target jumped 30-44 cm as the samples moved; the ground under the foot is
                                        //  enough going down. XLION_ANIM_SWING_DOWN=1: plan it as before, 2026-12-04)
                                        static const bool s_SwingDown = [] { const char* e = xlionrender::Env("XLION_ANIM_SWING_DOWN"); return e && *e == '1'; }();
                                        if (!s_SwingDown && Gland < Fe.m_Goff - 0.05f * Scale) G = Graw; else     /* (a real way down: more than 5 cm - level ground keeps its plan) */
                                        G = std::max(Graw, Graw + wPlan * wStep * (Fe.m_Goff + (Gland - Fe.m_Goff) * sm - Graw));
                                        // (one plan per pose time: the previous pose (P0) is last frame's current one (P1) - it takes the ground last frame's P1 planned, not its
                                        //  own re-plan with this frame's tLand and lift; the two disagreed by 10-30 cm going down steep ramps and the physics steps flipped
                                        //  between them, 2026-12-04. XLION_ANIM_PLAN_ONCE=1: on)
                                        { static const bool s_Once = [] { const char* e = xlionrender::Env("XLION_ANIM_PLAN_ONCE"); return e && *e == '1'; }();     /* (OFF: no effect measured on the ramps, 2026-12-04) */
                                          if (s_Once) { if (pP == &m_P1) { Fe.m_PlanG1 = G; Fe.m_bPlan1 = true; } else if (Fe.m_bPlan1) G = std::max(Graw, Fe.m_PlanG1); } }     /* (P0 is evaluated before P1 each frame: m_PlanG1 still holds last frame's P1 plan) */
                                        { static const bool s_Dbg = [] { const char* e = xlionrender::Env("XLION_ANIM_SWING_DEBUG"); return e && *e == '1'; }();
                                          if (s_Dbg && G - Graw > 0.12f * Scale) std::printf("[SwingDbg] leg %zu G %.3f Graw %.3f Gland %.3f Goff %.3f sm %.2f u %.2f tLand %.3f Lift %.3f tOther %.3f travel %.2f | now heel %.3f ball %.3f floor %.3f Wd %.2f clip %d t %.2f%c", l, G, Graw, Gland, Fe.m_Goff, sm, u, tLand, Lift, tOther, Travel.Length(), Heel.m_Y, Ball.m_Y, Floor, Wd, pAnim->m_Clip, tw, 10); }
                                        if (s_LandAimOn && s_SwingLand && m_bPelvisMeasure && pP == &m_P1)
                                        {   // LAND AIM (2026-12-03 night; Unreal FootPlacement chooses the plant, a step planner moves it): when the clip lands this foot astride an
                                            // edge (heel and ball over grounds 1 cm or more apart), the nearest shift along the facing, up to 10 cm, that puts both on one surface;
                                            // the swing aims there and the stance keeps it. XLION_ANIM_LAND_AIM=1 (with SWING_LAND)
                                            auto Fw = E.m_Q * xmath::fvec3(0, 0, 1); Fw.m_Y = 0; Fw = Fw.NormalizeSafeCopy();
                                            Fe.m_AimNext = xmath::fvec3(0, 0, 0); Fe.m_AimG = Gland;
                                            static const int s_AimSteps = [] { const char* e = xlionrender::Env("XLION_ANIM_LAND_AIM_MAX"); return e && *e ? std::max(1, int(std::atof(e) / 0.02f + 0.5f)) : 10; }();     // (m, in 2 cm steps; 0.20 default since item 125, was 0.10)
                                            // (PAD, record item 125: the foot BOX reaches past the heel and ball points - the steps' deep contacts are planted boxes straddling an edge
                                            //  (item 124) the two points did not see; with a pad the test points sit at heel - pad and ball + pad along the facing)
                                            static const float s_AimPad = [] { const char* e = xlionrender::Env("XLION_ANIM_LAND_AIM_PAD"); return e && *e ? float(std::atof(e)) : 0.04f; }();     // (default 0.04 m, item 125)
                                            const auto PadH = Fw * (-s_AimPad * Scale), PadB = Fw * (s_AimPad * Scale);
                                            const auto Ph = s_AimPad > 0 ? xlioncore::physics::CastGroundClosest(getGameMgr(), HeelL + PadH + Up, Down) : Ah, Pb = s_AimPad > 0 ? xlioncore::physics::CastGroundClosest(getGameMgr(), BallL + PadB + Up, Down) : Ab;
                                            if (Ph.m_bHit && Pb.m_bHit && std::fabs(Ph.m_Point.m_Y - Pb.m_Point.m_Y) >= 0.01f * Scale)
                                                for (int k = 1; k <= s_AimSteps; ++k) { bool bFound = false; for (float sg : { 1.0f, -1.0f })
                                                {
                                                    const auto Off = Fw * (sg * 0.02f * float(k) * Scale);
                                                    const auto Sh = xlioncore::physics::CastGroundClosest(getGameMgr(), HeelL + PadH + Off + Up, Down), Sb = xlioncore::physics::CastGroundClosest(getGameMgr(), BallL + PadB + Off + Up, Down);
                                                    if (Sh.m_bHit && Sb.m_bHit && std::fabs(Sh.m_Point.m_Y - Sb.m_Point.m_Y) < 0.01f * Scale) { Fe.m_AimNext = Off; Fe.m_AimG = std::max(Sh.m_Point.m_Y, Sb.m_Point.m_Y); bFound = true; break; }
                                                } if (bFound) break; }
                                        }
                                        if (s_LandAimOn && s_SwingLand) AimShift = Fe.m_AimNext * (sm * wPlan);
                                    }
                                }
                            }
                        }
                    }
                    if (pAnim && m_bPelvisMeasure && pP == &m_P1)
                    {   auto& Fe = m_FootEase[pAnim][std::min<std::size_t>(l, 3)];      // (the ground this foot stood on last while down: where its swing starts)
                        if (Wd >= 0.5f) { Fe.m_Goff = Graw; Fe.m_bCommit = false; Fe.m_bLandInit = false; Fe.m_LandOff = 0; }     // (planted: the next lift-off commits a new landing, item 166)
                        if (Wd >= 0.5f && !Fe.m_bPlantWas) pAnim->m_PlantAge = 0; Fe.m_bPlantWas = Wd >= 0.5f;     // (item 2: a foot came down - the step's end, where the matcher may change its plan)
                        if (s_LandAimOn) { if (Wd >= 0.5f && !Fe.m_bDownWas) { Fe.m_Aim = Fe.m_AimNext; Fe.m_AimGp = Fe.m_AimG; } if (Wd < 0.5f) Fe.m_Aim = xmath::fvec3(0, 0, 0); Fe.m_bDownWas = Wd >= 0.5f; } }
                    if (s_LandAimOn && s_SwingLand && pAnim && Wd >= 0.5f)
                    {   const auto& Fe = m_FootEase[pAnim][std::min<std::size_t>(l, 3)];     // (the stance keeps the aimed plant: its shift and that surface's height)
                        // (AIM AHEAD, item 217: a planned sample (not this frame's own pose) whose foot is already down while the foot is still in the air
                        //  NOW stood on the old state (no aim) and switched to the aimed tread on the real landing frame - a riser flip for ticks already
                        //  planned. XLION_ANIM_AIM_AHEAD=1: such a sample takes the planned landing (AimNext, AimG))
                        static const bool s_AimAhead = [] { const char* e = xlionrender::Env("XLION_ANIM_AIM_AHEAD"); return e && *e == '1'; }();
                        if (s_AimAhead && !(m_bPelvisMeasure && pP == &m_P1) && !Fe.m_bDownWas) { if (Fe.m_AimNext.LengthSq() > 0) { AimShift = Fe.m_AimNext * wPlan; G = Graw + wPlan * (Fe.m_AimG - Graw); } }
                        else
                        if (Fe.m_Aim.LengthSq() > 0) { AimShift = Fe.m_Aim * wPlan; G = Graw + wPlan * (Fe.m_AimGp - Graw); } }
                    { static const bool s_LegT = [] { const char* e = xlionrender::Env("XLION_LEG_SAMPLE_TRACE"); return e && *e == '1'; }();     // (item 217: every sample's per-leg ground decision; tools/leg_sample_flips.py)
                      if (s_LegT && pAnim) { const auto& Fq = m_FootEase[pAnim][std::min<std::size_t>(l, 3)]; std::printf("[LegS] %d %.4f %zu %d %d %.2f %.4f %.4f %.4f %.4f %.4f %.4f %d" "\n", pAnim->m_Clip, pAnim->m_Time + m_TimeShift, l, int(m_bPelvisMeasure && pP == &m_P1), int(pP == &m_P1), Wd, Graw, G, AimShift.m_X, AimShift.m_Z, Heel.m_X, Heel.m_Z, int(Fq.m_bDownWas) + 10 * MemoState); } }
                    static const float s_HoldRelease = [] { const char* e = xlionrender::Env("XLION_ANIM_PLANT_HOLD_RELEASE"); return e && *e ? float(std::atof(e)) : 0.03f; }();     // (m)
                    static const bool s_PlantHold = [] { const char* e = xlionrender::Env("XLION_ANIM_PLANT_HOLD"); return e && *e == '1'; }();
                    if (s_PlantHold && pAnim)
                    {   // PLANT HOLD (2026-12-03 night; Unreal FootPlacement keeps a planted foot's plant target until it unplants): while the clip has the foot
                        // down, it keeps the ground it landed on - a foot standing on a tread edge flipped its ground 15 cm frame to frame (two rays grazing
                        // the edge). Taken on the frame's own pose; the step poses of the frame use it too. XLION_ANIM_PLANT_HOLD=1: on
                        auto& Fe = m_FootEase[pAnim][std::min<std::size_t>(l, 3)];
                        if (m_bPelvisMeasure && pP == &m_P1)
                        {
                            const bool bDown = Wd > 0.5f;
                            if (bDown && !Fe.m_bPlanted) Fe.m_Gp = G;     // (the ground it landed on as the planner aimed it, not the raw rays - on a kerb edge the raw one held the wrong surface)
                            Fe.m_bPlanted = bDown;
                        }
                        if (Fe.m_bPlanted && Wd > 0.5f && std::fabs(Graw - Fe.m_Gp) < s_HoldRelease * Scale) G = Fe.m_Gp;     // (released when the ground under it moved more than 3 cm: the foot went off the kerb it landed on - kerbs wedged 14.5 -> 36 with the hold kept)
                    }
                    if (s_Ease[0] > 0 && pAnim)
                    {   // FOOT EASE (2026-12-03 night; Unreal FootPlacement's FloorLinearStiffness 1000 / FloorAngularStiffness 450): the ground under the heel and ball
                        // jumps by a whole step height in one frame when a ray crosses an edge, and the sole-flat weight snaps at toe-off - the TARGET foot jumped
                        // 13-20 cm in one physics step on steps, stairs and kerbs, 4.7 cm at every toe-off on the flat (the first red stage, before any drive).
                        // Both are eased per leg by critically damped springs on the frame's own pose; every other sample of the frame (the step poses, the step
                        // back) takes the same offset. XLION_ANIM_FOOT_EASE=ground stiffness,turn stiffness (0: off)
                        auto& Fe = m_FootEase[pAnim][std::min<std::size_t>(l, 3)];
                        if (m_bPelvisMeasure && pP == &m_P1)
                        {
                            const float dt = std::clamp(m_FlDt, 0.0f, 0.05f);
                            if (!Fe.m_bInit) { Fe.m_Gf = Graw; Fe.m_Wf = Wd; Fe.m_Gv = Fe.m_Wv = 0; Fe.m_bInit = true; }
                            Fe.m_Gv += (s_Ease[0] * (Graw - Fe.m_Gf) - 2 * std::sqrt(s_Ease[0]) * Fe.m_Gv) * dt; Fe.m_Gf += Fe.m_Gv * dt;
                            if (s_Ease[1] > 0) { Fe.m_Wv += (s_Ease[1] * (Wd - Fe.m_Wf) - 2 * std::sqrt(s_Ease[1]) * Fe.m_Wv) * dt; Fe.m_Wf = std::clamp(Fe.m_Wf + Fe.m_Wv * dt, 0.0f, 1.0f); }
                            Fe.m_dG = Fe.m_Gf - Graw;
                        }
                        if (Fe.m_bInit) { static const bool s_SwingOnly = [] { const char* e = xlionrender::Env("XLION_ANIM_FOOT_EASE_SWING"); return !(e && *e == '0'); }(); if (!s_SwingOnly || Wd < 0.5f) G = Graw + std::max(0.0f, Fe.m_dG); if (s_Ease[1] > 0) Wd = Fe.m_Wf; }     // (never under the ground it stands over: easing UP put the target into the step - wedged 23 -> 87 on kerbs; only the way down is eased)
                    }
                    static const bool s_Press = [] { const char* e = xlionrender::Env("XLION_ANIM_FOOT_PRESS"); return !(e && *e == '0'); }();
                    const float Press = s_Press ? std::min(0.15f, m_FootPress[pAnim][std::min<std::size_t>(l, 3)]) * Scale : 0.0f;
                    float Raise = G - Floor + Press;
                    const float Low = std::min(Heel.m_Y, Ball.m_Y) - Floor;                               // (the clip's sole over its floor)
                    const float Down01 = std::clamp(1.0f - Low / (0.04f * Scale), 0.0f, 1.0f);          // (1: the clip has this foot down)
                    auto N = Hh.m_bHit && (!Hb.m_bHit || Hh.m_Point.m_Y >= Hb.m_Point.m_Y) ? Hh.m_Normal : Hb.m_Normal;
                    const float Tilt = std::acos(std::clamp(N.m_Y, -1.0f, 1.0f));
                    auto FootW = W.m_R[Lg.m_Foot];
                    static const bool s_SoleFlat = [] { const char* e = xlionrender::Env("XLION_ANIM_SOLE_FLAT"); return !(e && *e == '0'); }();
                    bool bAligned = false;
                    if (s_SoleFlat && l < m_FlSoles.size() && Wd > 0.001f && Tilt < 0.8f && Hh.m_bHit && Hb.m_bHit && std::fabs(Hh.m_Point.m_Y - Hb.m_Point.m_Y) < 0.01f * Scale + 0.3f * std::tan(Tilt) * Scale)     // (one surface under heel and ball - astride an edge the clip's turn stays: flattened there, the foot slid off kerbs and rubble, 4 -> 12 cm)
                    {   // SOLE FLAT (2026-12-03 night; Unreal FootPlacement's plant alignment, FinalIK Grounder's foot rotation): while the clip has the foot
                        // down, the box's sole face is turned onto the ground (any slope, flat floor too), weighted by how down it is. The clip's stance foot
                        // was off flat; the target box then stood on a corner and the body, flattened by the floor, sat 6 deg off it with a corner in the
                        // ground (the left foot half its stance). XLION_ANIM_SOLE_FLAT=0: off (the old slope-only turn)
                        const auto& C = m_FlSoles[l]; const xmath::fvec3 Ax[3] = { C[1] - C[0], C[2] - C[0], C[4] - C[0] };
                        xmath::fvec3 Db(0, -1, 0); float Best = -2;
                        for (const auto& A0 : Ax) for (float sg : { 1.0f, -1.0f })
                        {   const auto A = A0.NormalizeSafeCopy() * sg; const float d = -(Ls.m_RestQ * A).m_Y; if (d > Best) { Best = d; Db = A; } }
                        const auto Cur = (FootW * Db).NormalizeSafeCopy(), Want = (E.m_Q.ConjugateCopy() * (N * -1.0f)).NormalizeSafeCopy();
                        const float ang = std::acos(std::clamp(Cur.Dot(Want), -1.0f, 1.0f)) * Wd;     // (the eased weight: a snap at toe-off was a 4.7 cm target jump)
                        const auto Axis = Cur.Cross(Want);
                        if (ang > 1e-4f && Axis.Length() > 1e-6f) { const auto An = Axis.NormalizeSafeCopy(); const float sn = std::sin(0.5f * ang); FootW = (xmath::fquat(An.m_X * sn, An.m_Y * sn, An.m_Z * sn, std::cos(0.5f * ang)) * FootW).NormalizeCopy(); bAligned = true; }
                    }
                    if (l < m_FlSoles.size())
                    {   // (Tomas 19:24Z: the stance foot sunk under the floor - the clip rolls the foot at heel strike and toe-off, and the long flat
                        // physics box's corners then sat under the ground in the TARGET, which the drives and the held hips pressed toward. The
                        // target is raised just enough that its box only touches: no clearance, no swing room - those made her walk on air)
                        float Lowest = 1e9f, Need = -1e9f;
                        static const bool s_Plane = [] { const char* e = xlionrender::Env("XLION_ANIM_GROUND_PLANE"); return e && *e == '1'; }();     /* (OFF: x2 on 8 lanes the floating share fell (ramps 432 -> 334, rubble 143 -> 96) but its height stayed ~7 cm and ramps slide 3 -> 12.6 cm: not the main cause) */
                        const auto& Hp = Hh.m_bHit && (!Hb.m_bHit || Hh.m_Point.m_Y >= Hb.m_Point.m_Y) ? Hh : Hb;     // (the higher hit: G's point, N's surface)
                        for (const auto& Cn : m_FlSoles[l])
                        {
                            const auto Pc = L2W.TransformPosition(W.m_P[Lg.m_Foot] + FootW * Cn); Lowest = std::min(Lowest, Pc.m_Y);
                            // GROUND PLANE (2026-12-03, the floating-feet sensor: planted feet hovered 5-8 cm on slopes and steps 20-44 % of the stance): each corner is
                            // lifted onto the plane of the surface it stands on (through G's hit point, its normal), not onto ONE height - with the sole turned to a
                            // 15 deg slope, its downhill corners were lifted to the uphill height, a whole foot length x the slope (6.7 cm). XLION_ANIM_GROUND_PLANE=0: off
                            if (s_Plane && Hp.m_Normal.m_Y > 0.5f) Need = std::max(Need, (G - (Hp.m_Normal.m_X * (Pc.m_X - Hp.m_Point.m_X) + Hp.m_Normal.m_Z * (Pc.m_Z - Hp.m_Point.m_Z)) / Hp.m_Normal.m_Y) - Pc.m_Y);
                        }
                        if (Lowest < 1e8f) Raise = std::max(Raise, (s_Plane && Need > -1e8f ? Need : G - Lowest) + Press);
                    }
                    static const float s_ToeAhead = [] { const char* e = xlionrender::Env("XLION_ANIM_TOE_AHEAD"); return e && *e ? float(std::atof(e)) : 0.06f; }();     // (ON, 0.06 m, 2026-12-03: neutral alone, but one of the two features the best set cannot lose - without it rubble slide 4.9 -> 20.6 cm; XLION_ANIM_TOE_AHEAD=0 off)
                    if (s_ToeAhead > 0 && l < m_FlSoles.size() && Down01 < 0.5f)
                    {   // TOE AHEAD (2026-12-03 night: kerbs - the swinging toe caught the riser, 278 mm/step^2 jolts): a swinging foot also clears the ground a
                        // little AHEAD of its box's front sole corners (along the facing, XLION_ANIM_TOE_AHEAD m, 0: off) - the heel and ball rays saw the kerb
                        // only once the toe was already in its face. Unreal FootPlacement sweeps a sphere for the same reason
                        const auto& C = m_FlSoles[l]; xmath::fvec3 Ctr(0, 0, 0); for (const auto& Cn : C) Ctr = Ctr + Cn * 0.125f;
                        const auto Fwd = xmath::fvec3(0, 0, 1);     // (model forward: the skeleton's rest +Z)
                        float Need = -1e9f;
                        for (const auto& Cn : C)
                        {
                            const auto Dm = FootW * (Cn - Ctr); if (Dm.m_Y > 0 || Dm.Dot(Fwd) <= 0) continue;     // (bottom-front corners only)
                            const auto Pw = L2W.TransformPosition(W.m_P[Lg.m_Foot] + FootW * Cn);
                            const auto Hf = xlioncore::physics::CastGroundClosest(getGameMgr(), Pw + E.m_Q * (Fwd * (s_ToeAhead * Scale)) + Up, Down);
                            if (Hf.m_bHit && Hf.m_Point.m_Y > G + 0.01f * Scale) Need = std::max(Need, Hf.m_Point.m_Y - Pw.m_Y + 0.01f * Scale);     // (only where the ground ahead RISES: on the flat its 1 cm clearance lifted the swing target near every touch-down - target jolts 0.8 -> 2.4 per step)
                        }
                        if (Need > -1e8f) Raise = std::max(Raise, Need);
                    }
                    { static const bool s_PelvisAll = [] { const char* e = xlionrender::Env("XLION_ANIM_PELVIS_ALL"); return !(e && *e == '0'); }();     /* (ON 2026-12-03: inside the best set kerbs pops 21 -> 16, step10 slide 10.4 -> 2.5 cm) */     /* (2026-12-03 night test: the swinging leg too, as Unreal's pelvis takes every leg's target) */
                      if (m_bPelvisMeasure && pP == &m_P1 && (Down01 > 0.5f || s_PelvisAll)) m_PelvisNeed = std::min(m_PelvisNeed, G - Floor0); }     // (the pelvis offset this down foot needs to reach its ground: only ground lower than the capsule's floor - the clip's own sole dip is the foot placement's)
                    // TURN GLUE (Tomas 2026-12-05 01:04 UTC+8 'the character rotation is really bad'; record items 172-173; Legs Animator's glue: a planted foot stays
                    // where it was put while the body turns over it, and steps when it is wrung too far). The turn sensor: the planted foot pivoted on the ground
                    // with the body - 50 deg a stance on a walking corner, 200 deg on a turn in place - and no turn clip ever played. XLION_ANIM_TURN_GLUE=1:
                    // while the clip has the foot down it is held at its world place and turn; when the body has turned past XLION_ANIM_GLUE_DEG (idle, moving:
                    // 30,70 deg) or the clip's spot moved off it by > 0.19 leg, it STEPS there (an arc over ~0.3 s, the other leg waits: strict alternation);
                    // when the clip lifts the foot the hold is let go over 0.12 s
                    xmath::fvec3 GlueShift(0, 0, 0); float GlueYaw = 0;
                    {   static const bool s_Glue = [] { const char* e = xlionrender::Env("XLION_ANIM_TURN_GLUE"); return !(e && *e == '0'); }();     // (ON by default for Tomas's look, item 175; =0 off)
                        static const std::array<float, 2> s_GlueDeg = [] { std::array<float, 2> v{ 30, 70 }; if (const char* e = xlionrender::Env("XLION_ANIM_GLUE_DEG"); e && *e) std::sscanf(e, "%f,%f", &v[0], &v[1]); return v; }();
                        if (s_Glue && pAnim && l < 4)
                        {   auto& Fe = m_FootEase[pAnim][l];
                            const auto AnkW = L2W.TransformPosition(W.m_P[Lg.m_Foot]);
                            const auto Fw = E.m_Q * xmath::fvec3(0, 0, 1); const float YawE = std::atan2(Fw.m_X, Fw.m_Z);
                            const float LegLen = ((W.m_P[Lg.m_Calf] - W.m_P[Lg.m_Thigh]).Length() + (W.m_P[Lg.m_Foot] - W.m_P[Lg.m_Calf]).Length()) * Scale;
                            const auto Wrap = [](float a) { return std::remainder(a, 6.2831853f); };
                            const bool bDown = Wd >= 0.5f, bMoving = pAnim->m_Move.Length() > 0.1f;
                            if (m_bPelvisMeasure && pP == &m_P1)
                            {   const float dt = std::clamp(m_FlDt, 0.0f, 0.05f);
                                {   // (v4, Tomas 2026-12-05 03:23 UTC+8 'the legs... on the moving platform... the spinning box': the hold was in the WORLD - on a moving
                                    //  or turning ground a held foot slid against it. It rides the ground now: carried by the ground's velocity at its point and its spin, item 178)
                                    const auto Gv = pAnim->m_GroundV + pAnim->m_GroundW.Cross(Fe.m_GlueP - pAnim->m_GroundC);
                                    Fe.m_GlueP = Fe.m_GlueP + xmath::fvec3(Gv.m_X, 0, Gv.m_Z) * dt; Fe.m_GlueYawE += pAnim->m_GroundW.m_Y * dt; }
                                bool bOtherStep = false; for (std::size_t k = 0; k < 4; ++k) if (k != l && m_FootEase[pAnim][k].m_Step >= 0) bOtherStep = true;
                                if (Fe.m_RelW > 0) Fe.m_RelW = std::max(0.0f, Fe.m_RelW - dt / 0.12f);
                                if (Fe.m_Step >= 0)
                                {   Fe.m_Step += dt / Fe.m_StepDur;
                                    if (Fe.m_Step >= 1) { Fe.m_Step = -1; Fe.m_bGlued = bDown; Fe.m_GlueP = AnkW; Fe.m_GlueYawE = YawE; }
                                }
                                else if (Fe.m_bGlued)
                                {   // (GLUE ALWAYS, Legs Animator study items 1-3: XLION_ANIM_GLUE_ALWAYS=1 - held on every plant, not only in a turn; a leg the hold
                                    //  stretches past 0.965 drags its foot toward the clip's (rate 14/s, its 'glue drag'), past 1.05 lets go (its 'unglue if stretch'))
                                    static const bool s_Always = [] { const char* e = xlionrender::Env("XLION_ANIM_GLUE_ALWAYS"); return !(e && *e == '0'); }();
                                    if (s_Always)
                                    {   const auto Hip = L2W.TransformPosition(W.m_P[Lg.m_Thigh]); const xmath::fvec3 Tg(Fe.m_GlueP.m_X, AnkW.m_Y, Fe.m_GlueP.m_Z);
                                        const float Str = (Tg - Hip).Length() / std::max(1e-3f, LegLen);
                                        const float ClipStr = (AnkW - Hip).Length() / std::max(1e-3f, LegLen), Lim = std::max(0.965f, ClipStr + 0.03f), Rel = std::max(1.05f, ClipStr + 0.1f);     // (item 200: against the CLIP's own leg reach - a standing clip's straight leg is ~0.97 already: the 0.965 rule stepped it in place 5 times in 2 s, forever)
                                        static const bool s_StepNotDrag = [] { const char* e = xlionrender::Env("XLION_ANIM_GLUE_STEP"); return !(e && *e == '0'); }();     // (item 194, Tomas 00:20 'slides his feet a lot when you tap a direction': an over-stretched held foot STEPS to the clip's spot (a lift) instead of being dragged along the floor; the drag stays for when the other leg is stepping)
                                        bool bOtherStep2 = false; for (std::size_t k2 = 0; k2 < 4; ++k2) if (k2 != l && m_FootEase[pAnim][k2].m_Step >= 0) bOtherStep2 = true;
                                        static const bool s_NoDrag = [] { const char* e = xlionrender::Env("XLION_ANIM_GLUE_NODRAG"); return e && *e == '1'; }();     // (item 220: stops - glued feet dragged 18-50 cm a stop; =1: hold, the stretch release below still lets go)
                                        if (s_StepNotDrag && Str > Lim && !bOtherStep2)
                                        {   const xmath::fvec3 Off(Fe.m_GlueP.m_X - AnkW.m_X, 0, Fe.m_GlueP.m_Z - AnkW.m_Z); Fe.m_bGlued = false; Fe.m_Step = 0; Fe.m_FromOff = Off; Fe.m_FromYaw = Wrap(Fe.m_GlueYawE - YawE);
                                            const float Df = std::clamp(Off.Length() / (0.6f * LegLen), 0.05f, 1.0f); Fe.m_StepDur = 0.3f * (1.55f + (0.85f - 1.55f) * std::min(1.0f, Df * 2.0f)); }
                                        else if (Str > Lim && !s_NoDrag) { const float k = std::min(1.0f, dt * 14.0f); Fe.m_GlueP = Fe.m_GlueP + xmath::fvec3(AnkW.m_X - Fe.m_GlueP.m_X, 0, AnkW.m_Z - Fe.m_GlueP.m_Z) * k; }
                                        if (Fe.m_bGlued && Str > Rel) { Fe.m_bGlued = false; Fe.m_RelW = 1; Fe.m_RelOff = xmath::fvec3(Fe.m_GlueP.m_X - AnkW.m_X, 0, Fe.m_GlueP.m_Z - AnkW.m_Z); Fe.m_RelYaw = Wrap(Fe.m_GlueYawE - YawE); }
                                    }
                                }
                                if (Fe.m_Step < 0 && Fe.m_bGlued)     // (after the drag above may have let it go)
                                {   const xmath::fvec3 Off(Fe.m_GlueP.m_X - AnkW.m_X, 0, Fe.m_GlueP.m_Z - AnkW.m_Z); const float Tw = Wrap(Fe.m_GlueYawE - YawE);
                                    if (!bDown) { Fe.m_bGlued = false; Fe.m_RelW = 1; Fe.m_RelOff = Off * std::clamp(std::fabs(Tw) / 0.1745329f, 0.0f, 1.0f); Fe.m_RelYaw = Tw; }
                                    else if (!bOtherStep && (std::fabs(Tw) > s_GlueDeg[bMoving ? 1 : 0] * 0.01745329f || (std::fabs(Tw) > 0.0873f && Off.Length() > 0.19f * LegLen)))
                                    {   Fe.m_bGlued = false; Fe.m_Step = 0; Fe.m_FromOff = Off; Fe.m_FromYaw = Tw;
                                        const float Df = std::clamp(Off.Length() / (0.6f * LegLen), 0.05f, 1.0f);
                                        Fe.m_StepDur = 0.3f * (1.55f + (0.85f - 1.55f) * std::min(1.0f, Df * 2.0f));     // (Legs Animator: 0.375 x 0.8, short steps slower)
                                        static unsigned s_n = 0; if ((++s_n % 20) == 1) std::printf("[TurnGlue] %u turn steps (leg %zu: twist %.0f deg, off %.2f m)%c", s_n, l, Tw * 57.29578f, Off.Length(), 10);
                                    }
                                }
                                else if (Fe.m_Step < 0 && bDown && Fe.m_RelW <= 0) { Fe.m_bGlued = true; Fe.m_GlueP = AnkW; Fe.m_GlueYawE = YawE; }
                            }
                            if (Fe.m_Step >= 0)
                            {   const float u = std::clamp(Fe.m_Step, 0.0f, 1.0f), s = u * u * (3.0f - 2.0f * u);
                                GlueShift = Fe.m_FromOff * (1.0f - s); GlueYaw = Fe.m_FromYaw * (1.0f - s);
                                const float Df = std::clamp(Fe.m_FromOff.Length() / (0.6f * LegLen), 0.05f, 1.0f);
                                Raise += (0.02f + 0.06f * Df) * Scale * std::sin(3.14159265f * std::min(1.0f, u / 0.91f));     // (the arc: down at 91 %, Legs Animator's raise curve; v3's 5-10 cm arc did not help, item 177)
                            }
                            else if (Fe.m_bGlued)     // (v2: held in proportion to how far the body has turned over it - 0 at 0 deg, all from 10 deg: on a straight walk the glue fought the planner's
                            {   //  own foot moves - hip error on steps 2.8 -> 7.6 cm, crates 1.6 -> 9.9, item 173)
                                GlueYaw = Wrap(Fe.m_GlueYawE - YawE); static const bool s_Always2 = [] { const char* e = xlionrender::Env("XLION_ANIM_GLUE_ALWAYS"); return !(e && *e == '0'); }(); const float wT = s_Always2 ? 1.0f : std::clamp(std::fabs(GlueYaw) / (10.0f * 0.01745329f), 0.0f, 1.0f);
                                GlueShift = xmath::fvec3(Fe.m_GlueP.m_X - AnkW.m_X, 0, Fe.m_GlueP.m_Z - AnkW.m_Z) * wT; }
                            else if (Fe.m_RelW > 0) { const float w = Fe.m_RelW * Fe.m_RelW * (3.0f - 2.0f * Fe.m_RelW); GlueShift = Fe.m_RelOff * w; GlueYaw = Fe.m_RelYaw * w; }
                            if (m_bPelvisMeasure && pP == &m_P1) Fe.m_LastShift = Fe.m_Step < 0 && Fe.m_bGlued ? GlueShift : xmath::fvec3(0, 0, 0);
                            { static const bool s_GT = [] { const char* e = xlionrender::Env("XLION_GLUE_TRACE"); return e && *e == '1'; }();     // (item 220: the glue's state per leg on the frame's own pose)
                              if (s_GT && m_bPelvisMeasure && pP == &m_P1) std::printf("[Glue] %zu %d %.2f %.2f %.2f %.3f %.3f %.3f %.3f" "\n", l, int(Fe.m_bGlued), Fe.m_Step, Fe.m_RelW, Wd, AnkW.m_X, AnkW.m_Z, GlueShift.m_X, GlueShift.m_Z); }
                            if (GlueYaw != 0) FootW = (xmath::fquat(xmath::fvec3(0, 1, 0), xmath::radian{ GlueYaw }) * FootW).NormalizeCopy();
                        }
                    }
                    if (std::fabs(Raise) < 0.001f * Scale && !bAligned && AimShift.LengthSq() == 0 && WallPush.LengthSq() == 0 && GlueShift.LengthSq() == 0 && GlueYaw == 0 && (Tilt < 0.01f || Down01 <= 0)) continue;     // (flat floor: the clip untouched)
                    const auto Ank = L2W.TransformPosition(W.m_P[Lg.m_Foot]);
                    const auto T = W2Lm.TransformPosition(Ank + xmath::fvec3(0, Raise, 0) + AimShift + WallPush + GlueShift);
                    const int a = Lg.m_Thigh, b = Lg.m_Calf, c = Lg.m_Foot;
                    const auto Sol = xanimation::SolveTwoBone(W.m_P[a], W.m_P[b], W.m_P[c], W.m_R[a], W.m_R[b], T, W.m_P[b] - (W.m_P[a] + W.m_P[c]) * 0.5f);
                    {   // LEG RESERVE (2026-12-03, the floating-feet sensor: planted feet hovered 2-7 cm where the TARGET leg was fully stretched and the physical
                        // leg - its joint limits, its drives - could not stretch as far; Unreal FootPlacement keeps the legs short of full extension through the
                        // pelvis): a down leg asked for more than XLION_ANIM_LEG_RESERVE (0.95) of its length lowers the pelvis by the excess
                        static const float s_Reserve = [] { const char* e = xlionrender::Env("XLION_ANIM_LEG_RESERVE"); return e && *e ? float(std::atof(e)) : 0.0f; }();     /* (OFF: 0.95 sank everything - flat in-floor 26 -> 840 /1000: the clip's own stance leg is often past 95 %) */
                        if (s_Reserve > 0 && s_Reserve < 1 && m_bPelvisMeasure && pP == &m_P1 && Down01 > 0.5f)
                        {
                            const float Len = ((W.m_P[b] - W.m_P[a]).Length() + (W.m_P[c] - W.m_P[b]).Length()), Dist = (T - W.m_P[a]).Length();
                            if (Dist > s_Reserve * Len) m_PelvisNeed = std::min(m_PelvisNeed, m_PelvisOff - (Dist - s_Reserve * Len) * Scale);     // (an absolute offset: this pose is already lowered by m_PelvisOff)
                        }
                    }
                    const int pa = S.m_Parent[a];
                    const auto ParR = pa >= 0 ? W.m_R[pa] : xmath::fquat::fromIdentity();
                    if (!bAligned && Tilt > 0.01f && Tilt < 0.8f && Down01 > 0)
                    {   // (the sole onto the slope: the world turn from up to the ground's normal, weighted by how down the clip has the foot)
                        const auto Ax = xmath::fvec3(0, 1, 0).Cross(N).NormalizeSafeCopy(); const float h = 0.5f * Tilt * Down01, sn = std::sin(h);
                        const xmath::fquat Rw(Ax.m_X * sn, Ax.m_Y * sn, Ax.m_Z * sn, std::cos(h));
                        FootW = ((E.m_Q.ConjugateCopy() * Rw * E.m_Q) * FootW).NormalizeCopy();
                    }
                    P.m_Rotation[std::size_t(a)] = (ParR.ConjugateCopy() * Sol.m_A).NormalizeCopy();
                    P.m_Rotation[std::size_t(b)] = (Sol.m_A.ConjugateCopy() * Sol.m_B).NormalizeCopy();
                    P.m_Rotation[std::size_t(c)] = (Sol.m_B.ConjugateCopy() * FootW).NormalizeCopy();
                    { static const bool s_Dbg = [] { const char* e = xlionrender::Env("XLION_ANIM_FOOT_DBG"); return e && *e == '1'; }();
                      if (s_Dbg) std::printf("[FootPlace] leg %zu at %.2f %.2f %.2f: floor %.3f ground %.3f raise %.3f tilt %.1f deg down %.2f miss %.3f%c", l, Heel.m_X, Heel.m_Y, Heel.m_Z, Floor, G, Raise, Tilt * 57.29578f, Down01, Sol.m_Miss, 10); }
                }
            }
            if (!m_pFrameLoop && s_LegSolve && pAnim && pAnim->m_bCollide && S.m_Warp.valid() && !s_RawTarget)
            {
                const xmath::fmat4 L2W(xmath::fvec3(Scale, Scale, Scale), E.m_Q, E.m_P); const auto W2Lm = L2W.InverseSRT();
                auto& Soles = m_LegSoles[pSkel];
                if (Soles.empty())
                {   // per leg, in the foot's / the toe's frame: the heel under the ankle and the ball under the toe joint, on the rest's floor
                    xanimation::details::rigid_worlds Wr; xanimation::details::Worlds(S.view(), S.m_Rest, Wr);
                    float Lo = 1e30f; for (const auto& p : Wr.m_P) Lo = std::min(Lo, p.m_Y);
                    for (const auto& Lg : S.m_Warp.m_Legs)
                    {
                        leg_sole Ls; const int f = Lg.m_Foot; Ls.m_RestQ = Wr.m_R[f]; Ls.m_Heel = Wr.m_R[f].ConjugateCopy() * xmath::fvec3(0, Lo - Wr.m_P[f].m_Y, 0);
                        for (int b = f + 1; b < nB; ++b) if (S.m_Parent[b] == f) { Ls.m_Toe = b; Ls.m_Ball = Wr.m_R[b].ConjugateCopy() * xmath::fvec3(0, Lo - Wr.m_P[b].m_Y, 0); break; }
                        Soles.push_back(Ls);
                    }
                }
                xanimation::details::rigid_worlds W; xanimation::details::Worlds(S.view(), m_P1, W);
                for (std::size_t l = 0; l < S.m_Warp.m_Legs.size() && l < Soles.size(); ++l)
                {
                    const auto& Lg = S.m_Warp.m_Legs[l]; const auto& Ls = Soles[l];
                    auto Heel = L2W.TransformPosition(W.m_P[Lg.m_Foot] + W.m_R[Lg.m_Foot] * Ls.m_Heel);
                    auto Ball = Ls.m_Toe >= 0 ? L2W.TransformPosition(W.m_P[Ls.m_Toe] + W.m_R[Ls.m_Toe] * Ls.m_Ball) : Heel;
                    if (l < m_FlSoles.size())     // (the ragdoll's own foot box, as R211's soles: the bone estimate sat above the box's corners - in the air the walk tracked 1.9 deg, on the floor the box still hit)
                        for (const auto& Cn : m_FlSoles[l]) { const auto Pc = L2W.TransformPosition(W.m_P[Lg.m_Foot] + W.m_R[Lg.m_Foot] * Cn); if (Pc.m_Y < Heel.m_Y) Heel = Pc; }
                    if (l < m_FlBalls.size())     // (the sole spheres hang below the box at the toe and heel: the right foot still flipped on them)
                        for (const auto& [Cn, Rr] : m_FlBalls[l]) { auto Pc = L2W.TransformPosition(W.m_P[Lg.m_Foot] + W.m_R[Lg.m_Foot] * Cn); Pc.m_Y -= Rr * Scale; if (Pc.m_Y < Heel.m_Y) Heel = Pc; }
                    const auto Ank = L2W.TransformPosition(W.m_P[Lg.m_Foot]);
                    const auto H = xlioncore::physics::CastGroundClosest(getGameMgr(), Ank + xmath::fvec3(0, 0.5f * Scale, 0), xmath::fvec3(0, -1.5f * Scale, 0));
                    if (!H.m_bHit) continue;
                    static const float s_Clear = [] { const char* e = xlionrender::Env("XLION_ANIM_LEG_CLEAR"); return e && *e ? float(std::atof(e)) : 0.005f; }();
                    // (Tomas 10:56Z "he did not lift high enough": a swinging foot gets more room - the ragdoll's foot runs a little behind and under its
                    // target and the clip's swing just clears the floor, so it scuffed and dragged; a planted foot keeps s_Clear so it still touches)
                    float Clear = s_Clear;
                    {
                        xanimation::details::rigid_worlds W0w; xanimation::details::Worlds(S.view(), m_P0, W0w);
                        const auto A0 = L2W.TransformPosition(W0w.m_P[Lg.m_Foot]);
                        // (forward speed in the character's frame: a planted foot moves BACK at the walk's speed there - the root carries the travel -
                        // and a swinging one forward; the plain speed gave every planted foot the swing's room and the feet floated 5 cm)
                        const auto Fw = E.m_Q * xmath::fvec3(0, 0, 1);
                        const float V = Dtb > 0 ? ((Ank.m_X - A0.m_X) * Fw.m_X + (Ank.m_Z - A0.m_Z) * Fw.m_Z) / Dtb : 0.0f;
                        static const float s_Swing = [] { const char* e = xlionrender::Env("XLION_ANIM_LEG_SWING_CLEAR"); return e && *e ? float(std::atof(e)) : 0.03f; }();
                        // (0.3 m/s forward: still planted; 1.5 m/s and up: full swing room) - eased over ~0.08 s: switched at once it shook the legs
                        auto& Sw = m_LegSwing[pAnim][std::min<std::size_t>(l, 3)];
                        const float Want = std::clamp((V / Scale - 0.3f) / 1.2f, 0.0f, 1.0f);
                        Sw += (Want - Sw) * (m_FlDt > 0 ? 1.0f - std::exp(-m_FlDt / 0.08f) : 1.0f);     // (by the frame's own time: this runs once a frame - eased by the fixed step it ran 2-4x faster at 600 fps than at 250, R218)
                        Clear += (s_Swing - s_Clear) * Sw;
                    }
                    const float Sink = H.m_Point.m_Y + Clear * Scale - std::min(Heel.m_Y, Ball.m_Y);     // (5 mm over the floor: a box resting exactly on it still rolls)
                    if (Sink <= 0) continue;                                          // (above the ground: the clip as it is)
                    const auto T = W2Lm.TransformPosition(Ank + xmath::fvec3(0, Sink, 0));
                    const int a = Lg.m_Thigh, b = Lg.m_Calf, c = Lg.m_Foot;
                    const auto Sol = xanimation::SolveTwoBone(W.m_P[a], W.m_P[b], W.m_P[c], W.m_R[a], W.m_R[b], T, W.m_P[b] - (W.m_P[a] + W.m_P[c]) * 0.5f);
                    const int pa = S.m_Parent[a];
                    const auto ParR = pa >= 0 ? W.m_R[pa] : xmath::fquat::fromIdentity();
                    const auto FootW = W.m_R[c];
                    m_P1.m_Rotation[std::size_t(a)] = (ParR.ConjugateCopy() * Sol.m_A).NormalizeCopy();
                    m_P1.m_Rotation[std::size_t(b)] = (Sol.m_A.ConjugateCopy() * Sol.m_B).NormalizeCopy();
                    m_P1.m_Rotation[std::size_t(c)] = (Sol.m_B.ConjugateCopy() * FootW).NormalizeCopy();     // (the foot keeps the clip's turn in the world)
                    { static const bool s_Dbg = [] { const char* e = xlionrender::Env("XLION_ANIM_LEG_SOLVE"); return e && *e == '2'; }();
                      if (s_Dbg) std::printf("[LegSolve] leg %zu: ground %.3f lowest %.3f sink %.3f miss %.3f%c", l, H.m_Point.m_Y, std::min(Heel.m_Y, Ball.m_Y), Sink, Sol.m_Miss, 10); }
                }
                // TOE IK (Tomas 2026-12-02 11:41Z "the same way we have a foot IK... Toe IK"): after the leg, each toe bends at its joint just enough
                // to keep its contact points (the toe body's box corners and sole spheres) out of the ground under them - at push-off the toes lie
                // flat while the heel rises; the clip's own toe bend stays when it already clears. At most 0.9 rad (the toe hinge's lift limit).
                xanimation::details::rigid_worlds W2; xanimation::details::Worlds(S.view(), m_P1, W2);
                for (std::size_t l = 0; l < S.m_Warp.m_Legs.size() && l < Soles.size() && l < m_FlToes.size(); ++l)
                {
                    const int f = S.m_Warp.m_Legs[l].m_Foot, t = Soles[l].m_Toe; if (t < 0 || m_FlToes[l].empty()) continue;
                    const auto J = L2W.TransformPosition(W2.m_P[std::size_t(t)]);
                    const auto H = xlioncore::physics::CastGroundClosest(getGameMgr(), J + xmath::fvec3(0, 0.5f * Scale, 0), xmath::fvec3(0, -1.5f * Scale, 0));
                    if (!H.m_bHit) continue;
                    xmath::fvec3 Lw(0, 1e9f, 0);
                    for (const auto& [Cn, Rr] : m_FlToes[l]) { auto Pc = L2W.TransformPosition(W2.m_P[std::size_t(t)] + W2.m_R[std::size_t(t)] * Cn); Pc.m_Y -= Rr * Scale; if (Pc.m_Y < Lw.m_Y) Lw = Pc; }
                    const float Sink = H.m_Point.m_Y + 0.003f * Scale - Lw.m_Y; if (Sink <= 0) continue;
                    const auto Fw = L2W.TransformPosition(W2.m_P[std::size_t(t)] + W2.m_R[std::size_t(t)] * xmath::fvec3(0, 0, 0));
                    auto Fd = Lw - Fw; Fd.m_Y = 0; const float Arm = Fd.Length(); if (Arm < 1e-3f) continue;
                    const xmath::fvec3 Ax = xmath::fvec3(0, 1, 0).Cross(Fd * (1.0f / Arm)).NormalizeSafeCopy();      // (world, horizontal, across the toe)
                    float Ang = std::asin(std::clamp(Sink / Arm, 0.0f, 1.0f)); Ang = std::min(Ang, 0.9f);
                    // which way lifts the point: try the turn and keep the sign that raises it
                    auto Turn = [&](float a) { const float sn = std::sin(0.5f * a); return xmath::fquat(Ax.m_X * sn, Ax.m_Y * sn, Ax.m_Z * sn, std::cos(0.5f * a)); };
                    if ((Turn(Ang) * (Lw - Fw)).m_Y < (Turn(-Ang) * (Lw - Fw)).m_Y) Ang = -Ang;
                    const auto Rm = E.m_Q.ConjugateCopy() * Turn(Ang) * E.m_Q;      // (the world turn in the character's model frame)
                    const auto ToeNew = (Rm * W2.m_R[std::size_t(t)]).NormalizeCopy();
                    m_P1.m_Rotation[std::size_t(t)] = (W2.m_R[std::size_t(f)].ConjugateCopy() * ToeNew).NormalizeCopy();
                }
            }
            if (m_pFrameLoop && pAnim && S.m_Warp.valid() && !s_RawTarget)
            {   // R211 (Tomas 2026-12-01: "May be the IK should be driving the ragdoll... the ragdoll is what is real... since it has the collisions"):
                // the target the ragdoll tracks is the frame loop's answer (the clip solved on the real ground), not the raw clip; the bodies'
                // collisions and joint drives then decide the drawn pose. The previous target is the loop's last answer (the drives' feed-forward)
                std::array<xanimation::ground_contact, 4> G; std::size_t nG = 0;
                for (; nG < pAnim->m_nGround && nG < G.size(); ++nG) G[nG] = { pAnim->m_Ground[nG].m_bHit, pAnim->m_Ground[nG].m_Height, pAnim->m_Ground[nG].m_Normal };
                // (the loop's clock is the game frame, not the fixed step it was first given: its foot speeds, its muscle cap and the drives'
                // feed-forward were all off by frame time / fixed step - the arms tracked 27-30 deg off with it, 13-16 without)
                const auto Raw1 = m_P1;
                const xmath::fmat4 L2W(xmath::fvec3(Scale, Scale, Scale), E.m_Q, E.m_P);
                static const bool s_Plan = [] { const char* e = xlionrender::Env("XLION_ANIM_STEP_PLAN"); return e && *e == '1'; }();
                if (s_Plan && m_pPlanner) PlanSteps(S, *pAnim, E, Scale, L2W, G, nG);
                // R211 ("it should not go throw surfaces... foot IK for everything"): a hand the clip swings into a wall gets a goal where it
                // touches instead - a sphere (the hand's size) cast from the shoulder to the hand, the ragdoll's own bodies skipped; the arm
                // may turn to reach it (XLION_ANIM_HAND_AVOID=radius)
                static const float s_HandR = [] { const char* e = xlionrender::Env("XLION_ANIM_HAND_AVOID"); return e && *e ? float(std::atof(e)) : 0.0f; }();
                std::array<xanimation::ik_task, 4> HandTask; std::size_t nHand = 0; thread_local std::vector<std::uint8_t> ArmW;
                if (s_HandR > 0)
                {
                    auto& Rg = m_ReflexRigs[pSkel];
                    if (!Rg.m_bInit) { Rg.m_bInit = true; if (const auto Ro = pSkel->getRoles(); int(Ro.size()) == nB) Rg.m_Rig = xanimation::FindReflexRig(S.view(), Ro); }
                    xanimation::details::rigid_worlds Wr; xanimation::details::Worlds(S.view(), m_P1, Wr);
                    ArmW.assign(std::size_t(nB), 0);
                    const auto W2Lm = L2W.InverseSRT();
                    for (int a = 0; a < Rg.m_Rig.m_nArms; ++a)
                    {
                        const auto& Ar = Rg.m_Rig.m_Arms[std::size_t(a)]; if (!Ar.valid()) continue;
                        const auto Sh = L2W.TransformPosition(Wr.m_P[Ar.m_Upper]), El = L2W.TransformPosition(Wr.m_P[Ar.m_Lower]), Hd = L2W.TransformPosition(Wr.m_P[Ar.m_Hand]);
                        // (the elbow first - shoulder to elbow; then the hand - from where the elbow ends up to the hand)
                        auto El2 = El;
                        if (const auto H = xlioncore::physics::CastGroundSphere(getGameMgr(), Sh, s_HandR * Scale, El - Sh); H.m_bHit && H.m_Fraction < 0.999f && nHand < HandTask.size())
                        {
                            El2 = Sh + (El - Sh) * H.m_Fraction;
                            auto& K = HandTask[nHand++]; K.m_Bone = Ar.m_Lower; K.m_bPosition = true; K.m_Position = W2Lm.TransformPosition(El2);
                            ArmW[std::size_t(Ar.m_Upper)] = 1;
                        }
                        const auto Hd2 = El2 + (Hd - El);
                        if (const auto H = xlioncore::physics::CastGroundSphere(getGameMgr(), El2, s_HandR * Scale, Hd2 - El2); (H.m_bHit && H.m_Fraction < 0.999f || El2.m_X != El.m_X || El2.m_Z != El.m_Z) && nHand < HandTask.size())
                        {
                            auto& K = HandTask[nHand++]; K.m_Bone = Ar.m_Hand; K.m_bPosition = true;
                            K.m_Position = W2Lm.TransformPosition(H.m_bHit && H.m_Fraction < 0.999f ? El2 + (Hd2 - El2) * H.m_Fraction : Hd2);
                            ArmW[std::size_t(Ar.m_Upper)] = ArmW[std::size_t(Ar.m_Lower)] = ArmW[std::size_t(Ar.m_Hand)] = 1;
                        }
                    }
                }
                xanimation::FrameLoop(S.view(), S.m_Warp, m_FlFeet.empty() ? std::span<const float>(S.m_FootHeights) : m_FlFeet, S.m_Rest, m_P1, L2W, std::span<const xanimation::ground_contact>(G.data(), nG), m_FlDt, *m_pFrameLoop, FlParams(), std::span<const xanimation::ik_task>(HandTask.data(), nHand), nHand ? std::span<const std::uint8_t>(ArmW) : std::span<const std::uint8_t>(), m_FlSoles, m_pPlanner && s_Plan ? std::span<const xanimation::step_plan>(PlansOf(*m_pPlanner).data(), std::min<std::size_t>(4, S.m_Warp.m_Legs.size())) : std::span<const xanimation::step_plan>());
                static const float s_HipsUp = [] { const char* e = xlionrender::Env("XLION_RAGDOLL_HIPS_UP"); return e && *e ? float(std::atof(e)) : 0.0f; }();
                if (s_HipsUp != 0) m_P1.m_Position[std::size_t(S.m_Warp.m_Hips)].m_Y += s_HipsUp;     // (R211 experiment: the held pelvis this much higher - does it crush the stance leg? ponytail: assumes the hips' parent frame is upright)
                // the feed-forward's "one fixed step back": the clip's own motion over Dtb, carried onto the loop's answer - each bone's step back
                // is the clip's (raw now -> raw Dtb back) applied to the answer (the loop's own frame-to-frame changes - a pin taken, a foot let
                // go - are corrections, not motion: fed forward they shook the legs 55-62 deg off at feed-forward 3)
                {   // (trace: the feet's turn from the clip's, in the world)
                    xanimation::details::rigid_worlds Wa, Wb; xanimation::details::Worlds(S.view(), Raw1, Wa); xanimation::details::Worlds(S.view(), m_P1, Wb);
                    for (std::size_t l = 0; l < S.m_Warp.m_Legs.size() && l < 4; ++l) { const int f = S.m_Warp.m_Legs[l].m_Foot;
                        m_FlFootTurn[l] = 2.0f * std::acos(std::min(1.0f, std::abs(xmath::fquat::Dot(Wa.m_R[f], Wb.m_R[f])))) * 57.29578f; }
                }
                for (int b = 0; b < nB; ++b)
                {
                    const auto i = std::size_t(b);
                    m_P0.m_Rotation[i] = (m_P1.m_Rotation[i] * (Raw1.m_Rotation[i].ConjugateCopy() * m_P0.m_Rotation[i])).NormalizeCopy();
                    m_P0.m_Position[i] = m_P0.m_Position[i] + (m_P1.m_Position[i] - Raw1.m_Position[i]);
                }
            }
            const auto n = static_cast<std::size_t>(nB);
            W0.resize(n); W1.resize(n); std::vector<float> Sc(n);
            xanimation::RigidBoneWorlds(S.view(), m_P0, E, Scale, W0, Sc);
            xanimation::RigidBoneWorlds(S.view(), m_P1, E, Scale, W1, Sc);
            return true;
        }

        // XLION_LEAD_STARTSTAND (Fable 2026-11-23, R114: ask only what the body can do from where it is): a clip tracker's ragdoll activated - Play
        // start, after every get-up - starts from rest: its Animation on the package's idle clip (the looped clip whose root moves least) at its
        // start, matching's velocity-now 0 building up at the measured acceleration (animation_system: m_bStartStand). Not the walk where it was.
        static bool LeadStartStand(void) noexcept { static const bool b = [] { const char* e = xlionrender::Env("XLION_LEAD_STARTSTAND"); return !(e && *e == '0'); }(); return b; }     // (ON by default since 2026-11-23: fix + this start 0.69 falls per tracked minute vs 1.52 without; XLION_LEAD_STARTSTAND=0 turns it off)
        void StartStanding( const xecs::component::entity& Ent, animation& A, xgeom_skin::xgpu::geom& Geom ) noexcept
        {
            using namespace xlioncore::resources;
            const std::uint64_t Pkg = A.m_Package.empty() ? Geom.getAnimationRef().m_Instance.m_Value : A.m_Package.m_Instance.m_Value;
            auto* pPkg = Pkg ? static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, Pkg)) : nullptr;
            if (pPkg == nullptr) return;
            int Idle = -1; float Best = 1e9f;
            for (int c = 0; c < int(pPkg->getClips().size()); ++c)
            {
                const auto& C = pPkg->getClips()[std::size_t(c)]; if (!C.m_bLoop || C.m_FPS <= 0 || C.m_nFrames <= 1) continue;
                const float L = float(C.m_nFrames) / float(C.m_FPS), Rm = xanimation::RootMotionAt(*pPkg, c, L).Length() / L;
                if (Rm < Best) { Best = Rm; Idle = c; }
            }
            if (Idle < 0) return;
            A.m_Clip = Idle; A.m_Time = 0; A.m_ClipName.clear(); A.m_bOneShot = false; A.m_ReturnClip = -1; A.m_MatchSinceJump = 0; A.m_MatchSince = 1e9f;
            A.m_bStartStand = true; A.m_StartVel = xmath::fvec3(0, 0, 0);
            std::printf("[ClipTrack] entity 0x%llX starts standing: clip %d (root %.2f m/s), the request builds up from rest\n", (unsigned long long)Ent.m_Value, Idle, Best); std::fflush(stdout);
        }

        bool Activate( const xecs::component::entity& Ent, ragdoll& R, const skinned_mesh& Skin, const animation* pAnim, const xlioncore::transform& T, const xecs::component::parent* pParent, const xlioncore::game& Game ) noexcept
        {
            using namespace xlioncore::resources;
            auto Fail = [&](const char* Why) { std::printf("[Ragdoll] entity 0x%llX not activated: %s\n", (unsigned long long)Ent.m_Value, Why); std::fflush(stdout); return false; };
            auto* pRag  = R.m_Ragdoll.empty() ? nullptr : static_cast<const xragdoll::ragdoll*>(GetResource(ragdoll_type_guid_v.m_Value, R.m_Ragdoll.m_Instance.m_Value));
            auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<const xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            if (pRag == nullptr || pSkel == nullptr) return Fail("its Ragdoll or its Skinned Mesh's skeleton is not loaded");
            const int nB = int(pSkel->getBones().size());
            if (int(pRag->m_nBones) != nB) return Fail("the Ragdoll was made for another skeleton (bone count)");
            if (LeadStartStand() && !R.m_Controller.empty() && pAnim) StartStanding(Ent, const_cast<animation&>(*pAnim), *pGeom);     // (before the body is made from the pose: she starts standing)

            auto& S = m_Skeletons[pSkel];
            if (int(S.m_Parent.size()) != nB) S = xanimation::MakeSkeleton(*pSkel);
            const xanimation::skeleton_view View = S.view();
            auto& GE = m_Graphs[pRag];
            if (GE.m_Rest.size() != std::size_t(nB))
            {
                std::vector<float> Sc(static_cast<std::size_t>(nB));
                GE.m_Rest.resize(std::size_t(nB)); xanimation::RigidBoneWorlds(View, S.m_Rest, {}, 1.0f, GE.m_Rest, Sc);
                GE.m_G = xragdoll::ToBodyGraph(*pRag, GE.m_Rest);
                if (const char* e = xlionrender::Env("XLION_RAGDOLL_SOLE_SPHERES"); e && *e && S.m_Warp.valid())
                {   // (R211 experiment, Tomas 15:56Z "go ahead with the feet": the foot box keeps its mass but stops touching; a heel and a ball
                    // sphere (radius e) at the two ends of the box's sole touch instead - a sole the floor cannot catch on a corner and flip)
                    const bool bCapsule = *e == 'c';            // ("c0.03": ONE capsule along the sole, heel to ball - one manifold with a real friction centre and twist friction; two spheres are two single-point manifolds)
                    const float r = float(std::atof(bCapsule ? e + 1 : e));
                    for (auto& B : GE.m_G.m_Graph.m_Bodies)
                    {
                        bool bFoot = false; for (const auto& Lg : S.m_Warp.m_Legs) bFoot = bFoot || B.m_Bone == Lg.m_Foot;
                        if (!bFoot || B.m_Bone < 0) continue;
                        std::vector<xanimation::body_shape> Add;
                        for (auto& Sh : B.m_Shapes) if (Sh.m_Kind == xanimation::shape_kind::BOX && Sh.m_bCollide)
                        {
                            const auto Wq = (GE.m_Rest[std::size_t(B.m_Bone)] * B.m_BoneToBody * Sh.m_Local).m_Q;
                            const xmath::fvec3 Ax[3] = { xmath::fvec3(1, 0, 0), xmath::fvec3(0, 1, 0), xmath::fvec3(0, 0, 1) };
                            const float H[3] = { Sh.m_HalfExtents.m_X, Sh.m_HalfExtents.m_Y, Sh.m_HalfExtents.m_Z };
                            int d = 0; for (int k = 1; k < 3; ++k) if (std::abs((Wq * Ax[k]).m_Y) > std::abs((Wq * Ax[d]).m_Y)) d = k;
                            const float sd = (Wq * Ax[d]).m_Y > 0 ? -1.0f : 1.0f;        // (the local axis's sign that points down at rest)
                            int a = (d + 1) % 3, b2 = (d + 2) % 3; const int lng = H[a] >= H[b2] ? a : b2;
                            if (bCapsule)
                            {
                                const auto Pl = Ax[d] * (sd * (H[d] - r));
                                const float h2 = 0.70710678f;
                                const xmath::fquat Qy = lng == 0 ? xmath::fquat(0, 0, -h2, h2) : lng == 2 ? xmath::fquat(h2, 0, 0, h2) : xmath::fquat::fromIdentity();     // (the capsule's segment is its local y: turned onto the sole's long axis)
                                xanimation::body_shape Cp; Cp.m_Kind = xanimation::shape_kind::CAPSULE; Cp.m_Radius = r; Cp.m_HalfSegment = std::max(0.0f, H[lng] - r); Cp.m_bMass = false;
                                Cp.m_Local = { Sh.m_Local.m_P + Sh.m_Local.m_Q * Pl, (Sh.m_Local.m_Q * Qy).NormalizeCopy() };
                                Add.push_back(Cp);
                            }
                            else for (int end = -1; end <= 1; end += 2)
                            {
                                const auto Pl = Ax[d] * (sd * (H[d] - r)) + Ax[lng] * (float(end) * (H[lng] - r));
                                xanimation::body_shape Sp; Sp.m_Kind = xanimation::shape_kind::SPHERE; Sp.m_Radius = r; Sp.m_bMass = false;
                                Sp.m_Local = { Sh.m_Local.m_P + Sh.m_Local.m_Q * Pl, xmath::fquat::fromIdentity() };
                                Add.push_back(Sp);
                            }
                            Sh.m_bCollide = false;
                        }
                        for (auto& Sp : Add) B.m_Shapes.push_back(Sp);
                        std::printf("[Ragdoll] bone %d: the foot box weighs only, %zu sole spheres (r %.3f) touch\n", B.m_Bone, Add.size(), r);
                    }
                }
                std::printf("[Ragdoll] %u bodies, %u joints, %.1f kg; joint anchors at the skeleton's rest %.2f mm apart (0: the rest it was compiled with)\n"
                    , pRag->m_nBodies, pRag->m_nJoints, pRag->m_TotalMass, 1000 * GE.m_G.m_RestAnchorGap);
            }
            if (!GE.m_G.m_Graph.m_bOk) return Fail("its joints name bodies it does not have");

            // the animated pose now and one fixed step back (the motion it carries into the bodies)
            const float Dt = Game.m_Time.m_FixedDeltaTime;
            std::vector<xanimation::rigid> W0, W1;
            float Scale = 1; const auto EW = WorldFrame(T, pParent, Scale);       // (a child (a player's Lilly on its capsule): its world pose)
            entity_state Feet; Feet.m_pGraph = &GE.m_G.m_Graph; Feet.m_pSD = &S; FootShapes(Feet, Ent.m_Value);     // (2026-12-03 night: the first pose stands on ITS feet - the foot
            m_pFrameLoop = nullptr; m_FlFeet = Feet.m_FlFeet;                                                             //  placement had no soles here and the bodies started 3.6 cm in the floor)
            m_FlSoles = Feet.m_FlSoles.size() == Feet.m_FlFeet.size() ? std::span<const std::array<xmath::fvec3, 8>>(Feet.m_FlSoles) : std::span<const std::array<xmath::fvec3, 8>>();
            if (!AnimatedWorlds(Skin, pAnim, EW, Scale, Dt, W0, W1)) return Fail("its skeleton is not loaded");
            if (pAnim && pAnim->m_bPlaying && pAnim->m_bRootMotion)
            {   // R219 (Tomas 2026-12-02 "This should not be require... otherwise we have failed"): the bodies start with the clip's WHOLE motion - its root
                // motion too. W0 was sampled on the entity's frame now, so a walking clip's bodies started standing still while the capsule walked
                // off at full speed: KE 50 J of in-place swing, a jolt in the first second. The frame one step back is moved back by the clip's own root step.
                const std::uint64_t Pk = pAnim->m_Package.empty() ? 0 : pAnim->m_Package.m_Instance.m_Value;
                auto* pPkg = Pk ? static_cast<xanim_package::anim_package*>(xlioncore::resources::GetResource(anim_package_type_guid_v.m_Value, Pk)) : nullptr;
                if (pPkg && pAnim->m_Clip >= 0 && pAnim->m_Clip < int(pPkg->getClips().size()))
                {
                    const float t1 = pAnim->m_Time, t0 = t1 - Dt * pAnim->m_Speed;
                    auto D = xanimation::RootMotionDelta(*pPkg, pAnim->m_Clip, t0, t1); D.m_Y = 0;
                    if (D.Length() < 1.0f)      // (a loop's wrap: skip)
                    {
                        auto EW0 = EW; EW0.m_P = EW.m_P - EW.m_Q * (D * Scale);
                        std::vector<xanimation::rigid> V0, V1;
                        if (AnimatedWorlds(Skin, pAnim, EW0, Scale, Dt, V0, V1)) W0.swap(V0);
                    }
                }
            }

            m_FlFeet = {}; m_FlSoles = {};     // (Feet ends here)
            xlioncore::physics::ragdoll_params Params;
            Params.m_Size = 2 * (pRag->m_Capsule.m_HalfSegment + pRag->m_Capsule.m_Radius) * Scale;
            if (Params.m_Size <= 0.01f) Params.m_Size = 1.7f;
            if (const char* p = xlionrender::Env("XLION_RAGDOLL_SUBSTEPS"); p && *p) Params.m_SubSteps = std::max(1, std::atoi(p));      // (a narrowing switch)
            std::string Note;
            R.m_pRuntime = xlioncore::physics::ActivateRagdoll(getGameMgr(), GE.m_G.m_Graph, GE.m_Rest, W0, W1, Dt, GE.m_G.m_Filter, Params, &Note);
            if (R.m_pRuntime == nullptr) return Fail("the game has no physics world");
            if (pParent) xlioncore::physics::RagdollIgnoreEntity(getGameMgr(), *R.m_pRuntime, pParent->m_Value.m_Value);     // (its carrier's body: the same character)

            auto& St = m_State[Ent.m_Value];
            {   // (the scorecard and the summary clock survive a re-activation - a get-up must not erase the fall from the score)
                auto Keep = std::make_tuple(St.m_BodyErr, St.m_nBodyErr, St.m_DriftSum, St.m_DriftMax, St.m_GSum, St.m_RSum, St.m_GMax, St.m_T, St.m_TimeErrSum, St.m_TimeErrMax, St.m_nTimeErr, St.m_nFalls);
                St = {};
                std::tie(St.m_BodyErr, St.m_nBodyErr, St.m_DriftSum, St.m_DriftMax, St.m_GSum, St.m_RSum, St.m_GMax, St.m_T, St.m_TimeErrSum, St.m_TimeErrMax, St.m_nTimeErr, St.m_nFalls) = Keep;
            }
            const auto Hips = xlioncore::physics::RagdollRootBody(*R.m_pRuntime, 1.0f);
            St.m_Offset = T.m_Position - Hips.m_P;
            St.m_Lead.clear(); St.m_LeadT = 0; St.m_LeadNow.clear(); St.m_bClipFallen = false;
            St.m_E = EW; St.m_Scale = Scale; St.m_pGraph = &GE.m_G.m_Graph; St.m_pSD = &S;
            St.m_Sleep = 0.05f * std::sqrt(Params.m_Size / 1.7f);
            xlioncore::physics::ragdoll_stats Stats; xlioncore::physics::RagdollStats(*R.m_pRuntime, Stats);
            St.m_KE0 = Stats.m_KE; St.m_Y0 = Stats.m_ComY; St.m_Mass = Stats.m_Mass;
            float Low = 1e30f; for (const auto& W : W1) Low = std::min(Low, W.m_P.m_Y);
            std::printf("[Ragdoll] entity 0x%llX activated: %d bodies, %.1f kg, size %.2f m, KE %.2f J, COM speed max %.2f m/s, COM y %.3f, lowest bone y %.3f, anim time %.3f%s%s\n"
                , (unsigned long long)Ent.m_Value, Stats.m_nBodies, Stats.m_Mass, Params.m_Size, Stats.m_KE, Stats.m_MaxSpeed, Stats.m_ComY, Low, pAnim ? pAnim->m_Time : 0.0f, Note.empty() ? "" : "; ", Note.c_str());
            std::fflush(stdout);
            return true;
        }
    };

    struct system : xecs::system::instance
    {
        constexpr static auto typedef_v = xecs::system::type::update{ .m_pName = "Render" };
        using query = std::tuple<xecs::query::must<const xlioncore::transform, const primitive>>;

        system(xecs::game_mgr::instance& GameMgr) noexcept : xecs::system::instance(GameMgr), m_pWorld(&GameMgr) {}

        const void* m_pWorld;   // the world this system belongs to (the key the host names when it draws or picks)

        // The layout of every Text of this world, kept until what it depends on changes: the text, the font, the size, the wrap, the spacing, the alignment, the anchor, and the atlas it reads
        // (never the transform, the camera, the color: those are not in a layout). Entries not seen in a frame are dropped.
        struct cached_text
        {
            std::size_t                     m_Hash      = 0;
            text_layout::result             m_Layout;
            xlioncore::resources::font_view m_Font;
            int                             m_Frame     = 0;
        };
        std::unordered_map<std::uint64_t, cached_text>  m_Texts;
        int                                             m_Frame = 0;
        std::pair<int, view>                            m_PrimitivesInScene{ -1, view::SCENE };     // (the frame and view whose RenderScene drew the Primitives: Collect leaves them out)
        std::unique_ptr<scene_renderer>                 m_pGameScene;   // (the GAME view's own renderer: a separate Game window draws the game while the editor's viewport keeps its own, 2026-12-04 - Tomas)
        std::unique_ptr<scene_renderer>                 m_pScene;       // the forward renderer of this world (Meshes, lights, Environment), made the first time it is asked to render
        view_options                                    m_ViewOptions;  // the editor's viewing choices (xRenderEditor::SetViewOptions): on top of the Environment, never saved

        static void Mix(std::size_t& Hash, std::size_t Value) noexcept { Hash ^= Value + 0x9E3779B97F4A7C15ull + (Hash << 6) + (Hash >> 2); }
        static std::size_t Bits(float V) noexcept { std::uint32_t B; std::memcpy(&B, &V, sizeof(B)); return B; }

        // The layout of the Text of an entity: null while its font is not there (no font chosen, not compiled yet, or the texture of its atlas not made yet). Rebuilt only when it has changed.
        const text_layout::result* LayoutOf(std::uint64_t Entity, const text& Tx) noexcept
        {
            if (Tx.m_Font.empty()) return nullptr;
            xlioncore::resources::font_view Font;
            if (!xlioncore::resources::GetFont(Tx.m_Font.m_Instance.m_Value, Font)) return nullptr;

            const auto Dimensions = Font.m_pTexture->getTextureDimensions();
            text_layout::settings Settings;
            Settings.m_WrapEm      = Tx.m_WrapWidth > 0.0f && Tx.m_Size > 0.0f ? Tx.m_WrapWidth / Tx.m_Size : 0.0f;
            Settings.m_LineSpacing = Tx.m_LineSpacing;
            Settings.m_HAlign      = Tx.m_HAlign;
            Settings.m_VAnchor     = Tx.m_VAnchor;
            Settings.m_PixelSize   = Tx.m_SizeMode == text_size_mode::SCREEN ? Tx.m_Size : 0.0f;       // BITMAP: seen at that many pixels, or (in the world) the biggest baked size
            Settings.m_AtlasWidth  = static_cast<int>(Dimensions[0]);
            Settings.m_AtlasHeight = static_cast<int>(Dimensions[1]);

            std::size_t Hash = std::hash<std::wstring_view>{}(Tx.m_Text);
            Mix(Hash, reinterpret_cast<std::size_t>(Font.m_pFont));
            Mix(Hash, Bits(Settings.m_WrapEm));      Mix(Hash, Bits(Settings.m_LineSpacing)); Mix(Hash, Bits(Settings.m_PixelSize));
            Mix(Hash, static_cast<std::size_t>(Settings.m_HAlign)); Mix(Hash, static_cast<std::size_t>(Settings.m_VAnchor));
            Mix(Hash, static_cast<std::size_t>(Settings.m_AtlasWidth)); Mix(Hash, static_cast<std::size_t>(Settings.m_AtlasHeight));

            auto& Entry = m_Texts[Entity];
            Entry.m_Frame = m_Frame;
            if (Entry.m_Hash != Hash || Entry.m_Font.m_pFont != Font.m_pFont)
            {
                text_layout::Layout(*Font.m_pFont, Tx.m_Text, Settings, Entry.m_Layout);
                Entry.m_Hash = Hash;
                Entry.m_Font = Font;
            }
            return &Entry.m_Layout;
        }

        // What the editor and its tests ask: the layout of the Text of an entity as lines of text. False when the entity has no Text.
        bool DescribeText(std::uint64_t Entity, std::string& Out) noexcept
        {
            bool bFound = false;
            const auto Found = findEntity(xecs::component::entity{ Entity }, [&](const text& Tx) noexcept
            {
                bFound = true;
                if (Tx.m_Font.empty()) { Out = "DescribeText: no font is chosen"; return; }
                if (const auto* pLayout = LayoutOf(Entity, Tx))
                    Out = std::format("DescribeText: ok\nLines={}\nQuads={}\nMissing={}\nBounds={:.4f},{:.4f},{:.4f},{:.4f}", pLayout->m_nLines, pLayout->m_Quads.size(), pLayout->m_nMissing
                                     , pLayout->m_Min.m_X, pLayout->m_Min.m_Y, pLayout->m_Max.m_X, pLayout->m_Max.m_Y);
                else
                    Out = "DescribeText: the font is not loaded (it is not compiled yet, or its atlas is not made)";
            });
            (void)Found;
            return bFound;
        }

        void OnCreate(void)  noexcept { SetActiveSystemInternal(m_pWorld, this); }
        void OnDestroy(void) noexcept { SetActiveSystemInternal(m_pWorld, nullptr); }
        void OnUpdate(void)  noexcept {} // required by xECS (else it Foreach's operator()); work is in Collect

        // The axes of the text in the world, as long as the scale of the entity (the shader replaces them when the text faces the camera, keeping the lengths).
        // Screen size mode ignores the scale: the size is in pixels, only the position places the text.
        static void TextAxes(const xlioncore::world_pose& T, const text& Tx, xmath::fvec3& AxisX, xmath::fvec3& AxisY) noexcept
        {
            xmath::fmat4 L2W;
            L2W.setupSRT(T.m_Scale, T.m_Rotation, T.m_Position);
            const xmath::fvec4 X = L2W * xmath::fvec4(1.0f, 0.0f, 0.0f, 0.0f);
            const xmath::fvec4 Y = L2W * xmath::fvec4(0.0f, 1.0f, 0.0f, 0.0f);
            AxisX = xmath::fvec3(X.m_X, X.m_Y, X.m_Z);
            AxisY = xmath::fvec3(Y.m_X, Y.m_Y, Y.m_Z);
            if (Tx.m_SizeMode == text_size_mode::SCREEN) { AxisX.NormalizeSafe(); AxisY.NormalizeSafe(); }
        }

        // What a view leaves out of the world: what the game says is not drawn (no_render, in every view) and, in the editor's scene view, what the editor hid (editor_no_render). An entity with
        // an exclusive disable tag (the game's or the editor's) is not in any query to begin with.
        static void LeaveOut(xecs::query::instance& Query, view View) noexcept
        {
            Query.m_NoneOf.AddFromComponents<xlioncore::no_render_tag>();
            static const bool s_GameAsScene = std::getenv("XLION_GAMEVIEW_AS_SCENE") != nullptr;     // (a test, item 150: the GAME view leaves out what the editor hides too)
            if (View == view::SCENE || s_GameAsScene) Query.m_NoneOf.AddFromComponents<xecs::editor::no_render_tag>();
        }

        // The Texts of the world: their layouts are kept up to date (the drawing of them comes next to this). The resource system of the core starts here, the first time there is a device.
        void CollectText(view View, const roles* pRoles = nullptr) noexcept
        {
            ++m_Frame;
            if (auto* pDevice = GetDeviceInternal())
                xlioncore::resources::Initialize(*pDevice, getGameMgr().m_SceneMgr.m_ProjectPath.c_str());

            xecs::query::instance Query;
            Query.m_Must.AddFromComponents<xlioncore::transform, text>();
            LeaveOut(Query, View);
            auto S = Search(Query);
            int nSeen = 0, nWithLayout = 0;
            Foreach(S, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const text& Tx, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
            {
                if (pRoles && (pRoles->IsHidden(Ent.m_Value) || pRoles->IsContext(Ent.m_Value))) return;       // the Texts of the context are not drawn (the fade quad is for solids), nor those of the hidden instance
                const auto T = xlioncore::WorldOf(Local, pParent, pRender, xlioncore::FixedInterpolateOf(getGameMgr()));   // a child's Transform is relative to its parent: what is drawn is at its world pose
                ++nSeen;
                const auto* pLayout = LayoutOf(Ent.m_Value, Tx);
                if (!pLayout) return;
                ++nWithLayout;

                // The same guard as the Primitive: one entity with a degenerate scale must not take the frame down.
                if (!T.m_Scale.isFinite() || T.m_Scale.m_X == 0.0f || T.m_Scale.m_Y == 0.0f || T.m_Scale.m_Z == 0.0f) return;

                xmath::fvec3 AxisX, AxisY;
                TextAxes(T, Tx, AxisX, AxisY);
                g_TextRenderer.Submit(m_Texts[Ent.m_Value].m_Font, *pLayout, Tx, T.m_Position, AxisX, AxisY);
            });

            g_TextRenderer.NoteCollected(nSeen, nWithLayout);
            std::erase_if(m_Texts, [&](const auto& Pair) noexcept { return m_Frame - Pair.second.m_Frame > 3; });       // (not "this one": two views collect in turn, and each sees entities the other does not)
        }

        // pRoles (the editor's session, null: every entity is the document): the hidden entities are not submitted; the context ones are, and the renderer draws them first, faded (xlionrender::roles).
        void Collect(view View = view::SCENE, const roles* pRoles = nullptr) noexcept
        {
            xlioncore::PropagateHierarchy(*this);       // the world pose of every child, from the Transforms as they are now (this is after everything that moves things)
            CollectText(View, pRoles);
            if (m_PrimitivesInScene.second == View && m_Frame - m_PrimitivesInScene.first <= 3) return;     // (the scene of this view draws them: RenderScene, a Collect or two ago - views collect in turn)
            xecs::query::instance Query;
            Query.m_Must.AddFromComponents<xlioncore::transform, primitive>();
            LeaveOut(Query, View);
            auto S = Search(Query);

            Foreach(S, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const primitive& Prim, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
            {
                if (pRoles && pRoles->IsHidden(Ent.m_Value)) return;
                const auto T = xlioncore::WorldOf(Local, pParent, pRender, xlioncore::FixedInterpolateOf(getGameMgr()));   // a child's Transform is relative to its parent: what is drawn is at its world pose
                // setupSRT asserts on a zero/non-finite scale (a degenerate world matrix has no
                // inverse, breaking anything downstream that needs one) - correct as a contract
                // check on ITS OWN inputs, but Transform.Scale here comes from arbitrary upstream
                // data (a saved level, a script, a gizmo drag, hand-typed Inspector zeros), any one
                // of which corrupting a single entity must not crash the whole render loop for
                // every OTHER entity too. Direct user report: a zeroed Scale on one entity in a
                // saved level asserted (Debug) on load. Skip just that entity's draw instead.
                if (!T.m_Scale.isFinite() || T.m_Scale.m_X == 0.0f || T.m_Scale.m_Y == 0.0f || T.m_Scale.m_Z == 0.0f)
                    return;

                // Unit mesh half-extents are 0.5 (ShapeLocalHalfExtents). Size is Transform.Scale
                // only: setupSRT(Scale, ...) => world half-extents = 0.5 * Scale. Outline Draw uses
                // this same L2W (Item.m_L2W shared with the solid draw).
                xmath::fmat4 L2W;
                L2W.setupSRT(T.m_Scale, T.m_Rotation, T.m_Position);
                SubmitInternal(Prim.m_Shape, L2W, T.m_Scale, Prim.m_Color, Ent.m_Value);
            });
        }

        // The world's Meshes, lights and Environment as this frame's scene, rendered into the world's view (xlionrender_scene_renderer.h); the host
        // blits it (BlitScene). Called while the frame is built, before the UI is rendered: it records render passes.
        void RenderScene(xgpu::window& Window, xgpu::tools::view& Camera, int W, int H, view View, scene_renderer::overlay_fn pOverlay, void* pUser, const roles* pRoles) noexcept
        {
            auto* pDevice = GetDeviceInternal();
            if (!pDevice) return;
            xlioncore::resources::Initialize(*pDevice, getGameMgr().m_SceneMgr.m_ProjectPath.c_str());
            XPROFILE_MEM_OWNER("LIONRender: a world's scene renderer");        // (the profiler's memory map: its views, GI, meshes, shadows...)
            auto& pScene = View == view::GAME ? m_pGameScene : m_pScene;     // (one renderer per view: its targets, history and GI are its own)
            if (!pScene) pScene = std::make_unique<scene_renderer>();
            auto& R = *pScene;
            if (!R.Init(*pDevice)) return;
            { auto* pAnimSys = findSystem<animation_system>(); R.m_pUpdated = pAnimSys ? &pAnimSys->m_Poser : nullptr; }     // (K0c: the poses the update made)
            if (auto* pRag = findSystem<ragdoll_system>()) { pRag->m_Eye = Camera.getPosition(); pRag->m_bEye = true; }     // (the step planner's distance LOD)

            xlioncore::PropagateHierarchy(*this);
            R.Begin();
            R.m_Scene.m_SelectedUser = GetSelectedInternal();
            const auto Interpolate = xlioncore::FixedInterpolateOf(getGameMgr());
            const auto L2WOf = [&](const xlioncore::transform& Local, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender, xmath::fmat4& L2W) noexcept
            {
                const auto T = xlioncore::WorldOf(Local, pParent, pRender, Interpolate);
                if (!T.m_Scale.isFinite() || T.m_Scale.m_X == 0.0f || T.m_Scale.m_Y == 0.0f || T.m_Scale.m_Z == 0.0f) return false;    // a degenerate scale: not drawn (as the Primitive)
                L2W.setupSRT(T.m_Scale, T.m_Rotation, T.m_Position);
                return true;
            };
            const auto Hidden = [&](std::uint64_t Entity) noexcept { return pRoles && pRoles->IsHidden(Entity); };
            const auto Each = [&]<typename T_COMPONENT>(auto&& Fn)
            {
                xecs::query::instance Query;
                Query.m_Must.AddFromComponents<xlioncore::transform, T_COMPONENT>();
                LeaveOut(Query, View);
                auto S = Search(Query);
                Foreach(S, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const T_COMPONENT& C, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
                {
                    xmath::fmat4 L2W;
                    if (Hidden(Ent.m_Value) || !L2WOf(Local, pParent, pRender, L2W)) return;
                    Fn(Ent.m_Value, C, L2W);
                });
            };
            {   // first: the meshes need to know whether GI is on (their surfels are baked when it is)
                xecs::query::instance Query;
                Query.m_Must.AddFromComponents<environment>();
                auto S = Search(Query);
                bool bFirst = true;
                Foreach(S, [&](const environment& E) noexcept { if (bFirst) R.SetEnvironment(E); bFirst = false; });
                {   // the SkyDome (one per level: the first): the background - after the Environment, whose cube map it defaults to
                    xecs::query::instance QDome;
                    QDome.m_Must.AddFromComponents<sky_dome>();
                    auto SD = Search(QDome);
                    bool bDome = true;
                    Foreach(SD, [&](const sky_dome& D) noexcept { if (bDome) R.SetSkyDome(D); bDome = false; });
                }
                auto& G = R.m_Scene.m_GI;                                   // the editor's viewing choices on top (view_options)
                if (m_ViewOptions.m_GIDebug >= 0) G.m_Debug = static_cast<gi_debug>(m_ViewOptions.m_GIDebug);
                if (m_ViewOptions.m_bNoGI)        G.m_bEnable   = false;
                if (m_ViewOptions.m_bNoPerPixel)  G.m_bPerPixel = false;
                if (m_ViewOptions.m_bNoMoments)   G.m_bMoments  = false;
                if (m_ViewOptions.m_bPathTraced)  G.m_bPathTraced = true;
                if (m_ViewOptions.m_GITraceAllowanceMs >= 0) G.m_TraceAllowanceMs = m_ViewOptions.m_GITraceAllowanceMs;
            }
            R.m_Renderer.m_bBoxesOnly    = m_ViewOptions.m_bBoxesOnly;         // huge meshes: their boxes, or the clusters a frame budget allows
            R.m_Renderer.m_FrameBudgetMs = m_ViewOptions.m_FrameBudgetMs;
            R.m_Renderer.m_bGPUCull      = !m_ViewOptions.m_bNoGPUCull;        // GPU cluster culling: on, its occlusion, frozen
            R.m_Renderer.m_bGPUOcclusion = !m_ViewOptions.m_bNoGPUOcclusion;
            R.m_Renderer.m_bFreezeCull   = m_ViewOptions.m_bFreezeCull;
            {   // the Meshes, with their MeshMaterial when they have one (old files: OldMaterials lists them for the editor to convert)
                xecs::query::instance Query;
                Query.m_Must.AddFromComponents<xlioncore::transform, mesh>();
                LeaveOut(Query, View);
                auto S = Search(Query);
                m_OldMaterials.clear();
                Foreach(S, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const mesh& C, const mesh_material* pMaterial, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
                {
                    if (HasOldMaterials(C, pMaterial)) m_OldMaterials.push_back(Ent.m_Value);
                    xmath::fmat4 L2W;
                    if (Hidden(Ent.m_Value) || !L2WOf(Local, pParent, pRender, L2W)) return;
                    R.AddMesh(C, pMaterial, L2W, Ent.m_Value);
                });
            }
            {   // the Primitives, as Meshes of this scene (one depth with everything else); Collect leaves them out of the old overlay for this view
                xecs::query::instance Query;
                Query.m_Must.AddFromComponents<xlioncore::transform, primitive>();
                LeaveOut(Query, View);
                auto S = Search(Query);
                Foreach(S, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const primitive& Prim, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
                {
                    if (Hidden(Ent.m_Value)) return;
                    const auto T = xlioncore::WorldOf(Local, pParent, pRender, Interpolate);
                    if (!T.m_Scale.isFinite() || T.m_Scale.m_X == 0.0f || T.m_Scale.m_Y == 0.0f || T.m_Scale.m_Z == 0.0f) return;     // (the same guard as Collect)
                    R.AddPrimitive(Prim.m_Shape, Prim.m_Color, T, Ent.m_Value);
                });
                m_PrimitivesInScene = { m_Frame, View };
            }
            {   // the Skinned Meshes, posed by their Animation when they have one
                xecs::query::instance Query;
                Query.m_Must.AddFromComponents<xlioncore::transform, skinned_mesh>();
                LeaveOut(Query, View);
                auto S = Search(Query);
                const float Alpha = [&] { const auto* pG = xlioncore::game::From(getGameMgr()); return pG ? pG->m_Time.m_FixedInterpolate : 1.0f; }();
                Foreach(S, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const skinned_mesh& C, const animation* pAnim, const ragdoll* pRagdoll, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
                {
                    xmath::fmat4 L2W;
                    if (Hidden(Ent.m_Value) || !L2WOf(Local, pParent, pRender, L2W)) return;
                    R.AddSkinnedMesh(C, pAnim, L2W, Ent.m_Value, pRagdoll && pRagdoll->m_bActive ? pRagdoll->m_pRuntime : nullptr, Alpha);
                });
                static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
                if (bLog && R.m_pUpdated && (R.m_pUpdated->m_Update % 300) == 1)      // (K0c: who posed the characters)
                    std::printf("[AnimPose] update %u: %d skinned meshes drawn, %d posed by the Animation system\n", R.m_pUpdated->m_Update, R.m_Stats.m_Meshes, R.m_Stats.m_PosedByUpdate);
            }
            Each.template operator()<light_sun>  ([&](std::uint64_t,   const light_sun& C,   const xmath::fmat4& L2W) { R.AddSun(C, L2W); });
            Each.template operator()<light_point>([&](std::uint64_t Id, const light_point& C, const xmath::fmat4& L2W) { R.AddPoint(C, L2W * xmath::fvec3(0, 0, 0), Id); });
            Each.template operator()<light_spot> ([&](std::uint64_t Id, const light_spot& C,  const xmath::fmat4& L2W) { R.AddSpot(C, L2W, Id); });
            Each.template operator()<reflection_probe_component>([&](std::uint64_t, const reflection_probe_component& C, const xmath::fmat4& L2W) { R.AddProbe(C, L2W); });
            R.Render(Window, Camera, W, H, pOverlay, pUser);
        }

        void BlitScene(xgpu::cmd_buffer& CmdBuffer) noexcept { if (m_pScene) m_pScene->Blit(CmdBuffer); }
        void BlitGameScene(xgpu::cmd_buffer& CmdBuffer) noexcept { if (m_pGameScene) m_pGameScene->Blit(CmdBuffer); }
        std::uint64_t PickPixel(int X, int Y, float* pDistance = nullptr) noexcept { if (pDistance) *pDistance = 0.0f; return m_pScene ? m_pScene->PickPixel(X, Y, pDistance) : ~0ull; }      // (the G-buffer prepass's id: xRenderEditor::PickPixel)

        // Old files' material data (a MeshMaterial, the Mesh's deprecated Materials list): the Meshes the last RenderScene found with it, and one
        // of them converted into its Mesh's own slots (UpgradeOldMaterials: false while its materials load, or when it has none)
        std::vector<std::uint64_t> m_OldMaterials;
        bool UpgradeOldMaterialsOf(std::uint64_t Entity) noexcept
        {
            bool bDone = false;
            xecs::query::instance Query;
            Query.m_Must.AddFromComponents<mesh>();
            auto S = Search(Query);
            Foreach(S, [&](const xecs::component::entity& Ent, mesh& M, mesh_material* pOld) noexcept
            {
                if (!bDone && Ent.m_Value == Entity) bDone = UpgradeOldMaterials(M, pOld);
            });
            return bDone;
        }

        // What the last RenderScene had (the editor's DescribeScene, tests)
        std::string DescribeScene() const noexcept
        {
            if (!m_pScene) return "DescribeScene: not rendered yet";
            const auto& S  = m_pScene->m_Stats;
            const auto& GI = m_pScene->m_Renderer.getGIStats();
            const auto  C  = m_pScene->m_Renderer.getCullStats();     // (the clusters kept: read back a few frames late)
            const auto  L  = m_pScene->m_Renderer.getLightStats();
            const auto& V  = m_pScene->m_Renderer.getVSMReport();
            return std::format("DescribeScene: ok\nViewW={}\nViewH={}\nMeshes={}\nDrawn={}\nWaiting={}\nConstantSlots={}\nMaterials={}\nSun={}\nLights={}\nDrawsRendered={}\nGIMeshes={}\nGIUpdated={}\nGIRays={}\nGIMs={:.2f}\nGILoadMs={:.0f}\nGILoadParts={:.0f}/{:.0f}/{:.0f}\nGIBad={}\nGICaptured={}\nGIEmissive={}\nGIAlbedo={:.3f},{:.3f},{:.3f}\nGILinks={}\nGIMaxEmitted={:.4f}\nGIMaxEmitter={:.3f},{:.3f},{:.3f}\nGICapturing={}\nGIUnsupported={}\nGITraceMs={:.2f}\nGIUploadMs={:.2f}\nBoxesOnly={}\nFrameBudgetMs={:.0f}\nClustersInView={}\nClustersDrawn={}\nBoxes={}\nIndexAllowance={}\nBudgetFrameMs={:.1f}\nGPUCullCandidates={}\nGPUCullRuns={}\nGPUCullDrawn={}\nGPUCullPrepass={}\nGPUCullPass2={}\nGPUCullFrozen={}\nGPUCullTriangles={}\nGPUCullOcclusionSkipped={}\nGPUCullOccludedShare={:.2f}\nGPUCullMs={:.3f}\nGPUCullOccludeMs={:.3f}"
                              , m_pScene->m_View.m_Width, m_pScene->m_View.m_Height, S.m_Meshes, S.m_Drawn, S.m_Waiting, S.m_ConstantSlots, S.m_Materials, S.m_bSun, S.m_Lights, m_pScene->m_Renderer.getDrawsRendered()
                              , S.m_GIMeshes, GI.m_Updated, GI.m_Rays, GI.m_Ms, m_pScene->m_TotalGILoadMs, m_pScene->m_GILoadPartMs[0], m_pScene->m_GILoadPartMs[1], m_pScene->m_GILoadPartMs[2], GI.m_nBad, GI.m_nColored, GI.m_nEmissive, GI.m_MeanAlbedo.m_X, GI.m_MeanAlbedo.m_Y, GI.m_MeanAlbedo.m_Z, GI.m_nLinks, GI.m_MaxEmitted, GI.m_MaxEmitter.m_X, GI.m_MaxEmitter.m_Y, GI.m_MaxEmitter.m_Z, int(m_pScene->m_Renderer.isGICapturingAny()), GI.m_nUnsupported, GI.m_TraceMs, GI.m_UploadMs
                              , int(m_pScene->m_Renderer.m_bBoxesOnly), m_pScene->m_Renderer.m_FrameBudgetMs, m_pScene->m_Renderer.getBudgetStats().m_nClusters, m_pScene->m_Renderer.getBudgetStats().m_nDrawn
                              , m_pScene->m_Renderer.getNotDrawn().size(), m_pScene->m_Renderer.getBudgetStats().m_Allowance, m_pScene->m_Renderer.getBudgetStats().m_FrameMs
                              , C.m_nCandidates, C.m_nRuns, C.m_nDrawn, C.m_nPrepassDrawn, C.m_nDrawnPass2, int(C.m_bFrozen), C.m_nTriangles, int(C.m_bOcclusionSkipped), C.m_OccludedShare, C.m_CullGpuMs, C.m_OccludeGpuMs)
                 + std::format("\nLightsLocal={}\nLightsDropped={}\nLightsShadowed={}\nLightsShadowFallback={}\nLightsShadowStale={}\nLightCellsOverflow={}\nLightCellsMB={:.1f}"
                              , L.m_nLights, L.m_nDropped, L.m_nShadowed, L.m_nShadowFallback, L.m_nShadowStale, L.m_nOverflowCells, L.m_CellRingMB)
                 + std::format("\nSunPages={}\nSunPagesRendered={}\nSunPagesNet={}\nSunPagesRejected={}\nSunPagesResident={}\nSunPoolLoad={:.2f}\nSunDynamicBias={:.2f}\nSunPixels={}\nSunPixelsOwnLevel={}\nSunPixelsCoarser={}\nSunPixelsNone={}\nSunRequestMs={:.3f}"
                              , 1, V.m_Pages.m_Rendered, V.m_Pages.m_RenderedPinned, V.m_Pages.m_Rejected, V.m_Pages.m_ResidentFine + V.m_Pages.m_ResidentPinned, V.m_Pages.m_PoolLoad, V.m_Pages.m_DynamicBias
                              , V.m_Counters[0], V.m_Counters[1], V.m_Counters[2], V.m_Counters[3], V.m_RequestGpuMs)
                 + LocalPages();
        }

        // The local lights' shadow pages (P1d): this frame's, and a ring late the request pass's pixel-light pairs by how they were shaded
        std::string LocalPages() const noexcept
        {
            const auto& P = m_pScene->m_Renderer.getLocalReport();
            return std::format("\nLocalPagesLights={}\nLocalPagesRequested={}\nLocalPagesRendered={}\nLocalPagesPinnedRendered={}\nLocalPagesRejected={}\nLocalPagesResident={}\nLocalPagesPinned={}\nLocalPagesStale={}\nLocalPixels={}\nLocalPixelsOwnLevel={}\nLocalPixelsCoarser={}\nLocalPixelsNone={}"
                              , P.m_Pages.m_Lights, P.m_Pages.m_Requested, P.m_Pages.m_Rendered, P.m_Pages.m_RenderedPinned, P.m_Pages.m_Rejected, P.m_Pages.m_Resident, P.m_Pages.m_ResidentPinned
                              , P.m_Pages.m_Stale, P.m_Counters[0], P.m_Counters[1], P.m_Counters[2], P.m_Counters[3]);
        }

        // The GI's main-thread time in the last RenderScene, all of it (the update and the upload: what the host's shared allowance is charged)
        float GITraceMs() const noexcept { return m_pScene ? float(m_pScene->m_Renderer.getGIStats().m_UpdateGIMs) : 0.0f; }

        // The GI's surfels of the last RenderScene to a CSV file (gi::world::Dump): the surfels written, -1 when there is no GI
        int DumpGI(const char* pPath) const noexcept { return m_pScene ? m_pScene->m_Renderer.DumpGI(pPath) : -1; }

        // Ray-vs-OBB: Transform Position/Rotation + half-extents 0.5*Scale (matches Collect L2W).
        // Closest hit wins. MaxT caps the ray (e.g. ground-plane hit) so empty floor clears
        // selection instead of selecting through distant AABBs.
        // The box of an entity (what Pick tests): its center, rotation and half extents in the world. False: none (a light, a text, not there)
        bool EntityBox(std::uint64_t Entity, xmath::fvec3& Center, xmath::fquat& Rotation, xmath::fvec3& Half) noexcept
        {
            bool bFound = false;
            xecs::query::instance MeshQuery;
            MeshQuery.m_Must.AddFromComponents<xlioncore::transform, mesh>();
            auto MS = Search(MeshQuery);
            Foreach(MS, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const mesh& M, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
            {
                if (bFound || Ent.m_Value != Entity || M.m_Geom.empty()) return;
                auto* pGeom = static_cast<xgeom_static::xgpu::geom*>(xlioncore::resources::GetResource(geom_static_type_guid_v.m_Value, M.m_Geom.m_Instance.m_Value));
                if (!pGeom) return;
                const auto T = xlioncore::WorldOf(Local, pParent, pRender, xlioncore::FixedInterpolateOf(getGameMgr()));
                if (!T.m_Scale.isFinite()) return;
                const xmath::fvec3 LocalCenter = (pGeom->m_BBox.m_Min + pGeom->m_BBox.m_Max) * 0.5f;
                Half     = ((pGeom->m_BBox.m_Max - pGeom->m_BBox.m_Min) * 0.5f * T.m_Scale).AbsCopy();
                Center   = T.m_Position + T.m_Rotation.RotateVector(LocalCenter * T.m_Scale);
                Rotation = T.m_Rotation;
                bFound   = true;
            });
            if (bFound) return true;
            xecs::query::instance Query;
            Query.m_Must.AddFromComponents<xlioncore::transform, primitive>();
            auto S = Search(Query);
            Foreach(S, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const primitive&, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
            {
                if (bFound || Ent.m_Value != Entity) return;
                const auto T = xlioncore::WorldOf(Local, pParent, pRender, xlioncore::FixedInterpolateOf(getGameMgr()));
                if (!T.m_Scale.isFinite()) return;
                Center = T.m_Position; Rotation = T.m_Rotation; Half = (T.m_Scale * 0.5f).AbsCopy(); bFound = true;
            });
            return bFound;
        }

        // bMeshes false: what draws no id into the G-buffer only (primitives, texts, lamps) - the click's second pick, in front of PickPixel's surface
        std::uint64_t Pick(const xmath::fvec3& Origin, const xmath::fvec3& Dir, float MaxT = std::numeric_limits<float>::max(), view View = view::SCENE, const roles* pRoles = nullptr, bool bMeshes = true) noexcept
        {
            xecs::query::instance Query;
            Query.m_Must.AddFromComponents<xlioncore::transform, primitive>();
            LeaveOut(Query, View);
            auto S = Search(Query);

            xeditor_tools::picking::closest_hit<std::uint64_t> Hit;
            // The context and the hidden are never picked: nothing of them has an id to find (editing in context, prefabs_plan.md phase 7).
            const auto NotPickable = [&](std::uint64_t Entity) noexcept { return pRoles && (pRoles->IsContext(Entity) || pRoles->IsHidden(Entity)); };
            Foreach(S, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const primitive&, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
            {
                if (NotPickable(Ent.m_Value)) return;
                const auto T = xlioncore::WorldOf(Local, pParent, pRender, xlioncore::FixedInterpolateOf(getGameMgr()));   // a child's Transform is relative to its parent: what is drawn is at its world pose
                // Same degenerate-scale guard as Collect() above - a zeroed OBB shouldn't ever be
                // hit, but there's no reason to feed RayOBBIntersect garbage either.
                if (!T.m_Scale.isFinite() || T.m_Scale.m_X == 0.0f || T.m_Scale.m_Y == 0.0f || T.m_Scale.m_Z == 0.0f)
                    return;

                float THit;
                const xmath::fvec3 LocalHalfExtents = T.m_Scale * 0.5f;
                if (xeditor_tools::picking::RayOBBIntersect(Origin, Dir, T.m_Position, T.m_Rotation, LocalHalfExtents, THit)
                    && THit < MaxT)
                    Hit.Consider(Ent.m_Value, THit);
            });

            // The Texts: the box of the text (by its metrics) as two triangles in the plane it is drawn in. A text that faces the camera is in the plane across the ray (horizontal reading
            // direction: the roll of the camera is not known here). Screen size texts are not picked: their size in the world depends on the camera, which a ray does not carry.
            xecs::query::instance TextQuery;
            TextQuery.m_Must.AddFromComponents<xlioncore::transform, text>();
            LeaveOut(TextQuery, View);
            auto TS = Search(TextQuery);
            Foreach(TS, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const text& Tx, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
            {
                if (NotPickable(Ent.m_Value)) return;
                const auto T = xlioncore::WorldOf(Local, pParent, pRender, xlioncore::FixedInterpolateOf(getGameMgr()));   // a child's Transform is relative to its parent: what is drawn is at its world pose
                if (Tx.m_SizeMode == text_size_mode::SCREEN || Tx.m_Opacity <= 0.0f) return;
                if (!T.m_Scale.isFinite() || T.m_Scale.m_X == 0.0f || T.m_Scale.m_Y == 0.0f || T.m_Scale.m_Z == 0.0f) return;
                const auto* pLayout = LayoutOf(Ent.m_Value, Tx);
                if (!pLayout || pLayout->m_Quads.empty()) return;

                xmath::fvec3 AxisX, AxisY;
                TextAxes(T, Tx, AxisX, AxisY);
                if (Tx.m_Orientation != text_orientation::ENTITY)
                {
                    const float ScaleX = AxisX.Length(), ScaleY = AxisY.Length();
                    AxisX = Dir.Cross(xmath::fvec3(0.0f, 1.0f, 0.0f));
                    if (AxisX.Length() < 1.0e-4f) return;                   // looking straight along the vertical: no reading direction to build
                    AxisX.NormalizeSafe();
                    AxisY = AxisX.Cross(Dir);
                    AxisY.NormalizeSafe();
                    AxisX *= ScaleX; AxisY *= ScaleY;
                }
                const auto Corner = [&](float X, float Y) noexcept { return T.m_Position + AxisX * (X * Tx.m_Size) + AxisY * (Y * Tx.m_Size); };
                const auto P0 = Corner(pLayout->m_Min.m_X, pLayout->m_Min.m_Y), P1 = Corner(pLayout->m_Max.m_X, pLayout->m_Min.m_Y);
                const auto P2 = Corner(pLayout->m_Max.m_X, pLayout->m_Max.m_Y), P3 = Corner(pLayout->m_Min.m_X, pLayout->m_Max.m_Y);
                float THit;
                if ((xeditor_tools::picking::RayTriangleIntersect(Origin, Dir, P0, P1, P2, THit) || xeditor_tools::picking::RayTriangleIntersect(Origin, Dir, P0, P2, P3, THit)) && THit < MaxT)
                    Hit.Consider(Ent.m_Value, THit);
            });
            // The Meshes: the box of their geometry (its bounds, scaled, rotated and placed by the entity). A geometry not loaded yet is not picked.
            // ponytail: the bounds, not the triangles - a click in the empty part of a big mesh's box picks it; ray vs the clusters when it shows
            xecs::query::instance MeshQuery;
            MeshQuery.m_Must.AddFromComponents<xlioncore::transform, mesh>();
            LeaveOut(MeshQuery, View);
            auto MS = Search(MeshQuery);
            if (bMeshes) Foreach(MS, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const mesh& M, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
            {
                if (NotPickable(Ent.m_Value) || M.m_Geom.empty()) return;
                auto* pGeom = static_cast<xgeom_static::xgpu::geom*>(xlioncore::resources::GetResource(geom_static_type_guid_v.m_Value, M.m_Geom.m_Instance.m_Value));
                if (!pGeom) return;
                const auto T = xlioncore::WorldOf(Local, pParent, pRender, xlioncore::FixedInterpolateOf(getGameMgr()));
                if (!T.m_Scale.isFinite() || T.m_Scale.m_X == 0.0f || T.m_Scale.m_Y == 0.0f || T.m_Scale.m_Z == 0.0f) return;
                const xmath::fvec3 LocalCenter = (pGeom->m_BBox.m_Min + pGeom->m_BBox.m_Max) * 0.5f;
                const xmath::fvec3 Half        = (pGeom->m_BBox.m_Max - pGeom->m_BBox.m_Min) * 0.5f * T.m_Scale;
                const xmath::fvec3 Center      = T.m_Position + T.m_Rotation.RotateVector(LocalCenter * T.m_Scale);
                float THit;
                if (xeditor_tools::picking::RayOBBIntersect(Origin, Dir, Center, T.m_Rotation, Half.AbsCopy(), THit) && THit < MaxT)
                    Hit.Consider(Ent.m_Value, THit);
                else if (THit = InsideExit(Origin, Dir, Center, T.m_Rotation, Half.AbsCopy()); THit > 0.0f && THit < MaxT)
                    Hit.Consider(Ent.m_Value, THit);        // (the eye inside its box - a street, a room: picked where its box ends, so what is in front of it wins)
            });

            // The lamps (a point, a spot): a 0.25 m sphere at the light - they draw nothing into the G-buffer, so only this picks them (Tomas,
            // 2026-11-08: the street lamps of Bistro Game could not be clicked). The sun has no place to click
            const auto LampPick = [&]<typename T_LIGHT>() noexcept
            {
                xecs::query::instance LampQuery;
                LampQuery.m_Must.AddFromComponents<xlioncore::transform, T_LIGHT>();
                LeaveOut(LampQuery, View);
                auto LS = Search(LampQuery);
                Foreach(LS, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const T_LIGHT&, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
                {
                    if (NotPickable(Ent.m_Value)) return;
                    const auto T = xlioncore::WorldOf(Local, pParent, pRender, xlioncore::FixedInterpolateOf(getGameMgr()));
                    float THit;
                    if (xeditor_tools::picking::RaySphereIntersect(Origin, Dir, T.m_Position, 0.25f, THit) && THit < MaxT) Hit.Consider(Ent.m_Value, THit);
                });
            };
            LampPick.template operator()<light_point>();
            LampPick.template operator()<light_spot>();

            return Hit.isValid() ? Hit.m_Id : xecs::component::entity::invalid_entity_v;
        }

        // The ray's exit distance from a box it starts inside (0: it starts outside). RayOBBIntersect refuses a ray from inside: a Level whose
        // one mesh is the whole street (Bistro) picked nothing at all, the eye always inside its bounds (Tomas, 2026-11-08)
        static float InsideExit(const xmath::fvec3& Origin, const xmath::fvec3& Dir, const xmath::fvec3& Center, const xmath::fquat& Rotation, const xmath::fvec3& Half) noexcept
        {
            const xmath::fquat InvR = Rotation.InverseCopy();
            const xmath::fvec3 O = InvR.RotateVector(Origin - Center), D = InvR.RotateVector(Dir);
            const float Oa[3]{ O.m_X, O.m_Y, O.m_Z }, Da[3]{ D.m_X, D.m_Y, D.m_Z }, Ha[3]{ Half.m_X, Half.m_Y, Half.m_Z };
            float TExit = std::numeric_limits<float>::max();
            for (int i = 0; i < 3; ++i)
            {
                if (Oa[i] < -Ha[i] || Oa[i] > Ha[i]) return 0.0f;
                if (std::fabs(Da[i]) > 1.0e-12f) TExit = std::min(TExit, ((Da[i] > 0.0f ? Ha[i] : -Ha[i]) - Oa[i]) / Da[i]);
            }
            return TExit == std::numeric_limits<float>::max() ? 0.0f : TExit;
        }
    };
}

#endif // XLIONRENDER_SYSTEM_H
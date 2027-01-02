#ifndef XLIONRENDER_SYSTEM_H
#define XLIONRENDER_SYSTEM_H
#pragma once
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
#include "dependencies/xLIONCore/src/game/xlioncore_camera_follow.h"      // (whose character is the player's own)
#undef  XSCRIPT_IMPORT_ONLY
#include "plugins/xscript_module.plugin/source/Runtime/xscript_registration.h"   // registering macro back for anything after
#include "dependencies/xeditor_tools/src/xeditor_tools_picking.h"
#include "dependencies/xLIONCore/src/physics/xlioncore_ragdoll_api.h"
#include "dependencies/xAnimation/source/nervous/xanimation_nervous.h"
#include "dependencies/xAnimation/source/adapters/xanimation_package_map.h"     // the clips as the matching sees them, and the clip map (shared with the package editor)
#include "dependencies/xAnimation/source/adapters/xanimation_live_clips.h"
#include "dependencies/xAnimation/source/motion/xanimation_warp_window.h"
#include "xlionrender_way.h"
#include "dependencies/xAnimation/source/motion/xanimation_recovery.h"
#include "xlionrender_recovery_vs.h"
#include "dependencies/xAnimation/source/motion/xanimation_distance_match.h"
#include "dependencies/xAnimation/source/blend/xanimation_blend_space.h"
#include "dependencies/xAnimation/source/physical/xanimation_get_up.h"
#include "dependencies/xAnimation/source/physical/xanimation_firmness.h"
#include "dependencies/xAnimation/source/motion/xanimation_reflex_pose.h"
#include "dependencies/xLIONCore/src/physics/xlioncore_physics_api.h"     // CastRayClosest (the feet's ground, K3)
#include "dependencies/xstrtool/source/xstrtool.h"           // (a clip requested by name: its hash, as the compiler makes it)
#include "plugins/xragdoll.plugin/source/xragdoll_body_graph.h"
#include "plugins/xlocomotion.plugin/source/xlocomotion.h"
#include "plugins/xlocomotion.plugin/source/xlocomotion_motion.h"     // rhythm channels and pose match over clips: the Locomotion editor's code
#include <map>
#include <tuple>
#include <cstring>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <chrono>
#include <limits>
#include <string>
#include <unordered_map>
#include <filesystem>

namespace xlionrender
{
    // The transition system (2026-12-21, step 1): the ONE place a clip changes. Today it changes the clip and its time and says why; the
    // start frame by pose and the blend from the pose's distance come here next (each site chose them its own way: five pops, five patches)
    inline void SwitchClip(animation& A, animation::switch_reason Why, int Clip, float Time, float PoseErr = -1) noexcept
    {
        static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
        if (bLog && A.m_bFollowParent && (Why != animation::switch_reason::MATCH || PoseErr >= 0))
        {
            static constexpr const char* Names[] = { "-", "request", "interaction", "turn", "return", "match", "get-up", "air" };
            static_assert(std::size(Names) == std::size_t(animation::switch_reason::AIR) + 1, "a reason without its name: the log read past the table and crashed, 2026-12-24");
            std::printf("[AnimSwitch] %s: clip %d at %.2f s -> clip %d at %.2f s, pose %s\n", Names[int(Why)], A.m_Clip, A.m_Time, Clip, Time, PoseErr >= 0 ? std::format("{:.1f} cm off", PoseErr * 100).c_str() : "not compared"); std::fflush(stdout);
        }
        // (the same clip again - a roll out of a roll - is a new source for the blend too: the renderer knows one by its clip and the jump count)
        if (Clip == A.m_Clip && Why != animation::switch_reason::MATCH) ++A.m_MatchJumps;
        A.m_Clip = Clip; A.m_Time = Time; A.m_LastSwitch = Why; ++A.m_nSwitches;
    }

    // R228 root offset (FollowParent with RootLag): where the drawn body is off its capsule, world - added where it is posed and drawn
    inline xmath::fvec3 RootOffsetOf(const animation& A) noexcept { return A.m_bFollowParent && A.m_RootLag > 0 && A.m_bRootOff ? A.m_RootOff : xmath::fvec3(0, 0, 0); }

    // What a handle is a handle of: the body it is on or a child of (a door, a crate); without one its parent, or itself. A character is not a thing: what is on its belt is. (Sys: any system; before the game starts a body is still its properties)
    template <class T_SYSTEM> std::uint64_t ThingOf(T_SYSTEM& Sys, const xecs::component::entity& Ent, const xecs::component::parent* pParent) noexcept
    {
        namespace ph = xlioncore::physics; const auto There = [&](xecs::component::entity E) { return E.m_Value != 0 && Sys.getGameMgr().m_ComponentMgr.isEntityValid(E); };
        std::uint64_t Root = Ent.m_Value; const auto* p = pParent; for (int i = 0; p && i < 16 && There(p->m_Value); ++i) { Root = p->m_Value.m_Value; p = nullptr; (void)Sys.findEntity(xecs::component::entity{ Root }, [&](const xecs::component::parent* q, const xlioncore::transform&) noexcept { p = q; }); }
        const xecs::component::entity R{ Root }; if ((Sys.template hasComponents<ph::physics_body>(R) || Sys.template hasComponents<ph::physics_body_properties>(R)) && !Sys.template hasComponents<ph::character_controller>(R)) return Root;
        return pParent && There(pParent->m_Value) && !Sys.template hasComponents<animation>(pParent->m_Value) && !Sys.template hasComponents<ph::character_controller>(pParent->m_Value) ? pParent->m_Value.m_Value : Ent.m_Value;
    }

    // A Handle as what a limb reaches for, the world
    inline xanimation::reach_place HandlePlace(const handle& H, const xmath::fvec3& P, const xmath::fquat& Q) noexcept
    {
        xanimation::reach_place G; G.m_At = P; G.m_Out = Q * xmath::fvec3(0, 0, 1); G.m_With = H.m_Kind == handle_kind::PRESS ? xanimation::reach_with::FINGER : xanimation::reach_with::PALM;
        if (H.m_Kind == handle_kind::HOLD || H.m_Kind == handle_kind::TAKE || H.m_Kind == handle_kind::HANG) { G.m_Bar = Q * xmath::fvec3(0, 1, 0); G.m_Grip = std::max(0.0f, 0.5f * H.m_Thick); } return G;
    }

    // The body a character can let go loose, or none; and how big it is, seen from the root of its tail (to hang from a branch)
    inline const xragdoll::ragdoll* LooseBody(const ragdoll* pR) noexcept { return pR && pR->m_bYield && !pR->m_bActive && pR->m_Tracking > 0 && !pR->m_Ragdoll.empty() ? static_cast<const xragdoll::ragdoll*>(xlioncore::resources::GetResource(ragdoll_type_guid_v.m_Value, pR->m_Ragdoll.m_Instance.m_Value)) : nullptr; }
    inline xanimation::hang_body HangBodyOf(const xragdoll::ragdoll& Rag, const xanimation::skeleton_data& S)
    {
        const auto n = S.m_Parent.size(); if (!S.m_TailHold.valid() || std::size_t(Rag.m_nBones) != n) return {}; std::vector<float> Sc(n); std::vector<xanimation::rigid> Rest(n); xanimation::RigidBoneWorlds(S.view(), S.m_Rest, {}, 1.0f, Rest, Sc);
        float Low = 1e30f; for (const auto& L : S.m_Warp.m_Legs) Low = std::min(Low, Rest[std::size_t(L.m_Ball >= 0 ? L.m_Ball : L.m_Foot)].m_P.m_Y);
        const auto G = xragdoll::ToBodyGraph(Rag, Rest); return G.m_Graph.m_bOk ? xanimation::HangBodyOf(G.m_Graph, Rest, Rest[std::size_t(S.m_TailHold.m_Bones[0])].m_P, S.m_TailHold.m_Forward, Low) : xanimation::hang_body{};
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
        // WHAT IT COSTS (XLION_ANIM_COST=1): once a second, ms an update: choosing (clips, speeds, uses, ways: every operator() together), posing (all of OnPostUpdate), and the time from one update to the next, which is the whole frame
        struct cost { using clock = std::chrono::steady_clock; clock::time_point m_Pre{}, m_Said{}; std::vector<float> m_Choose, m_Pose, m_Frame; static float Ms(clock::time_point A, clock::time_point B) noexcept { return std::chrono::duration<float, std::milli>(B - A).count(); } };
        cost m_Cost;
        static bool CostOn(void) noexcept { static const bool b = [] { const char* e = xlionrender::Env("XLION_ANIM_COST"); return e && *e == '1'; }(); return b; }
        void SayCost(cost& C, cost::clock::time_point Post) noexcept
        {
            const auto Now = cost::clock::now(); C.m_Choose.push_back(cost::Ms(C.m_Pre, Post)); C.m_Pose.push_back(cost::Ms(Post, Now)); if (cost::Ms(C.m_Said, Now) < 1000.0f) return; C.m_Said = Now;
            const auto At = [](std::vector<float>& V, float P) { if (V.empty()) return 0.0f; std::sort(V.begin(), V.end()); return V[std::min(V.size() - 1, std::size_t(P * float(V.size())))]; };
            std::printf("[AnimCost] %zu posed, %zu updates: choose %.3f / %.3f ms, pose %.3f / %.3f ms, frame %.3f / %.3f ms (middle / 99 of 100)\n", m_Poser.m_Posed.size(), C.m_Choose.size(), At(C.m_Choose, .5f), At(C.m_Choose, .99f), At(C.m_Pose, .5f), At(C.m_Pose, .99f), At(C.m_Frame, .5f), At(C.m_Frame, .99f)); std::fflush(stdout);
            C.m_Choose.clear(); C.m_Pose.clear(); C.m_Frame.clear();
        }
        // The characters of this update, each posed by one core from beginning to end: it reads the world and writes only what is its own, so the order does not matter (a recording is the same to
        // the last digit). XLION_ANIM_WORKERS=n: how many cores at most (1: one after another), default 8
        // SMALL IN THE PICTURE. Between two poses a time Step apart a limb is drawn on the straight line from one to the other; the most that is off is its acceleration * Step^2 / 8. So the Step a character
        // may take is the one that keeps this under a pixel, by how many pixels a meter is where it stands (its eye: the view drawn last; two for the editor's two windows; none: everybody every picture).
        // It comes in gradually from Near pixels a meter on, and never for the player's character, one that uses a thing, climbs or fights. XLION_ANIM_FAR=0: everybody every picture
        // Drawn is what was Step less a picture ago, which always lies between two of the last poses; and Step changes by a quarter of the time that passes at most. (Drawn from one pose to the next as they came, a foot jumped by a picture's way, 8.6 cm,
        // where a character came near enough to be posed every picture, 2026-12-27)
        struct eye { xmath::fvec3 m_At{ 0, 0, 0 }; float m_Pixels = 0; std::uint32_t m_Update = 0; }; std::array<eye, 2> m_Eyes;
        struct far_state { float m_Pixels = 0, m_Step = 0, m_Wait = 0, m_Ago = 0, m_AskSpeed = 0, m_AskWay = 0; int m_Steps = 0; struct shown { float m_Older = 0; std::vector<xmath::fmat4> m_Worlds; }; std::vector<shown> m_Past;
                           enum : std::uint8_t { NONE, MOVED, TURNED } m_Seam = NONE; xmath::fvec3 m_Off{ 0, 0, 0 }; xmath::fmat4 m_At;
                           void Keep(const std::vector<xmath::fmat4>& W, float Dt)      // (a new pose, Dt after the last; what is older than the one Step back is not needed, and its memory is the new one's)
                           {
                               shown N; if (!m_Past.empty() && m_Past.back().m_Worlds.size() != W.size()) m_Past.clear(); for (auto& P : m_Past) P.m_Older += Dt;
                               while (m_Past.size() > 1 && m_Past[1].m_Older >= m_Step) { N = std::move(m_Past.front()); m_Past.erase(m_Past.begin()); }
                               N.m_Older = 0; N.m_Worlds = W; m_Past.push_back(std::move(N));
                           } };      // (m_Seam: its frame went elsewhere at once, by -m_Off, or to where it lies; the two poses are in that frame and go along. m_At: its frame a picture ago)
        //                                                                                                          (m_Wait: since it was posed; m_Past: its last poses, the newest last, each so much older than that one; m_Ago: how far back what is drawn lies)
        std::unordered_map<std::uint64_t, far_state> m_Far; int m_nHeld = 0; float m_FarDt = 0;
        static bool  FarOn(void) noexcept { static const bool b = [] { const char* e = xlionrender::Env("XLION_ANIM_FAR"); return !(e && *e == '0'); }(); return b; }
        // The player's own: the Play camera follows it (or its parent), whoever moves it - the player, a course, a cutscene - or its controller listens to the game's input.
        // (Animation's Player alone does not say it: our playable characters have it on the controller, and a recording switches that off, 2026-12-27)
        bool Played(const xecs::component::entity& Ent, const xecs::component::parent* pParent) noexcept
        {
            bool b = false; const auto Of = [&](const xecs::component::entity E) noexcept
            {
                if (hasComponents<xlioncore::camera_follow>(E)) (void)findEntity(E, [&](const xlioncore::camera_follow& C) noexcept { b = b || C.m_bEnabled; });
                if (!b && hasComponents<xlioncore::physics::character_controller>(E)) (void)findEntity(E, [&](const xlioncore::physics::character_controller& C) noexcept { b = b || C.m_bPlayer; });
            };
            if (pParent) Of(pParent->m_Value); if (!b) Of(Ent);
            return b;
        }
        bool Gives(std::uint64_t E) const noexcept { if (!xlionrender::GiveFresh()) return false; const auto& Y = m_Poser.m_Sh.m_Yield; const auto It = Y.find(E); return It != Y.end() && !It->second.m_Give.empty() && It->second.m_Down.empty(); }
        static float FarStep(float Pixels) noexcept { constexpr float Near = 150, Full = 100, Accel = 100; return Pixels <= 0 || Pixels >= Near ? 0.0f : std::min(0.1f, std::sqrt(8 / (Accel * Pixels))) * std::min(1.0f, (Near - Pixels) / (Near - Full)); }
        float PixelsAt(const xmath::fvec3& P) const noexcept
        {
            float Px = 0; for (const auto& E : m_Eyes) if (E.m_Pixels > 0 && m_Poser.m_Update - E.m_Update < 30) Px = std::max(Px, E.m_Pixels / std::max(0.1f, (P - E.m_At).Length())); return Px;
        }
        static void DrawBetween(const far_state& F, std::vector<xmath::fmat4>& Out) noexcept
        {
            const float Back = F.m_Ago - F.m_Wait; auto k = F.m_Past.size() - 1; while (k > 0 && F.m_Past[k].m_Older < Back) --k;      // (k: the newest that is as old as that)
            const auto& A = F.m_Past[k]; if (Back <= 0 || k + 1 == F.m_Past.size() || A.m_Older <= Back) { Out = A.m_Worlds; return; }
            const auto& B = F.m_Past[k + 1]; const float w = (A.m_Older - Back) / (A.m_Older - B.m_Older);
            Out.resize(A.m_Worlds.size()); for (std::size_t i = 0; i < Out.size(); ++i) { const float *a = reinterpret_cast<const float*>(&A.m_Worlds[i]), *b = reinterpret_cast<const float*>(&B.m_Worlds[i]); auto* o = reinterpret_cast<float*>(&Out[i]); for (int k = 0; k < 16; ++k) o[k] = a[k] + (b[k] - a[k]) * w; }
        }
        struct pose_job { const animation* m_pAnim; const xskeleton::skeleton* m_pSkel; const xanim_package::anim_package* m_pPkg; xmath::fmat4 m_L2W; std::uint64_t m_Entity, m_Parent; float m_Scale, m_StepDt; bool m_bClip; far_state* m_pFar; float m_Dt; int m_Steps; bool m_bHeld; };
        std::vector<pose_job> m_Jobs; std::vector<std::unique_ptr<anim_poser>> m_Helpers;
        struct ground_job { animation* m_pA; const xanimation::skeleton_data* m_pSD; const xanim_package::anim_package* m_pPkg; decltype(xlioncore::WorldOf(std::declval<const xlioncore::transform&>(), static_cast<const xecs::component::parent*>(nullptr))) m_T;
                            std::uint64_t m_Entity; xanimation::warp_params m_Wp; std::array<xanimation::ground_ease, 4>* m_pEased; float m_Time; int m_Clip; bool m_bMirror, m_bOff, m_bLands, m_bDone = false, m_bGone = false; };
        std::vector<ground_job> m_GroundJobs;
        static int PoseWorkers(void) noexcept { static const int n = [] { const char* e = xlionrender::Env("XLION_ANIM_WORKERS"); return e && *e ? std::clamp(std::atoi(e), 1, 64) : 8; }(); return n; }
        template <class F> void PoseMany(F&& One) noexcept
        {
            const int n = int(m_Jobs.size()), nWork = std::min(PoseWorkers(), n / 2);      // (one or two are quicker alone)
            // XLION_ANIM_WORKERS_CHECK=1: everybody one after another first, then again from the same state by all cores: the bones must be the same to the last bit. Said once a second
            static const bool bCheck = [] { const char* e = xlionrender::Env("XLION_ANIM_WORKERS_CHECK"); return e && *e == '1'; }(); std::unordered_map<std::uint64_t, anim_poser::posed> Alone;
            const auto Fa = bCheck ? m_Far : decltype(m_Far){}; const float GameDt = m_Poser.m_GameDt; const int GameSteps = m_Poser.m_GameSteps;
            if (bCheck)
            {
                auto& Sh = m_Poser.m_Sh; const auto Tr = Sh.m_Tracks; const auto Yi = Sh.m_Yield; const auto Po = Sh.m_Posed; const auto Re = Sh.m_Reaches, Ho = Sh.m_Holds, Te = Sh.m_TailReaches, Th = Sh.m_TailHolds;
                for (const auto& J : m_Jobs) One(m_Poser, J);
                Alone = Sh.m_Posed; Sh.m_Tracks = Tr; Sh.m_Yield = Yi; Sh.m_Posed = Po; Sh.m_Reaches = Re; Sh.m_Holds = Ho; Sh.m_TailReaches = Te; Sh.m_TailHolds = Th; for (const auto& [Id, F] : Fa) m_Far[Id] = F;
            }
            if (nWork <= 1) for (const auto& J : m_Jobs) One(m_Poser, J);
            else
            {
                while (int(m_Helpers.size()) < nWork - 1) m_Helpers.push_back(std::make_unique<anim_poser>(anim_poser::helper_of{ m_Poser }));
                for (auto& H : m_Helpers) { H->m_GameDt = m_Poser.m_GameDt; H->m_GameSteps = m_Poser.m_GameSteps; }
                std::atomic<int> Next{ 0 }; gi::ParallelFor(nWork, [&](int w) noexcept { auto& Po = w ? *m_Helpers[std::size_t(w - 1)] : m_Poser; for (int i; (i = Next++) < n;) One(Po, m_Jobs[std::size_t(i)]); });
            }
            if (bCheck)
            {
                static int nAll = 0, nOther = 0, nTimes = 0; for (const auto& J : m_Jobs) { const auto &a = Alone[J.m_Entity].m_Worlds, &b = m_Poser.m_Posed[J.m_Entity].m_Worlds; ++nAll; nOther += a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) != 0; }
                if (++nTimes % 60 == 0) { std::printf("[AnimCheck] %d poses worked out twice, by %d cores: %d came out otherwise%c", nAll, nWork, nOther, 10); std::fflush(stdout); }
            }
            m_Jobs.clear(); m_Poser.m_GameDt = GameDt; m_Poser.m_GameSteps = GameSteps;
        }
        // RIDING: a character sits on another one's back (a Seat). Asked by Locomotion.Action "Ride" (the nearest seat), "Ride Name" and "GetOff", by a player, a script or the console alike. Those who carry are posed first,
        // then each rider is put where the seat is in that very picture and is posed there: never a picture late. Its capsule is guided along and touches nothing. It walks to the mount's side, gets on by one way that leads its hips from the ground to the seat (xanimation::mount_way), and off by the same way back
        struct seat_seen { std::string m_Name; std::uint64_t m_Mount = 0; const xanimation::back_shape* m_pBack = nullptr; xmath::fvec3 m_Offset{ 0, 0, 0 }; float m_Turn = 0; std::uint64_t m_By = 0; float m_Along = 0.5f; };
        struct ride_now { std::uint64_t m_Seat = 0; enum : std::uint8_t { UP, SITS, DOWN, OFF } m_Phase = SITS; xanimation::mount_way m_Path, m_PathNow; xmath::fvec3 m_SeatAt{ 0, 0, 0 }; xanimation::mount_clock m_Clock; xanimation::pose m_Stood; xmath::fvec3 m_RootFrom{ 0, 0, 0 }; float m_Side = 1; bool m_bPath = false; float m_T = 0, m_Dt = 0, m_Way = 0; xanimation::mount_beat m_Beat; xanimation::stand_up m_Stand; xanimation::rider_lean m_Lean; xanimation::calm_tilt m_Calm; xanimation::mount_urge m_Urge; bool m_bSet = false, m_bSeen = true, m_bLeads = false, m_bOffNext = false; xmath::fvec3 m_From{ 0, 0, 0 }, m_Now{ 0, 0, 0 }, m_Was{ 0, 0, 0 }, m_V{ 0, 0, 0 }, m_Down{ 0, 0, 0 }, m_Ask{ 0, 0, 0 }, m_HoldAt{ 0, 0, 0 }, m_HoldLeft{ 1, 0, 0 }; float m_Hold = 0, m_HoldOut = 0; };      // (m_Way: the way it faced a picture ago, rad; m_Ask: where the stick points, 0 0 0: nowhere)
        std::unordered_map<std::uint64_t, seat_seen> m_Seats; std::unordered_map<std::uint64_t, ride_now> m_Rides; std::unordered_map<std::uint64_t, std::string> m_RideAsk;
        std::unordered_map<std::uint64_t, xmath::fmat4> m_MountAt; std::vector<pose_job> m_RiderJobs;      // (where those who carry are drawn; those who ride, this picture)
        ride_measures m_Measures;
        std::unordered_map<std::uint64_t, std::uint64_t> m_ThrownOff;      // (who falls off a mount, and the body that carries that mount: the fall does not catch on it)
        // Its falling body has the pose? Down, and not yet: this is the picture its fall begins from, and it is drawn where it was going. (Put back on its capsule there, a galloping horse went 6 cm in one picture and its rider 4 cm back,
        // and the fall took its speed from that)
        bool BodyHasIt(std::uint64_t E) noexcept { if (!FallsFromPose()) return true; const auto Yi = m_Poser.m_Sh.m_Yield.find(E); return Yi != m_Poser.m_Sh.m_Yield.end() && !Yi->second.m_Down.empty(); }
        std::uint64_t CarrierOf(std::uint64_t Mount) noexcept { xecs::component::entity E{ Mount }; if (hasComponents<xecs::component::parent>(E)) (void)findEntity(E, [&](const xecs::component::parent& Up) noexcept { E = Up.m_Value; }); return E.m_Value; }
        // Whose body one who begins to fall has under them (0: nobody's). The fall may begin before the ride knows of it
        std::uint64_t ThrownOff(std::uint64_t Rider) noexcept
        {
            if (const auto Ti = m_ThrownOff.find(Rider); Ti != m_ThrownOff.end()) return Ti->second;
            const auto Ri = m_Rides.find(Rider); if (!RiderThrown() || Ri == m_Rides.end()) return 0; const auto Si = m_Seats.find(Ri->second.m_Seat); return Si == m_Seats.end() ? 0 : m_ThrownOff[Rider] = CarrierOf(Si->second.m_Mount);
        }
        struct comes_now { std::uint64_t m_Seat = 0; float m_Side = 1, m_T = 0, m_WayT = 0, m_Near = 1e9f, m_Still = 0; bool m_bOther = false, m_bRound = false; xmath::fvec3 m_To{ 0, 0, 0 }; xanimation::flat m_Corner{}; float m_Far = 0, m_Off = 0; bool m_bLet = false; xmath::fvec3 m_Held{ 0, 0, 0 }, m_Lo{ 1e9f, 1e9f, 1e9f }, m_Hi{ -1e9f, -1e9f, -1e9f }; }; std::unordered_map<std::uint64_t, comes_now> m_Comes;      // (who is on its way to a mount)
        // Beside a seat, on the ground its mount stands on: where one gets on from that side (1: its left)
        xmath::fvec3 Beside(const seat_seen& S, float Side, float Scale, xmath::fvec3* pOut = nullptr) noexcept
        {
            const auto W = DrawnOf(S.m_Mount); xmath::fvec3 At = W.m_Position;
            if (const auto Pi = m_Poser.m_Posed.find(S.m_Mount); Pi != m_Poser.m_Posed.end() && S.m_pBack->m_Bone < int(Pi->second.m_Worlds.size())) { xmath::fmat4 M; M.setupSRT(W.m_Scale, W.m_Rotation, W.m_Position); At = SeatPlace(*S.m_pBack, S.m_Offset, S.m_Turn, Pi->second.m_Worlds, M).m_At; }
            return BesideSeat(*S.m_pBack, At, W.m_Position, W.m_Rotation, W.m_Scale.m_X, Side, Scale, pOut);
        }
        // What moves the mount: its own Locomotion, or the one of the body it is drawn for. (findEntity takes for granted that an entity has what is asked for)
        template <class T_FN> void WithMover(std::uint64_t Mount, T_FN&& Fn) noexcept
        {
            xecs::component::entity Mover{ Mount }; bool bMoves = hasComponents<xlioncore::locomotion>(Mover);
            if (!bMoves && hasComponents<xecs::component::parent>(Mover)) { (void)findEntity(Mover, [&](const xecs::component::parent& Up) noexcept { Mover = Up.m_Value; }); bMoves = hasComponents<xlioncore::locomotion>(Mover); }
            if (bMoves) (void)findEntity(Mover, [&](xlioncore::locomotion& M) noexcept { Fn(M); });
        }
        // Two on one mount: may this one steer it? The foremost who sits does, and nobody while another gets on or off: it stands for them
        bool Steers(std::uint64_t Rider, const seat_seen& Seat) noexcept
        {
            if (RideTwo()) for (const auto& [Who, O] : m_Rides) if (Who != Rider)
                if (const auto Si = m_Seats.find(O.m_Seat); Si != m_Seats.end() && Si->second.m_Mount == Seat.m_Mount && O.m_Phase != ride_now::OFF)
                    if (O.m_Phase != ride_now::SITS || std::pair(Si->second.m_Along, O.m_Seat) > std::pair(Seat.m_Along, m_Rides[Rider].m_Seat)) return false;
            return true;
        }
        // Who rides and does not steer looks ahead: their own stick moves nothing. (It drew one of the hands that hold the front one 14 cm off to a side. Looking where the mount is asked to go, as who steers does, twisted the trunk 30 degrees in a turn)
        bool RidesAlong(std::uint64_t Rider) noexcept
        {
            const auto Ri = m_Rides.find(Rider); if (Ri == m_Rides.end() || Ri->second.m_Phase != ride_now::SITS || !RideLook()) return false;
            const auto Si = m_Seats.find(Ri->second.m_Seat); return Si != m_Seats.end() && !Steers(Rider, Si->second);
        }
        // What a mount is asked by who rides it or gets on: over its own way (a Course, a player of its own), which writes Move anew at every step - it walked on while somebody ran after it to get on
        static void Obeys(xlioncore::locomotion& M, const xmath::fvec3& V) noexcept { M.m_Move = V; if (RideHalt()) { M.m_Steer = V; M.m_SteerFace = xmath::fvec3(0, 0, 0); M.m_SteerT = 0.1f; } }
        void Halt(std::uint64_t Mount) noexcept { WithMover(Mount, [](xlioncore::locomotion& M) noexcept { Obeys(M, xmath::fvec3(0, 0, 0)); }); }
        bool Ridden(std::uint64_t Mount) noexcept { for (const auto& [Who, O] : m_Rides) if (const auto Si = m_Seats.find(O.m_Seat); Si != m_Seats.end() && Si->second.m_Mount == Mount) return true; return false; }
        // The ground a mount stands on, as a thing to walk round: all its joints, as wide as its trunk. It only grows while somebody is on the way (a swinging tail moved it by 7 cm, a corner already passed was before them again, and they turned back to it)
        xlioncore::physics::seen_shape Under(comes_now& C, const seat_seen& S) noexcept
        {
            xlioncore::physics::seen_shape O; const auto Pi = m_Poser.m_Posed.find(S.m_Mount); if (!RideRound() || Pi == m_Poser.m_Posed.end() || Pi->second.m_Worlds.empty()) return O;
            const auto W = DrawnOf(S.m_Mount); auto &Lo = C.m_Lo, &Hi = C.m_Hi; for (const auto& J : Pi->second.m_Worlds) { const auto P = J * xmath::fvec3(0, 0, 0); Lo = xmath::fvec3(std::min(Lo.m_X, P.m_X), std::min(Lo.m_Y, P.m_Y), std::min(Lo.m_Z, P.m_Z)); Hi = xmath::fvec3(std::max(Hi.m_X, P.m_X), std::max(Hi.m_Y, P.m_Y), std::max(Hi.m_Z, P.m_Z)); }
            const float Sc = W.m_Scale.m_X, Trunk = *std::max_element(S.m_pBack->m_Half.begin(), S.m_pBack->m_Half.end()); const auto F = W.m_Rotation * xmath::fvec3(0, 0, 1), Mid = W.m_Position + W.m_Rotation * ((Lo + Hi) * (0.5f * Sc));
            O.m_Entity = S.m_Mount; O.m_At = Mid; O.m_HalfX = std::max(Trunk, 0.5f * (Hi.m_X - Lo.m_X)) * Sc; O.m_HalfZ = 0.5f * (Hi.m_Z - Lo.m_Z) * Sc; O.m_Yaw = std::atan2(F.m_X, F.m_Z); O.m_Low = W.m_Position.m_Y; O.m_High = W.m_Position.m_Y + Hi.m_Y * Sc; return O;
        }
        // It walks to the mount's side, round what stands in the way. 1: it is there; -1: it cannot get there; 0: on its way
        int Comes(const xecs::component::entity& Ent, comes_now& C, const seat_seen& S, const xmath::fvec3& Body, xlioncore::locomotion& L, float Dt) noexcept
        {
            const auto Me = DrawnOf(Ent.m_Value); const float Sc = Me.m_Scale.m_X; xmath::fvec3 Out; const auto To = Beside(S, C.m_Side, Sc, &Out); const auto By = xmath::fvec3(To.m_X - Body.m_X, 0, To.m_Z - Body.m_Z); const float Far = By.Length(); C.m_T += Dt;
            const auto F = Me.m_Rotation * xmath::fvec3(0, 0, 1); const float Yaw = std::atan2(F.m_X, F.m_Z), Off = std::fabs(std::remainder(std::atan2(-Out.m_X, -Out.m_Z) - Yaw, 6.2831853f)); C.m_Far = Far; C.m_Off = Off; if (Far < (RideHalt() && !Ridden(S.m_Mount) ? 8.0f : 2.0f) * Sc) Halt(S.m_Mount);      // (one nobody rides waits as soon as it is asked)
            if (Far < C.m_Near - 0.01f * Sc) { C.m_Near = Far; C.m_Still = 0; } else C.m_Still += Dt;
            // (a body that stands leaves a small turn undone, and the way up takes along what is left: one stood 3 cm from the place, 27 degrees off, and waited until it gave up)
            if ((Off < 0.35f && Far < 0.08f * Sc) || (C.m_Still > 0.6f && Far < 0.4f * Sc && Off < 0.8f)) return 1; if (C.m_Still > 4 || C.m_T > 20) return -1;
            const float Walk = L.m_ClipWalk > 0 ? L.m_ClipWalk : 1.2f * Sc; auto Go = By; float Long = Far, Most = Walk;
            if (Far > 0.15f * Sc)
            {
                if ((C.m_WayT -= Dt) <= 0)
                {
                    C.m_WayT = 0.1f; std::uint64_t Own = 0; (void)findEntity(Ent, [&](const xlioncore::transform&, const xecs::component::parent* p) noexcept { if (p) Own = p->m_Value.m_Value; }); const auto K = SkinOf(Ent.m_Value); if (!K.m_pSkel) return -1;
                    const auto W = WayTo({ &m_Poser.SkeletonOf(*K.m_pSkel), Ent.m_Value, Own, 0, 0, Body, Yaw, Sc, Walk }, To, C.m_bRound ? &C.m_Corner : nullptr, Under(C, S)); const auto& P = W.m_Points;
                    if (P.empty() && Far > 0.6f * Sc) { if (C.m_bOther) return -1; C.m_bOther = true; C.m_Side = -C.m_Side; C.m_bRound = false; C.m_Near = 1e9f; return 0; }      // (from the other side, then)
                    if (C.m_bRound = P.size() > 2; C.m_bRound) { std::size_t i = 1; while (i + 1 < P.size() && xanimation::details::FlatDist(P[0], P[i]) < 0.02f * Sc) ++i; C.m_Corner = P[i]; C.m_To = xmath::fvec3(P[i].m_X, 0, P[i].m_Z); Most = std::min(Walk, W.m_Speed); C.m_Still = 0; }
                }
                if (C.m_bRound) { Go = xmath::fvec3(C.m_To.m_X - Body.m_X, 0, C.m_To.m_Z - Body.m_Z); Long = std::max(Far, Go.Length()); }
            }
            L.m_Steer = Far > 0.03f * Sc ? Go * (std::min(Most, 3.0f * Long) / std::max(1e-4f, Go.Length())) : xmath::fvec3(0, 0, 0); L.m_SteerFace = C.m_bRound || Far > 0.9f * Sc ? xmath::fvec3(0, 0, 0) : Out * -1.0f; L.m_SteerT = 0.1f; return 0;
        }
        // Is there room for one who stands there?
        bool RoomAt(const xmath::fvec3& At, float Sc, std::uint64_t Me, std::uint64_t Mount) noexcept
        {
            const auto Up = [&](std::uint64_t E) { std::uint64_t O = 0; (void)findEntity(xecs::component::entity{ E }, [&](const xlioncore::transform&, const xecs::component::parent* p) noexcept { if (p) O = p->m_Value.m_Value; }); return O; }; const auto Own = Up(Me), Its = Up(Mount);
            std::uint64_t In[8]; const int n = std::min(8, xlioncore::physics::OverlapShape(getGameMgr(), At, xlioncore::physics::query_shape::Capsule(xmath::fvec3(0, 0.7f, 0) * Sc, xmath::fvec3(0, 1.3f, 0) * Sc, 0.3f * Sc), In, 8, true)); for (int i = 0; i < n; ++i) if (In[i] != Mount && In[i] != Its && Stands(In[i], Me, Own)) return false; return true;
        }
        struct skin_of { xgeom_skin::xgpu::geom* m_pGeom = nullptr; xskeleton::skeleton* m_pSkel = nullptr; };
        skin_of SkinOf(std::uint64_t E) noexcept
        {
            using namespace xlioncore::resources; skin_of O; (void)findEntity(xecs::component::entity{ E }, [&](const skinned_mesh& Skin) noexcept
            {
                O.m_pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value)); if (O.m_pGeom) O.m_pSkel = static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, O.m_pGeom->getSkeletonRef().m_Instance.m_Value));
            }); return O;
        }
        const xanimation::rider_rig* RiderRigOf(std::uint64_t E) noexcept
        {
            const auto K = SkinOf(E); return K.m_pSkel && !K.m_pSkel->getBones().empty() ? m_Measures.Rider(*K.m_pGeom, *K.m_pSkel, m_Poser.SkeletonOf(*K.m_pSkel)) : nullptr;
        }
        std::unordered_map<std::uint64_t, float> m_FastOf;      // (how fast the fastest gait of a mount goes, world units/s)
        void SeeSeats(void) noexcept
        {
            m_Seats.clear(); m_MountAt.clear(); m_Poser.m_Sh.m_Sits.clear(); struct found { std::uint64_t m_E, m_Up; seat m_S; }; std::vector<found> All; xecs::query::instance Q; Q.m_Must.AddFromComponents<seat>();
            Foreach(Search(Q), [&](const xecs::component::entity& Ent, const seat& S, const xecs::component::parent* pParent) noexcept { All.push_back({ Ent.m_Value, pParent ? pParent->m_Value.m_Value : 0, S }); });
            for (const auto& F : All)
            {
                auto& O = m_Seats[F.m_E]; O.m_Name = F.m_S.m_Name; O.m_Offset = F.m_S.m_Offset; O.m_Turn = F.m_S.m_Turn; O.m_By = F.m_S.m_By; O.m_Along = F.m_S.m_Along;
                O.m_Mount = hasComponents<animation>(xecs::component::entity{ F.m_E }) ? F.m_E : Alive(F.m_Up) && hasComponents<animation>(xecs::component::entity{ F.m_Up }) ? F.m_Up : 0; if (!O.m_Mount) continue;
                if (const auto K = SkinOf(O.m_Mount); K.m_pSkel && !K.m_pSkel->getBones().empty()) O.m_pBack = m_Measures.Back(F.m_E, F.m_S, *K.m_pGeom, *K.m_pSkel, m_Poser.SkeletonOf(*K.m_pSkel));
            }
            StepLoads(m_Poser.m_GameDt);
            if (!m_Rides.empty()) for (auto It = m_Rides.begin(); It != m_Rides.end();) if (Alive(It->first)) { if (const auto Si = m_Seats.find(It->second.m_Seat); Si != m_Seats.end()) m_MountAt[Si->second.m_Mount]; ++It; } else { Leaves(It->second.m_Seat, It->first); It = m_Rides.erase(It); }
        }
        void Leaves(std::uint64_t Seat, std::uint64_t Who) noexcept { if (Alive(Seat)) (void)findEntity(xecs::component::entity{ Seat }, [&](seat& S) noexcept { if (S.m_By == Who) S.m_By = 0; }); }
        // What a body weighs, by its ragdoll; 0: it has none
        float WeighsOf(std::uint64_t E) noexcept
        {
            float M = 0; if (Alive(E) && hasComponents<ragdoll>(xecs::component::entity{ E })) (void)findEntity(xecs::component::entity{ E }, [&](const ragdoll& G) noexcept { if (!G.m_Ragdoll.empty()) if (const auto* p = static_cast<const xragdoll::ragdoll*>(xlioncore::resources::GetResource(ragdoll_type_guid_v.m_Value, G.m_Ragdoll.m_Instance.m_Value))) M = p->m_TotalMass; }); return M;
        }
        // A mount feels its rider: Path's load while they get on or off, their weight once they sit. Drawn from its next pose on
        void Weighs(const ride_now& R, std::uint64_t Rider, std::uint64_t Mount, const seat_place& Sp, const xmath::fvec3& At, float High, const xmath::fmat4& L2W) noexcept
        {
            const auto Pi = m_Poser.m_Posed.find(Mount); if (Pi == m_Poser.m_Posed.end()) return; const auto& S = m_Poser.m_Sh.m_AnimSkeleton[Pi->second.m_pSkel]; const int H = S.m_Warp.m_Hips; if (H < 0 || H >= int(Pi->second.m_Worlds.size())) return;
            auto& L = m_Poser.m_Sh.m_Loads[Mount]; if (L.m_Height <= 0) L.m_Height = xanimation::details::BoneAt(S.view(), S.m_Rest, H).m_Y * L2W.ExtractScale().m_X;
            const float Own = WeighsOf(Mount), Mm = Own > 0 ? Own : xanimation::GuessMass(L.m_Height, int(S.m_Warp.m_Legs.size())), Rm = WeighsOf(Rider), Mr = Rm > 0 ? Rm : xanimation::GuessMass(High, 2);
            xmath::fvec3 A(0, -9.81f, 0); if (R.m_Phase != ride_now::SITS) { const auto F = Sp.m_Tilt * xmath::fvec3(0, 0, 1); const float h = 0.5f * std::atan2(F.m_X, F.m_Z); A = xmath::fquat(0, std::sin(h), 0, std::cos(h)) * R.m_Path.Load(R.m_Phase == ride_now::UP ? R.m_Clock.m_T : R.m_Path.m_TEnd - R.m_T); }
            const float Tr = std::max(Mr, TotalKg(Rider, Mr));      // (the rider with all it carries and all who ride it)
            if (!L.m_bHeld) L.m_G.Begin(); L.m_G.AddCarry(At, A * Tr, L2W * Pi->second.m_Worlds[std::size_t(H)].ExtractPosition(), L.m_Height, Mm);
            L.m_bHeld = true;
        }
        // WHAT A BODY WEIGHS WITH ALL IT CARRIES (R277): its own mass and everything joined to it in this picture - what its hands, mouth or
        // tail hold, what hangs on its sockets, and everyone who sits on one of its Seats with all they carry. Worked out from what is joined,
        // never added or taken away: what is let go, or a rider who gets off, is simply no longer in it (R277a). Own: its own when known, else 0
        float TotalKg(std::uint64_t E, float Own = -1, int Depth = 0) noexcept
        {
            if (const auto Mi = m_TotalMemo.find(E); Mi != m_TotalMemo.end() && Own < 0) return Mi->second;
            if (!m_bWeightFrame) WeightFrame();
            const float Own0 = Own < 0 ? WeighsOf(E) : Own; float Kg = Own0; if (Depth > 8) return Kg;
            for (const auto* pC : { &m_Carry, &m_TailCarry }) if (const auto It = pC->find(E); It != pC->end()) Kg += std::max(0.0f, It->second.m_Kg);
            if (const auto Si = m_SocketKg.find(E); Si != m_SocketKg.end()) Kg += Si->second;
            if (const auto Ri = m_RidersOf.find(E); Ri != m_RidersOf.end()) for (const auto Who : Ri->second) if (Who != E) Kg += TotalKg(Who, -1, Depth + 1);
            if (Own < 0) m_TotalMemo[E] = Kg; return Kg;
        }
        // (said when it changes: what it weighs, what it carries; back to its own weight exactly once all is let go)
        void SayWeights(void) noexcept
        {
            std::vector<std::uint64_t> Who; for (const auto* pC : { &m_Carry, &m_TailCarry }) for (const auto& [E, C] : *pC) Who.push_back(E);
            for (const auto& [S, Se] : m_Seats) if (Se.m_By) Who.push_back(Se.m_Mount); for (const auto& [E, W] : m_Weighed) Who.push_back(E);
            std::sort(Who.begin(), Who.end()); Who.erase(std::unique(Who.begin(), Who.end()), Who.end());
            for (const auto E : Who)
            {
                if (!Alive(E)) { m_Weighed.erase(E); continue; }
                const float Own = WeighsOf(E), T = TotalKg(E, Own); auto& W = m_Weighed[E];
                if (std::fabs(T - W) > 0.005f) { std::printf("[AnimWeight] entity 0x%llX: %.2f kg, its own %.2f and %.2f carried%c", (unsigned long long)E, T, Own, T - Own, 10); std::fflush(stdout); W = T; }
                if (std::fabs(T - Own) < 1e-4f) m_Weighed.erase(E);
            }
        }
        // Carried weight on the move (R277, step 2): what it carries slows its start, its stop and its turn by Own/Total, and its top speed softly by the load
        struct load_move { xmath::fvec3 m_V{ 0, 0, 0 }; float m_Top = 1, m_Over = 0, m_K = 1; bool m_bWent = false; }; float m_LeadTop = 1, m_LeadK = 1;      // (m_Lead*: the one LeadTravel leads now)
        static float CarriesOf(const animation& A, const xanimation::skeleton_data& Sd) noexcept { return A.m_Carries > 0 ? A.m_Carries : Sd.m_Warp.m_Legs.size() > 2 ? 0.6f : 1.2f; }
        std::unordered_map<std::uint64_t, load_move> m_LoadMove;
        void LoadMove(std::uint64_t E, animation& A, const xlioncore::transform& T, float Dt, const xanim_package::anim_package* pPkg, int nLegs) noexcept
        {
            const float Own = WeighsOf(E); if (Own <= 0 || Dt <= 0) { m_LoadMove.erase(E); return; }
            const float Tot = TotalKg(E), L = (Tot - Own) / Own; auto It = m_LoadMove.find(E);
            const auto Want = T.m_Rotation * A.m_Move;              // (the move asked, the world)
            if (L < 0.005f && (It == m_LoadMove.end() || (It->second.m_V - Want).Length() < 0.02f)) { if (It != m_LoadMove.end()) m_LoadMove.erase(It); return; }
            const float Most = A.m_Carries > 0 ? A.m_Carries : nLegs > 2 ? 0.6f : 1.2f, q = std::min(L / Most, 1.2f), Top = std::max(0.35f, 1 - 0.5f * q * q);
            float Acc = 5.0f; if (pPkg) if (const auto Mi = m_Match.find(pPkg); Mi != m_Match.end() && Mi->second.m_Limits.m_Accel > 0) Acc = Mi->second.m_Limits.m_Accel;
            Acc *= T.m_Scale.m_X * Own / Tot;
            if (It == m_LoadMove.end()) It = m_LoadMove.emplace(E, load_move{ Want, Top }).first;      // (it comes with the speed it had)
            auto& S = It->second; S.m_Top = Top; S.m_K = Own / Tot; const auto Goal = Want * Top; auto Dv = Goal - S.m_V; Dv.m_Y = 0;
            const float n = Dv.Length(), Most1 = Acc * Dt; if (n > Most1) Dv = Dv * (Most1 / n);
            S.m_V = S.m_V + Dv; A.m_Move = T.m_Rotation.ConjugateCopy() * S.m_V;
            S.m_Over = L > 1.25f * Most ? S.m_Over + Dt : 0.0f; if (S.m_Over <= 0) S.m_bWent = false;      // (once down for it, not again until it bears less)      // (more than it can bear, for a while: it goes down, as a struck one does)
            if (S.m_Over > 0.6f && !S.m_bWent && A.m_bCanFall && !A.m_bDown && !A.m_bTrav && !A.m_bPair)
            { A.m_bDown = true; A.m_FallV = S.m_V; S.m_bWent = true; std::printf("[AnimWeight] entity 0x%llX: %.0f kg is too much for it (%.2f of its own, it bears %.2f): down\n", (unsigned long long)E, Tot, L, 1.25f * Most); std::fflush(stdout); }
        }
        std::unordered_map<std::uint64_t, float> m_Weighed, m_TotalMemo, m_SocketKg; std::unordered_map<std::uint64_t, std::vector<std::uint64_t>> m_RidersOf; bool m_bWeightFrame = false;
        // (once a picture: what hangs on whose sockets, and who sits on whom - asked for each of 137 riders it took the frame from 13 to 45 ms)
        void WeightFrame(void) noexcept
        {
            m_bWeightFrame = true; m_TotalMemo.clear(); m_SocketKg.clear(); m_RidersOf.clear();
            xecs::query::instance Q; Q.m_Must.AddFromComponents<socket, xecs::component::parent>();
            Foreach(Search(Q), [&](const socket& S, const xecs::component::parent& Par) noexcept { if (S.m_iBone >= 0 && S.m_Weight > 0) m_SocketKg[Par.m_Value.m_Value] += S.m_Weight; });
            for (const auto& [Who, Ri] : m_Rides) if (Ri.m_Phase == ride_now::SITS) if (const auto Si = m_Seats.find(Ri.m_Seat); Si != m_Seats.end()) m_RidersOf[Si->second.m_Mount].push_back(Who);
        }
        // Once a frame, before anybody is posed
        void StepLoads(float Dt) noexcept
        {
            m_bWeightFrame = false; SayWeights();
            for (auto It = m_Poser.m_Sh.m_Loads.begin(); It != m_Poser.m_Sh.m_Loads.end();)
            {
                auto& L = It->second; if (!L.m_bHeld) L.m_G.m_Xl = L.m_G.m_Rl = xmath::fvec3(0, 0, 0); if (Dt > 0) L.m_G.Step(Dt); const auto M = L.m_G.Shown(); L.m_Most = std::max(L.m_Most, M.m_P.Length());
                if (!Alive(It->first) || (!L.m_bHeld && L.m_G.Still())) { std::printf("[AnimRide] entity 0x%llX: carries nobody any more, its hips went %.1f cm%c", (unsigned long long)It->first, 100 * L.m_Most, 10); std::fflush(stdout); It = m_Poser.m_Sh.m_Loads.erase(It); continue; } L.m_bHeld = false; ++It;
            }
        }
        // The riders, once those who carry them are posed: each where its seat is now
        void SeatRiders(float Interpolate) noexcept
        {
            for (auto& J : m_RiderJobs)
            {
                const auto Ri = m_Rides.find(J.m_Entity); if (Ri == m_Rides.end() || Ri->second.m_Phase == ride_now::OFF) continue; auto& R = Ri->second; const auto Si = m_Seats.find(R.m_Seat); if (Si == m_Seats.end() || !Si->second.m_pBack) continue;
                const auto& St = Si->second; const auto Mi = m_MountAt.find(St.m_Mount); const auto* pM = m_Poser.Posed(St.m_Mount); const auto& B = *St.m_pBack; const auto* pRig = RiderRigOf(J.m_Entity); if (!pRig || !pM || Mi == m_MountAt.end() || B.m_Bone >= int(pM->m_Worlds.size())) continue;
                const float Sr = std::max(1e-6f, J.m_Scale); const auto Sp = SeatPlace(B, St.m_Offset, St.m_Turn, pM->m_Worlds, Mi->second); const bool bSits = R.m_Phase == ride_now::SITS;
                if (!bSits && !R.m_bPath)
                {   // (the way is made once: up from where its hips are as it stands there, down to where it can stand)
                    const auto F = Sp.m_Tilt * xmath::fvec3(0, 0, 1); const float Yaw = std::atan2(F.m_X, F.m_Z), h = -0.5f * Yaw; const auto In = [&](const xmath::fvec3& V) { return xmath::fquat(0, std::sin(h), 0, std::cos(h)) * (V - Sp.m_At) * (1 / Sr); }; const auto Pi = m_Poser.m_Posed.find(J.m_Entity);
                    const bool bUp = R.m_Phase == ride_now::UP, bHas = bUp && Pi != m_Poser.m_Posed.end() && pRig->m_Hips < int(Pi->second.m_Worlds.size()); const auto Hips = In(bHas ? J.m_L2W * Pi->second.m_Worlds[std::size_t(pRig->m_Hips)].ExtractPosition() : (bUp ? J.m_L2W.ExtractPosition() : R.m_Down) + xmath::fvec3(0, pRig->m_High * Sr, 0));
                    R.m_Path = xanimation::mount_way::From(B, Sp.m_Scale / Sr, *pRig, Hips.m_Y, 0, pRig->m_Deep, R.m_Side); R.m_Path.m_Out = Hips.m_X * R.m_Path.m_Side; R.m_Path.m_Along = Hips.m_Z; R.m_Path.m_Own = bUp ? 0.0f : 1.0f; R.m_bPath = true; R.m_SeatAt = Sp.m_At; R.m_Stood = bHas ? Pi->second.m_Local : xanimation::pose{};
                    if (bUp) { const auto Fw = J.m_L2W.ExtractRotation().NormalizeSafeCopy() * pRig->m_Forward; R.m_Path.m_Aside = std::remainder(std::atan2(Fw.m_X, Fw.m_Z) - Yaw + 1.57079633f * R.m_Path.m_Side, 6.2831853f); }
                    R.m_RootFrom = bUp ? J.m_L2W.ExtractPosition() - RiderPlace(Sp, B, *pRig, Sr, R.m_Path, 0).m_Root : xmath::fvec3(0, 0, 0);
                }
                if (!bSits) { const auto F = Sp.m_Tilt * xmath::fvec3(0, 0, 1); const float h = -0.5f * std::atan2(F.m_X, F.m_Z); const float Left = R.m_Phase == ride_now::UP ? R.m_Clock.Left() : 0.0f; R.m_PathNow = R.m_Path.Kept(xmath::fquat(0, std::sin(h), 0, std::cos(h)) * (R.m_SeatAt - Sp.m_At + R.m_RootFrom * Left) * (1 / Sr)); if (Left > 0) R.m_PathNow.m_Own = Left; }
                auto At = bSits ? RiderPlace(Sp, B, *pRig, Sr) : RiderPlace(Sp, B, *pRig, Sr, R.m_PathNow, R.m_Phase == ride_now::UP ? R.m_Clock.m_T : R.m_Path.m_TEnd - R.m_T, R.m_RootFrom * (1 - (R.m_Phase == ride_now::UP ? R.m_Clock.Left() : 0.0f))); if (R.m_Phase == ride_now::UP) { At.m_Sits.m_pStood = &R.m_Stood; At.m_Sits.m_Left = R.m_Clock.Left(); } const auto& Q = At.m_Q; const auto& Root = At.m_Root;
                // (in the mount's rhythm: it rises to a trot)
                if (const float High = B.m_High * At.m_Sits.m_Scale * Sr; bSits && RiderRises() && B.m_Front[0] >= 0 && High > 0 && R.m_bSet && R.m_Dt > 0)
                {
                    auto V = (Root - R.m_Now) * (1 / R.m_Dt); V.m_Y = 0; const float Feet = B.Feet([&](int b) { return pM->m_Worlds[std::size_t(b)].ExtractPosition(); }), Up = (Root.m_Y - Mi->second.ExtractPosition().m_Y) / High;
                    R.m_Beat.Tick(Feet, Up, V.LengthSq() / (9.81f * High), R.m_Dt); At.m_Sits.m_Rise = 0.085f * R.m_Beat.Rise();
                    // (and it stands in the stirrups at a gallop)
                    if (RiderStands()) { const float Leg = (pRig->m_Legs[0].m_L1 + pRig->m_Legs[0].m_L2) * Sr; R.m_Stand.Tick(R.m_Beat.m_Speed, R.m_Beat.Twice(), Root.m_Y / std::max(1e-6f, Leg), R.m_Dt); At.m_Sits.m_Stand = R.m_Stand.On(); At.m_Sits.m_StandOff = R.m_Stand.Off(); }
                }
                // (into the corner. Its own stick says how the way will bend before the mount begins to: that is what it leans for; on a mount that goes by itself, how it bends now)
                {
                    const auto Fw = At.m_Q * At.m_Sits.m_Tilt * xmath::fvec3(0, 0, 1); const auto Round = [](float a) { return std::remainder(a, 6.2831853f); }; const float Aside = St.m_Turn * 0.0174532925f, Way = Round(std::atan2(Fw.m_X, Fw.m_Z) - Aside);      // (Aside: a seat may be turned; the mount's way is the seat's without that)
                    if (bSits && RiderLeans() && R.m_bSet && R.m_Dt > 0)
                    {
                        auto V = R.m_V; V.m_Y = 0; const float Turns = R.m_Ask.LengthSq() > 0 ? Round(std::atan2(R.m_Ask.m_X, R.m_Ask.m_Z) - Way) / 0.5f : Round(Way - R.m_Way) / R.m_Dt; At.m_Sits.m_Lean = R.m_Lean.Tick(V.Length() * std::clamp(Turns, -4.0f, 4.0f), R.m_Dt) * std::cos(Aside);
                    }
                    R.m_Way = Way;
                }
                if (bSits && RiderCalm()) { auto Up = At.m_Sits.m_Tilt * xmath::fvec3(0, 1, 0);
                    // (on a hill the hips go with the saddle, the trunk stays as upright as on the flat, within a degree or so on 15: riders sit parallel to the trees. It tipped back 7 degrees going up 15, and forward 7 going down. Against: the trunk goes with the hips a little yet)
                    if (const auto Ti = m_Poser.m_Tracks.find(St.m_Mount); RideHill() && Ti != m_Poser.m_Tracks.end() && Ti->second.m_GroundPitch != 0) { constexpr float Against = 0.2f; const auto Ahead = At.m_Q.ConjugateCopy() * xmath::fvec3(std::sin(R.m_Way), 0, std::cos(R.m_Way)); Up = xanimation::details::AxisAngle(Ahead.Cross(xmath::fvec3(0, 1, 0)), -(1 + Against) * Ti->second.m_GroundPitch) * Up; }
                    At.m_Sits.m_Calm = R.m_Calm.Tick(Up, R.m_Dt); At.m_Sits.m_bCalm = true; }
                // (somebody sits ahead on the same mount: it holds them by the waist. Kept in the seat's frame, so that the hands let go gently of one who is gone)
                if (RideHold())
                {
                    const ride_now* pO = nullptr; const seat_seen* pS = nullptr; std::uint64_t Who = 0; for (const auto& [W, O] : m_Rides) if (W != J.m_Entity && O.m_Phase == ride_now::SITS) if (const auto Oi = m_Seats.find(O.m_Seat); Oi != m_Seats.end() && Oi->second.m_Mount == St.m_Mount && Oi->second.m_pBack && Oi->second.m_Along > St.m_Along && (!pS || Oi->second.m_Along < pS->m_Along)) { pO = &O; pS = &Oi->second; Who = W; }
                    const auto* pIts = pS ? RiderRigOf(Who) : nullptr; const bool bHas = pIts && pS->m_pBack->m_Bone < int(pM->m_Worlds.size()); if (bHas)
                    {
                        const auto Os = SeatPlace(*pS->m_pBack, pS->m_Offset, pS->m_Turn, pM->m_Worlds, Mi->second); float So = Sr; for (const auto& K : m_RiderJobs) if (K.m_Entity == Who) So = std::max(1e-6f, K.m_Scale); const float Leg = pIts->m_Legs[0].m_L1 + pIts->m_Legs[0].m_L2, Rise = (pO->m_Beat.Rise() * 0.085f + pO->m_Stand.Off()) * Leg;
                        R.m_HoldAt = Sp.m_Tilt.ConjugateCopy() * (Os.m_At + Os.m_Tilt * xmath::fvec3(0, (pIts->m_Under + 0.17f * pIts->m_High + Rise) * So, -0.1f * pIts->m_High * So) - Sp.m_At); R.m_HoldLeft = Sp.m_Tilt.ConjugateCopy() * Os.m_Tilt * xmath::fvec3(1, 0, 0); R.m_HoldOut = (0.8f * (pIts->m_Apart + pIts->m_Thigh) * So + 0.027f * pRig->m_High * Sr) / Sr;      // (a waist is narrower than the hips; and a wrist lies a little outside of it)
                    }
                    R.m_Hold = std::clamp(R.m_Hold + (bHas ? R.m_Dt : -R.m_Dt) / 0.5f, 0.0f, 1.0f); At.m_Sits.m_Hold = R.m_Hold * R.m_Hold * (3 - 2 * R.m_Hold); At.m_Sits.m_HoldOut = R.m_HoldOut; At.m_Sits.m_HoldAt = At.m_Q.ConjugateCopy() * (Sp.m_At + Sp.m_Tilt * R.m_HoldAt - Root) * (1 / Sr); At.m_Sits.m_HoldLeft = At.m_Sits.m_Tilt * R.m_HoldLeft;
                }
                if (MountGives()) Weighs(R, J.m_Entity, St.m_Mount, Sp, Root + xmath::fvec3(0, pRig->m_High * Sr, 0), pRig->m_High * Sr, Mi->second);
                m_Poser.m_Sh.m_Sits[J.m_Entity] = At.m_Sits; J.m_L2W.setupSRT(xmath::fvec3(Sr, Sr, Sr), Q, Root); R.m_Now = Root; R.m_bSet = true;
                // (everybody else who asks where it is drawn finds it there: its Transform's turn, and how far it is off its capsule)
                const auto Up = J.m_Parent ? DrawnOf(J.m_Parent).m_Rotation : xmath::fquat::fromIdentity(); (void)findEntity(xecs::component::entity{ J.m_Entity }, [&](xlioncore::transform& T, animation& A, const xecs::component::parent* pPar, xlioncore::render_transform* pR) noexcept
                    { T.m_Rotation = (Up.ConjugateCopy() * Q).NormalizeCopy(); if (pR) pR->m_PrevRotation = T.m_Rotation; A.m_RootOff = Root - xlioncore::WorldOf(T, pPar, pR, Interpolate).m_Position; A.m_bRootOff = true; });
            }
        }
        // Once a frame, before what a character does by itself: true, it rides (and does nothing else)
        // The player's one Action button beside a mount: is there a free seat at hand? Its getting-on place within 2.5 m of a person's size, on either side, and not behind the body (a handle is used from 1.5 m; a horse is larger, and it walks there itself)
        bool SeatAtHand(std::uint64_t Me, const xmath::fvec3& Body, float Yaw, float Sc) noexcept
        {
            const auto Off = [](const xmath::fvec3& V) { return std::hypot(V.m_X, V.m_Z); };
            for (const auto& [E, S] : m_Seats)
            {
                if (!S.m_pBack || S.m_By || S.m_Mount == Me || m_Rides.contains(S.m_Mount)) continue; const auto To = DrawnOf(S.m_Mount).m_Position - Body; const float d = Off(To);
                if (d > 0.1f && (To.m_X * std::sin(Yaw) + To.m_Z * std::cos(Yaw)) < -0.2f * d) continue;
                if (std::abs(To.m_Y) < 1.5f * Sc && std::min(Off(Beside(S, 1, Sc) - Body), Off(Beside(S, -1, Sc) - Body)) < 2.5f * Sc) return true;
            }
            return false;
        }
        bool Ride(const xecs::component::entity& Ent, animation& A, const xmath::fvec3& Capsule, xlioncore::locomotion* pLoco, float Dt) noexcept
        {
            const auto Id = Ent.m_Value; const auto Say = [&](const char* What) { std::printf("[AnimRide] entity 0x%llX: %s%c", (unsigned long long)Id, What, 10); std::fflush(stdout); };
            std::string Ask; if (const auto Ai = m_RideAsk.find(Id); Ai != m_RideAsk.end()) { Ask = std::move(Ai->second); m_RideAsk.erase(Ai); }
            auto It = m_Rides.find(Id); if (!pLoco) return false;
            if (const auto Ci = m_Comes.find(Id); Ci != m_Comes.end())
            {   // (on its way there: it walks as it does to a thing. Any other riding order, or the player's stick after the first moment, ends that)
                auto& C = Ci->second; const auto Si = m_Seats.find(C.m_Seat); const auto Stops = [&](const char* Why) { Say(Why); Leaves(C.m_Seat, Id); m_Comes.erase(Id); pLoco->m_SteerT = 0; pLoco->m_Steer = xmath::fvec3(0, 0, 0); return false; };
                if (Si == m_Seats.end() || !Si->second.m_pBack) return Stops("the seat is gone"); if (Ask == "GetOff") return Stops("does not ride after all");
                // (the stick may still be held from before the button: it counts once it was let go, or when it points another way, 60 degrees and more)
                if (const auto K = pLoco->m_Stick; RideStick() && pLoco->m_bSteered)
                {
                    const float L = std::hypot(K.m_X, K.m_Z), H = std::hypot(C.m_Held.m_X, C.m_Held.m_Z); const bool bPush = L > 0.3f * std::max(0.5f, pLoco->m_ClipWalk);
                    if (!bPush) C.m_bLet = true; else if (C.m_bLet || (H > 0 && K.m_X * C.m_Held.m_X + K.m_Z * C.m_Held.m_Z < 0.5f * L * H)) return Stops("goes where the stick points instead"); else if (H <= 0) C.m_Held = K;
                }
                if (A.m_bDown || A.m_bTrav || A.m_bPair || pLoco->m_bAir) return Stops("cannot ride now: its body has something else to do");
                const int n = Dt > 0 ? Comes(Ent, C, Si->second, Capsule + RootOffsetOf(A), *pLoco, Dt) : 0; if (n < 0) { const auto T = std::format("there is no way to it: {:.2f} m left, turned {:.0f} degrees off it", C.m_Far, C.m_Off * 57.29578f); return Stops(T.c_str()); } if (n == 0) return false;
                auto& R = m_Rides[Id]; R.m_Seat = C.m_Seat; R.m_Side = C.m_Side; R.m_Phase = ride_now::UP; R.m_From = Capsule; R.m_Now = R.m_Was = Capsule + RootOffsetOf(A);      // (where it is drawn: its capsule may be 20 cm off that as it stops)
                m_Comes.erase(Id); pLoco->m_SteerT = 0; pLoco->m_Steer = xmath::fvec3(0, 0, 0); pLoco->m_bGuide = true; ++pLoco->m_GuideSerial; pLoco->m_GuideAt = pLoco->m_GuideVel = xmath::fvec3(0, 0, 0); pLoco->m_DriveT = 0; Say(R.m_Side > 0 ? "gets on from its left" : "gets on from its right"); return true;
            }
            if (It == m_Rides.end() && Ask.empty()) return false;
            if (It == m_Rides.end())
            {
                if (Ask == "GetOff") { Say("sits on nobody"); return false; } if (A.m_bDown || A.m_bTrav || A.m_bPair) { Say("cannot ride now: its body has something else to do"); return false; } if (!A.m_bFollowParent || A.m_RootLag <= 0) { Say("cannot ride: its Animation needs FollowParent and RootLag"); return false; } if (!RiderRigOf(Id)) return false;
                const std::string Name = Ask.size() > 5 ? Ask.substr(5) : std::string{}; std::uint64_t Best = 0; float Near = Name.empty() ? 4.0f : 1e9f; bool bTaken = false;
                for (const auto& [E, S] : m_Seats)
                {
                    if (!S.m_pBack || S.m_Mount == Id || (!Name.empty() && S.m_Name != Name)) continue; if (S.m_By || m_Rides.contains(S.m_Mount)) { bTaken = true; continue; }      // (nor on one who rides itself: who carries is posed before who is carried)
                    if (const float d = (DrawnOf(S.m_Mount).m_Position - Capsule).Length(); d < Near) { Near = d; Best = E; }
                }
                if (!Best) { Say(bTaken ? "the seat is taken" : Name.empty() ? "there is no seat within 4 m" : "there is no seat of that name"); return false; }
                if (RiderClimbs())
                {   // (by the nearer side that has room to stand at, as for getting off: beside a wall one climbed on across it)
                    const auto& S = m_Seats[Best]; const float Sc = DrawnOf(Id).m_Scale.m_X; float Side = (Beside(S, 1, Sc) - Capsule).LengthSq() <= (Beside(S, -1, Sc) - Capsule).LengthSq() ? 1.0f : -1.0f; bool bOther = false;
                    if (RideRound() && !RoomAt(Beside(S, Side, Sc), Sc, Id, S.m_Mount)) { Side = -Side; bOther = true; if (!RoomAt(Beside(S, Side, Sc), Sc, Id, S.m_Mount)) { Say("there is no room beside it to get on"); return false; } }
                    auto& C = m_Comes[Id]; C.m_Seat = Best; C.m_Side = Side; C.m_bOther = bOther;
                    (void)findEntity(xecs::component::entity{ Best }, [&](seat& X) noexcept { X.m_By = Id; }); Say("walks to it"); return false;
                }
                auto& R = m_Rides[Id]; R.m_Seat = Best; R.m_From = R.m_Now = R.m_Was = Capsule; (void)findEntity(xecs::component::entity{ Best }, [&](seat& S) noexcept { S.m_By = Id; }); pLoco->m_bGuide = true; ++pLoco->m_GuideSerial; pLoco->m_GuideAt = pLoco->m_GuideVel = xmath::fvec3(0, 0, 0); pLoco->m_DriveT = 0; Say("sits down on it"); return true;
            }
            auto& R = It->second; const auto End = [&](const char* Why) { Say(Why); Leaves(R.m_Seat, Id); pLoco->m_bGuide = false; m_Rides.erase(Id); return false; }; const auto Si = m_Seats.find(R.m_Seat);
            // (the mount goes down: who sits on it goes down too, as fast as the seat went. It stayed in the saddle, and ended half a metre under the floor)
            if (RiderThrown() && Si != m_Seats.end())
            {
                xecs::component::entity Mount{ Si->second.m_Mount }; bool bDown = false; if (hasComponents<animation>(Mount)) (void)findEntity(Mount, [&](const animation& M) noexcept { bDown = M.m_bDown; });
                if (bDown && !A.m_bDown) { if (!A.m_bCanFall) return End("lets go: its mount fell"); A.m_bDown = true; A.m_FallV = xmath::fvec3(0, 0, 0); Say("its mount falls"); }
                if (A.m_bDown) { m_ThrownOff[Id] = CarrierOf(Si->second.m_Mount); if (R.m_bLeads) Halt(Si->second.m_Mount); }      // (nobody asks it to run any more: it galloped on, to the end of the level and over it)
            }
            if (A.m_bDown && BodyHasIt(Id)) return End("falls off"); if (Dt <= 0) return true; pLoco->m_bGuide = true; pLoco->m_DriveT = 0; R.m_T += Dt; R.m_Dt = Dt;
            if (R.m_Phase == ride_now::OFF) { if (R.m_T > 0.25f) return End("stands beside it"); R.m_Now = R.m_Down; pLoco->m_GuideAt = R.m_Down - R.m_From; pLoco->m_GuideVel = xmath::fvec3(0, 0, 0); return true; }
            if (Si == m_Seats.end() || !Si->second.m_pBack) return End("the seat is gone");
            if (R.m_Phase != ride_now::SITS)
            {   // (on its way up or down: the mount stands)
                if (R.m_Phase == ride_now::UP && R.m_bPath)
                {   // (a blow on the mount, or the rider thinks better of it: back down, unless they are nearly up)
                    const auto Yi = m_Poser.m_Sh.m_Yield.find(Si->second.m_Mount); const bool bHit = Yi != m_Poser.m_Sh.m_Yield.end() && (!Yi->second.m_Hold.empty() || !Yi->second.m_Down.empty()); if (!R.m_Clock.m_bBack && (bHit || Ask == "GetOff")) if (!R.m_Clock.Back(R.m_Path)) R.m_bOffNext |= Ask == "GetOff"; else Say(bHit ? "lets go of it: it was hit" : "gets down again");
                    R.m_Clock.Tick(Dt, R.m_Path.m_TEnd); R.m_T = R.m_Clock.m_T; if (R.m_Clock.Gone()) { R.m_T = 0; R.m_Phase = ride_now::OFF; R.m_Down = R.m_Now; return true; }
                }
                Halt(Si->second.m_Mount); if (R.m_bPath && R.m_T >= R.m_Path.m_TEnd) { R.m_T = 0; if (R.m_Phase == ride_now::UP) { R.m_Phase = ride_now::SITS; Say("sits on it"); } else { R.m_Phase = ride_now::OFF; R.m_Down = R.m_Now; } }
                if (R.m_bSet) { const auto V = (R.m_Now - R.m_Was) * (1 / Dt); R.m_V = R.m_V + (V - R.m_V) * (1 - std::exp(-Dt / 0.05f)); R.m_Was = R.m_Now; } pLoco->m_GuideAt = R.m_Now - R.m_From; pLoco->m_GuideVel = R.m_V; return true;
            }
            if (R.m_bOffNext) { R.m_bOffNext = false; Ask = "GetOff"; }      // (asked when they were nearly up)
            // (the rider's stick is the mount's: its way, and its walk and run for the rider's. No stick: the mount stops once, and is its own again)
            if (!Steers(Id, Si->second)) { R.m_bLeads = false; R.m_Ask = xmath::fvec3(0, 0, 0); }
            else if (const float Asked = std::hypot(pLoco->m_Move.m_X, pLoco->m_Move.m_Z); Asked > 0.05f || R.m_bLeads)
            {
                // (its run held straight ahead: the mount's fastest gait, which has no key of its own)
                const float Urge = R.m_Urge.Tick(pLoco->m_ClipRun > pLoco->m_ClipWalk && Asked > 0.9f * pLoco->m_ClipRun, std::remainder(std::atan2(pLoco->m_Move.m_X, pLoco->m_Move.m_Z) - R.m_Way, 6.2831853f), Dt); const auto Fi = m_FastOf.find(Si->second.m_Mount); const float Fast = Fi != m_FastOf.end() ? Fi->second : 0.0f;
                WithMover(Si->second.m_Mount, [&](xlioncore::locomotion& M) noexcept { const float Own = xanimation::MountSpeed(Asked, pLoco->m_ClipWalk, pLoco->m_ClipRun, M.m_ClipWalk, M.m_ClipRun); const auto V = pLoco->m_Move * (Asked > 0.05f ? (Own + std::max(0.0f, Fast - Own) * Urge) / Asked : 0.0f); if (Asked > 0.05f) Obeys(M, xmath::fvec3(V.m_X, 0, V.m_Z)); else { M.m_Move = xmath::fvec3(0, 0, 0); M.m_SteerT = 0; } });
                R.m_bLeads = Asked > 0.05f; R.m_Ask = R.m_bLeads ? xmath::fvec3(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z) : xmath::fvec3(0, 0, 0);
            }
            // (it stands in the stirrups yet: the mount stops, the rider sits down, then gets off. At once, it dropped into the seat in one picture, the elbows 14 cm)
            if (Ask == "GetOff" && R.m_Stand.m_On > 0) { Halt(Si->second.m_Mount); R.m_bLeads = false; R.m_bOffNext = true; Ask.clear(); }
            if (Ask == "GetOff" && RiderClimbs())
            {   // (by the side it came from, if there is room to stand, or by the other one)
                const float Sc = DrawnOf(Id).m_Scale.m_X; float Side = R.m_Side; auto To = Beside(Si->second, Side, Sc); if (!RoomAt(To, Sc, Id, Si->second.m_Mount)) { Side = -Side; To = Beside(Si->second, Side, Sc); if (!RoomAt(To, Sc, Id, Si->second.m_Mount)) { Say("there is no room to get off"); Ask.clear(); } }
                if (!Ask.empty()) { Halt(Si->second.m_Mount); R.m_bLeads = false; R.m_Side = Side; R.m_Down = To; R.m_bPath = false; R.m_Phase = ride_now::DOWN; R.m_T = 0; Say(Side > 0 ? "gets off to its left" : "gets off to its right"); return true; }
            }
            else if (Ask == "GetOff")
            {   // (to the animal's left, half its width and a step away from its middle, on the ground it stands on)
                const auto W = DrawnOf(Si->second.m_Mount); const float Sm = W.m_Scale.m_X; auto Left = W.m_Rotation * xmath::fvec3(1, 0, 0); Left.m_Y = 0; R.m_Phase = ride_now::OFF; R.m_T = 0; R.m_Down = xmath::fvec3(R.m_Now.m_X, W.m_Position.m_Y, R.m_Now.m_Z) + Left.NormalizeSafeCopy() * (Si->second.m_pBack->WidestTo(1e3f) * Sm + 0.5f); return true;
            }
            if (!Ask.empty()) Say("rides already"); if (R.m_bSet) { const auto V = (R.m_Now - R.m_Was) * (1 / Dt); R.m_V = R.m_T > 3 * Dt ? R.m_V + (V - R.m_V) * (1 - std::exp(-Dt / 0.05f)) : xmath::fvec3(0, 0, 0); R.m_Was = R.m_Now; } pLoco->m_GuideAt = R.m_Now - R.m_From; pLoco->m_GuideVel = R.m_V; return true;
        }
        void OnPreUpdate(void) noexcept { m_Searches = 0; if (CostOn()) { auto& C = m_Cost; const auto Now = cost::clock::now(); if (C.m_Pre != cost::clock::time_point{}) C.m_Frame.push_back(cost::Ms(C.m_Pre, Now)); C.m_Pre = Now; } }
        void OnPostUpdate(void) noexcept
        {
            struct said { animation_system& S; cost::clock::time_point T = cost::clock::now(); ~said() { if (CostOn()) S.SayCost(S.m_Cost, T); } } Said{ *this };
            GroundMany();
            if (scene_renderer::AnimMode() != scene_renderer::anim_mode::NEW) return;
            const auto* pGame = xlioncore::game::From(getGameMgr());
            if (pGame == nullptr) return;
            XPROFILE_SCOPE("Animation: pose (update)");
            using namespace xlioncore::resources;
            if (s_bNoDevice) { static xgpu::device s_None; xlioncore::resources::Initialize(s_None, getGameMgr().m_SceneMgr.m_ProjectPath.c_str()); }     // (E61: once - it returns at once after the first)
            xlioncore::PropagateHierarchy(*this);
            ++m_Poser.m_Update; m_Poser.m_GameClock = double(pGame->m_Time.m_Time); m_Poser.m_GameDt = std::max(0.0f, pGame->m_Time.m_DeltaTime); if (m_Poser.m_GameDt > 0) m_FarDt += (m_Poser.m_GameDt - m_FarDt) * (m_FarDt > 0 ? 0.1f : 1.0f); m_Poser.m_GameSteps = pGame->m_Time.m_FixedSteps;
            const auto Interpolate = xlioncore::FixedInterpolateOf(getGameMgr());
            // (the handles where they are drawn now, and the hands on their way to one: it may have moved, a door swings)
            m_Handles.clear(); xecs::query::instance QH; QH.m_Must.AddFromComponents<xlioncore::transform, handle>();
            Foreach(Search(QH), [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const handle& H, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
            {
                const auto T = xlioncore::WorldOf(Local, pParent, pRender, Interpolate); auto& O = m_Handles[Ent.m_Value]; O.m_Kind = H.m_Kind; O.m_Name = H.m_Name; O.m_Q = T.m_Rotation; O.m_Thing = ThingOf(Ent, pParent); O.m_At = HandlePlace(H, T.m_Position, T.m_Rotation);
                if (const float Up = H.m_Kind == handle_kind::TAKE && O.m_Thing ? DrawnOf(O.m_Thing).m_Position.m_Y : T.m_Position.m_Y; T.m_Position.m_Y < Up - 0.02f)
                {   // (it lies on its handle, as a bucket that was knocked over does: the handle is under the floor, and a snout went 12 cm in after it. It is taken by what is over the floor there: its rim)
                    const float r = std::max(0.02f, O.m_At.m_Grip); const xmath::fvec3 From(T.m_Position.m_X, Up, T.m_Position.m_Z);
                    if (const auto G = xlioncore::physics::CastShapeClosest(getGameMgr(), From, xlioncore::physics::query_shape::Sphere(r), xmath::fvec3(0, T.m_Position.m_Y - r - Up, 0), O.m_Thing, true); G.m_bHit)
                    { O.m_At.m_At.m_Y = std::max(T.m_Position.m_Y, Up + (T.m_Position.m_Y - r - Up) * G.m_Fraction); O.m_At.m_Out.m_Y = std::fabs(O.m_At.m_Out.m_Y); }
                }
            });
            SwingOn(m_Poser.m_GameDt);
            for (const auto& [Id, H] : m_Handles) if (H.m_Kind == handle_kind::HOLD && !m_Rested.contains(H.m_Thing) && Rests(H)) m_Rested.insert(H.m_Thing);
            // (a character that is gone, or no longer updated, holds nothing: the next one can have it)
            if (pGame->m_Time.m_DeltaTime > 0) for (auto It = m_Uses.begin(); It != m_Uses.end();) if (It->second.m_bSeen) { It->second.m_bSeen = false; ++It; } else { m_Poser.m_Reaches.erase(It->first); m_Poser.m_TailReaches.erase(It->first); m_Hangs.erase(It->first); It = m_Uses.erase(It); }
            for (auto It = m_ThrownOff.begin(); It != m_ThrownOff.end();)      // (up again before they were clear of the mount they fell off, or gone)
            {
                bool bDown = false; if (Alive(It->first)) (void)findEntity(xecs::component::entity{ It->first }, [&](const animation& A) noexcept { bDown = A.m_bDown; }); if (bDown) { ++It; continue; }
                xlioncore::physics::IgnoreThing(getGameMgr(), It->first, 0); It = m_ThrownOff.erase(It);
            }
            for (auto It = m_HandBack.begin(); It != m_HandBack.end();) if (Clock() < It->second) ++It; else { if (const auto R = m_Poser.m_Reaches.find(It->first); R != m_Poser.m_Reaches.end() && ((R->second.m_For >> 58) & 1)) m_Poser.m_Reaches.erase(R); It = m_HandBack.erase(It); }
            for (auto It = m_Handled.begin(); It != m_Handled.end();) if (Clock() < It->second.second) ++It; else { xlioncore::physics::IgnoreThing(getGameMgr(), It->first, 0); It = m_Handled.erase(It); }
            for (auto* pAsks : { &m_Poser.m_Reaches, &m_Poser.m_TailReaches }) for (auto& [Id, R] : *pAsks) if (const auto It = m_Handles.find(R.m_For); It != m_Handles.end()) R.m_At = It->second.m_At;
            SeeSeats();
            xecs::query::instance Query;
            Query.m_Must.AddFromComponents<xlioncore::transform, skinned_mesh, animation>();
            Foreach(Search(Query), [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const skinned_mesh& Skin, const animation& A
                                      , const xecs::component::parent* pParent, const xlioncore::render_transform* pRender, const ragdoll* pRagdoll, const expression* pFeel) noexcept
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
                xmath::fmat4 L2W; L2W.setupSRT(T.m_Scale, T.m_Rotation, T.m_Position + RootOffsetOf(A)); if (!m_MountAt.empty()) if (const auto Mi = m_MountAt.find(Ent.m_Value); Mi != m_MountAt.end()) Mi->second = L2W;
                const std::uint64_t Pkg = A.m_Package.empty() ? pGeom->getAnimationRef().m_Instance.m_Value : A.m_Package.m_Instance.m_Value;
                auto* pPkg = Pkg ? static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, Pkg)) : nullptr;
                const bool bClip = pPkg && A.m_Clip >= 0 && A.m_Clip < int(pPkg->getClips().size()) && pPkg->getBoneNameHashes().size() == pSkel->getBones().size();
                m_Poser.m_GameStepDt = StepDtOf(pParent, pRender);
                if (auto& Fs = m_Far[Ent.m_Value]; true)
                {
                    if (const auto K = std::exchange(Fs.m_Seam, far_state::NONE); K != far_state::NONE && xlionrender::FarFall()) { const auto To = L2W.InverseSRT() * (K == far_state::MOVED ? xmath::fmat4::fromTranslation(Fs.m_Off) * L2W : Fs.m_At); for (auto& V : Fs.m_Past) for (auto& M : V.m_Worlds) M = To * M; }
                    Fs.m_At = L2W;
                }
                auto& Fr = m_Far[Ent.m_Value]; const float Dt = m_Poser.m_GameDt; Fr.m_Wait += Dt; Fr.m_Steps += m_Poser.m_GameSteps; Fr.m_Pixels = PixelsAt(T.m_Position);
                const float Step = FarOn() && !A.m_bPlayer && !A.m_bTrav && A.m_RungSpacing <= 0 && !A.m_bPair && A.m_Fight == animation::fight::NONE && !m_Uses.contains(Ent.m_Value) && !m_Rides.contains(Ent.m_Value) && !(xlionrender::MountNear() && m_MountAt.contains(Ent.m_Value)) && !Played(Ent, pParent) ? FarStep(Fr.m_Pixels) : 0.0f; Fr.m_Step += std::clamp(Step - Fr.m_Step, -0.25f * Dt, 0.25f * Dt); Fr.m_Ago = std::max(0.0f, Fr.m_Step - m_FarDt);
                if (const auto Pi = m_Poser.m_Posed.find(Ent.m_Value); Fr.m_Step > 0 && Dt > 0 && Fr.m_Wait + Dt <= Fr.m_Step && !Gives(Ent.m_Value) && Pi != m_Poser.m_Posed.end() && Pi->second.m_pSkel == pSkel && !Pi->second.m_Worlds.empty() && !Fr.m_Past.empty() && Fr.m_Past.back().m_Worlds.size() == Pi->second.m_Worlds.size())
                { ++m_nHeld; m_Jobs.push_back({ &A, pSkel, pPkg, L2W, Ent.m_Value, 0, T.m_Scale.m_X, m_Poser.m_GameStepDt, bClip, &Fr, 0, 0, true }); return; }
                m_Poser.Feel(Ent.m_Value, pFeel);
                m_Poser.Prepare(*pSkel, pPkg, bClip, A, Ent.m_Value); if (A.m_bFootIK && xlionrender::ToesBend()) m_Poser.m_Tracks[Ent.m_Value].m_pToes = &ToesOf(*pSkel, *pGeom);
                if (bLead) { auto& Ld = m_LeadDrawn[Ent.m_Value]; m_Poser.PoseEntity(*pSkel, pPkg, bClip, &A, L2W, Ent.m_Value, Ld.second); Ld.first = m_Poser.m_Update; return; }     // (kept apart: the renderer draws her bodies)
                (m_Rides.contains(Ent.m_Value) ? m_RiderJobs : m_Jobs).push_back({ &A, pSkel, pPkg, L2W, Ent.m_Value, pParent ? pParent->m_Value.m_Value : 0, T.m_Scale.m_X, m_Poser.m_GameStepDt, bClip, &Fr, Fr.m_Wait, Fr.m_Steps, false });
            });
            const auto PoseOne = [&](anim_poser& Po, const pose_job& J) noexcept
            {
                const animation& A = *J.m_pAnim; const auto& L2W = J.m_L2W; auto& P = Po.m_Posed[J.m_Entity]; Po.m_GameStepDt = J.m_StepDt; auto& Fr = *J.m_pFar;
                if (J.m_bHeld) { DrawBetween(Fr, P.m_Worlds); P.m_Update = Po.m_Update; return; }
                const bool bBetween = Fr.m_Step > 0.5f * m_FarDt; Po.m_GameDt = J.m_Dt; Po.m_GameSteps = J.m_Steps;
                Po.PoseEntity(*J.m_pSkel, J.m_pPkg, J.m_bClip, &A, L2W, J.m_Entity, P.m_Worlds);
                P.m_Local = *Po.m_pAnimUsed; P.m_Update = Po.m_Update; P.m_pSkel = J.m_pSkel;
                if (A.m_bFollowParent && A.m_bFootIK && J.m_Parent)
                {   // (only next to something that does not move: a sphere round the chest, above what is stepped on)
                    std::uint64_t Near[8]; const int n = std::min(8, xlioncore::physics::OverlapShape(getGameMgr(), L2W.ExtractPosition() + xmath::fvec3(0, 1.3f * J.m_Scale, 0), xlioncore::physics::query_shape::Sphere(0.85f * J.m_Scale), Near, 8, true));
                    const auto Fixed = [&](std::uint64_t E) { return E != J.m_Entity && E != J.m_Parent && (!hasComponents<xlioncore::physics::physics_dynamics>(xecs::component::entity{ E }) || Shut(E)); };
                    bool bNear = false; for (int i = 0; i < n; ++i) bNear = bNear || Fixed(Near[i]);
                    Po.KeepLimbsOut(*J.m_pSkel, J.m_Entity, P, L2W, bNear && !A.m_bTrav && !A.m_bPair && A.m_Fight == animation::fight::NONE, [&](const xmath::fvec3& O, const xmath::fvec3& D, float Thick, xmath::fvec3& At, xmath::fvec3& N, float& Far)
                        { const auto H = Thick > 0 ? xlioncore::physics::CastShapeClosest(getGameMgr(), O, xlioncore::physics::query_shape::Sphere(Thick), D, J.m_Parent, true) : xlioncore::physics::CastRayClosest(getGameMgr(), O, D, true); At = H.m_Point; N = H.m_Normal; Far = H.m_Fraction; return H.m_bHit && Fixed(H.m_Entity); });
                }
                Po.ShowGive(J.m_Entity, P, L2W, double(pGame->m_Time.m_Time), 2.0 * pGame->m_Time.m_FixedDeltaTime);     // (last: what the body gives, on whatever the animation is)
                Po.ShowLoad(J.m_Entity, P, L2W);
                Fr.m_Wait = 0; Fr.m_Steps = 0; if (bBetween) { Fr.Keep(P.m_Worlds, J.m_Dt); DrawBetween(Fr, P.m_Worlds); } else Fr.m_Past.clear();
            };
            PoseMany(PoseOne); if (!m_RiderJobs.empty()) { SeatRiders(Interpolate); m_Jobs.swap(m_RiderJobs); PoseMany(PoseOne); m_RiderJobs.clear(); }      // (who rides, after who carries)
            m_Poser.SweepPosed(); if ((m_Poser.m_Update & 255) == 0) std::erase_if(m_Far, [&](const auto& F) { return !m_Poser.m_Posed.contains(F.first); });
            CarryThings(Interpolate, std::max(0.0f, pGame->m_Time.m_DeltaTime));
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
                const auto Turn = SocketTurn(S);
                T.m_Position = M.ExtractPosition() + R * S.m_Offset;
                T.m_Rotation = (R * Turn).NormalizeSafeCopy();
            });
        }

        std::unordered_map<const xskeleton::skeleton*, xanimation::skeleton_data> m_Skeletons;        // (a mirrored clip's root motion: the skeleton's mirror table)
        std::unordered_map<std::uint64_t, std::array<xanimation::ground_ease, 4>> m_GroundEase;       // (GROUND: each character's feet from frame to frame; Animation is at the size a component may have)
        std::unordered_set<std::uint64_t> m_FromAir;      // (GROUND: who is in the air: the first picture on the ground is another matter, GroundFeet)
        xanimation::live_clips m_LiveClips;     // what each character plays, while somebody looks (xRenderEditor::LiveClips)
        struct match_db { std::vector<xanimation::matching_clip> m_Clips; xanimation::clip_map m_Map;       // (what each clip is for, and the set's gaits)
                          std::vector<int> m_Breaks;      // (its idle variations)
                          xanimation::mouth_habit m_Mouth;      // (an animal's: how it brings its mouth to the ground)
                          std::vector<xanimation::reversal> m_Flips; float m_CurveAccel = 0; std::vector<float> m_Longest; std::array<float, 8> m_Ways[3]{};       // (its reversals made facing one way; how fast it goes in each direction: walk, run, low)
                          xanimation::matching_db m_Db; xanimation::vehicle_limits m_Limits;
                          int m_nPkg = -1; const void* m_pOf = nullptr; int m_SpA = -1, m_SpB = -1, m_SpN = 0; float m_SpOff = 0;
                          std::vector<int> m_MirSrc, m_MirOf; float m_SideOn = 0; };      // (mirrored entries: entry clip -> its source clip; source clip -> its mirrored entry, -1: none)      // (a motion space: clips SpA..SpB, SpN samples after the package's clips)
        // The decision sensor in the game: each character's last 20 s of motion-matching searches (the record DecideMatching fills, the wish,
        // where it was, its mover's look-ahead); MarkIssue writes them as JSON lines (xanimation::DecisionJson), the bench's own format.
        struct decision_rec { double m_T; xanimation::matching_decision m_D; xanimation::matching_wish m_W; std::string m_Extra; };
        std::unordered_map<std::uint64_t, std::deque<decision_rec>> m_Decisions;
        void RecordDecision(const xecs::component::entity& Ent, animation& A, const xanimation::matching_db& Db, xanimation::matching_decision& D, const xanimation::matching_wish& W,
                            const xlioncore::transform* pT, const xecs::component::parent* pParent, double Now) noexcept
        {
            auto& Q = m_Decisions[Ent.m_Value];
            if (!Q.empty() && Now < Q.back().m_T) Q.clear();        // (a new Play)
            if (!D.m_Query.empty())
            {
                auto P = pT ? pT->m_Position : xmath::fvec3(0, 0, 0); auto F = pT ? pT->m_Rotation * xmath::fvec3(0, 0, 1) : xmath::fvec3(0, 0, 1);
                bool bParentT = false;      // (a character under a mover: the parent's transform carries it - one level, what these rigs use)
                if (pParent && hasComponents<xlioncore::transform>(pParent->m_Value))
                    (void)findEntity(pParent->m_Value, [&](const xlioncore::transform& PT) noexcept { P = PT.m_Position + PT.m_Rotation * (P * PT.m_Scale.m_X); F = PT.m_Rotation * F; bParentT = true; });
                if (A.m_bHasLastWorld) P = A.m_LastWorld;
                if (Q.empty())
                    std::printf("[AnimIssue] recording entity %016llX: parent %s, transform from %s, mover %s\n", (unsigned long long)Ent.m_Value, pParent ? std::format("{:016X}", pParent->m_Value.m_Value).c_str() : "none",
                                bParentT ? "the parent" : "its own", pParent && hasComponents<xlioncore::physics::character_controller>(pParent->m_Value) ? "the parent's controller" : hasComponents<xlioncore::physics::character_controller>(Ent) ? "its own controller" : "none");
                std::string X = std::format(",\"pos\":[{:.4f},{:.4f},{:.4f}],\"yaw_deg\":{:.2f}", P.m_X, P.m_Y, P.m_Z, std::atan2(F.m_X, F.m_Z) * 57.29578f);
                const auto Pred = [&](const xlioncore::physics::character_controller& C)
                {
                    X += std::format(",\"pred\":[{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}],\"pred_err10\":{:.4f}", C.m_Predict02.m_X, C.m_Predict02.m_Z, C.m_Predict04.m_X, C.m_Predict04.m_Z,
                                     C.m_Predict06.m_X, C.m_Predict06.m_Z, C.m_Predict10.m_X, C.m_Predict10.m_Z, C.m_PredictError10);
                };
                if (pParent && hasComponents<xlioncore::physics::character_controller>(pParent->m_Value)) (void)findEntity(pParent->m_Value, Pred);
                else if (hasComponents<xlioncore::physics::character_controller>(Ent)) (void)findEntity(Ent, Pred);
                Q.push_back({ Now, std::move(D), W, std::move(X) });
                while (Now - Q.front().m_T > 20.0) Q.pop_front();
            }
            if (!A.m_bMarkIssue) return;
            A.m_bMarkIssue = false;
            std::error_code E; const auto Dir = std::filesystem::path(getGameMgr().m_SceneMgr.m_ProjectPath) / "Cache" / "Temp" / "AnimIssues"; std::filesystem::create_directories(Dir, E);
            const auto Path = Dir / std::format("anim_{:016X}_{:.1f}s.decisions.jsonl", Ent.m_Value, Now);
            if (FILE* f = std::fopen(Path.string().c_str(), "w"))
            {
                for (const auto& R : Q) std::fprintf(f, "%s\n", xanimation::DecisionJson(float(R.m_T), R.m_D, R.m_W, Db, R.m_Extra).c_str());
                std::fclose(f);
                A.m_IssueFile = Path.string();
                std::printf("[AnimIssue] %zu searches (%.1f s) written to %s\n", Q.size(), Q.empty() ? 0.0 : Q.back().m_T - Q.front().m_T, A.m_IssueFile.c_str());
            }
            else std::printf("[AnimIssue] could not write %s\n", Path.string().c_str());
        }
        // Locomotion States in game (the Locomotion editor's decisions, the same table): per entity its table read from the compiled
        // Locomotion (states.txt), the runtime of its path (sub-states: one level per nested table), the inputs' last snapshot
        struct states_run
        {
            const xlocomotion::controller*  m_pRes = nullptr;
            xlocomotion::states             m_S;
            xanimation::state::machine      m_R;
            xanimation::state::snapshot     m_Snap;
            std::uint64_t                   m_Tick = 0;
            float                           m_LastTime = 0; double m_GameTime = -1;
            std::string                     m_Last, m_Why;      // the last switch said in words; a table that could not be read
            std::string                     m_Mix;              // a blend space's weights in words (the sensor)
            std::string                     m_StartHow;         // how the last clip started (in step / pose matched), in words
            std::string                     m_ExitHow;          // a touch-down that opened an exit (said with the switch it lets through)
            xanimation::blend_space::smoother m_Sm;             // a blend space's sample, following its inputs over the state's AxisSmoothing
            std::uint32_t                   m_SmState = 0;      // the blend space state m_Sm follows (another: it lands on the inputs again)
            int                             m_Main = -1;        // a blend space's heaviest clip (its rhythm and pose are read, as the editor's ClipOf); -1: the clip playing
            float                           m_MainScale = 1;    // its length over the clip playing's (the first point's): A.m_Time * this = its time
            std::string                     m_MainName;         // its name (the log says which clip a switch read)
        };
        std::unordered_map<std::uint64_t, states_run> m_States;
        // the clips' rhythm channels and grounded poses, baked once (the Locomotion editor's code: xlocomotion::motion) - Start in step, pose
        // matched, an exit at a touch-down (ponytail: a reloaded package at the same address keeps its old bakes until the editor restarts)
        std::map<std::tuple<const void*, int, std::uint32_t>, xanimation::rhythm::track> m_RhythmBakes;
        std::map<std::pair<const void*, int>, xlocomotion::motion::clip_poses>          m_PoseBakes;
        std::map<std::pair<const void*, int>, float>                                    m_OtherFoot;                    // (seconds: OtherFoot)
        const xanimation::rhythm::track* RhythmOf(const xanim_package::anim_package& P, const xskeleton::skeleton& S, int c, const std::string& Bone) noexcept
        {
            if (c < 0 || c >= int(P.getClips().size()) || Bone.empty() || P.m_nBones != S.getBones().size()) return nullptr;
            const auto H = xstrtool::CRC32(Bone); const auto Key = std::tuple<const void*, int, std::uint32_t>{ &P, c, H };
            if (auto it = m_RhythmBakes.find(Key); it != m_RhythmBakes.end()) return &it->second;
            const int b = S.findBoneIndex(H); if (b < 0) return nullptr;
            return &(m_RhythmBakes[Key] = xlocomotion::motion::BakeRhythm(P, S.getBones(), c, b));
        }
        // (the transition system's measure: how far the pose it leaves is from the pose it enters, m RMS over the bones; -1: not compared - a
        // mirrored side, whose poses are not baked mirrored yet)
        float SwitchError(const animation& A, const xanim_package::anim_package* pPkg, const skinned_mesh* pSkin, int Clip, float Time, bool bToMirror, float Ahead = 0) noexcept      // (Ahead: from the pose he will have that many seconds from now)
        {
            using namespace xlioncore::resources;
            if (!pPkg || !pSkin || pSkin->m_Geom.empty() || A.m_Clip < 0 || Clip < 0) return -1;
            auto* pGeom = static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value)); if (!pGeom) return -1;
            auto* pSkel = static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)); if (!pSkel) return -1;
            const auto *pO = PosesOf(*pPkg, *pSkel, A.m_Clip, A.m_bMirror), *pN = PosesOf(*pPkg, *pSkel, Clip, bToMirror); if (!pO || !pN) return -1;
            const auto& Co = pPkg->getClips()[std::size_t(A.m_Clip)]; const auto& Cn = pPkg->getClips()[std::size_t(Clip)];
            return xlocomotion::motion::PoseErrorAt(*pO, float(Co.m_FPS), Co.m_bLoop, A.m_Time + Ahead, *pN, float(Cn.m_FPS), Cn.m_bLoop, Time, true);
        }

        // (the transition system, step 3: the blend from how far the poses are - one rule for every switch the matcher does not choose. Before,
        // one site lengthened it to 0.4 s past 25 cm and the others not at all: a landing handed back to a run 40 cm off at the default 0.15 s)
        static float BlendFor(float Base, float PoseErr) noexcept
        {
            if (PoseErr <= 0.15f) return Base;
            const float B = PoseErr <= 0.25f ? Base + (0.4f - Base) * (PoseErr - 0.15f) / 0.10f : 0.4f + 0.1f * std::min(1.0f, (PoseErr - 0.25f) / 0.15f);
            return std::max(Base, B);
        }
        // THE CLIP LEADS (Animation.ClipLead, 2026-12-22; research/animation_books_vs_sensors): the capsule sped up at once, so the matcher never saw
        // a start (the body was already at full speed) and the clip's lean came 0.45-0.67 s after the speed change - people lean first. Here one
        // velocity, the LED one, is what the controller, the matcher and the warp all get:
        //  - a transition clip (not a loop: a start, a stop, a turn) leads: the led velocity goes to the clip's own speed now, along the ask;
        //  - a loop is led by the ask;
        //  - both at LeadAccel at most, and never further behind the ask than ClipLead metres (the budget: past it the ask takes over).
        // Actions, turns in place, a jump and a wall (the capsule held back) give the control straight back
        // A package's traversal clips (its "Traverse" markers), measured once
        std::unordered_map<const void*, std::vector<xanimation::traversal_clip>> m_Traversals;
        const std::vector<xanimation::traversal_clip>& Traversals(const xanim_package::anim_package& Pkg, const xskeleton::skeleton& Skel) noexcept
        {
            if (const auto It = m_Traversals.find(&Pkg); It != m_Traversals.end()) return It->second;
            auto& Out = m_Traversals[&Pkg];
            auto& SD = m_Skeletons[&Skel]; if (SD.m_Parent.size() != Skel.getBones().size()) SD = xanimation::MakeSkeleton(Skel);
            const auto Limbs = xanimation::FindClimbLimbs(SD, Skel.getRoles()); if (!Limbs.valid() || Pkg.m_nBones != Skel.getBones().size()) return Out;
            static const std::uint32_t Traverse = xstrtool::CRC32("Traverse");
            for (int c = 0; c < int(Pkg.getClips().size()); ++c)
            {
                if (!xanimation::HasMarker(Pkg, c, { Traverse })) continue;
                const auto M = xanimation::PackageTraversal(SD, Limbs, Pkg, c);
                std::printf("[AnimTraverse] clip %d: %s, %.2f m high, hand %.2f m up and %.2f m ahead at %.2f-%.2f s, off %.2f land %.2f, %.1f m/s, feet clear %.2f m, edge %.2f m ahead, met at %.2f s\n", c, !M.valid() ? (M.m_Clear > 0 ? "a leg passes under the hand - not used, over" : "no hand plant found - not used") : M.m_bOnto ? "onto" : M.m_bFalls ? "over, a drop behind" : "over", M.m_Height, M.m_HandY, M.m_HandAhead, M.m_Hand0, M.m_Hand1, M.m_Off, M.m_Land, M.m_Speed, M.m_Clear, M.m_HandAhead - M.m_Inset, M.m_Meet);
                if (M.valid()) Out.push_back(M);
            }
            static const bool s_bOneSide = [] { const char* e = xlionrender::Env("XLION_ANIM_TRAVMIRROR"); return e && *e == '0'; }();      // (0: only as they were made, as before 2026-12-25)
            if (!s_bOneSide) for (std::size_t i = 0, n = Out.size(); i < n; ++i) if (xanimation::isMirrorable(SD, Pkg, Out[i].m_Clip)) Out.push_back(xanimation::Mirrored(Out[i]));
            std::fflush(stdout); return Out;
        }
        // The package's take-offs, falls and landings (measured once), and how high its hips stand
        struct air_set { std::vector<xanimation::air_clip> m_Clips; float m_Hips = 0, m_Up = 0; };
        std::unordered_map<const void*, air_set> m_Airs;
        const air_set& Airs(const xanim_package::anim_package& Pkg, const xskeleton::skeleton& Skel) noexcept
        {
            if (const auto It = m_Airs.find(&Pkg); It != m_Airs.end()) return It->second;
            auto& Out = m_Airs[&Pkg]; auto& SD = m_Skeletons[&Skel]; if (SD.m_Parent.size() != Skel.getBones().size()) SD = xanimation::MakeSkeleton(Skel);
            if (!SD.m_Warp.valid() || Pkg.m_nBones != Skel.getBones().size()) return Out;
            xanimation::details::rigid_worlds W; xanimation::details::Worlds(SD.view(), SD.m_Rest, W); Out.m_Hips = std::max(1e-3f, W.m_P[std::size_t(SD.m_Warp.m_Hips)].m_Y); float Sum = 0; int n = 0;
            for (int c = 0; c < int(Pkg.getClips().size()); ++c)
            {
                const auto M = xanimation::PackageAir(SD, Pkg, c, Out.m_Hips); if (!M.valid()) continue;
                Out.m_Clips.push_back(M); if (M.m_bRises) { Sum += xanimation::LeaveSpeed(M); ++n; }
                std::printf("[AnimAir] clip %d:%s%s%s%s", c, M.m_bRises ? " takes off" : "", M.m_bDrops ? " goes off an edge" : "", M.m_bFalls ? " falls" : "", M.m_bLands ? " lands" : "");
                if (M.leaves()) std::printf(", off the floor at %.2f s, %.2f m up at %.2f s, going %.1f %.1f m/s", M.m_Leave, M.m_Rise, M.m_Top, M.m_VelLeave.m_X, M.m_VelLeave.m_Z);
                if (M.m_bLands) std::printf(", touches at %.2f s going %.1f %.1f, gives %.0f %%, up again at %.2f s, goes on at %.1f %.1f m/s", M.m_Touch, M.m_VelLand.m_X, M.m_VelLand.m_Z, 100 * M.m_Give, M.m_Up, M.m_VelOut.m_X, M.m_VelOut.m_Z);
                std::printf("\n");
            }
            if (n) Out.m_Up = Sum / float(n);
            std::fflush(stdout); return Out;
        }
        // Hands, feet, hips and head of a clip at t, model space with the root motion in it: what combat and pairs are measured from
        struct body_limbs { int m_Hips = -1, m_Head = -1; std::array<int, 4> m_L{ -1, -1, -1, -1 }; bool m_bOk = false; };
        static body_limbs LimbsOf(const xskeleton::skeleton& Skel) noexcept
        {
            const auto Ro = Skel.getRoles(); body_limbs R; int nH = 0, nF = 0;
            for (int b = 0; b < int(Ro.size()); ++b)
            {
                const auto Is = [&](xanimation::bone_slot s) { return Ro[std::size_t(b)] == std::uint8_t(s); };
                if (Is(xanimation::bone_slot::HAND)) { if (nH < 2) R.m_L[std::size_t(nH++)] = b; } else if (Is(xanimation::bone_slot::FOOT)) { if (nF < 2) R.m_L[std::size_t(2 + nF++)] = b; }
                else if (Is(xanimation::bone_slot::HIPS) && R.m_Hips < 0) R.m_Hips = b; else if (Is(xanimation::bone_slot::HEAD) && R.m_Head < 0) R.m_Head = b;
            }
            R.m_bOk = nH == 2 && nF == 2 && R.m_Hips >= 0 && R.m_Head >= 0; return R;
        }
        static xanimation::combat_sample BodyAt(const xanimation::skeleton_data& SD, const xanim_package::anim_package& Pkg, const body_limbs& L, int c, float t) noexcept
        {
            thread_local xanimation::pose P, Scr; thread_local xanimation::details::rigid_worlds W;
            xanimation::combat_sample Sm; Sm.m_Root = xanimation::RootMotionAt(Pkg, c, t); if (!xanimation::SampleClip(SD, Pkg, c, t, false, P, Scr)) return Sm;
            xanimation::details::Worlds(SD.view(), P, W); const float a = xanimation::RootTurnAt(Pkg, c, t);
            const auto At = [&](int b) { return Sm.m_Root + xanimation::SpinY(W.m_P[std::size_t(b)], a); };
            Sm.m_Hips = At(L.m_Hips); Sm.m_Head = At(L.m_Head); for (int k = 0; k < 4; ++k) Sm.m_Limbs[std::size_t(k)] = At(L.m_L[std::size_t(k)]);
            return Sm;
        }
        // A scene for two by its name: the package's clips Name_A and Name_B, measured the first time it is asked (invalid: refused, said once)
        std::map<std::pair<const void*, std::uint32_t>, xanimation::pair_clip> m_PairClips;
        const xanimation::pair_clip& PairOf(const xanim_package::anim_package& Pkg, const xskeleton::skeleton& Skel, const std::string& Name) noexcept
        {
            const auto Key = std::pair<const void*, std::uint32_t>{ &Pkg, xstrtool::CRC32(Name) }; if (const auto It = m_PairClips.find(Key); It != m_PairClips.end()) return It->second;
            auto& Out = m_PairClips[Key]; const int a = Pkg.findClipIndex(xstrtool::CRC32(Name + "_A")), b = Pkg.findClipIndex(xstrtool::CRC32(Name + "_B"));
            if (a < 0 || b < 0) { std::printf("[AnimPair] %s: the package has no clips %s_A and %s_B\n", Name.c_str(), Name.c_str(), Name.c_str()); std::fflush(stdout); return Out; }
            auto& SD = m_Skeletons[&Skel]; if (SD.m_Parent.size() != Skel.getBones().size()) SD = xanimation::MakeSkeleton(Skel);
            const auto Li = LimbsOf(Skel); if (!Li.m_bOk || Pkg.m_nBones != Skel.getBones().size()) return Out;
            Out = xanimation::MeasurePair(a, b, std::min(ClipLen(Pkg, a), ClipLen(Pkg, b)), [&](float t) { return BodyAt(SD, Pkg, Li, a, t); }, [&](float t) { return BodyAt(SD, Pkg, Li, b, t); });
            if (!Out.valid()) std::printf("[AnimPair] %s: only %.2f s in which a hand keeps to the other body - where the two stand cannot be told, not used\n", Name.c_str(), Out.m_Worth);
            else
            {
                std::printf("[AnimPair] %s (clips %d and %d, %.2f s): the second stands at %.2f %.2f %.2f, turned %.0f deg (%.2f s of evidence); they touch from %.2f s", Name.c_str(), a, b, Out.m_Length, Out.m_At.m_X, Out.m_At.m_Y, Out.m_At.m_Z, Out.m_Yaw * 57.29578f, Out.m_Worth, Out.m_Meet);
                for (const auto& H : Out.m_Holds) std::printf(", hands %d-%d %.2f-%.2f", H.m_LimbA, H.m_LimbB, H.m_T0, H.m_T1); std::printf("; climbs from %.2f / %.2f s\n", std::min(99.0f, Out.m_Rise[0]), std::min(99.0f, Out.m_Rise[1]));
            }
            std::fflush(stdout); return Out;
        }
        // A package's strikes and reactions (its "Strike" and "React" markers), measured once
        struct combat_clips { std::vector<xanimation::strike_clip> m_Strikes; std::vector<xanimation::react_clip> m_Reacts; };
        std::unordered_map<const void*, combat_clips> m_Combat;
        const combat_clips& Combat(const xanim_package::anim_package& Pkg, const xskeleton::skeleton& Skel) noexcept
        {
            if (const auto It = m_Combat.find(&Pkg); It != m_Combat.end()) return It->second;
            auto& Out = m_Combat[&Pkg];
            auto& SD = m_Skeletons[&Skel]; if (SD.m_Parent.size() != Skel.getBones().size()) SD = xanimation::MakeSkeleton(Skel);
            const auto Limbs = LimbsOf(Skel); if (!Limbs.m_bOk || Pkg.m_nBones != Skel.getBones().size()) return Out;
            static const std::uint32_t Strike = xstrtool::CRC32("Strike"), React = xstrtool::CRC32("React"); static constexpr const char* Names[] = { "first hand", "second hand", "first foot", "second foot" };
            for (int c = 0; c < int(Pkg.getClips().size()); ++c)
            {
                bool bS = false, bR = false; for (const auto& E : Pkg.getClipEvents(c)) if (E.m_Kind == xanim_package::event_kind::MARKER) { bS |= E.m_NameHash == Strike; bR |= E.m_NameHash == React; }
                if (!bS && !bR) continue;
                const auto Sample = [&](float t) { return BodyAt(SD, Pkg, Limbs, c, t); };
                if (const char* e = xlionrender::Env("XLION_ANIM_COMBAT_DUMP"); e && *e)       // (what it measures from, for tuning outside the engine)
                    if (std::FILE* pF = nullptr; fopen_s(&pF, e, "a") == 0 && pF)
                    {
                        for (float t = 0; t < ClipLen(Pkg, c); t += 1.0f / 60)
                        {
                            const auto Q = Sample(t); std::fprintf(pF, "%d %d %.4f", c, int(bS), t);
                            for (const auto* p : { &Q.m_Root, &Q.m_Hips, &Q.m_Head, &Q.m_Limbs[0], &Q.m_Limbs[1], &Q.m_Limbs[2], &Q.m_Limbs[3] }) std::fprintf(pF, " %.4f %.4f %.4f", p->m_X, p->m_Y, p->m_Z);
                            std::fprintf(pF, "\n");
                        }
                        std::fclose(pF);
                    }
                if (bS)
                {
                    const auto M = xanimation::MeasureStrike(c, ClipLen(Pkg, c), Sample);
                    if (M.valid()) { Out.m_Strikes.push_back(M); std::printf("[AnimCombat] clip %d: a strike, the %s, off %.2f hits %.2f of %.2f s, at %.2f %.2f %.2f, %.1f m/s (%.1f %.1f %.1f)\n", c, Names[M.m_Limb], M.m_Go, M.m_Hit, M.m_Length, M.m_At.m_X, M.m_At.m_Y, M.m_At.m_Z, M.m_Vel.Length(), M.m_Vel.m_X, M.m_Vel.m_Y, M.m_Vel.m_Z); }
                    else std::printf("[AnimCombat] clip %d: marked Strike, no blow found - not used\n", c);
                }
                if (bR)
                {
                    const auto M = xanimation::MeasureReact(c, ClipLen(Pkg, c), Sample);
                    if (M.valid()) { Out.m_Reacts.push_back(M); std::printf("[AnimCombat] clip %d: a reaction, thrown %.0f deg at %.1f m/s from %.2f of %.2f s, ends %s\n", c, std::atan2(M.m_Dir.m_X, M.m_Dir.m_Z) * 57.29578f, M.m_Power, M.m_Start, M.m_Length, M.m_bDown ? "on the ground" : "on its feet"); }
                    else std::printf("[AnimCombat] clip %d: marked React, the head hardly moves - not used\n", c);
                }
            }
            std::fflush(stdout); return Out;
        }
        // COMBAT, once a frame on a FollowParent character with Combat on. The drawn body goes exactly along its (bent) clip; the capsule is DRIVEN
        // after it, not guided as over a fence: it still meets walls and other characters, and where it is held the body waits with it
        struct fighter { double m_Seen = 0; xmath::fvec3 m_At{ 0, 0, 0 }; bool m_bDown = false; };
        struct blow { xmath::fvec3 m_Push{ 0, 0, 0 }; std::uint64_t m_From = 0; };
        std::unordered_map<std::uint64_t, fighter> m_Fighters; std::unordered_map<std::uint64_t, blow> m_Blows;
        struct body_hit { xmath::fvec3 m_Point{ 0, 0, 0 }, m_Impulse{ 0, 0, 0 }; };
        std::unordered_map<std::uint64_t, body_hit> m_BodyHits;     // the same blow for its body (Ragdoll/Yield): read by the Ragdoll system this same frame
        // The drawn body goes off its capsule (the root offset), and the capsule alone knew the walls: a run into one left the body up to RootLagCap inside
        // it, and standing there it stayed (the gap closes only as fast as either moves; Tomas's picture 2026-12-22). So the body goes from its capsule
        // to its place as a capsule would: it stops at what it meets and slides along it
        // ponytail: 28 cm (the character's own capsule less 2 cm of touch); the collider's radius when characters come in other builds
        // (pTr: an animal, whose trunk, neck and head must stay outside too: at a trot its head went 14 cm into a post before the capsule was pushed back)
        // Where the solid parts of an animal are as last drawn, from its capsule: Q turns its body, Off is how far the drawn one is off its capsule
        // The toes of a mesh's shoes (or its hooves, its paws), found once: the points of its soles (xanimation_sole.h) that hang mostly on the joint a leg stands on, or on one after it
        std::unordered_map<const void*, anim_poser::toe_pads> m_Toes;
        const anim_poser::toe_pads& ToesOf(const xskeleton::skeleton& Skel, const xgeom_skin::xgpu::geom& Geom)
        {
            auto [It, bNew] = m_Toes.try_emplace(&Geom); auto& Out = It->second; if (!bNew) return Out;
            const auto& S = m_Poser.SkeletonOf(Skel); const auto Bones = Skel.getBones(); const int nB = int(Bones.size()); Out.m_Legs.resize(S.m_Warp.m_Legs.size());
            for (const auto& Foot : scene_renderer::MakeSoles(Skel, Geom)) for (const auto& P : Foot) for (std::size_t l = 0; l < Out.m_Legs.size(); ++l)
            {
                const int Ball = S.m_Warp.m_Legs[l].m_Ball; if (Ball < 0) continue; float W = 0;
                for (std::size_t j = 0; j < 4; ++j) if (P.m_W[j] > 0) { int b = P.m_Bone[j]; while (b > Ball && b < nB) b = Bones[std::size_t(b)].m_iParent; if (b == Ball) W += P.m_W[j]; }
                if (W < 0.5f) continue; auto& Pd = Out.m_Legs[l]; Pd.m_Rest = Pd.m_At.empty() ? P.m_Rest : std::min(Pd.m_Rest, P.m_Rest); Pd.m_At.push_back(Bones[std::size_t(Ball)].m_InvBindPose.TransformPosition(P.m_At));
            }
            std::string T; for (const auto& L : Out.m_Legs) T += std::format(" {} ({:.1f} mm)", L.m_At.size(), 1000 * L.m_Rest); std::printf("[AnimToes] points of the soles on what each leg stands on:%s\n", T.c_str()); std::fflush(stdout); return Out;
        }
        static int SolidParts(const anim_poser::anim_track& Tr, const xmath::fquat& Q, const xmath::fvec3& Off, float Sc, std::span<xlioncore::locomotion::solid_part> Out) noexcept
        {
            const int n = std::min(Tr.m_nSolid, int(Out.size()));
            for (int i = 0; i < n; ++i) { const auto& B = Tr.m_Solid[std::size_t(i)]; Out[std::size_t(i)] = { Off + Q * (B.m_A * Sc), Off + Q * (B.m_B * Sc), B.m_Radius * Sc * (i >= int(xanimation::long_part::NECK) ? Tr.m_SolidHead : 1.0f) }; }
            return n;
        }
        // Does anything stand where its neck and head would be, turned by Yaw round a point Pivot ahead of its hips? Less: how much thinner than they are, m
        bool HeadMeets(const anim_poser::anim_track& Tr, const xmath::fvec3& Capsule, const xmath::fquat& Q, const xmath::fvec3& Off, float Sc, float Yaw, float Pivot, float Less, std::uint64_t Self, std::uint64_t Own) noexcept
        {
            const float Fit = Tr.m_Size > 0 ? std::min(1.0f, Tr.m_Size) : 1.0f; Less *= Fit; const xmath::fquat T(0, std::sin(0.5f * Yaw), 0, std::cos(0.5f * Yaw)); const auto P = Off + Q * xmath::fvec3(0, 0, Pivot); xlioncore::locomotion::solid_part Long[4]; const int n = SolidParts(Tr, Q, Off, Sc, Long);
            for (int i = int(xanimation::long_part::NECK); i < n; ++i) if (const auto& L = Long[i]; L.m_Radius > Less + 0.01f * Fit)
            {
                std::uint64_t In[8]; const int k = std::min(8, xlioncore::physics::OverlapShape(getGameMgr(), Capsule, xlioncore::physics::query_shape::Capsule(P + T * (L.m_A - P), P + T * (L.m_B - P), L.m_Radius - Less), In, 8, true));
                for (int j = 0; j < k; ++j) if (In[j] != Self && In[j] != Own) return true;
            }
            return false;
        }
        // ROOM TO TURN. Asked to go back the way it came an animal can go round either way, and beside a wall one of them is through the wall: its head was 45 cm in it for half a second. When there is no room the way it would
        // turn and there is the other way, it goes the other way, until it is round. Under 120 degrees it does not: the other way would be far
        void RoomToTurn(animation& A, anim_poser::anim_track& Tr, const xmath::fvec3& Capsule, const xmath::fquat& Q, const xmath::fvec3& Off, float Sc, const xmath::fvec3& Want, float Long, std::uint64_t Self, std::uint64_t Own) noexcept
        {
            const auto F = Q.ConjugateCopy() * Want; const float Err = std::atan2(F.m_X, F.m_Z), To = std::atan2(Want.m_X, Want.m_Z);
            if (Want.LengthSq() < 0.01f || std::fabs(Err) < 0.6f || Tr.m_nSolid < int(xanimation::long_part::COUNT)) { Tr.m_WayRound = 0; Tr.m_WayAsk = 1e9f; return; }
            if (std::fabs(Tr.m_WayAsk) < 10 && std::fabs(std::remainder(To - Tr.m_WayAsk, 6.2831853f)) < 0.35f) return;      // (chosen for this ask)
            Tr.m_WayAsk = To; Tr.m_WayRound = 0; if (std::fabs(Err) < 2.0944f) return;
            const auto Free = [&](float s) { const float All = s * Err > 0 ? std::fabs(Err) : 6.2831853f - std::fabs(Err); for (float a = 0.35f; a < All; a += 0.35f) if (HeadMeets(Tr, Capsule, Q, Off, Sc, s * a, 0.5f * Long, 0.03f, Self, Own)) return false; return true; };
            if (const bool L = Free(1), Rt = Free(-1); L != Rt) Tr.m_WayRound = L ? 1.0f : -1.0f;      // (whichever way it would have turned: right about is as far either way, and which one is a hair's breadth)
        }
        // BRAKE BEFORE A WALL (R228: the capsule stays game-fast, the drawn body takes up the gap). The capsule stops at a wall at once, and the body stopped with it: a runner went from 3.6 to 1.0 m/s in one picture, 16 g, a
        // trotting horse from 1.3 to nothing. Toward a wall the body goes no faster than it can still stop at 7 m/s2, along it as it likes; what it stays behind it catches up as after a turn
        bool BrakeAtWalls(animation& A, const xmath::fvec3& Capsule, const xmath::fvec3& Was, const xecs::component::entity Self, float Sc, float Dt, const anim_poser::anim_track* pTr, const xmath::fquat& Q, const xmath::fvec3& Off) noexcept
        {
            auto Step = Capsule + A.m_RootOff - Was; Step.m_Y = 0; const float V = Step.Length() / Dt; if (V < 0.3f * Sc || (V > 12 * Sc && Step.LengthSq() > Sc * Sc)) return false;      // (put elsewhere: over a metre at once. By its speed alone the brake let go of who had fallen behind: a galloping horse, held 42 cm back, asked for 12 m/s to catch up and went 21 cm in one picture)
            xlioncore::locomotion::solid_part Long[4]; const int nLong = pTr ? SolidParts(*pTr, Q, Off, Sc, Long) : 0;
            const float Tall = pTr && pTr->m_Size > 0 ? std::min(Sc, pTr->m_Size) : Sc, Dec = 7.0f * Sc, h = 0.5f * Dec * Dt; const auto Shape = xlioncore::physics::query_shape::Capsule(xmath::fvec3(0, 0.75f * Tall, 0), xmath::fvec3(0, 1.4f * Tall, 0), 0.28f * Tall);     // (KeepOffWalls' own)
            const auto From = xmath::fvec3(Was.m_X, Capsule.m_Y, Was.m_Z); auto Go = Step * (V / (2 * Dec * Dt) + 1); xmath::fvec3 At(0, 0, 0); const auto Asked = Step;
            for (int k = 0; k < 3 && Go.LengthSq() > 1e-6f; ++k)
            {
                auto H = xlioncore::physics::CastShapeClosest(getGameMgr(), From + At, Shape, Go, Self.m_Value, true);
                for (int i = 0; i < nLong; ++i) if (const auto& P = Long[i]; P.m_Radius > 0.03f)
                    if (const auto Hp = xlioncore::physics::CastShapeClosest(getGameMgr(), From + At, xlioncore::physics::query_shape::Capsule(P.m_A, P.m_B, std::max(0.5f * P.m_Radius, P.m_Radius - 0.02f)), Go, Self.m_Value, true); Hp.m_bHit && (!H.m_bHit || Hp.m_Fraction < H.m_Fraction)) H = Hp;
                if (!H.m_bHit) break;
                const float Fr = std::max(0.0f, H.m_Fraction); At = At + Go * Fr; Go = Go * (1 - Fr);
                auto N = H.m_Normal; N.m_Y = 0; const float L = N.Length(); if (L < 0.7f) break; N = N * (1 / L);      // (a slope is walked up)
                const float Room = std::max(0.0f, -At.Dot(N)), May = (std::sqrt(h * h + 2 * Dec * Room) - h) * Dt;
                if (const float In = -Step.Dot(N); In > May) Step = Step + N * (In - May);
                if (const float In = Go.Dot(N); In < 0) Go = Go - N * In; else break;
            }
            A.m_RootOff = A.m_RootOff + (Step - Asked); return (Step - Asked).LengthSq() > 1e-8f;      // (did it hold it back)
        }
        void KeepOffWalls(animation& A, const xmath::fvec3& Capsule, const xecs::component::entity Self, float Sc, float Dt, anim_poser::anim_track* pTr = nullptr, const xmath::fquat& Q = xmath::fquat::fromIdentity(), const xmath::fvec3& Off = xmath::fvec3(0, 0, 0)) noexcept
        {
            xlioncore::locomotion::solid_part Long[4]; const int nLong = pTr ? SolidParts(*pTr, Q, Off, Sc, Long) : 0; const float OutWas = pTr ? std::exchange(pTr->m_OutV, 0.0f) : 0.0f;
            auto Go = A.m_RootOff; Go.m_Y = 0; if (Go.LengthSq() < 1e-6f) return;
            const float Tall = pTr && pTr->m_Size > 0 ? std::min(Sc, pTr->m_Size) : Sc;      // (a small animal's own upright part, not a person's: it goes under what a person walks into)
            const auto Shape = xlioncore::physics::query_shape::Capsule(xmath::fvec3(0, 0.75f * Tall, 0), xmath::fvec3(0, 1.4f * Tall, 0), 0.28f * Tall);     // (from 0.47 m up: what is lower he steps on)
            xmath::fvec3 At(0, 0, 0), Skin(0, 0, 0);      // (Skin: 4 mm off the walls met so far, for the next look only. Begun touching, it met the same wall again at no distance, and the way along it was lost: a horse beside a block stood still for two pictures)
            const auto Meets = [&](const xmath::fvec3& From, const xmath::fvec3& Go) noexcept
            {
                auto H = xlioncore::physics::CastShapeClosest(getGameMgr(), From, Shape, Go, Self.m_Value, true);
                for (int i = 0; i < nLong; ++i) if (const auto& P = Long[i]; P.m_Radius > 0.03f)
                    if (const auto Hp = xlioncore::physics::CastShapeClosest(getGameMgr(), From, xlioncore::physics::query_shape::Capsule(P.m_A, P.m_B, std::max(0.5f * P.m_Radius, P.m_Radius - 0.02f)), Go, Self.m_Value, true); Hp.m_bHit && (!H.m_bHit || Hp.m_Fraction < H.m_Fraction)) H = Hp;
                return H;
            };
            for (int k = 0; k < 3 && Go.LengthSq() > 1e-8f; ++k)
            {
                const auto H = Meets(Capsule + At + Skin, Go);
                if (!H.m_bHit) { At = At + Go; break; }
                // (at the capsule's own place the body is in something, which has no side then. Where it stands it may be free, and stays: a horse 5 cm behind its capsule was put against the wall in two pictures, 12 g)
                if (k == 0 && H.m_Fraction <= 0 && H.m_Normal.LengthSq() < 1e-6f && xlionrender::WallStands()) if (const auto Hs = Meets(Capsule + Go, Go * -0.02f); !Hs.m_bHit || Hs.m_Fraction > 0 || Hs.m_Normal.LengthSq() > 0.5f) { At = Go; break; }
                At = At + Go * std::max(0.0f, H.m_Fraction); Go = Go * (1 - std::max(0.0f, H.m_Fraction));
                auto N = H.m_Normal; N.m_Y = 0; const float L = N.Length(); if (L < 1e-3f) break; N = N * (1 / L); if (xlionrender::WallBrake()) Skin = Skin + N * 0.004f;
                if (const float In = Go.Dot(N); In < 0) Go = Go - N * In; else break;
            }
            // (what it must come back: at once while it walks in, since that is no more than its own step; a wall it finds itself in, at 2 m/s)
            auto Back = At - A.m_RootOff; Back.m_Y = 0; const float L = Back.Length(); float Most = std::max(2.0f, A.m_ClipVel.Length()) * Sc * Dt;
            // (a long body's parts get into something by a turn of the neck too, while it stands: more than its own step begins and ends softly, at 1 g. A horse that drew its head back from a post was moved 6 cm in two pictures on standing feet, 12 g)
            if (pTr && Dt > 0 && xlionrender::SoftOut()) { const float a = 10.0f * Sc; Most = std::min(Most, std::max(A.m_ClipVel.Length() * Sc, std::min(OutWas + a * Dt, std::sqrt(2 * a * L))) * Dt); pTr->m_OutV = std::min(L, Most) / Dt; }
            if (L > Most) Back = Back * (Most / L);
            A.m_RootOff = A.m_RootOff + Back;
        }
        // How far a strike has run on after its hit, for having gone after its target (the speed is kept with its poses: the component has no room, a page is the most it may have)
        xmath::fvec3 RunsOn(const xecs::component::entity& Ent, const animation& A, float t) noexcept
        {
            if (A.m_Fight != animation::fight::STRIKE || A.m_Time < A.m_FightPath.m_C.m_Hit || !xlionrender::FollowOn()) return xmath::fvec3(0, 0, 0);
            const auto It = m_Poser.m_Tracks.find(Ent.m_Value); return It == m_Poser.m_Tracks.end() ? xmath::fvec3(0, 0, 0) : A.m_FightPath.RunOut(t, It->second.m_StrikeAsked, It->second.m_StrikeGo);
        }
        void Fight(const xecs::component::entity& Ent, animation& A, const xmath::fvec3& V, const xmath::fvec3& Capsule, const xmath::fquat& Rp, xlioncore::locomotion* pLoco, const xanim_package::anim_package* pPkg, const skinned_mesh* pSkin, xlioncore::transform* pT, float Dt, double Now) noexcept
        {
            using fight = animation::fight;
            if (A.m_Fight != fight::NONE && (A.m_bDown || !pLoco || !pPkg || !A.m_bOneShot || A.m_ReturnClip < 0 || A.m_Clip != A.m_FightPath.m_C.m_Clip)) { A.m_Fight = fight::NONE; A.m_FightVel = xmath::fvec3(0, 0, 0); }
            if (!A.m_bCombat || !pLoco || !pPkg || !pT || !pSkin || pSkin->m_Geom.empty() || Dt <= 0) { A.m_bStrikeAsk = false; return; }
            auto* pGeom = static_cast<xgeom_skin::xgpu::geom*>(xlioncore::resources::GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<xskeleton::skeleton*>(xlioncore::resources::GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            if (!pSkel) return;
            const auto& Cl = Combat(*pPkg, *pSkel); const float Sc = pT->m_Scale.m_X; const auto Body = Capsule + RootOffsetOf(A);
            const auto YawOf = [&] { const auto F = Rp * (pT->m_Rotation * xmath::fvec3(0, 0, 1)); return std::atan2(F.m_X, F.m_Z); };
            const auto Spin = [](const xmath::fvec3& P, float a) { const float Cs = std::cos(a), Sn = std::sin(a); return xmath::fvec3(P.m_X * Cs + P.m_Z * Sn, P.m_Y, -P.m_X * Sn + P.m_Z * Cs); };
            const auto Start = [&](fight What, int c, float T0, float Pose)
            {
                A.m_bMirror = false; A.m_bTip = false; A.m_bTipStart = false; A.m_bTipTravel = false; A.m_TipScale = 1; A.m_TipRate = 1; A.m_ClipName.clear(); A.m_RequestHash = 0;
                if (!A.m_bOneShot || A.m_ReturnClip < 0) { A.m_ReturnClip = A.m_Clip; A.m_ReturnTime = A.m_Time; LeaveSpace(A); }
                A.m_bOneShot = true; A.m_bPlaying = true; A.m_SpaceB = -1; A.m_AirHold = 0;
                A.m_Fight = What; A.m_FightFrom = Body; A.m_FightYaw = YawOf() - xanimation::RootTurnAt(*pPkg, c, T0); A.m_bStruck = false;      // (the clip's own frame: a clip turns its root too)
                Switch(Ent, A, animation::switch_reason::REQUEST, c, T0, Pose);
            };
            // struck: whatever it was doing
            if (const auto It = m_Blows.find(Ent.m_Value); It != m_Blows.end())
            {
                const auto B = It->second; m_Blows.erase(It);
                const auto Push = Spin(B.m_Push, -YawOf()); const float Power = std::hypot(Push.m_X, Push.m_Z);
                // (off balance: what is left of the last blows, lost at the 2.5 m/s2 he brakes with, counts with this one. A punch he takes, the kick right after it puts him down)
                const float Was = A.m_Stagger.Length(), Left = std::max(0.0f, Was - 2.5f * Sc * float(Now - A.m_StaggerAt)); A.m_Stagger = (Was > 1e-4f ? A.m_Stagger * (Left / Was) : A.m_Stagger) + B.m_Push; A.m_StaggerAt = Now;
                const bool bFalls = A.m_bCanFall && !A.m_bDown && !A.m_bKnockDown && !A.m_bTrav && !A.m_bPair && Fells(A, Spin(A.m_Stagger, -YawOf()), Sc, 1.3f);
                if (bFalls)
                {
                    A.m_bDown = true; const float L = std::max(1e-3f, A.m_Stagger.Length()); A.m_FallV = A.m_Stagger * (std::min(L, 3.0f * Sc) / L); A.m_Stagger = xmath::fvec3(0, 0, 0); A.m_bShoveStep = false; A.m_ShoveT = 0;
                    A.m_bStrikeAsk = false;      // (what he was in the middle of holds this one frame more, below: ended here his pose rose 4 cm in 3 ms, and the body took it for 13 m/s)
                    std::printf("[AnimCombat] entity 0x%llX struck: pushed %.0f deg at %.1f m/s, %.1f with what was left: down\n", (unsigned long long)Ent.m_Value, std::atan2(Push.m_X, Push.m_Z) * 57.29578f, Power, L); std::fflush(stdout);
                }
                int k = bFalls || A.m_bDown ? -1 : xanimation::ChooseReact(Cl.m_Reacts, Push, Power, A.m_bKnockDown); if (k < 0 && !A.m_bDown) k = xanimation::ChooseReact(Cl.m_Reacts, Push, Power, !A.m_bKnockDown);
                if (k >= 0 && A.m_Fight != fight::DOWN)
                {
                    const auto& C = Cl.m_Reacts[std::size_t(k)]; const float T0 = std::max(0.0f, C.m_Start - 0.03f);
                    const float Off = std::remainder(std::atan2(Push.m_X, Push.m_Z) - std::atan2(C.m_Dir.m_X, C.m_Dir.m_Z), 6.2831853f);
                    const auto Speed = A.m_Fight != fight::NONE ? A.m_FightVel : V;
                    Start(fight::REACT, C.m_Clip, T0, SwitchError(A, pPkg, pSkin, C.m_Clip, T0, false));
                    A.m_FightPath.BeginReact(C, T0, std::clamp(Off, -0.5f, 0.5f), xmath::fvec3(Speed.m_X, 0, Speed.m_Z)); A.m_FightWith = B.m_From; A.m_bStrikeAsk = false; A.m_bStruck = C.m_bDown;
                    // (on its feet, it ends facing who struck it: hit from the side it stepped back across the other's way, and the two went round each other)
                    if (const auto By = m_Fighters.find(B.m_From); !C.m_bDown && By != m_Fighters.end()) A.m_FightPath.EndFacing(A.m_FightYaw, std::atan2(By->second.m_At.m_X - Body.m_X, By->second.m_At.m_Z - Body.m_Z));
                    std::printf("[AnimCombat] entity 0x%llX struck: pushed %.0f deg at %.1f m/s, clip %d (thrown %.0f deg at %.1f), turned %.0f deg\n", (unsigned long long)Ent.m_Value, std::atan2(Push.m_X, Push.m_Z) * 57.29578f, Power, C.m_Clip, std::atan2(C.m_Dir.m_X, C.m_Dir.m_Z) * 57.29578f, C.m_Power, std::clamp(Off, -0.5f, 0.5f) * 57.29578f); std::fflush(stdout);
                }
            }
            else if (A.m_bStrikeAsk && A.m_Clip >= 0 && !Cl.m_Strikes.empty() && !A.m_bTrav && A.m_Fight != fight::DOWN)
            {
                A.m_bStrikeAsk = false;
                const float Yaw = YawOf(); std::uint64_t Who = 0; if (A.m_Fight != fight::STRIKE) A.m_FightAim = Yaw; if (A.m_Ask.Length() > 0.3f) A.m_FightAim = std::atan2(A.m_Ask.m_X, A.m_Ask.m_Z);
                xmath::fvec3 To = Spin(xmath::fvec3(0, 0, 1), A.m_FightAim) * Sc; float Near = 3.0f * Sc;
                for (const auto& [Id, F] : m_Fighters)
                {
                    if (Id == Ent.m_Value || F.m_bDown || Now - F.m_Seen > 0.25) continue;
                    auto D = F.m_At - Body; const float Up = std::fabs(D.m_Y); D.m_Y = 0; const float L = D.Length(); if (Up > Sc || L < 1e-3f) continue;
                    const float Side = std::fabs(std::remainder(std::atan2(D.m_X, D.m_Z) - Yaw, 6.2831853f)), Q = L * (1 + Side / 3.14159f); if (Side > 1.9f || Q >= Near) continue;
                    Near = Q; Who = Id; To = D * (std::max(0.2f * Sc, L - 0.18f * Sc) / L);       // (its front, not its middle)
                }
                auto In = Spin(To, -Yaw) * (1.0f / Sc); In.m_Y = 1.35f;
                // (where each would begin: the frame before its limb sets off whose pose is nearest)
                thread_local std::vector<float> Poses, Starts; Poses.assign(Cl.m_Strikes.size(), 1e9f); Starts.assign(Cl.m_Strikes.size(), 0.0f);
                for (std::size_t i = 0; i < Cl.m_Strikes.size(); ++i) for (float t = 0; t <= std::max(0.0f, Cl.m_Strikes[i].m_Go - 0.12f); t += 1.0f / 30)
                    if (const float Pe = std::max(0.0f, SwitchError(A, pPkg, pSkin, Cl.m_Strikes[i].m_Clip, t, false)); Pe < Poses[i]) { Poses[i] = Pe; Starts[i] = t; }
                if (static const bool bSayP = xlionrender::Env("XLION_ANIM_FIGHT_DEBUG") != nullptr; bSayP) for (std::size_t i = 0; i < Poses.size(); ++i) std::printf("[AnimFight] from clip %d at %.2f: strike %d at %.2f is %.1f cm off, back at %.2f s\n", A.m_Clip, A.m_Time, Cl.m_Strikes[i].m_Clip, Starts[i], Poses[i] * 100, Cl.m_Strikes[i].m_Back);
                int k = Who ? xanimation::ChooseStrike(Cl.m_Strikes, In, A.m_LastStrike, {}, Poses) : -1; const bool bReach = k >= 0;
                if (k < 0)      // (nobody in reach: the one that starts nearest his pose - and is about as long as the way there)
                {
                    float Best = 1e30f;
                    for (std::size_t i = 0; i < Cl.m_Strikes.size(); ++i) if (const auto& C = Cl.m_Strikes[i]; C.valid())
                        if (const float E = Poses[i] + (Who ? std::fabs(std::hypot(In.m_X, In.m_Z) - std::hypot(C.m_At.m_X, C.m_At.m_Z)) : 0.0f) + (C.m_Clip == A.m_LastStrike ? 0.25f : 0.0f); E < Best) { Best = E; k = int(i); }
                }
                auto C = Cl.m_Strikes[std::size_t(k)]; const auto AtWas = C.m_At; C.m_At = C.m_At * Sc;
                if (!bReach) To = To * (std::hypot(C.m_At.m_X, C.m_At.m_Z) / std::max(1e-3f, To.Length()));      // (nobody in reach: it strikes the air, its own way)
                const float T0 = Starts[std::size_t(k)], Pose = Poses[std::size_t(k)];
                C.m_At = C.m_At - xmath::fvec3(1, 0, 1) * ((xanimation::RootMotionAt(*pPkg, C.m_Clip, T0) - xanimation::RootMotionAt(*pPkg, C.m_Clip, 0.0f)) * Sc);      // (from where it starts)
                const auto Speed = A.m_Fight != fight::NONE ? A.m_FightVel : V;
                Start(fight::STRIKE, C.m_Clip, T0, std::min(Pose, 0.18f));      // (a blow lands after 0.2-0.4 s: the long blend of a far pose was still under way, the fist 20 cm short)
                A.m_FightGoal = xmath::fvec3(0, 0, 0);
                A.m_FightPath.Begin(C, T0, To, A.m_FightYaw); A.m_FightPath.EndFacing(A.m_FightYaw, std::atan2(To.m_X, To.m_Z));
                const auto V0 = Spin((xanimation::RootMotionAt(*pPkg, C.m_Clip, T0 + 1.0f / 30) - xanimation::RootMotionAt(*pPkg, C.m_Clip, T0)) * (30.0f * Sc), A.m_FightYaw + A.m_FightPath.m_Turn);
                A.m_FightPath.m_V = xmath::fvec3(Speed.m_X - V0.m_X, 0, Speed.m_Z - V0.m_Z); A.m_FightWith = Who; A.m_LastStrike = C.m_Clip; m_Poser.m_Tracks[Ent.m_Value].m_StrikeGo = xmath::fvec3(0, 0, 0);
                std::printf("[AnimCombat] entity 0x%llX strikes %s0x%llX %.2f m away: clip %d (reach %.2f m) from %.2f s, bent %.2f m, turned %.0f deg, pose %.1f cm off\n", (unsigned long long)Ent.m_Value, bReach ? "" : "short of ", (unsigned long long)Who, Near, C.m_Clip, std::hypot(AtWas.m_X, AtWas.m_Z), T0, A.m_FightPath.m_Extra, A.m_FightPath.m_Turn * 57.29578f, Pose * 100); std::fflush(stdout);
            }
            if (A.m_Fight != fight::NONE)
            {
                const int c = A.m_Clip; auto Root = [&](float t) { return xanimation::RootMotionAt(*pPkg, c, t) * Sc; };
                if (const auto It = m_Fighters.find(A.m_FightWith); A.m_Fight == fight::STRIKE && !A.m_bStruck && It != m_Fighters.end() && A.m_Time < A.m_FightPath.m_C.m_Hit)
                {
                    auto D = It->second.m_At - A.m_FightFrom; D.m_Y = 0;
                    if (const float L = D.Length(); L > 0.2f * Sc && Dt > 0) { const auto By = A.m_FightPath.Track(D * ((L - 0.18f * Sc) / L), A.m_FightYaw, 3.0f * Sc * Dt) * (1 / Dt); auto& Tr = m_Poser.m_Tracks[Ent.m_Value]; Tr.m_StrikeGo = Tr.m_StrikeGo + (By - Tr.m_StrikeGo) * (1 - std::exp(-Dt / 0.03f)); Tr.m_StrikeAsked = A.m_Time; }
                    if (const float L = D.Length(); L > 1e-3f) A.m_FightGoal = xmath::fvec3(It->second.m_At.m_X, A.m_FightFrom.m_Y + A.m_FightPath.m_C.m_At.m_Y, It->second.m_At.m_Z) - D * (0.18f * Sc / L);      // (the wrist: a fist's length and half a chest short of its middle)
                }
                const float t = A.m_Time, h = 1.0f / 120, b = std::max(A.m_FightPath.m_T0 + 2 * h, std::min(t + h, A.m_FightPath.m_C.m_Length - 1.0f / 30));
                A.m_FightVel = A.m_Fight == fight::DOWN ? xmath::fvec3(0, 0, 0) : (A.m_FightPath.At(b, A.m_FightYaw, Root) - A.m_FightPath.At(b - 2 * h, A.m_FightYaw, Root) + RunsOn(Ent, A, b) - RunsOn(Ent, A, b - 2 * h)) * (A.m_Speed / (2 * h)); A.m_FightVel.m_Y = 0;
                // (the capsule held back by the world: the body does not go on into it)
                auto Gap = A.m_FightFrom + A.m_FightPath.At(t, A.m_FightYaw, Root) + RunsOn(Ent, A, t) - Capsule; Gap.m_Y = 0;
                if (const float L = Gap.Length(), Mx = 0.45f * Sc; L > Mx) { const auto Back = Gap * ((L - Mx) / L); A.m_FightFrom = A.m_FightFrom - Back; Gap = Gap - Back; }
                pLoco->m_Drive = A.m_FightVel + Gap * 10.0f; pLoco->m_DriveT = 0.1f; pLoco->m_DrivePush = 4;       // (at the stick's 8 m/s^2 the capsule trailed a kick's lunge by 0.8 m and the blow fell short)
                const float Turn = std::remainder(A.m_FightYaw + A.m_FightPath.FacingAt(t, xanimation::RootTurnAt(*pPkg, c, t)) - YawOf(), 6.2831853f);      // (without the clip's own turn a haymaker's body was 110 deg off its path)
                if (static const bool bSay = xlionrender::Env("XLION_ANIM_FIGHT_DEBUG") != nullptr; bSay) std::printf("[AnimFight] 0x%llX clip %d t %.3f: clip's turn %.1f, path's %.1f, from %.1f, was %.1f, turned %.1f\n", (unsigned long long)Ent.m_Value, c, t, xanimation::RootTurnAt(*pPkg, c, t) * 57.29578f, A.m_FightPath.TurnAt(t) * 57.29578f, A.m_FightYaw * 57.29578f, YawOf() * 57.29578f, Turn * 57.29578f);
                pT->m_Rotation = (pT->m_Rotation * xmath::fquat(0.0f, std::sin(0.5f * Turn), 0.0f, std::cos(0.5f * Turn))).NormalizeSafeCopy();
                // the contact: is it really there?
                if (A.m_Fight == fight::STRIKE && !A.m_bStruck && t >= A.m_FightPath.m_C.m_Hit)
                {
                    A.m_bStruck = true; const auto& C = A.m_FightPath.m_C; const auto It = m_Fighters.find(A.m_FightWith);
                    const auto Limb = A.m_FightFrom + A.m_FightPath.At(C.m_Hit, A.m_FightYaw, Root) + Spin(C.m_At - (Root(C.m_Hit) - Root(A.m_FightPath.m_T0)), A.m_FightYaw + A.m_FightPath.m_Turn);
                    const float Off = It != m_Fighters.end() ? std::hypot(It->second.m_At.m_X - Limb.m_X, It->second.m_At.m_Z - Limb.m_Z) : 1e9f;
                    const bool bHit = Off < 0.35f * Sc; const auto Push = Spin(C.m_Vel, A.m_FightYaw + A.m_FightPath.m_Turn) * (0.25f * Sc);
                    if (bHit)
                    {
                        m_Blows[A.m_FightWith] = blow{ xmath::fvec3(Push.m_X, 0, Push.m_Z), Ent.m_Value };
                        // ponytail: 3.5 kg behind every limb (a punch's effective mass, 2-5 kg measured in boxers); per limb when a kick must weigh more
                        const auto Vl = Spin(C.m_Vel, A.m_FightYaw + A.m_FightPath.m_Turn) * Sc; const float L = std::max(1e-3f, std::hypot(Vl.m_X, Vl.m_Z));
                        m_BodyHits[A.m_FightWith] = body_hit{ xmath::fvec3(It->second.m_At.m_X - 0.1f * Sc * Vl.m_X / L, Limb.m_Y, It->second.m_At.m_Z - 0.1f * Sc * Vl.m_Z / L), Vl * (3.5f * Sc * Sc * Sc) };
                    }
                    std::printf("[AnimCombat] entity 0x%llX %s: the limb %.0f cm from its middle, %.2f m up\n", (unsigned long long)Ent.m_Value, bHit ? "hits" : "misses", std::min(Off, 99.0f) * 100, C.m_At.m_Y); std::fflush(stdout);
                }
            }
            m_Fighters[Ent.m_Value] = fighter{ Now, A.m_Fight != fight::NONE ? xmath::fvec3(A.m_FightFrom + A.m_FightPath.At(A.m_Time, A.m_FightYaw, [&](float t) { return xanimation::RootMotionAt(*pPkg, A.m_Clip, t) * Sc; }) + RunsOn(Ent, A, A.m_Time)) : Body, A.m_bDown || A.m_Fight == fight::DOWN || (A.m_Fight == fight::REACT && A.m_bStruck) };
        }
        // PAIRS, once a frame on a FollowParent character with Pairs on. The one asked finds a partner, casts the parts, places the scene and calls the
        // other; from there each goes its own path on the same clock
        // USING THINGS, once a frame on a FollowParent character: Locomotion.Action "Use" (or "Use Name", or the player's Traverse button with a handle at hand). It walks to where the arm reaches the handle (Locomotion.Steer),
        // the hand sets off while it still walks the last steps, touches or holds, and goes back. The handles as they are drawn now: OnPostUpdate gathers them, before the poses
        struct handle_seen { xanimation::reach_place m_At; handle_kind m_Kind = handle_kind::PRESS; std::string m_Name; xmath::fquat m_Q = xmath::fquat::fromIdentity(); std::uint64_t m_Thing = 0; };      // (m_Thing: what it is a handle of: ThingOf)
        std::unordered_map<std::uint64_t, handle_seen> m_Handles; std::unordered_set<std::uint64_t> m_Rested;      // (the doors that have been shut once: as they come into the world)
        struct use_now { std::string m_Ask; std::uint64_t m_Of = 0; enum : std::uint8_t { NONE, WALK, REACH, ON } m_Phase = NONE; float m_T = 0, m_Near = 1e9f, m_Still = 0, m_Away = 0, m_Yaw = 0, m_Side = 0, m_Rest = -1, m_Ahead = 9; int m_Hand = -1; bool m_bTurnFirst = false, m_bStep = false, m_bLook = false, m_bButton = false, m_bSeen = true;
                         bool m_bPut = false, m_bHinge = false; float m_HingeAt = 1e9f, m_HingeV = 0, m_Behind = 0; bool m_bNarrow = false, m_bThrough = false, m_bGoes = false, m_bPush = false; int m_OutActs = 0; bool m_bFarShut = false; float m_Came = 0; xmath::fvec3 m_PrevBody{ 1e9f, 0, 0 }; bool m_bLatch = false; bool m_bTail = false; float m_Aside = 0; float m_Back = 0, m_BackThing = 0; xmath::fvec3 m_BackAt{ 1e9f, 0, 0 }; handle_seen m_Put; float m_To = 0, m_Least = 1e9f, m_Stuck = 0; float m_Late = 0; bool m_bAside = false; float m_Off = 1e9f; bool m_bRound = false; float m_WayT = 0, m_WayLeft = 0, m_WayPace = 0; xanimation::flat m_WayAt, m_WayTo; };       // (putting down what it carries, and where; opening: where to on the hinge, the least left so far, how long it has not come further)
        std::unordered_map<std::uint64_t, use_now> m_Uses;
        // HANGING from a branch by its tail (a Handle of the kind HANG). It stands before the branch with its back to it, leaps up and back (the capsule guided along a throw's path) while its tail sets off, and where the leap is
        // over the tail is round the branch; from there its body is real, loose, and hangs by the tail (the Ragdoll system: Fall with this), until it is asked anything else. Then it turns upright as it falls
        struct hang_now
        {
            enum : std::uint8_t { READY, LEAP, HANGS, LETS_GO } m_Phase = READY; std::uint64_t m_Thing = 0; float m_T = 0, m_Long = 0, m_Leg = 0; xanimation::hang_plan m_Plan; xanimation::reach_place m_At;      // (the tail between body and branch, world; its legs' length. Thing: the branch, which its body lets through)
            xmath::fvec3 m_From{ 0, 0, 0 }, m_Body{ 0, 0, 0 }, m_Now{ 0, 0, 0 }, m_By{ 0, 0, 0 }, m_Off{ 0, 0, 0 }, m_AtWas{ 0, 0, 0 }, m_V{ 0, 0, 0 }, m_C{ 0, 0, 0 }, m_Mid{ 0, 0, 0 }, m_MidUp{ 0, 0, 0 };      // (the capsule as it took off, its body then and in the air: the capsule comes to it on the way; how it goes over the ground; the root of its tail from the capsule then; where the middle of the body was, and its speed; C: that middle, standing, in the model; Mid: it now; MidUp: as it is over the feet once it is upright)
        };
        std::unordered_map<std::uint64_t, hang_now> m_Hangs;
        std::unordered_map<std::uint64_t, xanimation::hang_body> m_HangBodies;      // (how big its body is, from the root of its tail: its ragdoll's shapes)
        // What a character carries: the thing rides its hand as it was when the hand closed on it. By character: one thing each
        struct carry_now
        {
            std::uint64_t m_Of = 0, m_Thing = 0; int m_Hand = -1; bool m_bGot = false, m_bBody = false, m_bLand = false, m_bHangs = false; float m_Below = 0, m_Kg = 0, m_Yaw = 0;      // (its handle; got: the hand has it; land: on its way down; hangs: from its handle in a mouth, that has no wrist to keep it upright; how far its lowest point is under its origin; the way the body faced)
            xanimation::step_clock m_Clock; xmath::fvec3 m_BodyP{ 0, 0, 0 }, m_ReadP{ 0, 0, 0 }, m_ReadAt{ 0, 0, 0 }, m_HandleV{ 0, 0, 0 }, m_Hang{ 0, 0, 0 }; xmath::fquat m_ReadQ = xmath::fquat::fromIdentity(); bool m_bRead = false;      // (its speed, read over the steps its carrier made: where it was then; which way it hung)
            xmath::fvec3 m_Off{ 0, 0, 0 }, m_HOff{ 0, 0, 0 }, m_P{ 0, 0, 0 }, m_V{ 0, 0, 0 }, m_W{ 0, 0, 0 }, m_Half{ 0.08f, 0.08f, 0.08f }, m_DestP{ 0, 0, 0 };      // (the thing in the hand's frame, the handle in the thing's; where it is and how it goes, world; where it is to be)
            xmath::fquat m_Turn = xmath::fquat::fromIdentity(), m_HTurn = xmath::fquat::fromIdentity(), m_Q = xmath::fquat::fromIdentity(), m_QTake = xmath::fquat::fromIdentity(), m_DestQ = xmath::fquat::fromIdentity(); xanimation::reach_place m_Place;      // (m_Place: how it is carried, in the character's own space)
        };
        std::unordered_map<std::uint64_t, carry_now> m_Carry, m_TailCarry;      // (a tail has its own: one thing in the mouth or a hand and one in the tail)
        std::unordered_map<std::uint64_t, carry_now>& CarryOf(bool bTail) noexcept { return bTail ? m_TailCarry : m_Carry; }
        std::unordered_map<std::uint64_t, double> m_HandBack;      // character: until when its hand, let go of a door that swings shut, is on its way back out of the leaf's way (a reach of its own, For with bit 58)
        std::unordered_map<std::uint64_t, std::pair<std::uint64_t, double>> m_Handled;      // character: the thing it uses, and until when what that thing does to it is no blow (a door it pulls to itself threw it on its back)
        // How long a physics step is for what reads the speed of the body this entity is, or hangs on; 0: that body is drawn smoothly between its steps (RenderTransform). See xanimation_step_clock.h
        float StepDtOf(const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
        {
            const bool bSmooth = pParent ? Alive(pParent->m_Value.m_Value) && hasComponents<xlioncore::render_transform>(pParent->m_Value) : pRender != nullptr;
            const auto* pGame = xlioncore::game::From(getGameMgr()); return pGame && !bSmooth ? pGame->m_Time.m_FixedDeltaTime : 0.0f;
        }
        double Clock() noexcept { const auto* pGame = xlioncore::game::From(getGameMgr()); return pGame ? double(pGame->m_Time.m_Time) : 0.0; }
        bool Alive(std::uint64_t E) noexcept { return E != 0 && getGameMgr().m_ComponentMgr.isEntityValid(xecs::component::entity{ E }); }
        // (its own bodies do not touch the thing either: the hand on the handle held the door shut, and a drawer that came out stopped at the hips)
        void Handles(const xecs::component::entity& Ent, std::uint64_t Thing, double For) noexcept
        {
            m_Handled[Ent.m_Value] = { Thing, Clock() + For }; std::uint64_t Up = 0; xlioncore::physics::ragdoll* pR = nullptr; (void)findEntity(Ent, [&](const xlioncore::transform&, const xecs::component::parent* p, const ragdoll* r) noexcept { if (p) Up = p->m_Value.m_Value; if (r) pR = r->m_pRuntime ? r->m_pRuntime : r->m_pHitShapes; });      // (an animated character's bodies are its hit shapes)
            xlioncore::physics::IgnoreThing(getGameMgr(), Ent.m_Value, Thing, Up ? Up : Ent.m_Value, pR);
        }
        std::uint64_t ThingOf(const xecs::component::entity& Ent, const xecs::component::parent* pParent) noexcept { return xlionrender::ThingOf(*this, Ent, pParent); }
        static xmath::fquat Spun(float Yaw) noexcept { return xmath::fquat(0, std::sin(0.5f * Yaw), 0, std::cos(0.5f * Yaw)); }
        xlioncore::world_pose DrawnOf(std::uint64_t E) noexcept
        {
            xlioncore::world_pose W; const float k = xlioncore::FixedInterpolateOf(getGameMgr());
            (void)findEntity(xecs::component::entity{ E }, [&](const xlioncore::transform& T, const xecs::component::parent* pPar, const xlioncore::render_transform* pR) noexcept { W = xlioncore::WorldOf(T, pPar, pR, k); }); return W;
        }
        void PutThing(std::uint64_t E, const xmath::fvec3& P, const xmath::fquat& Q) noexcept
        {
            xlioncore::world_pose Up; (void)findEntity(xecs::component::entity{ E }, [&](const xlioncore::transform&, const xecs::component::parent* pPar) noexcept { if (pPar && Alive(pPar->m_Value.m_Value)) Up = DrawnOf(pPar->m_Value.m_Value); });
            (void)findEntity(xecs::component::entity{ E }, [&](xlioncore::transform& T, const xecs::component::parent* pPar, xlioncore::render_transform* pR) noexcept
            {
                if (pPar) xlioncore::LocalFromWorld(Up, { P, Q, xmath::fvec3::fromOne() }, pPar->m_Follow, true, true, false, T); else { T.m_Position = P; T.m_Rotation = Q; }
                if (pR) { pR->m_PrevPosition = T.m_Position; pR->m_PrevRotation = T.m_Rotation; }
            });
        }
        // Out of the hand: it stands where it is put, or falls with the speed it had. What is no body has nothing to fall with: it is on the ground below
        bool Stands(std::uint64_t E, std::uint64_t Me, std::uint64_t Own) noexcept { return E && E != Me && E != Own && !hasComponents<xlioncore::physics::physics_dynamics>(xecs::component::entity{ E }) && !hasComponents<xlioncore::physics::character_controller>(xecs::component::entity{ E }); }      // (something that does not move: a wall, a table, the ground)
        // (pFrom: the chest of the one who has it. A thing whose body was off may be in a wall or in the ground by now: it falls from this side of it)
        void LetGo(carry_now& C, bool bPut, const xmath::fvec3* pFrom = nullptr) noexcept
        {
            if (!bPut && pFrom)
            {
                const auto D = C.m_P - *pFrom; const float d = D.Length(), Thin = std::min({ C.m_Half.m_X, C.m_Half.m_Y, C.m_Half.m_Z });
                if (d > 1e-3f) if (const auto H = xlioncore::physics::CastRayClosest(getGameMgr(), *pFrom, D * ((d + Thin) / d), true); H.m_bHit && Stands(H.m_Entity, C.m_Thing, 0)) { C.m_P = H.m_Point - D * ((Thin + 0.02f) / d); C.m_V = xmath::fvec3(0, 0, 0); }
                const xmath::fvec3 Up(C.m_P.m_X, std::max(pFrom->m_Y, C.m_P.m_Y), C.m_P.m_Z); if (const auto H = xlioncore::physics::CastRayClosest(getGameMgr(), Up, xmath::fvec3(0, C.m_P.m_Y - C.m_Below - Up.m_Y, 0), true); H.m_bHit && Stands(H.m_Entity, C.m_Thing, 0) && H.m_Normal.m_Y > 0.5f) C.m_P.m_Y = std::max(C.m_P.m_Y, H.m_Point.m_Y + C.m_Below + 0.005f);
                if (const float v = C.m_V.Length(); v > 5) C.m_V = C.m_V * (5 / v);
            }
            if (C.m_Of && Alive(C.m_Of) && hasComponents<handle>(xecs::component::entity{ C.m_Of })) (void)findEntity(xecs::component::entity{ C.m_Of }, [&](handle& H) noexcept { H.m_bOn = false; }); if (!Alive(C.m_Thing)) return;
            if (!bPut && !C.m_bBody) if (const auto H = xlioncore::physics::CastRayClosest(getGameMgr(), C.m_P, xmath::fvec3(0, -20, 0), true); H.m_bHit) C.m_P.m_Y = H.m_Point.m_Y + C.m_Below;
            PutThing(C.m_Thing, C.m_P, C.m_Q); if (C.m_bBody) (void)xlioncore::physics::CarryBody(getGameMgr(), xecs::component::entity{ C.m_Thing }, false, C.m_P, C.m_Q, bPut ? xmath::fvec3(0, 0, 0) : C.m_V, bPut ? xmath::fvec3(0, 0, 0) : C.m_W);
        }
        // What it takes hold with: a hand, or an animal's mouth. Where the body is to stand for it, how long the limb is
        static bool Takes(const xanimation::skeleton_data& B, bool bTail = false) noexcept { return bTail ? B.m_TailHold.valid() : B.m_Reach.valid() || B.m_Mouth.valid(); }
        static xanimation::reach_stand StandTo(const xanimation::skeleton_data& B, const xanimation::mouth_habit& Habit, const xanimation::reach_place& G, const xmath::fvec3& At, float Yaw, float Sc, unsigned Busy, const xanimation::stand_params& Ps = {}) noexcept
        {
            if (B.m_Reach.valid()) return xanimation::StandFor(B.m_Reach, G, At, Yaw, Sc, Busy, Ps); if (Busy & 1) return {};
            xanimation::mouth_params Pm; Pm.m_Habit = Habit; Pm.m_Aside = Ps.m_Aside; return xanimation::StandForMouth(B.m_Mouth, G, At, Yaw, Sc, Pm);
        }
        static float LimbOf(const xanimation::skeleton_data& B, int Hand) noexcept { return Hand == 2 ? B.m_TailHold.m_Length : B.m_Reach.valid() ? B.m_Reach.m_Hands[std::size_t(Hand)].m_Length : B.m_Mouth.m_Length; }
        // How far before its middle a body has its feet (for a tail: behind it): what is put down nearer than that is under it
        static float FrontOf(const xanimation::skeleton_data& B, bool bTail = false) noexcept { return bTail ? 0.1f - B.m_TailHold.m_Root.Dot(B.m_TailHold.m_Forward) : !B.m_Reach.valid() && !B.m_Mouth.valid() ? 0.33f : B.m_Reach.valid() ? 0.33f : B.m_Mouth.m_Base.Dot(B.m_Mouth.m_Forward); }
        // The way to a place round what stands between (WayThrough, the same as in the picture of a Handle), over the bodies that are there now
        xanimation::way WayTo(const walker& M, const xmath::fvec3& To, const xanimation::flat* pBefore, const xlioncore::physics::seen_shape& Also = {}) noexcept
        {
            const auto T0 = std::chrono::steady_clock::now(); xmath::fvec3 Lo, Hi; M.Around(To, Lo, Hi); xlioncore::physics::seen_shape S[65]; const int nAll = xlioncore::physics::ShapesAround(getGameMgr(), Lo, Hi, S, 64); int n = std::min(64, nAll); if (static int s_Most = 64; nAll > s_Most) { s_Most = nAll; std::printf("[AnimWay] %d solid shapes round one way, only 64 are looked at: it may walk into one of the others. Give the things there fewer shapes%c", nAll, 10); std::fflush(stdout); } if (Also.m_HalfZ > 0) S[n++] = Also; 
            const auto HeightAt = [&](const xmath::fvec3& P, float Up, float Down) noexcept { const auto H = xlioncore::physics::CastRayClosest(getGameMgr(), xmath::fvec3(P.m_X, P.m_Y + Up, P.m_Z), xmath::fvec3(0, -(Up + Down), 0), true); return H.m_bHit ? H.m_Point.m_Y : P.m_Y; }; auto Way = WayThrough(M, To, { S, std::size_t(n) }, pBefore, HeightAt);
            if (static const bool bSay = xlionrender::Env("XLION_ANIM_WAY_DEBUG") != nullptr; bSay)
            {
                const double Ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - T0).count(); std::printf("[AnimWay] 0x%llX %.3f ms, %d shapes, from %.2f %.2f to %.2f %.2f:", (unsigned long long)M.m_Me, Ms, n, M.m_At.m_X, M.m_At.m_Z, To.m_X, To.m_Z);
                for (const auto& P : Way.m_Points) std::printf(" (%.2f %.2f)", P.m_X, P.m_Z); std::printf(" near %.3f at %.2f m/s\n", Way.m_Near, Way.m_Speed);
            }
            return Way;
        }
        // How it is carried, in the character's own space: a thing that hangs from its handle (a bucket) at the side, the handle fore and aft; all else before the hand's own shoulder, the elbow bent, as upright as it stood. Clear of the body either way
        static xanimation::reach_place CarryAt(const xanimation::reach_rig& R, const carry_now& C, const handle_seen& H, const xmath::fquat& Hand, const xmath::fquat& In, float Sc) noexcept
        {
            const auto& A = R.m_Hands[std::size_t(C.m_Hand)]; const float L = A.m_Length, Wide = std::max(C.m_Half.m_X, C.m_Half.m_Z) / Sc; const auto Out = R.m_SideAxis * (A.m_Side == 0 ? 1.0f : A.m_Side); xanimation::reach_place G;
            G.m_With = xanimation::reach_with::PALM; G.m_Grip = H.m_At.m_Grip / Sc; G.m_bHeld = true; G.m_Hand = Hand; auto Mid = In * (C.m_P - H.m_At.m_At) * (1.0f / Sc); const float Under = (H.m_At.m_At.m_Y - (C.m_P.m_Y - C.m_Below)) / Sc;
            if (H.m_At.m_Out.m_Y > 0.7f && Under > 0.35f * L)
            {
                const auto Go = Hand * A.m_Along; const float Yaw = std::remainder(std::atan2(Out.m_X, Out.m_Z) - std::atan2(Go.m_X, Go.m_Z), 6.2831853f); G.m_Hand = (Spun(Yaw) * Hand).NormalizeCopy();
                G.m_At = A.m_Shoulder + Out * (0.1f * L + std::max(0.0f, std::min(Wide, 0.4f * L) - 0.08f * L)) + xmath::fvec3(0, -0.93f * L - 0.8f * A.m_Middle.Length(), 0.05f * L); return G;
            }
            // (taken behind the back or far to a side, it is turned about the upright until the hand points before the body, no further than the wrist needs. Kept as it was taken, 150 degrees round, the wrist was asked for
            // the way opposite to the forearm: which side it gives to changed from one picture to the next, and the arm jumped 16 cm)
            if (const auto Go = Hand * A.m_Along; Go.m_X * Go.m_X + Go.m_Z * Go.m_Z > 0.1f)
            {
                const auto Mid0 = xmath::fvec3(0, 0, 1) - Out * 0.27f; const float Off = std::remainder(std::atan2(Go.m_X, Go.m_Z) - std::atan2(Mid0.m_X, Mid0.m_Z), 6.2831853f), Yaw = std::clamp(Off, -0.95f, 0.95f) - Off;
                if (Yaw != 0) { const auto T = Spun(Yaw); G.m_Hand = (T * Hand).NormalizeCopy(); Mid = T * Mid; }
            }
            G.m_At = A.m_Shoulder + xmath::fvec3(0, -0.42f * L, 0.62f * L) - Out * (0.15f * L); G.m_At.m_Z += std::clamp(A.m_Shoulder.m_Z + 0.3f * L + Wide - (G.m_At + Mid).m_Z, 0.0f, 0.3f * L); return G;
        }
        // Once a frame, after the poses: each thing that is carried goes where the hand has it
        void CarryThings(float Interpolate, float Dt) noexcept { const bool bAny = !m_Carry.empty() || !m_TailCarry.empty(); CarryThings(false, Interpolate, Dt); CarryThings(true, Interpolate, Dt); if (bAny) xlioncore::PropagateHierarchy(*this); }      // (what hangs on the things: their handles, their parts)
        void CarryThings(bool bTail, float Interpolate, float Dt) noexcept
        {
            auto& Carried = CarryOf(bTail); auto& Holds = bTail ? m_Poser.m_TailHolds : m_Poser.m_Holds;
            for (auto It = Carried.begin(); It != Carried.end();)
            {
                const auto Id = It->first; auto& C = It->second; bool bDown = true; float StepDt = 0; xmath::fmat4 L2W;
                if (Alive(Id) && hasComponents<xlioncore::transform, animation>(xecs::component::entity{ Id })) (void)findEntity(xecs::component::entity{ Id }, [&](const xlioncore::transform& T, const animation& A, const xecs::component::parent* pPar, const xlioncore::render_transform* pR) noexcept { bDown = A.m_bDown; StepDt = StepDtOf(pPar, pR); const auto At = xlioncore::WorldOf(T, pPar, pR, Interpolate); L2W.setupSRT(At.m_Scale, At.m_Rotation, At.m_Position + RootOffsetOf(A)); });      // (where its body is drawn, off its capsule and all: without that, what it carried went up to 13 cm through its hand and back as it set off and stopped)
                if (bDown || !Alive(C.m_Thing))
                {   // (it falls, or is gone: nobody holds on to a thing as he goes down)
                    std::printf("[AnimUse] entity 0x%llX: what it carried %s\n", (unsigned long long)Id, !Alive(C.m_Thing) ? "is gone" : bTail ? "falls out of its tail" : "falls out of its hand"); std::fflush(stdout); const auto Chest = L2W.ExtractPosition() + xmath::fvec3(0, 0.6f * L2W.ExtractScale().m_X, 0); if (Alive(Id) && Alive(C.m_Thing)) Handles(xecs::component::entity{ Id }, C.m_Thing, 1.0); LetGo(C, false, bDown ? &Chest : nullptr); Holds.erase(Id); It = Carried.erase(It); continue;
                }
                const auto* pP = m_Poser.Posed(Id); const auto SI = pP ? m_Poser.m_AnimSkeleton.find(pP->m_pSkel) : m_Poser.m_AnimSkeleton.end(); ++It; if (SI == m_Poser.m_AnimSkeleton.end() || !Takes(SI->second, bTail)) continue;
                const auto& Rig = SI->second.m_Reach; const bool bMouth = !Rig.valid(); const auto b = std::size_t(bTail ? std::max(0, m_Poser.m_Tracks[Id].m_TailOut.m_Bone) : bMouth ? SI->second.m_Mouth.m_Head : Rig.m_Arms.m_Arms[std::size_t(C.m_Hand)].m_Hand); if (b >= pP->m_Worlds.size()) continue;
                const auto M = L2W * pP->m_Worlds[b]; const auto Hp = M.ExtractPosition(); const auto Hr = M.ExtractRotation().NormalizeSafeCopy(), In = L2W.ExtractRotation().NormalizeSafeCopy().ConjugateCopy(); const float Sc = std::max(1e-6f, L2W.ExtractScale().m_X); auto& Tr = m_Poser.m_Tracks[Id];
                if (!C.m_bGot)
                {   // (the hand has closed on it: from now on it is where the hand is)
                    const auto Hi = m_Handles.find(C.m_Of); if (Hi == m_Handles.end()) continue; const auto& H = Hi->second; const auto W = DrawnOf(C.m_Thing); C.m_P = W.m_Position; C.m_Q = C.m_QTake = W.m_Rotation.NormalizeSafeCopy(); C.m_bGot = true;
                    C.m_Off = Hr.ConjugateCopy() * (C.m_P - Hp); C.m_Turn = (Hr.ConjugateCopy() * C.m_Q).NormalizeCopy(); C.m_HOff = C.m_Q.ConjugateCopy() * (H.m_At.m_At - C.m_P); C.m_HTurn = (C.m_Q.ConjugateCopy() * H.m_Q).NormalizeCopy();
                    if (bTail)
                    {   // (behind it, off the ground; what hangs from its handle hangs)
                        xanimation::reach_place G; G.m_Grip = H.m_At.m_Grip / Sc; G.m_Bar = In * H.m_At.m_Bar; G.m_Out = In * H.m_At.m_Out; C.m_Place = xanimation::CarryForTail(SI->second.m_TailHold, G, (H.m_At.m_At.m_Y - C.m_P.m_Y + C.m_Below) / Sc, std::max(C.m_Half.m_X, C.m_Half.m_Z) / Sc); C.m_bHangs = H.m_At.m_Out.m_Y > 0.7f && H.m_At.m_At.m_Y - C.m_P.m_Y > 0.5f * C.m_Half.m_Y;
                        m_Poser.m_TailHolds[Id] = { C.m_Of ^ (1ull << 61), C.m_Place, true }; m_Poser.m_TailReaches.erase(Id);
                    }
                    else if (bMouth) { C.m_Place = {}; C.m_Place.m_Grip = H.m_At.m_Grip / Sc; C.m_Place.m_bHeld = true; C.m_bHangs = H.m_At.m_Out.m_Y > 0.7f && H.m_At.m_At.m_Y - C.m_P.m_Y > 0.5f * C.m_Half.m_Y; } else C.m_Place = CarryAt(Rig, C, H, (In * Hr).NormalizeCopy(), In, Sc);       // (in its mouth: wherever the clips move the head)
                    if (!bTail) { m_Poser.m_Holds[Id] = { C.m_Of ^ (1ull << 61), C.m_Place, true }; m_Poser.m_Reaches.erase(Id); Tr.m_Hold = Tr.m_Reach; Tr.m_HoldOut = Tr.m_ReachOut; Tr.m_Reach = {}; Tr.m_ReachOut = {}; }
                }
                auto P = Hp + Hr * C.m_Off; auto Q = (Hr * C.m_Turn).NormalizeCopy();
                const auto* pGame = xlioncore::game::From(getGameMgr()); const auto BodyP = L2W.ExtractPosition(); if (!C.m_bRead) { C.m_ReadP = C.m_P; C.m_ReadQ = C.m_Q; C.m_bRead = true; }
                const float Took = C.m_Clock.Take((BodyP - C.m_BodyP).LengthSq() > 1e-12f, Dt, pGame ? pGame->m_Time.m_FixedSteps : 0, StepDt); C.m_BodyP = BodyP;      // (0: the body has not made a step since; what it carries goes with the hand)
                if (C.m_bHangs)
                {   // (a pendulum at the handle: its middle falls, and is kept as far from the handle as it is. What slows its swing is the rub at the handle, so against the handle's own way: slowed against the world, it trailed 19 degrees at a fox's walk and 33 at its trot; no further than 60 degrees)
                    // (how fast the handle goes is read over the steps of the body; the swing goes on in every picture. Swung over those steps as well, a bucket trembled 60 times a second on a faster screen)
                    const auto At = P + Q * C.m_HOff; const float l = std::max(1e-3f, C.m_HOff.Length());
                    if (C.m_Hang.LengthSq() < 0.5f) { C.m_Hang = (P - At).NormalizeSafeCopy(); C.m_ReadAt = At; C.m_HandleV = xmath::fvec3(0, 0, 0); } else if (Took > 1e-4f) { C.m_HandleV = (At - C.m_ReadAt) * (1 / Took); C.m_ReadAt = At; }
                    const auto Was = C.m_Hang; auto D = Was; if (Dt > 1e-5f) D = (Was * l + ((C.m_V - C.m_HandleV) * std::exp(-3.0f * Dt) + xmath::fvec3(0, -9.81f * Dt, 0)) * Dt).NormalizeSafeCopy();
                    if (D.m_Y > -0.5f) { auto F = xmath::fvec3(D.m_X, 0, D.m_Z).NormalizeSafeCopy(); D = xmath::fvec3(F.m_X * 0.866f, -0.5f, F.m_Z * 0.866f); }
                    // (on its way down the swing is taken out of it before it is there: put on the ground out of the middle of a swing, it went the last 10 cm in a twentieth of a second)
                    if (C.m_bLand) { const float t = std::clamp(((bTail ? Tr.m_TailOut : Tr.m_HoldOut).m_W - 0.05f) / 0.6f, 0.0f, 1.0f), w = t * t * (3 - 2 * t); D = xmath::fvec3(D.m_X * (1 - w), D.m_Y * (1 - w) - w, D.m_Z * (1 - w)).NormalizeSafeCopy(); }
                    Q = (xanimation::details::FromTo((Q * C.m_HOff * -1.0f).NormalizeSafeCopy(), D) * Q).NormalizeCopy(); P = At + D * l; C.m_Hang = D; if (Dt > 1e-5f) C.m_V = C.m_HandleV + (D - Was) * (l / Dt);
                }
                if (C.m_bLand)
                {   // (the last of the way down it goes to its place itself: the wrist may not turn as far as it did to take it)
                    const float t = std::clamp(((bTail ? Tr.m_TailOut : Tr.m_HoldOut).m_W - 0.6f) / 0.4f, 0.0f, 1.0f), w = t * t * (3 - 2 * t); P = P + (C.m_DestP - P) * w; Q = xmath::fquat::Slerp(Q, Q.Dot(C.m_DestQ) < 0 ? xmath::fquat(-C.m_DestQ.m_X, -C.m_DestQ.m_Y, -C.m_DestQ.m_Z, -C.m_DestQ.m_W) : C.m_DestQ, w).NormalizeCopy();
                }
                if (Took > 1e-4f) { const float k = 1 - std::pow(0.6f, 60 * Took); if (!C.m_bHangs) C.m_V = C.m_V + ((P - C.m_ReadP) * (1 / Took) - C.m_V) * k; C.m_W = C.m_W + (xanimation::details::RotVec((Q * C.m_ReadQ.ConjugateCopy()).NormalizeCopy()) * (1 / Took) - C.m_W) * k; C.m_ReadP = P; C.m_ReadQ = Q; }
                C.m_P = P; C.m_Q = Q; PutThing(C.m_Thing, P, Q); if (const auto Hi = Holds.find(Id); Hi != Holds.end()) { Hi->second.m_ThingP = P; Hi->second.m_ThingQ = Q; }
            }
        }
        // Where to put a thing down before the body: on what is there at that spot, flat and with room for it; the nearest to where the hand goes best. false: no such place
        bool SpotFor(const xecs::component::entity& Ent, const carry_now& C, const xanimation::skeleton_data& B, const xanimation::mouth_habit& Habit, const xmath::fvec3& Body, float Yaw, float Sc, xmath::fvec3& Spot, bool bTail = false) noexcept
        {
            // (a tail puts it behind the body, as far off as it stands to take a thing: about half its length)
            std::uint64_t Own = 0; (void)findEntity(Ent, [&](const xlioncore::transform&, const xecs::component::parent* p) noexcept { if (p) Own = p->m_Value.m_Value; }); const bool bHand = !bTail && B.m_Reach.valid(); const auto& T = B.m_TailHold; const float Side = bTail ? 0.0f : bHand ? B.m_Reach.m_Hands[std::size_t(C.m_Hand)].m_Shoulder.m_X * Sc : 0.0f, High = (bTail ? 1.04f * T.m_Root.m_Y : bHand ? 1.04f * B.m_Reach.m_Hands[std::size_t(C.m_Hand)].m_Shoulder.m_Y : B.m_Mouth.m_Base.m_Y) * Sc, L = (bTail ? FrontOf(B, true) + 0.45f * T.m_Length : bHand ? LimbOf(B, C.m_Hand) : (FrontOf(B) + Habit.m_Ahead * B.m_Mouth.m_Length) / 0.95f) * Sc; const auto Q = Spun(bTail ? Yaw + 3.14159265f : Yaw); const float Wide = std::max(C.m_Half.m_X, C.m_Half.m_Z);
            for (const float s : { 0.7f, 0.0f, 1.6f }) for (const float d : { 0.95f, 1.1f, 0.8f, 1.25f, 0.65f })
            {
                const auto At = Body + Q * xmath::fvec3(Side * s, 0, std::max(d * L + (bHand ? 0.5f * Wide : 0.0f), FrontOf(B, bTail) * Sc + Wide)), Top = At + xmath::fvec3(0, High, 0); const auto Eye = Body + xmath::fvec3(0, Top.m_Y - Body.m_Y, 0);
                if (const auto W = xlioncore::physics::CastRayClosest(getGameMgr(), Eye, Top - Eye, true); W.m_bHit && W.m_Entity != Own) continue;       // (a wall before it)
                const auto H = xlioncore::physics::CastRayClosest(getGameMgr(), Top, xmath::fvec3(0, Body.m_Y - Top.m_Y - 0.2f * Sc, 0), true); if (!H.m_bHit || H.m_Entity == Own || H.m_Normal.m_Y < 0.95f) continue;
                std::uint64_t In[8]; const int n = std::min(8, xlioncore::physics::OverlapShape(getGameMgr(), H.m_Point + xmath::fvec3(0, C.m_Half.m_Y + 0.02f, 0), xlioncore::physics::query_shape::Box(xmath::fvec3(Wide, C.m_Half.m_Y, Wide) * 0.98f), In, 8, true));
                bool bFree = true; for (int i = 0; i < n; ++i) bFree = bFree && (In[i] == Own || In[i] == C.m_Thing); if (bFree) { Spot = H.m_Point; return true; }
            }
            return false;
        }
        // The handle a character would use from where it is: by name from anywhere, or the nearest within Most (what is behind it counts as further). 0: none
        // One that another character is using, or is on its way to, is taken
        // What is carried by somebody is taken too. With a thing in the hand there are places to put it, and no second thing to take; bPut: only those places
        std::uint64_t HandleFor(std::uint64_t Me, std::string_view Name, const xmath::fvec3& Body, float Yaw, float Most, bool bPut = false, bool bTail = false) const noexcept
        {
            const bool bHas = (bTail ? m_TailCarry : m_Carry).contains(Me);
            std::uint64_t Best = 0; float Least = 1e30f; const auto Taken = [&](std::uint64_t Id) { for (const auto& [E, U] : m_Uses) if (E != Me && U.m_Of == Id && U.m_Phase != use_now::NONE) return true; for (const auto* pC : { &m_Carry, &m_TailCarry }) for (const auto& [E, C] : *pC) if (const auto Hi = m_Handles.find(Id); C.m_Of == Id || (Hi != m_Handles.end() && Hi->second.m_Thing == C.m_Thing)) return true; return false; };
            for (const auto& [Id, H] : m_Handles)
            {
                if (H.m_Kind == handle_kind::PLACE ? !bHas : bPut || (bHas && (H.m_Kind == handle_kind::TAKE || H.m_Kind == handle_kind::HANG))) continue; if (H.m_Kind == handle_kind::HANG && !bTail && Name.empty()) continue;      // (only a tail hangs, so far)
                if (!Name.empty() && H.m_Name != Name) continue; const auto D = H.m_At.m_At - Body; const float d = std::hypot(D.m_X, D.m_Z), Off = std::fabs(std::remainder(std::atan2(D.m_X, D.m_Z) - Yaw, 6.2831853f));
                if (Name.empty() && (d > Most || std::fabs(D.m_Y) > 1.5f * Most)) continue; if (const float c = d + 0.4f * Most * Off / 3.1416f; c < Least && !Taken(Id)) { Least = c; Best = Id; }
            }
            return Best;
        }
        static xmath::fvec3 HingeArm(const xlioncore::physics::hinge_now& J, const xmath::fvec3& At) noexcept { const auto D = At - J.m_Anchor; return D - J.m_Axis * D.Dot(J.m_Axis); }
        // A door or a drawer that has a handle to hold is shut until somebody uses the handle, and stays where it is left: without that, the body that had just closed a door brushed it open again
        bool Rests(const handle_seen& H) noexcept
        {
            const auto J = xlioncore::physics::HingeOf(getGameMgr(), xecs::component::entity{ H.m_Thing }); if (!J.m_bThere) return false;
            return xlioncore::physics::RestHinge(getGameMgr(), xecs::component::entity{ H.m_Thing }, J.m_bSlide ? 0.02f : 0.04f, 10.0f * (J.m_bSlide ? 1.0f : std::max(0.05f, HingeArm(J, H.m_At.m_At).Length())));
        }
        bool Shut(std::uint64_t Thing, float More = 1) noexcept { if (!m_Rested.contains(Thing) || !Alive(Thing)) return false; const auto J = xlioncore::physics::HingeOf(getGameMgr(), xecs::component::entity{ Thing }); return J.m_bThere && std::fabs(J.m_At) <= (J.m_bSlide ? 0.02f : 0.04f) * More; }
        // What was pushed and let go swings on: as fast as the hand had it, slower as its end comes, and it stops at whatever stands in its way
        struct swing_now { std::uint64_t m_Handle = 0; float m_To = 0, m_V = 0, m_R = 1, m_Least = 1e9f, m_Stuck = 0; }; std::unordered_map<std::uint64_t, swing_now> m_Swings;
        void SwingOn(float Dt) noexcept
        {
            if (Dt > 0) std::erase_if(m_Swings, [&](auto& E)
            {
                auto& W = E.second; if (!Alive(E.first)) return true; const xecs::component::entity Thing{ E.first }; const auto J = xlioncore::physics::HingeOf(getGameMgr(), Thing); if (!J.m_bThere) return true; const float Left = W.m_To - J.m_At, Far = std::fabs(Left);
                if (Far < W.m_Least - 0.006f) { W.m_Least = Far; W.m_Stuck = 0; } else W.m_Stuck += Dt;
                if (Far < 0.03f || W.m_Stuck > 0.5f) { if (const auto Hi = m_Handles.find(W.m_Handle); Hi != m_Handles.end()) (void)Rests(Hi->second); std::printf("[AnimUse] what was pushed stands at %.2f%c", J.m_At, 10); std::fflush(stdout); return true; }
                (void)xlioncore::physics::DriveHinge(getGameMgr(), Thing, std::copysign(std::min(W.m_V, 2.5f * Far + 0.05f), Left), 40.0f * W.m_R); return false;
            });
        }
        // Is what is held a door or a drawer? Then to where it goes: closed when it is open; else open, away from the one who opens it when it goes both ways
        // A doorway? Beside the leaf, somewhere on its way round (all of it, however far it is open now), there is the doorpost or the wall: who goes round with the door is led into it. At: where the feet are beside it now
        bool Doorway(const xlioncore::physics::hinge_now& J, const xmath::fvec3& At, float Sc, std::uint64_t Me) noexcept
        {
            const float Low = J.m_bLimit ? J.m_Low : J.m_bSlide ? -0.5f : -1.5708f, High = J.m_bLimit ? J.m_High : J.m_bSlide ? 0.5f : 1.5708f; for (int k = 0; k <= 16; ++k)
            {
                const float a = Low + (High - Low) * float(k) / 16 - J.m_At; const auto P = J.m_bSlide ? At + J.m_Axis * a : J.m_Anchor + xanimation::details::AxisAngle(J.m_Axis, a) * (At - J.m_Anchor);
                std::uint64_t In[8]; const int n = std::min(8, xlioncore::physics::OverlapShape(getGameMgr(), xmath::fvec3(P.m_X, At.m_Y, P.m_Z), xlioncore::physics::query_shape::Capsule(xmath::fvec3(0, 0.7f, 0) * Sc, xmath::fvec3(0, 1.3f, 0) * Sc, 0.46f * Sc), In, 8, true));
                for (int i = 0; i < n; ++i) if (Stands(In[i], Me, 0)) return true;
            }
            return false;
        }
        void HingeAsked(use_now& U, const handle_seen& H, const xmath::fvec3& Body) noexcept
        {
            const auto J = xlioncore::physics::HingeOf(getGameMgr(), xecs::component::entity{ H.m_Thing }); if (!J.m_bThere) return; const float Some = J.m_bSlide ? 0.03f : 0.1f; const float Low = J.m_bLimit ? J.m_Low : J.m_bSlide ? -0.5f : -1.5708f, High = J.m_bLimit ? J.m_High : J.m_bSlide ? 0.5f : 1.5708f;
            if (High - Low < Some) return; const auto Way = J.m_bSlide ? J.m_Axis : J.m_Axis.Cross(HingeArm(J, H.m_At.m_At)); const bool bAway = Way.Dot(H.m_At.m_At - Body) > 0;
            if (std::fabs(J.m_At) > 0.15f * std::max(std::fabs(Low), std::fabs(High))) U.m_To = std::clamp(0.0f, Low, High); else U.m_To = High < Some ? Low : Low > -Some ? High : bAway ? High : Low;
            U.m_bStep = true;      // (the feet come along, also of one that had it in reach where it stood: with its feet planted, a fox pulled a door 25 degrees and its tail was at its end)
            if (xlionrender::DoorRoom() && !U.m_bNarrow) U.m_BackAt = xmath::fvec3(1e9f, 0, 0);       // (the room it needs is another now that the thing will move)
            m_Swings.erase(H.m_Thing); U.m_bPush = U.m_bNarrow && !J.m_bSlide && xlionrender::DoorDance() && (Way * (U.m_To - J.m_At)).Dot(H.m_At.m_At - Body) > 0;      // (opening or shutting: whenever the hand goes away from the body. Shut from the far side, it walked after the leaf into the doorway, its head 12 cm in it)
            U.m_bHinge = true; U.m_HingeAt = 1e9f; U.m_HingeV = 0; U.m_Behind = 0; U.m_Least = 1e9f; U.m_Stuck = 0; std::printf("[AnimUse] a %s at %.2f of %.2f to %.2f: to %.2f\n", J.m_bSlide ? "slide" : "hinge", J.m_At, Low, High, U.m_To); std::fflush(stdout);
        }
        // Can it hang there, and from where does it leap? The words why not, or none. (How big it is, from its ragdoll's shapes: worked out as it is asked)
        std::string PlanFor(const xecs::component::entity& Ent, const xanimation::skeleton_data& Body, const xanimation::reach_place& G, float Ground, float Sc, hang_now& N, bool bFirst) noexcept
        {
            if (bFirst) { auto& B = m_HangBodies[Ent.m_Value]; B = {}; (void)findEntity(Ent, [&](const ragdoll& R) noexcept { if (const auto* pRag = LooseBody(&R)) B = HangBodyOf(*pRag, Body); }); }
            const auto Bi = m_HangBodies.find(Ent.m_Value); const auto X = xanimation::HangFrom(&Body.m_TailHold, Bi == m_HangBodies.end() ? nullptr : &Bi->second, G, Ground, Sc); N.m_Plan = X.m_Plan; N.m_Long = X.m_Long; N.m_At = G;
            if (bFirst) std::printf("[AnimHang] entity 0x%llX: %.2f m over the ground, it can from %.2f to %.2f; up %.2f m in %.2f s, from %.2f m before it; %.1f cm of tail between them\n", (unsigned long long)Ent.m_Value, G.m_At.m_Y - Ground, N.m_Plan.m_Low, N.m_Plan.m_High, N.m_Plan.m_Rise, N.m_Plan.m_Time, N.m_Plan.m_Off, 100 * N.m_Long);
            return X.can() ? std::string() : X.Text();
        }
        static xmath::fvec3 LevelOf(const xmath::fvec3& V) noexcept { return { V.m_X, 0, V.m_Z }; }
        static xmath::fvec3 MiddleOf(const xanimation::hang_body& B, const xanimation::tail_rig& T) noexcept { return T.m_Root + xmath::fvec3(0, 1, 0).Cross(T.m_Forward) * B.m_Middle.m_X + xmath::fvec3(0, B.m_Middle.m_Y, 0) + T.m_Forward * B.m_Middle.m_Z; }      // (where its weight is, standing: the model's space)
        // One frame of it, from the leap on. false: it is over, or did not come to it (Why says it)
        bool HangOn(const xecs::component::entity& Ent, animation& A, hang_now& N, const xanimation::reach_place& G, const xmath::fvec3& Capsule, const xmath::fquat& Rw, xlioncore::locomotion& L, const xanimation::skeleton_data& Body, float Sc, float Dt, bool bLetGo, const char*& Why) noexcept
        {
            constexpr float Lead = 0.3f; const xmath::fvec3 Up(0, 1, 0), At = Capsule + RootOffsetOf(A); auto& Tr = m_Poser.m_Tracks[Ent.m_Value]; N.m_At = G; N.m_T += Dt; L.m_Steer = xmath::fvec3(0, 0, 0); L.m_SteerT = 0.1f;
            const auto Root = [&] { const auto It = m_Poser.m_Posed.find(Ent.m_Value); const auto b = std::size_t(Body.m_TailHold.m_Bones[0]); return Rw * (It != m_Poser.m_Posed.end() && b < It->second.m_Worlds.size() ? It->second.m_Worlds[b].ExtractPosition() : Body.m_TailHold.m_Root) * Sc; };
            if (N.m_Phase == hang_now::READY)
            {   // (it gathers itself while its tail sets off)
                if (N.m_Leg <= 0) { xanimation::details::rigid_worlds W; xanimation::details::Worlds(Body.view(), Body.m_Rest, W); N.m_Leg = std::max(1e-3f, xanimation::details::LegOf(Body.m_Warp, W) * Sc); }
                const float Ready = Lead * std::sqrt(Sc); if (bLetGo) { Tr.m_Gather = 0; Why = "stays on the ground"; return false; }
                L.m_SteerFace = Rw * xmath::fvec3(0, 0, 1); Tr.m_Gather = xanimation::GatherAt(N.m_T, Ready, 0.35f, N.m_Plan.Speed(0).m_Y / N.m_Leg); if (N.m_T < Ready) return true;
                N.m_Phase = hang_now::LEAP; N.m_T -= Ready; N.m_From = Capsule; N.m_Body = N.m_Now = At; N.m_Off = Root(); auto& P = N.m_Plan; P.m_Rise = std::max(0.02f * Sc, G.m_At.m_Y - N.m_Long - At.m_Y - N.m_Off.m_Y); P.m_Time = std::sqrt(2 * P.m_Rise / P.m_Gravity);
                N.m_By = LevelOf(G.m_At - At - N.m_Off) * (1 / P.m_Time);      // (from where its body is: the capsule may be some way off it)
                L.m_bGuide = true; ++L.m_GuideSerial; L.m_DriveT = 0; std::printf("[AnimHang] entity 0x%llX: leaps, %.2f m up and %.2f back in %.2f s\n", (unsigned long long)Ent.m_Value, P.m_Rise, N.m_By.Length() * P.m_Time, P.m_Time);
            }
            if (N.m_Phase == hang_now::LEAP)
            {
                const auto& P = N.m_Plan; if (!L.m_bGuide || A.m_bDown || bLetGo) { L.m_bGuide = L.m_bGuide && !bLetGo; Why = bLetGo ? "lets it be" : "lets go: the body has something else to do"; return false; }
                // (up as a thing that is thrown; the root of its tail to the branch, whatever its pose does in the air)
                const float t = std::min(N.m_T, P.m_Time), w = t / P.m_Time, s = w * w * (3 - 2 * w); const auto Way = N.m_By * t + Up * P.At(t).m_Y - (Root() - N.m_Off) * s, Lag = N.m_Body - N.m_From; N.m_Now = N.m_Body + Way; L.m_GuideAt = Way + Lag * s; L.m_GuideVel = N.m_By + Up * P.Speed(t).m_Y + Lag * (6 * w * (1 - w) / P.m_Time); L.m_bAir = true; if (N.m_T < P.m_Time) return true;
                const auto Far = G.m_At - At - Root(); if (Tr.m_TailOut.m_Phase != xanimation::reach_phase::ON && N.m_T < P.m_Time + 0.05f) return true;
                if (Tr.m_TailOut.m_Phase != xanimation::reach_phase::ON || Tr.m_TailOut.m_Miss > 0.1f * Sc) { Why = "misses it"; std::printf("[AnimHang] entity 0x%llX: misses it by %.1f cm (phase %d), the branch %.1f cm from the root of its tail\n", (unsigned long long)Ent.m_Value, 100 * Tr.m_TailOut.m_Miss, int(Tr.m_TailOut.m_Phase), 100 * Far.Length()); L.m_bGuide = false; return false; }
                std::printf("[AnimHang] entity 0x%llX: has it, after %.2f s; the branch %.1f cm from the root of its tail, %.1f cm of tail\n", (unsigned long long)Ent.m_Value, N.m_T, 100 * Far.Length(), 100 * N.m_Long); std::fflush(stdout);
                N.m_Phase = hang_now::HANGS; N.m_T = 0; N.m_V = L.m_GuideVel; if (const auto Bi = m_HangBodies.find(Ent.m_Value); Bi != m_HangBodies.end()) N.m_C = MiddleOf(Bi->second, Body.m_TailHold); N.m_MidUp = Rw * N.m_C * Sc; N.m_AtWas = N.m_Mid = At + N.m_MidUp; A.m_bDown = true; A.m_FallV = A.m_DownAt = xmath::fvec3(0, 0, 0); return true;
            }
            // (the capsule goes with the middle of the body, standing: letting go, that is what falls, and it turns over about it)
            if (!A.m_bDown) { L.m_bGuide = false; Why = N.m_Phase == hang_now::LETS_GO ? "lets go" : "lost it"; return false; }
            if (A.m_DownAt.LengthSq() > 0) { const auto V = (N.m_Mid - N.m_AtWas) * (1 / Dt); if (N.m_T > 2.5f * Dt) N.m_V = N.m_V + (V - N.m_V) * (1 - std::exp(-Dt / 0.04f)); N.m_AtWas = N.m_Mid; L.m_GuideAt = N.m_Mid - N.m_MidUp - N.m_From; L.m_GuideVel = N.m_V; }
            if (bLetGo && N.m_Phase == hang_now::HANGS) N.m_Phase = hang_now::LETS_GO; return true;
        }
        void Use(const xecs::component::entity& Ent, animation& A, const xmath::fvec3& Capsule, const xmath::fquat& Rp, xlioncore::locomotion* pLoco, const xanimation::skeleton_data* pBody, xlioncore::transform* pT, float Dt, const xlioncore::game::input* pIn, const xanim_package::anim_package* pPkg) noexcept
        {
            const auto It = m_Uses.find(Ent.m_Value); if (It == m_Uses.end()) return; auto& U = It->second; U.m_bSeen = true; if (U.m_Ask.empty() && U.m_Phase == use_now::NONE) return;
            // (when it ends its steps end with it. Its last one, asked for 0.1 s more, stayed what the body is asked to do: against something that stood in the way it pushed on, and a fox's front swung 3 degrees there and back in one picture)
            const struct ends { use_now& m_U; xlioncore::locomotion* m_pLoco; bool m_bWas; ~ends() noexcept { if (m_bWas && m_pLoco && m_U.m_Phase == use_now::NONE) { m_pLoco->m_SteerT = 0; m_pLoco->m_Steer = m_pLoco->m_Move = xmath::fvec3(0, 0, 0); } } } Ends{ U, pLoco, U.m_Phase != use_now::NONE };
            const auto Say = [&](const char* What, float M) { std::printf("[AnimUse] entity 0x%llX: %s (%.2f m), %s hand, %.2f s\n", (unsigned long long)Ent.m_Value, What, M, U.m_Hand < 0 ? "no" : U.m_Hand == 2 ? "the tail as a" : U.m_Hand ? "second" : "first", U.m_T); std::fflush(stdout); };
            const auto Touch = [&](bool bOn) { if (U.m_Of) (void)findEntity(xecs::component::entity{ U.m_Of }, [&](handle& H) noexcept { if (bOn && !H.m_bOn) { ++H.m_Count; H.m_By = Ent.m_Value; } H.m_bOn = bOn; }); };
            // (UseTail, PutTail, DropTail: the same with its tail, whatever its mouth or its hands have)
            if (U.m_Phase == use_now::NONE) { const auto e = U.m_Ask.find(' '), n = e == std::string::npos ? U.m_Ask.size() : e; U.m_bTail = n > 4 && U.m_Ask.compare(n - 4, 4, "Tail") == 0; if (U.m_bTail) U.m_Ask.erase(n - 4, 4); }
            const bool bTail = U.m_bTail; auto& Carried = CarryOf(bTail); auto& Holds = bTail ? m_Poser.m_TailHolds : m_Poser.m_Holds; auto& Reaches = bTail ? m_Poser.m_TailReaches : m_Poser.m_Reaches;
            const auto Ci = Carried.find(Ent.m_Value); auto* pC = Ci != Carried.end() ? &Ci->second : nullptr; if (pC && !pC->m_bGot) return;
            const auto Stop = [&](const char* Why, float M)
            {
                Say(Why, M); if (U.m_Phase == use_now::ON) Touch(false); if (U.m_bHinge || U.m_bLatch) if (const auto Hi = m_Handles.find(U.m_Of); Hi != m_Handles.end()) (void)Rests(Hi->second);
                if (U.m_bPut && pC && pC->m_bLand) { pC->m_bLand = false; Holds[Ent.m_Value] = { pC->m_Of ^ (1ull << 61), pC->m_Place, true }; }       // (not put down after all: carried on)
                if (U.m_bLook) A.m_LookAtWeight = 0; Reaches.erase(Ent.m_Value); U = {};
            };
            if (const auto Ni = m_Hangs.find(Ent.m_Value); Ni != m_Hangs.end())
            {   // (on its way up, or hanging: asked for anything else, it lets go)
                const char* Why = "the branch is gone"; const auto Hi = m_Handles.find(U.m_Of); if (Hi == m_Handles.end() && Ni->second.m_Phase == hang_now::HANGS) U.m_Ask = "DropTail"; const bool bLetGo = !std::exchange(U.m_Ask, {}).empty(); if (!pLoco || !pT || !pBody || Dt <= 0) return;
                if (const std::uint64_t Of = Hi != m_Handles.end() ? Hi->second.m_Thing : 0) Handles(Ent, Of, 0.5); Ni->second.m_Thing = Hi != m_Handles.end() ? Hi->second.m_Thing : 0; const auto Was = Ni->second.m_Phase; const bool bOn = HangOn(Ent, A, Ni->second, Hi != m_Handles.end() ? Hi->second.m_At : Ni->second.m_At, Capsule, Rp * pT->m_Rotation, *pLoco, *pBody, pT->m_Scale.m_X, Dt, bLetGo, Why);
                U.m_T += Dt; if (bOn && Was != hang_now::HANGS && Ni->second.m_Phase == hang_now::HANGS) { Touch(true); Say("hangs from it", 0); U.m_T = 0; } if (Ni->second.m_Phase == hang_now::LETS_GO) Reaches.erase(Ent.m_Value);
                if (!bOn) { U.m_Phase = use_now::ON; m_Hangs.erase(Ni); m_Poser.m_Tracks[Ent.m_Value].m_Gather = 0; Stop(Why, 0); } return;
            }
            if (!pLoco || !pT || !pBody || !Takes(*pBody, bTail) || Dt <= 0) { if (U.m_Phase != use_now::NONE) Stop("cannot use anything", 0); U = {}; return; }
            xanimation::mouth_habit Habit; if (const auto Mi = m_Match.find(pPkg); Mi != m_Match.end()) Habit = Mi->second.m_Mouth; m_Poser.m_Tracks[Ent.m_Value].m_MouthHabit = Habit; const float Front = FrontOf(*pBody, bTail);
            const float Sc = pT->m_Scale.m_X; const auto Body = Capsule + RootOffsetOf(A); const auto Fw = Rp * (pT->m_Rotation * xmath::fvec3(0, 0, 1)); const float Yaw = std::atan2(Fw.m_X, Fw.m_Z);
            // (where it stands for a place: with a hand or a mouth facing it, with a tail its back to it. Side: the one way to come to it from, as the yaw that faces it; Faces: that yaw for a stand)
            struct stand : xanimation::reach_stand { float m_Faces = 0, m_Aside = 0; };
            // (its hind feet are not where the thing is, nor where it goes to: a paw was put on the bucket, and the hips it lifted took the tail out of reach. HindOn: whether they are, standing so)
            const auto HindOn = [&](const xmath::fvec3& At, float Face) -> bool
            {
                const auto& T = pBody->m_TailHold; const auto Q = Spun(Face); const auto Mid = At + Q * T.m_HindMid * Sc;
                if (U.m_bPut) { const auto D = Q.ConjugateCopy() * (U.m_Put.m_At.m_At - Mid); return pC && std::hypot(std::max(0.0f, std::fabs(D.m_X) - T.m_HindHalf.m_X * Sc), std::max(0.0f, std::fabs(D.m_Z) - T.m_HindHalf.m_Z * Sc)) < std::max(pC->m_Half.m_X, pC->m_Half.m_Z); }
                const auto Hi = m_Handles.find(U.m_Of); if (Hi == m_Handles.end() || !Hi->second.m_Thing) return false; std::uint64_t In[8]; const int n = std::min(8, xlioncore::physics::OverlapShape(getGameMgr(), Mid, xlioncore::physics::query_shape::Box(T.m_HindHalf * Sc, Q), In, 8, true)); for (int i = 0; i < n; ++i) if (In[i] == Hi->second.m_Thing) return true; return false;
            };
            hang_now Hang; bool bHang = false;      // (a branch: how it leaps to it)
            const auto StandAt = [&](const xanimation::reach_place& G, unsigned Busy, const float* pSide) -> stand
            {
                stand X; if (bHang)
                {   // (before the branch, its back to it, on the side where it is; far enough for its head to pass)
                    static_cast<xanimation::reach_stand&>(X) = xanimation::StandForHang(pBody->m_TailHold, G, Body, Hang.m_Plan.m_Off, Sc, pSide); X.m_Faces = X.m_Yaw - 3.14159265f; return X;
                }
                if (bTail)
                {   // (it turns no further to it than it needs to, and as far as its hind feet need: chosen as it sets off)
                    const float a = pSide ? *pSide + 3.14159265f : 0.0f; xanimation::tail_params Pm; if (U.m_T > Dt) Pm.m_Aside = U.m_Aside;
                    for (const float Least = U.m_T > Dt ? Pm.m_Aside : 0.0f;; Pm.m_Aside -= 0.3f)
                    { const auto T = xanimation::StandForTail(pBody->m_TailHold, G, Body, Yaw, Sc, Pm, pSide ? &a : nullptr); static_cast<xanimation::reach_stand&>(X) = T; X.m_Faces = T.m_From - 3.14159265f; X.m_Aside = Pm.m_Aside; if (T.m_Hand < 0 || Pm.m_Aside - 0.3f < Least - 1e-3f || !HindOn(X.m_At, X.m_Yaw)) break; }
                    if (X.m_bHere && U.m_T <= Dt && HindOn(Body, Yaw)) X.m_bHere = false; return X;
                }
                auto To = G; xanimation::stand_params Ps; if (pSide) { Ps.m_Aside = 0; To.m_Out = xmath::fvec3(-std::sin(*pSide), 0, -std::cos(*pSide)); } static_cast<xanimation::reach_stand&>(X) = StandTo(*pBody, Habit, To, Body, Yaw, Sc, Busy, Ps); X.m_Faces = X.m_Yaw; return X;
            };
            if (U.m_Phase == use_now::NONE)
            {
                // (Use: a handle, by name or the nearest; Put: what it carries, on a place or before it; Drop; Act, the player's one button: what is at hand, and with nothing there what it carries is put down)
                const std::string Asked = std::exchange(U.m_Ask, {}); const bool bAct = Asked == "Act"; bool bPut = Asked.starts_with("Put"); const auto Sp = Asked.find(' '); const auto Name = Sp != std::string::npos ? std::string_view(Asked).substr(Sp + 1) : std::string_view{}; U.m_T = 0; U.m_Hand = -1;
                if ((bPut || Asked == "Drop") && !pC) { Say("has nothing in its hand", 0); U = {}; return; }
                if (Asked == "Drop") { Say("lets it fall", 0); const auto Chest = Body + xmath::fvec3(0, 1.2f * Sc, 0); Handles(Ent, pC->m_Thing, 1.0); LetGo(*pC, false, &Chest);      // (it falls past the legs of who had it: let go at a run, a bucket hit his own thigh at 3 m/s)
                    Holds.erase(Ent.m_Value); Carried.erase(Ent.m_Value); U = {}; return; }
                U.m_Of = HandleFor(Ent.m_Value, Name, Body, Yaw, (bAct || bPut ? 1.5f : 3.0f) * Sc, bPut, bTail); if (!U.m_Of && bAct && pC) bPut = true;
                if (!U.m_Of && (!bPut || !Name.empty())) { Say("there is nothing free to use", 0); U = {}; return; }
                if (const auto Hi = m_Handles.find(U.m_Of); Hi != m_Handles.end() && Hi->second.m_Kind == handle_kind::TAKE && hasComponents<xlioncore::static_tag>(xecs::component::entity{ Hi->second.m_Thing })) { Say("cannot take it: it is Static", 0); U = {}; return; }
                if (bPut || (U.m_Of && m_Handles.find(U.m_Of)->second.m_Kind == handle_kind::PLACE))
                {   // (where it goes, once: turned to the body as it was when it was picked up, its lowest point on the ground there. So the hand comes to it as it came then)
                    const auto Hi = m_Handles.find(U.m_Of); xmath::fvec3 Spot(0, 0, 0); float Face = Yaw, Faces = Yaw + (bTail ? 3.14159265f : 0.0f); const int h = pC->m_Hand;
                    if (Hi != m_Handles.end()) { Spot = Hi->second.m_At.m_At; xanimation::reach_place To; To.m_At = Spot + xmath::fvec3(0, pC->m_Below + (pC->m_QTake * pC->m_HOff).m_Y, 0); To.m_Out = Hi->second.m_At.m_Out; if (bTail) { To.m_Grip = pC->m_Place.m_Grip * Sc; To.m_Out = pC->m_QTake * pC->m_HTurn * xmath::fvec3(0, 0, 1); To.m_Bar = {}; } const auto St = StandAt(To, ~(1u << h), nullptr); Face = St.m_Yaw; Faces = St.m_Faces; }
                    else if (!SpotFor(Ent, *pC, *pBody, Habit, Body, Yaw, Sc, Spot, bTail)) { Say("there is no room to put it down", 0); U = {}; return; }
                    // (a tail turned it round as it lifted it: it is put down as it hangs now)
                    float By = Face - pC->m_Yaw; if (bTail) { const auto D = (pC->m_Q * pC->m_QTake.ConjugateCopy()).NormalizeCopy(); By = Face - Yaw + 2 * std::atan2(D.m_Y, D.m_W); }
                    pC->m_DestQ = (Spun(By) * pC->m_QTake).NormalizeCopy(); pC->m_DestP = Spot + xmath::fvec3(0, pC->m_Below, 0); auto& G = U.m_Put; G.m_Kind = handle_kind::PLACE; G.m_At.m_At = pC->m_DestP + pC->m_DestQ * pC->m_HOff; const auto Hq = pC->m_DestQ * pC->m_HTurn;
                    G.m_At.m_Out = Hq * xmath::fvec3(0, 0, 1); G.m_At.m_Bar = Hq * xmath::fvec3(0, 1, 0); G.m_At.m_With = xanimation::reach_with::PALM; G.m_At.m_Grip = pC->m_Place.m_Grip * Sc; G.m_At.m_bHeld = true; G.m_At.m_Hand = (pC->m_DestQ * pC->m_Turn.ConjugateCopy()).NormalizeCopy();
                    U.m_bPut = true; U.m_Hand = h; U.m_Side = Faces - (std::hypot(G.m_At.m_Out.m_X, G.m_At.m_Out.m_Z) > 0.5f ? std::atan2(-G.m_At.m_Out.m_X, -G.m_At.m_Out.m_Z) : 0.0f);
                }
                U.m_Phase = use_now::WALK; U.m_bButton = pLoco->m_bButtonAct; U.m_Near = 1e9f; U.m_Still = U.m_Away = 0; U.m_Ahead = 9; U.m_bTurnFirst = false; U.m_bStep = false; U.m_Yaw = Yaw; if (A.m_LookAtWeight <= 0 && !bTail) U.m_bLook = true;
            }
            const auto Hit = m_Handles.find(U.m_Of); if (U.m_bPut ? pC == nullptr : Hit == m_Handles.end()) { Stop("the handle is gone", 0); return; } const auto& H = U.m_bPut ? U.m_Put : Hit->second; const bool bFirst = U.m_T == 0; U.m_T += Dt;
            if (A.m_bDown || A.m_bTrav || A.m_bPair || A.m_Fight != animation::fight::NONE || pLoco->m_bAir) { Stop("lets go: the body has something else to do", 0); return; }
            // (the side it comes from is chosen once, as it sets off: chosen again on the way, from a body that is beside its own shoulder, it went round a thing on the floor. It turns with the handle, as a door does)
            const bool bSide = std::hypot(H.m_At.m_Out.m_X, H.m_At.m_Out.m_Z) > 0.5f; const float Turned = bSide ? std::atan2(-H.m_At.m_Out.m_X, -H.m_At.m_Out.m_Z) : 0.0f; auto From = H.m_At;
            // (behind the door its handle is on: the door is as solid as any, and the way goes round it. It gave way to its user from 2 m on, and who came from behind walked through it, shut, 2026-12-30)
            const bool bBehind = !U.m_bPut && !U.m_bThrough && bSide && H.m_Kind == handle_kind::HOLD && U.m_Phase == use_now::WALK && (Body - H.m_At.m_At).Dot(H.m_At.m_Out) < 0 && xlionrender::DoorRoom();
            if (H.m_Thing && !U.m_bPut && !bBehind && (H.m_At.m_At - Body).Length() < 2.0f * Sc) Handles(Ent, H.m_Thing, 0.5);
            if (U.m_bHinge && U.m_Phase == use_now::ON) if (const auto J = xlioncore::physics::HingeOf(getGameMgr(), xecs::component::entity{ H.m_Thing }); J.m_bThere)
            {   // (the feet go to where the handle will be: a drawer that comes to it needs the room it stands in)
                const auto Arm = HingeArm(J, H.m_At.m_At); const float r = J.m_bSlide ? 1.0f : std::max(0.05f, Arm.Length()), Left = (U.m_To - J.m_At) * r; const auto Way = J.m_bSlide ? J.m_Axis : J.m_Axis.Cross(Arm) * (1 / r); From.m_At = From.m_At + Way * std::clamp(Left, -0.15f * Sc, 0.15f * Sc);
            }
            if (H.m_Kind == handle_kind::HANG && !U.m_bPut)
            {
                bHang = true; const std::string Why = !bTail ? "only a tail hangs, so far" : PlanFor(Ent, *pBody, H.m_At, Body.m_Y, Sc, Hang, bFirst); if (!Why.empty()) { Stop(Why.c_str(), H.m_At.m_At.m_Y - Body.m_Y); return; }
            }
            const float Side0 = U.m_Side + Turned; auto X = StandAt(From, U.m_Hand < 0 ? (pC ? 1u << pC->m_Hand : 0u) : ~(1u << U.m_Hand), U.m_Hand < 0 ? nullptr : &Side0); if (X.m_Hand < 0) { Stop(bTail ? "its tail cannot hold that" : "no hand is free", 0); return; }
            if (bTail && bFirst && !U.m_bPut && H.m_Kind == handle_kind::PRESS) { Stop("a tail cannot press a button", 0); return; }
            if (bTail && bFirst && U.m_bPut) U.m_Aside = X.m_Aside;
            if (bTail && bFirst && !U.m_bPut && !bHang && H.m_At.m_Out.m_Y > 0.7f) if (const float Under = H.m_At.m_Grip + 2 * pBody->m_TailHold.m_Thick * Sc; xlioncore::physics::CastShapeClosest(getGameMgr(), H.m_At.m_At, xlioncore::physics::query_shape::Sphere(0.005f * Sc), xmath::fvec3(0, -Under, 0), H.m_Thing, true).m_bHit)
            { Stop("there is no room for its tail under it", Under); return; }       // (a tail goes round the under side of what is offered upward: a bucket's handle, not a stick that lies on the floor)
            if (U.m_Hand < 0) { U.m_Hand = X.m_Hand; U.m_bStep = bHang || !X.m_bHere; U.m_Side = X.m_Faces - Turned; U.m_Aside = X.m_Aside; Say(U.m_bStep ? "walks to a handle" : "a handle is in reach", X.m_Way); }
            if (U.m_bPut && bFirst) { U.m_bStep = !X.m_bHere || std::hypot(H.m_At.m_At.m_X - Body.m_X, H.m_At.m_At.m_Z - Body.m_Z) < (Front - 0.02f) * Sc + std::max(pC->m_Half.m_X, pC->m_Half.m_Z); Say(U.m_bStep ? "walks to put it down" : "puts it down here", X.m_Way); }
            // (a doorway is known as one before it comes up to it: it stands there as near as ever, and the door does not wait)
            if (bFirst && !bTail && !U.m_bPut && !pBody->m_Mouth.valid() && H.m_Kind == handle_kind::HOLD && xlionrender::DoorRoom()) if (const auto J = xlioncore::physics::HingeOf(getGameMgr(), xecs::component::entity{ H.m_Thing }); J.m_bThere)
            U.m_bNarrow = Doorway(J, X.m_At - xmath::fvec3(std::sin(X.m_Yaw), 0, std::cos(X.m_Yaw)) * (0.14f * Sc), Sc, Ent.m_Value);
            if (U.m_bStep)
            {   // (it stands where there is room for its body: before a table, not in it; off the door it opens; not where it puts the thing. The side it comes from is chosen for that as it sets off; how far off it stands, again when the handle has moved)
                const bool bLeaf = !bTail && !pBody->m_Mouth.valid() && !U.m_bPut && !U.m_bNarrow && H.m_Kind == handle_kind::HOLD && xlionrender::DoorRoom() && (U.m_bHinge || xlioncore::physics::HingeOf(getGameMgr(), xecs::component::entity{ H.m_Thing }).m_bThere);      // (from the first step on: come up as near as to a wall, it had the door in its knee as it began to move)
                if ((H.m_At.m_At - U.m_BackAt).Length() > (bLeaf ? 0.02f : 0.05f) * Sc)
                {
                    std::uint64_t Own = 0; (void)findEntity(Ent, [&](const xlioncore::transform&, const xecs::component::parent* p) noexcept { if (p) Own = p->m_Value.m_Value; }); const bool bHand = !pBody->m_Mouth.valid(); const float Hip = pBody->m_Mouth.m_Body.m_Hip * Sc, Long = FrontOf(*pBody) * Sc, Off = bTail ? 1.0f : -1.0f;
                    // (Wide: a person who walks carries the skull 25 cm ahead of its middle, and a knee swings as far. Beside a door that swings with it, 32 cm put the head 2 cm and the knee 8 cm into the leaf, 2026-12-29)
                    // (the door itself moves, so it is not among what stands: it is asked for by name)
                    float Wide = bLeaf ? 0.46f : 0.32f;        // (an animal: a box from its hips to its front, over what it steps on)
                    const bool bComing = U.m_Phase != use_now::ON; const std::uint64_t Its = bComing && !U.m_bPut ? H.m_Thing : 0;
                    const auto Room = [&](const xanimation::reach_stand& Y, float& Back)
                    {
                        const auto Man = xlioncore::physics::query_shape::Capsule(xmath::fvec3(0, 0.7f, 0) * Sc, xmath::fvec3(0, 1.3f, 0) * Sc, Wide * Sc);
                        const auto D = H.m_At.m_At - Y.m_At; const float Least = U.m_bPut ? std::max(0.0f, Front * Sc + std::max(pC->m_Half.m_X, pC->m_Half.m_Z) - std::hypot(D.m_X, D.m_Z)) : bComing ? 0.0f : U.m_BackThing;
                        // (an animal's head as it carries it wants room too: a fox stood where its bowed neck reached a button on a post, and as the neck straightened its nose went 5 cm into the post and the whole body was
                        //  pushed back 8 cm. No farther than its neck reaches well: where there is no such place, the nearest one with room for its trunk)
                        const auto Tk = m_Poser.m_Tracks.find(Ent.m_Value); const bool bNose = !bHand && !bTail && !bHang && Tk != m_Poser.m_Tracks.end() && Tk->second.m_nSolid == int(xanimation::long_part::COUNT); float Near = -1;
                        for (float s = Least; s <= Least + 0.6f * Sc && (Near < 0 || s <= Near + 0.3f * pBody->m_Mouth.m_Length * Sc); s += (bLeaf ? 0.01f : 0.05f) * Sc)
                        {
                            const auto Trunk = bHand ? Man : xlioncore::physics::query_shape::Box(xmath::fvec3(0.17f * Hip, 0.35f * Hip, 0.5f * Long), Spun(Y.m_Yaw)); const auto Mid = bHand ? xmath::fvec3(0, 0, Off * s) : xmath::fvec3(0, 0.7f * Hip, 0.5f * Long + Off * s);
                            std::uint64_t In[8]; const int n = std::min(8, xlioncore::physics::OverlapShape(getGameMgr(), Y.m_At + Spun(Y.m_Yaw) * Mid, Trunk, In, 8, true)); bool bRoom = true; for (int i = 0; i < n; ++i) bRoom = bRoom && !Stands(In[i], Ent.m_Value, Own) && (!Its || In[i] != Its) && !(bLeaf && In[i] == H.m_Thing);
                            if (bRoom && Near < 0) Near = s;
                            if (bRoom && !(bNose && HeadMeets(Tk->second, Y.m_At + Spun(Y.m_Yaw) * xmath::fvec3(0, 0, Off * s), Spun(Y.m_Yaw), xmath::fvec3(0, 0, 0), Sc, 0, 0, 0, Ent.m_Value, Own))) { Back = s; return true; }
                        }
                        Back = Near >= 0 ? Near : Least; return Near >= 0;
                    };
                    U.m_BackAt = H.m_At.m_At;
                    if (bHang)
                    {   // (this side of the branch, or the other where there is something in the way)
                        float Back = 0; if (bFirst && !(Room(X, Back) && Back < 1e-3f)) { const float Side = U.m_Side + 3.14159265f; if (const auto Y = StandAt(From, ~0u, &Side); Room(Y, Back) && Back < 1e-3f) { U.m_Side = Side; X = Y; } else { Stop("there is no room to leap to it", X.m_Way); return; } }
                    }
                    else if (bFirst && !U.m_bPut)
                    {
                        float Best = 1e9f; const float Was = U.m_Side;
                        for (;; Wide = 0.32f)
                        {
                        for (const float a : { 0.0f, 0.26f, -0.26f, 0.52f, -0.52f, 0.79f, -0.79f, 1.05f, -1.05f, 1.57f, -1.57f, 2.1f, -2.1f })
                        {
                            const float Side = Was + a; if ((bSide && a != 0 && std::fabs(std::remainder(Side, 6.2831853f)) > 0.7f) || 0.25f * Sc * std::fabs(a) >= Best) continue; const float At = Side + Turned; float Back = 0;
                            const auto Y = StandAt(From, ~(1u << U.m_Hand), &At); if (Y.m_Hand < 0 || !Room(Y, Back)) continue; if (const float c = Back + 0.25f * Sc * std::fabs(a); c < Best) { Best = c; U.m_Side = Side; U.m_Back = Back; U.m_Aside = Y.m_Aside; X = Y; }
                        }
                        if (Best < 1e8f || Wide < 0.33f) break;
                        }
                    }
                    else if (!Room(X, U.m_Back) && bLeaf && U.m_Phase == use_now::ON) { U.m_bNarrow = true; U.m_BackThing = U.m_Back = 0; U.m_BackAt = xmath::fvec3(1e9f, 0, 0); }      // (in a doorway there is no such room: it goes along as near as an upright body fits, and the door does not wait)
                    if (bComing) U.m_BackThing = U.m_Back;
                }
                X.m_At = X.m_At + xmath::fvec3(std::sin(X.m_Yaw), 0, std::cos(X.m_Yaw)) * (bTail ? U.m_Back : -U.m_Back); X.m_Way = std::hypot(X.m_At.m_X - Body.m_X, X.m_At.m_Z - Body.m_Z);
                // (SHUTTING A DOOR IN A DOORWAY FROM THIS SIDE: the feet stay ahead of the leaf. Where the leaf is at an angle t from shut, a body at a along the shut door is clear of it while it stands no further out than
                // a tan t less its half width over cos t: so it steps into the doorway to take the handle and steps back out as the door comes, and the door waits for it (X.m_Way). It stood still inside the sweep, and the leaf
                // it pulled came into its head, 9 to 12 cm (records/2026-12-30_door_basics.md). Along the door it stays in the middle of the opening, clear of both posts)
                if (U.m_bNarrow && !bTail && !U.m_bPut && !pBody->m_Mouth.valid() && H.m_Kind == handle_kind::HOLD && xlionrender::DoorDance()) if (const auto J = xlioncore::physics::HingeOf(getGameMgr(), xecs::component::entity{ H.m_Thing }); J.m_bThere && !J.m_bSlide)
                {
                    const float Low = J.m_bLimit ? J.m_Low : -1.5708f, High = J.m_bLimit ? J.m_High : 1.5708f, Shut = std::clamp(0.0f, Low, High), To = U.m_bHinge ? U.m_To : Shut;
                    const bool bShuts = U.m_bHinge ? std::fabs(U.m_To - Shut) < 0.05f : std::fabs(J.m_At - Shut) > 0.15f * std::max(std::fabs(Low), std::fabs(High));
                    const auto Arm = HingeArm(J, H.m_At.m_At); const float rh = Arm.Length(), Th = std::fabs(To - J.m_At);
                    const bool bPulls = J.m_Axis.Cross(Arm).Dot(Body - H.m_At.m_At) * (To - J.m_At) > 0;      // (only who pulls it to itself: who pushes it shut from the far side is behind the leaf, and was led back through the doorway, 110 cm)
                    if (bShuts && bPulls && rh > 0.1f * Sc && Th > 0.03f)
                    {
                        const auto Flat = [](xmath::fvec3 v) { v.m_Y = 0; const float l = v.Length(); return l > 1e-5f ? v * (1 / l) : v; };
                        const auto l = Flat(Arm), c = Flat(xanimation::details::AxisAngle(J.m_Axis, To - J.m_At) * Arm), n = Flat(l - c * l.Dot(c)); const auto D = X.m_At - J.m_Anchor;
                        const float t = std::min(Th, 1.2f), a = std::clamp(D.Dot(c), 0.45f * rh, 0.8f * rh), o = D.Dot(n), Most = [&] { const auto Hh = H.m_At.m_At - J.m_Anchor; for (const float Wd : { 0.42f, 0.3f }) { const float m = std::min(a * std::tan(t) - Wd * Sc / std::cos(t), 0.45f * Sc); if (Wd < 0.35f || std::hypot(Hh.Dot(c) - a, Hh.Dot(n) - m) < 0.6f * Sc) return m; } return 0.0f; }();      // (room for the head as it leans to the handle, 25 cm ahead of the hips, where the hand still reaches: with 30 cm the head was 4.8 cm in the leaf at 67 degrees)
                        if (o > Most && (Body - J.m_Anchor).Dot(n) < 0.6f * Sc)      // (who is in the room the door opens to is not led back through the doorway: it was, 110 cm, to pull it shut from there)
                        {
                            const auto Was = X.m_At; auto P = J.m_Anchor + c * a + n * Most; P.m_Y = X.m_At.m_Y; X.m_At = P; X.m_Yaw = std::atan2(H.m_At.m_At.m_X - P.m_X, H.m_At.m_At.m_Z - P.m_Z); X.m_Way = std::hypot(P.m_X - Body.m_X, P.m_Z - Body.m_Z);
                            if ((U.m_OutActs++ % 30) == 0) { std::printf("[AnimUse] entity 0x%llX: stands ahead of the leaf, %.0f cm back from where it would, the door %.0f degrees from shut (%d pictures)%c", (unsigned long long)Ent.m_Value, 100 * std::hypot(P.m_X - Was.m_X, P.m_Z - Was.m_Z), 57.3f * Th, U.m_OutActs, 10); std::fflush(stdout); }
                        }
                        // (SHUT BEHIND, from the room it opens to: who has gone through stands beyond the leaf's free edge, a little ahead of the handle as it comes round, so the leaf passes before it;
                        // it lets go at 30 degrees and the door swings shut by itself, as a person gives it a pull and walks on. Led back into the doorway it pulled the leaf through itself, its head 13 cm in it)
                        else if (bPulls && (Body - J.m_Anchor).Dot(n) >= 0.6f * Sc)
                        {
                            const auto Hd = Flat(H.m_At.m_At - J.m_Anchor); const float th = std::atan2(Hd.Dot(n), Hd.Dot(c)), ph = std::max(th - 0.25f, 0.45f), Rr = rh + 0.5f * Sc; const auto Was = X.m_At;
                            auto P = J.m_Anchor + (c * std::cos(ph) + n * std::sin(ph)) * Rr; P.m_Y = X.m_At.m_Y; X.m_At = P; X.m_Yaw = std::atan2(H.m_At.m_At.m_X - P.m_X, H.m_At.m_At.m_Z - P.m_Z); X.m_Way = std::hypot(P.m_X - Body.m_X, P.m_Z - Body.m_Z); U.m_bFarShut = true;
                            if ((U.m_OutActs++ % 30) == 0) { std::printf("[AnimUse] entity 0x%llX: stands beyond the leaf to shut it behind, %.0f cm from where it would, the door %.0f degrees from shut (%d pictures)%c", (unsigned long long)Ent.m_Value, 100 * std::hypot(P.m_X - Was.m_X, P.m_Z - Was.m_Z), 57.3f * Th, U.m_OutActs, 10); std::fflush(stdout); }
                        }
                    }
                }
            }
            // (COMING AT A RUN to a door in a doorway it stands 10 cm further off: braking from 3 m/s the body leans on, and its head went 4 cm and a knee 7.5 into the shut leaf, 33 cm ahead of its hips)
            if ((U.m_Phase == use_now::WALK || U.m_Phase == use_now::REACH) && U.m_PrevBody.m_X < 1e8f && Dt > 0) U.m_Came = std::max(U.m_Came, std::hypot(Body.m_X - U.m_PrevBody.m_X, Body.m_Z - U.m_PrevBody.m_Z) / Dt); U.m_PrevBody = Body;      // (how fast it came, from where its body was: the feet's own speed is written only while a clip leads)
            if (U.m_bNarrow && U.m_bStep && U.m_Phase != use_now::ON && H.m_Kind == handle_kind::HOLD && !bTail && !pBody->m_Mouth.valid() && xlionrender::DoorDance() && pLoco->m_ClipWalk > 0 && U.m_Came > 1.5f * pLoco->m_ClipWalk)
            { X.m_At = X.m_At - xmath::fvec3(std::sin(X.m_Yaw), 0, std::cos(X.m_Yaw)) * (0.1f * Sc); X.m_Way = std::hypot(X.m_At.m_X - Body.m_X, X.m_At.m_Z - Body.m_Z); }
            // (a door stands still for who comes to it, as if on its latch: its body had pushed it open before the hand was there)
            if (!U.m_bPut && H.m_Kind == handle_kind::HOLD && !U.m_bLatch && X.m_Way < 1.0f * Sc) if (const auto J = xlioncore::physics::HingeOf(getGameMgr(), xecs::component::entity{ H.m_Thing }); J.m_bThere)
            { U.m_bLatch = true; if (std::fabs(J.m_At) > (J.m_bSlide ? 0.02f : 0.04f)) (void)xlioncore::physics::DriveHinge(getGameMgr(), xecs::component::entity{ H.m_Thing }, 0, 200.0f * Sc * Sc * Sc * (J.m_bSlide ? 1.0f : std::max(0.05f, HingeArm(J, H.m_At.m_At).Length()))); }
            if (U.m_bLook) { A.m_LookAt = H.m_At.m_At; A.m_LookAtWeight = 1; }
            const auto By = xmath::fvec3(X.m_At.m_X - Body.m_X, 0, X.m_At.m_Z - Body.m_Z); const float Off = std::fabs(std::remainder(X.m_Yaw - Yaw, 6.2831853f));
            // (the player's stick, held away from it, takes the character back)
            if (U.m_bButton && pIn) { const xmath::fvec3 S(pIn->m_MoveWorld[0], 0, pIn->m_MoveWorld[1]), D(H.m_At.m_At.m_X - Body.m_X, 0, H.m_At.m_At.m_Z - Body.m_Z); U.m_Away = S.Length() > 0.4f && S.Dot(D) < 0.3f * S.Length() * D.Length() ? U.m_Away + Dt : 0.0f; if (U.m_Away > 0.15f) { Stop("lets go: the player walks away", X.m_Way); return; } }
            xmath::fvec3 V(0, 0, 0), Face(std::sin(U.m_bStep ? X.m_Yaw : U.m_Yaw), 0, std::cos(U.m_bStep ? X.m_Yaw : U.m_Yaw)); float Left = 0;
            // (it stands when it is there, or as near as it comes with something in the way: walking on against a wall, it stepped on the spot. Off again when the handle has gone 10 cm further)
            // (how near is near, and what is a last step: measured on people, and on animals as high. A small one has its share: a fox of 39 cm at the hips began to bow 8 cm before its place, a quarter of its neck and head, and went down until its shoulder was 9 cm over the ground)
            const float Sz = [&] { const auto It = m_Poser.m_Tracks.find(Ent.m_Value); return It != m_Poser.m_Tracks.end() && It->second.m_Size > 0 ? std::min(Sc, It->second.m_Size) : Sc; }();
            if (U.m_Rest >= 0 && X.m_Way > U.m_Rest + 0.1f * Sz) { U.m_Rest = -1; U.m_Near = X.m_Way; U.m_Still = 0; }
            float Long = X.m_Way; bool bWay = false;       // (how far it has to walk)
            if (U.m_bStep && U.m_Rest < 0 && X.m_Way > 0.03f * Sz)
            {
                const float Walk = pLoco->m_ClipWalk > 0 ? pLoco->m_ClipWalk : 1.2f * Sc; float Most = Walk; auto Go = By;
                // (round what stands in the way: asked again ten times a second from where it is, at a corner each time, so that nothing is kept but the point it goes to, which says the side it took. A fox shoved a bucket 2.4 m
                // before it to a ball behind it, and put its head 12 cm into a post)
                if (static const bool s_Straight = [] { const char* e = xlionrender::Env("XLION_ANIM_WAYROUND"); return e && *e == '0'; }(); !s_Straight && X.m_Way > 0.15f * Sz && !(U.m_Phase == use_now::ON && U.m_bHinge && U.m_bNarrow && xlionrender::DoorDance()))
                {
                    const auto Off2 = [&] { return std::hypot(U.m_WayAt.m_X - Body.m_X, U.m_WayAt.m_Z - Body.m_Z); };
                    if ((U.m_WayT -= Dt) <= 0 || (U.m_bRound && Off2() < 0.15f * Sz))
                    {
                        std::uint64_t Own = 0; (void)findEntity(Ent, [&](const xlioncore::transform&, const xecs::component::parent* p) noexcept { if (p) Own = p->m_Value.m_Value; }); const bool bWas = U.m_bRound; U.m_WayT = 0.1f;
                        const auto W = WayTo({ pBody, Ent.m_Value, Own, U.m_bPut || bBehind ? 0 : H.m_Thing, pC ? pC->m_Thing : 0, Body, Yaw, Sc, Walk }, X.m_At, bWas ? &U.m_WayTo : nullptr); const auto& P = W.m_Points;
                        if (P.empty() && bBehind) { U.m_bThrough = true; U.m_WayT = 0; }      // (in a wall, its only handle on the far side: no way round. It gives way, as it did)
                        else if (P.empty() && X.m_Way > 0.6f * Sz) { Stop("there is no way to it", X.m_Way); return; }
                        if (U.m_bRound = P.size() > 2; U.m_bRound)
                        {
                            std::size_t i = 1; while (i + 1 < P.size() && xanimation::details::FlatDist(P[0], P[i]) < 0.02f * Sz) ++i; U.m_WayTo = P[i]; if (!bWas) U.m_WayAt = P[i]; U.m_WayPace = W.m_Speed; U.m_WayLeft = 0; for (++i; i < P.size(); ++i) U.m_WayLeft += xanimation::details::FlatDist(P[i - 1], P[i]);
                        }
                        if (U.m_bRound != bWas) { U.m_Near = 1e9f; U.m_Still = 0; if (U.m_bRound) Say("goes round what stands in the way", Off2() + U.m_WayLeft); }
                    }
                    // (the corner it goes to moves a little each time it is asked: gone to at once, ten times a second, its direction came in steps of half a degree and shook a fox's head by 13 mm)
                    if (U.m_bRound) { const float k = 1.0f - std::exp(-Dt / 0.1f); U.m_WayAt.m_X += (U.m_WayTo.m_X - U.m_WayAt.m_X) * k; U.m_WayAt.m_Z += (U.m_WayTo.m_Z - U.m_WayAt.m_Z) * k; bWay = true; Long = std::max(X.m_Way, Off2() + U.m_WayLeft); Most = std::min(Walk, U.m_WayPace); Go = xmath::fvec3(U.m_WayAt.m_X - Body.m_X, 0, U.m_WayAt.m_Z - Body.m_Z); }
                }
                else U.m_bRound = false;
                const float v = std::min(Most, 3.0f * Long); V = Go * (v / std::max(1e-4f, Go.Length())); Left = Long / Walk + (Long < Walk / 3 ? 0.2f : 0.0f);      // (it slows over the last steps)
                // (an upright body whose clips do not go the way that is left, facing as it will stand: it walks there as it can, and turns round on the place. An animal that had turned its back for a branch swung its hips
                // from one side to the other, 160 degrees in 0.3 s, over the last steps backwards. The last 15 cm it goes on as it faces: the way there is no direction any more)
                const auto Mt = m_Match.find(pPkg); const bool bRound = pBody->m_Warp.m_Level <= 0 && Mt != m_Match.end() && !Mt->second.m_Map.m_Gaits.empty() && !Mt->second.m_Map.GoesTo(std::remainder(std::atan2(By.m_X, By.m_Z) - X.m_Yaw, 6.2831853f));
                // (with the hand on its way to it the feet may still go round a corner, the body stays turned to it: a player 40 cm from a cup turned 150 degrees away to walk round the table's corner, and took it behind the back)
                const bool bFaces = bWay && U.m_Phase != use_now::REACH;
                if (bFaces) Face = Go * (1.0f / std::max(1e-4f, Go.Length())); else if (X.m_Way > (bRound ? 0.15f : 0.9f) * Sz) Face = By * (1.0f / X.m_Way); else if (bRound) Face = Fw;
                // (the way there it walks as a player's stick makes it walk: no Face asked is "face where you go". Asked to face what it walked to, it was locked on to it, and a fox that had to turn round walked sideways
                // meanwhile, its legs across its body for 8 of 16 s, a front foot 20 cm in one picture)
                static const bool s_Faces = [] { const char* e = xlionrender::Env("XLION_ANIM_USEFACE"); return e && *e == '1'; }(); if (!s_Faces && (bFaces || X.m_Way > 0.9f * Sz))
                {
                    Face = xmath::fvec3(0, 0, 0); const float Ahead = std::fabs(std::remainder(std::atan2(Go.m_X, Go.m_Z) - Yaw, 6.2831853f)), To = Go.Length(), Len = xlionrender::TurnsByLength() ? pBody->m_Warp.carries() * Sc : 0.0f;
                    // (an animal goes where it faces, round a circle. What lies inside that circle it would walk round for ever: it turns to it on the spot first)
                    const auto Cm = xlionrender::ComesAbout() && Mt != m_Match.end() ? xanimation::ComeAbout(Len, v, v, Ahead, Walk, xlionrender::TurnFeet(Walk, Mt->second.m_Map.gait(1) * Sc)) : xanimation::coming_about{ .m_Speed = v, .m_Rate = xanimation::TurnsAt(Len, std::max(Walk, v), v) };
                    const float Round = Len > 0 && v > 0 ? 2.0f * Cm.m_Speed / std::max(0.1f, Cm.m_Rate) * std::sin(std::min(Ahead, 1.5708f)) : 0.0f;
                    if (U.m_bTurnFirst = Ahead > 0.35f && To < (U.m_bTurnFirst ? 1.5f : 1.0f) * Round; U.m_bTurnFirst) { V = xmath::fvec3(0, 0, 0); Face = Go * (1.0f / std::max(1e-4f, To)); }
                    // (and while it comes round to its way it gets on, though not nearer)
                    if (Ahead > 0.3f && Ahead < U.m_Ahead - 0.02f) { U.m_Ahead = Ahead; U.m_Near = Long; U.m_Still = 0; } else if (Ahead > U.m_Ahead + 0.3f) U.m_Ahead = Ahead;
                }
            }
            // (its place goes round with the door: that speed first, and what is left on top. By what is left alone the body trailed its place by 17 cm, and the door it pulled shut went into its head and its knee)
            const bool bWith = !bTail && !U.m_bNarrow && !pBody->m_Mouth.valid() && U.m_Phase == use_now::ON && U.m_bHinge && xlionrender::DoorRoom();
            if (bWith) if (const auto J = xlioncore::physics::HingeOf(getGameMgr(), xecs::component::entity{ H.m_Thing }); J.m_bThere)
            {
                if (U.m_HingeAt < 1e8f) U.m_HingeV += ((J.m_At - U.m_HingeAt) / Dt - U.m_HingeV) * (1.0f - std::exp(-Dt / 0.05f)); U.m_HingeAt = J.m_At; auto Pv = J.m_bSlide ? J.m_Axis * U.m_HingeV : J.m_Axis.Cross(HingeArm(J, X.m_At)) * U.m_HingeV; Pv.m_Y = 0;
                // (the place is where the handle will be, 15 cm ahead of it: over the last 15 it stands still already. With the thing's speed to its end the body went past it, and came back)
                Pv = Pv * std::clamp((std::fabs(U.m_To - J.m_At) * (J.m_bSlide ? 1.0f : std::max(0.05f, HingeArm(J, H.m_At.m_At).Length())) - 0.12f * Sc) / (0.06f * Sc), 0.0f, 1.0f);
                // (there is such a place, but it does not get there (0.6 s: it has to set off, and the door waits for it. After 0.25 the door it shut was in its head): then as in a doorway, straight on, as near as an upright body fits, and the door does not wait)
                U.m_Behind = X.m_Way > 0.2f * Sc ? U.m_Behind + Dt : 0.0f; if (U.m_bRound || U.m_Behind > 0.6f) { U.m_bNarrow = true; U.m_BackThing = U.m_Back = 0; U.m_BackAt = xmath::fvec3(1e9f, 0, 0); }
                V = V + Pv; const float Most = pLoco->m_ClipWalk > 0 ? pLoco->m_ClipWalk : 1.2f * Sc; if (const float l = V.Length(); l > Most) V = V * (Most / l);
                // (it steps or it stands. Led on at 6 to 10 cm a second, in a direction that wandered, the foot in the air swung round with it, 18 cm in one picture)
                U.m_bGoes = V.Length() > (U.m_bGoes ? 0.15f : 0.3f) * Sc; if (!U.m_bGoes) V = xmath::fvec3(0, 0, 0);
            }
            if (U.m_bPush && U.m_Phase == use_now::ON) { V = xmath::fvec3(0, 0, 0); Face = xmath::fvec3(0, 0, 0); }       // (it stands before the doorway and pushes, and does not turn: it turned round on the spot, 180 degrees and back, with the hand on the handle)
            pLoco->m_Steer = V; pLoco->m_SteerFace = Face; pLoco->m_SteerT = 0.1f; U.m_bAside = (!bWay || U.m_Phase == use_now::REACH) && X.m_Way <= 0.9f * Sz && V.LengthSq() > 0 && (U.m_bAside || V.Dot(Fw) < 0.9f * V.Length());      // (a small step back or to the side, to the end of it. At 60 degrees and more only, a fox came up to a stick at 47, its front swung round as it bowed, and its chest went 20 cm lower than for the same stick straight ahead)
            if (Long < U.m_Near - 0.01f * Sz) { U.m_Near = Long; U.m_Still = 0; } else U.m_Still += Dt;
            if (Off < U.m_Off - 0.02f) { U.m_Off = Off; if (U.m_Rest >= 0) U.m_Still = 0; } else if (U.m_Rest < 0) U.m_Off = 1e9f;       // (it stands there and turns: nothing is in its way)
            // (a mouth is at the front of a long body: what is left to turn, its front has still to go to the side. A fox began to bow 20 degrees off, and its chest swung 19 cm over front feet that stood already)
            const bool bMouth = !bTail && pBody->m_Mouth.valid(), bThere = !U.m_bStep || (X.m_Way < 0.08f * Sz && Off < (bMouth ? 0.12f : 0.35f)); const float Need = xanimation::ReachTime(0.6f * LimbOf(*pBody, U.m_Hand), LimbOf(*pBody, U.m_Hand), xanimation::reach_params{}.m_Pace) * std::sqrt(Sc);
            const bool bStuck = U.m_Still > 0.8f && !bThere;        // (something is in the way: from here, if the body can make up for it)
            if (U.m_Rest < 0 && (bStuck || X.m_Way < 0.03f * Sz)) U.m_Rest = X.m_Way;
            auto& Tr = m_Poser.m_Tracks[Ent.m_Value];
            if (bHang)
            {   // (there, and turned to it: it leaps)
                if (bStuck && X.m_Way > 0.15f * Sz) { Stop("cannot get there", X.m_Way); return; } if (!((U.m_Rest >= 0 || X.m_Way < 0.04f * Sz) && Off < 0.15f)) return;
                Say("leaps to it", X.m_Way); U.m_Phase = use_now::ON; U.m_T = 0; Reaches[Ent.m_Value] = { U.m_Of, H.m_At }; Reaches[Ent.m_Value].m_bHang = true; Reaches[Ent.m_Value].m_Time = Hang.m_Plan.m_Time + 0.3f * std::sqrt(Sc); m_Hangs[Ent.m_Value] = Hang; return;
            }
            if (U.m_Phase == use_now::WALK && (bThere || bStuck || (Left < 0.5f * Need && Off < (bMouth ? 0.12f : 0.6f))))
            {   // (the hand goes while the last steps are walked: people do not wait for the feet)
                if (bStuck && X.m_Way > 0.6f * Sz) { Stop("cannot get there", X.m_Way); return; }
                U.m_Phase = use_now::REACH; if (U.m_bPut) { Holds[Ent.m_Value] = { pC->m_Of ^ (1ull << 62), H.m_At }; pC->m_bLand = true; } else { if (!bTail) Tr.m_ReachBusy = ~(1u << U.m_Hand); Reaches[Ent.m_Value] = { U.m_Of, H.m_At }; } Say("reaches", X.m_Way); U.m_Still = 0;
            }
            else if (U.m_Phase == use_now::REACH)
            {
                const auto& O = bTail ? Tr.m_TailOut : U.m_bPut ? Tr.m_HoldOut : Tr.m_ReachOut; const bool bOn = O.m_Phase == xanimation::reach_phase::ON && O.m_Miss < 0.02f * Sz;
                if (bOn && U.m_bPut)
                {   // (it stands: the hand opens and goes)
                    Say("has put it down", X.m_Way); Handles(Ent, pC->m_Thing, 1.0); pC->m_P = pC->m_DestP; pC->m_Q = pC->m_DestQ; LetGo(*pC, true); Holds.erase(Ent.m_Value); Carried.erase(Ent.m_Value); if (U.m_bLook) A.m_LookAtWeight = 0; U = {}; return;
                }
                if (bOn && H.m_Kind == handle_kind::TAKE)
                {   // (the hand is round it: it goes along from here - CarryThings, after this frame's pose)
                    Touch(true); carry_now C; C.m_Of = U.m_Of; C.m_Thing = H.m_Thing; C.m_Hand = U.m_Hand; C.m_Yaw = Yaw; xlioncore::physics::carried_body I; C.m_bBody = xlioncore::physics::CarryBody(getGameMgr(), xecs::component::entity{ H.m_Thing }, true, {}, xmath::fquat::fromIdentity(), {}, {}, &I);
                    if (C.m_bBody) if (const float Own = WeighsOf(Ent.m_Value); Own > 0 && (TotalKg(Ent.m_Value) + I.m_Kg - Own) / Own > CarriesOf(A, *pBody))
                    {   // (too heavy for it: the hand was round it, it does not come up)
                        (void)xlioncore::physics::CarryBody(getGameMgr(), xecs::component::entity{ H.m_Thing }, false); Stop("too heavy to lift", I.m_Kg); return;
                    }
                    Say("takes it", X.m_Way);
                    if (C.m_bBody) { C.m_Below = I.m_Below; C.m_Half = I.m_Half; C.m_Kg = I.m_Kg; } else { const auto P = DrawnOf(H.m_Thing).m_Position; if (const auto G = xlioncore::physics::CastRayClosest(getGameMgr(), P, xmath::fvec3(0, -0.6f, 0), true); G.m_bHit) C.m_Below = P.m_Y - G.m_Point.m_Y; }
                    Carried[Ent.m_Value] = C; if (U.m_bLook) A.m_LookAtWeight = 0; U = {}; return;
                }
                if (bOn) { U.m_Phase = use_now::ON; U.m_Still = 0; Touch(true); Say(H.m_Kind == handle_kind::HOLD ? "holds it" : "touches it", X.m_Way); U.m_Away = 0; U.m_T = 0; if (H.m_Kind == handle_kind::HOLD) HingeAsked(U, H, Body); }
                else if (O.m_Phase == xanimation::reach_phase::ON && (bThere || U.m_Still > 0.8f) && (U.m_Late += Dt) > (pBody->m_Reach.valid() ? 0.0f : 1.0f)) { Stop("cannot reach it", O.m_Miss); return; }      // (an animal's back, bent as it came, takes that long to be straight)
            }
            else if (U.m_Phase == use_now::ON && U.m_bHinge)
            {   // (opening: the hand goes as fast as a hand does, slower as the end comes, when the feet are behind and when it comes short (a tail has no shoulder that gives: the door was 2 cm off it as it set off), and as hard as a person can; the feet come after it)
                const auto J = xlioncore::physics::HingeOf(getGameMgr(), xecs::component::entity{ H.m_Thing }); const float Left = U.m_To - J.m_At, Far = std::fabs(Left), r = J.m_bSlide ? 1.0f : std::max(0.05f, HingeArm(J, H.m_At.m_At).Length()), Done = J.m_bSlide ? 0.01f : 0.03f;
                U.m_Rest = -1; if (Far < U.m_Least - 0.2f * Done) { U.m_Least = Far; U.m_Stuck = 0; } else U.m_Stuck += Dt;
                if (U.m_bFarShut && J.m_bThere && Far < 0.5f && Far >= Done) { m_Swings[H.m_Thing] = { U.m_Of, U.m_To, std::min(0.8f * std::sqrt(Sc), 0.05f + 3.0f * U.m_T) / r, r }; auto Pl = H.m_At; auto Ou = H.m_At.m_At - J.m_Anchor; Ou.m_Y = 0; Ou = Ou * (1 / std::max(1e-4f, Ou.Length())); const auto Of = U.m_Of; Stop("lets it swing shut", J.m_At);
                    Pl.m_At = Pl.m_At + Ou * (0.3f * Sc); Pl.m_Out = {}; Pl.m_Bar = {}; Pl.m_Grip = 0; Pl.m_bHeld = false; Pl.m_Hand = { 0, 0, 0, 0 }; Reaches[Ent.m_Value] = { Of ^ (1ull << 58), Pl }; m_HandBack[Ent.m_Value] = Clock() + 0.8; }      // (the hand that let go comes back out past the leaf's free edge, as a person's does, and only then down: going straight back it was where the leaf came, which bounced off it at 12 degrees)
                else if (U.m_bPush && J.m_bThere)
                {   // (as far as the arm goes. Held on to all the way round, it was drawn into the doorway after the door, and its head was 10 cm in the leaf)
                    const float v = std::min(0.8f * std::sqrt(Sc), 0.05f + 3.0f * U.m_T) / r;
                    if (Far < Done) Stop("has moved it", J.m_At); else if (Tr.m_ReachOut.m_Miss > 0.015f * Sc || U.m_Stuck > 0.8f) { m_Swings[H.m_Thing] = { U.m_Of, U.m_To, v, r }; Stop("gives it a push", J.m_At); }
                    else (void)xlioncore::physics::DriveHinge(getGameMgr(), xecs::component::entity{ H.m_Thing }, std::copysign(std::min(v, (3.0f * Far + 0.1f * Done)), Left), 200.0f * Sc * Sc * Sc * r);
                }
                else if (!J.m_bThere) Stop("it came off", 0); else if (Far < Done) Stop("has moved it", J.m_At); else if (U.m_Stuck > 0.8f) Stop("it does not move further", J.m_At);
                else (void)xlioncore::physics::DriveHinge(getGameMgr(), xecs::component::entity{ H.m_Thing }, std::copysign(std::min({ 0.8f * std::sqrt(Sc) / r, 3.0f * Far + 0.1f * Done, (0.05f + 3.0f * U.m_T) / r }) * std::clamp(1.0f - (X.m_Way - (bWith && !U.m_bNarrow ? 0.06f : 0.15f) * Sc) / ((bWith && !U.m_bNarrow ? 0.16f : 0.35f) * Sc), 0.0f, 1.0f) * std::clamp(1.0f - (bTail ? Tr.m_TailOut : Tr.m_ReachOut).m_Miss / ((bTail ? 0.008f : 0.03f) * Sc), 0.0f, 1.0f), Left), 200.0f * Sc * Sc * Sc * r);
            }
            else if (U.m_Phase == use_now::ON && (H.m_Kind == handle_kind::PRESS ? U.m_T > 0.15f : U.m_T > 0.3f && pLoco->m_Action.empty())) Stop("lets go", X.m_Way);
        }

        struct pairable { double m_Seen = 0; xmath::fvec3 m_At{ 0, 0, 0 }; float m_Yaw = 0; const void* m_pPkg = nullptr; bool m_bFree = false; std::uint64_t m_With = 0; int m_Clip = -1; float m_Time = 0; bool m_bMirror = false; };
        struct pair_call { xanimation::pair_path m_Path; std::uint64_t m_From = 0; double m_Since = 0; float m_Hold1 = 0, m_Pose = 0; };
        std::unordered_map<std::uint64_t, pairable> m_Pairables; std::unordered_map<std::uint64_t, pair_call> m_PairCalls;
        void Pair(const xecs::component::entity& Ent, animation& A, const xmath::fvec3& V, const xmath::fvec3& Capsule, const xmath::fquat& Rp, xlioncore::locomotion* pLoco, const xanim_package::anim_package* pPkg, const skinned_mesh* pSkin, xlioncore::transform* pT, float Dt, double Now) noexcept
        {
            const auto Leave = [&] { A.m_bPair = false; A.m_bTrav = false; A.m_PairWith = 0; A.m_PairHold = {}; if (pLoco) pLoco->m_bGuide = false; };
            if (A.m_bPair && (!pLoco || !pPkg || !pT || !A.m_bOneShot || A.m_ReturnClip < 0 || A.m_Clip != A.m_PairPath.m_Clip[std::size_t(A.m_PairPath.m_Role)])) Leave();
            if (!A.m_bPairs || !pLoco || !pPkg || !pT || !pSkin || pSkin->m_Geom.empty() || Dt <= 0) { A.m_PairAsk.clear(); return; }
            const float Sc = pT->m_Scale.m_X; const auto Body = Capsule + RootOffsetOf(A);
            const auto YawOf = [&] { const auto F = Rp * (pT->m_Rotation * xmath::fvec3(0, 0, 1)); return std::atan2(F.m_X, F.m_Z); };
            const auto Root = [&](int c, float t) { return (xanimation::RootMotionAt(*pPkg, c, t) - xanimation::RootMotionAt(*pPkg, c, 0.0f)) * Sc; };
            const auto Begin = [&](const xanimation::pair_path& Path, float T0, std::uint64_t With, double Since, float Hold1, float Pose)
            {
                A.m_PairPath = Path; const int c = Path.m_Clip[std::size_t(Path.m_Role)]; const float h = 1.0f / 30;
                const auto V0 = xanimation::SpinY((Root(c, T0 + h) - Root(c, T0)) * (1 / h), Path.m_Yaw); A.m_PairPath.m_V = xmath::fvec3(V.m_X - V0.m_X, 0, V.m_Z - V0.m_Z);
                A.m_bMirror = false; A.m_ClipName.clear(); A.m_RequestHash = 0; A.m_ReturnClip = A.m_Clip; A.m_ReturnTime = A.m_Time; A.m_bOneShot = true; A.m_bPlaying = true; A.m_RetSpaceB = -1; A.m_SpaceB = -1; A.m_AirHold = 0; A.m_TravArm = 0;
                A.m_bPair = A.m_bTrav = true; A.m_PairWith = With; A.m_PairSince = Since; A.m_PairHold = {};
                A.m_TravPath = {}; A.m_TravPath.m_C.m_Clip = c; A.m_TravPath.m_C.m_Length = Path.m_Length; A.m_TravPath.m_C.m_Land = Hold1;      // (what action control asks: when it may be left)
                Switch(Ent, A, animation::switch_reason::REQUEST, c, T0, Pose);
                pLoco->m_bGuide = true; ++pLoco->m_GuideSerial; pLoco->m_GuideAt = xmath::fvec3(0, 0, 0); pLoco->m_GuideVel = V; pLoco->m_DriveT = 0;
                A.m_TravFrom = A.m_PairPath.At(T0, [&](float t) { return Root(c, t); });
            };
            const auto Post = [&] { m_Pairables[Ent.m_Value] = pairable{ Now, Body, YawOf(), pPkg, !A.m_bPair && !A.m_bOneShot && A.m_bMatching && A.m_Clip >= 0 && !A.m_bTrav && A.m_Fight == animation::fight::NONE, A.m_PairWith, A.m_Clip, A.m_Time, A.m_bMirror }; };
            if (A.m_bPair)
            {
                if (const auto It = m_Pairables.find(A.m_PairWith); Now - A.m_PairSince > 0.3 && (It == m_Pairables.end() || It->second.m_With != Ent.m_Value || Now - It->second.m_Seen > 0.25))
                {   // (the other one left before the end: alone it cannot go on)
                    if (A.m_Time < A.m_PairPath.m_Length - 0.3f) { std::printf("[AnimPair] entity 0x%llX: its partner is gone at %.2f s, it leaves too\n", (unsigned long long)Ent.m_Value, A.m_Time); std::fflush(stdout); A.m_Time = A.m_PairPath.m_Length; Leave(); Post(); return; }
                }
                const auto& Path = A.m_PairPath; const int c = A.m_Clip; const float t = A.m_Time, h = 1.0f / 120; const auto R = [&](float x) { return Root(c, x); };
                pLoco->m_GuideAt = Path.At(t, R) - A.m_TravFrom; { const float b = std::max(Path.m_T0 + 2 * h, std::min(t + h, Path.m_Length - 1.0f / 30)); pLoco->m_GuideVel = (Path.At(b, R) - Path.At(b - 2 * h, R)) * (1 / (2 * h)); }
                pLoco->m_bGuide = true; pLoco->m_DriveT = 0;
                const float Turn = std::remainder(Path.YawAt(t, xanimation::RootTurnAt(*pPkg, c, t)) - YawOf(), 6.2831853f);
                pT->m_Rotation = (pT->m_Rotation * xmath::fquat(0.0f, std::sin(0.5f * Turn), 0.0f, std::cos(0.5f * Turn))).NormalizeSafeCopy();
                for (const auto& [K, C] : m_PairClips) if (K.first == pPkg && C.m_Clip == Path.m_Clip) for (int l = 0; l < 2; ++l)
                { xmath::fvec3 At(0, 0, 0); A.m_PairHold[std::size_t(l)] = xanimation::PairHold(C, Path.m_Role, l, t, At); A.m_TravHand[std::size_t(l)] = Path.m_SceneO + xanimation::SpinY(At * Sc, Path.m_SceneYaw) + xmath::fvec3(0, Path.HoldLift(t), 0); }
                Post(); return;
            }
            Post();
            if (const auto It = m_PairCalls.find(Ent.m_Value); It != m_PairCalls.end())
            {
                const auto C = It->second; m_PairCalls.erase(It); const float Late = float(Now - C.m_Since);
                if (m_Pairables[Ent.m_Value].m_bFree && Late < 0.25f) { Begin(C.m_Path, C.m_Path.m_T0 + Late, C.m_From, C.m_Since, C.m_Hold1, C.m_Pose); Post(); A.m_PairAsk.clear(); return; }
            }
            if (A.m_PairAsk.empty()) return;
            const auto Ask = A.m_PairAsk; if (!m_Pairables[Ent.m_Value].m_bFree) return;
            const auto Say = [&](const char* Why, float M) { if (!A.m_bPairSaid) { std::printf("[AnimPair] %s: %s (%.2f m)\n", Ask.c_str(), Why, M); std::fflush(stdout); } A.m_bPairSaid = true; };
            auto* pGeom = static_cast<xgeom_skin::xgpu::geom*>(xlioncore::resources::GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<xskeleton::skeleton*>(xlioncore::resources::GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr; if (!pSkel) return;
            const auto& C = PairOf(*pPkg, *pSkel, Ask); if (!C.valid()) { A.m_PairAsk.clear(); return; }
            float Best = 1e9f, BestPose = 0, OtherPose = 0; pair_call Call; xanimation::pair_path Mine; std::uint64_t Who = 0; float Near = 1e9f, Off = 0, Walk = 1.6f; int nFree = 0; xmath::fvec3 WalkBy(0, 0, 0); float WalkYaw = 0;
            for (const auto& [Id, Q] : m_Pairables)
            {
                if (Id == Ent.m_Value || !Q.m_bFree || Q.m_pPkg != pPkg || Now - Q.m_Seen > 0.25) continue; ++nFree;
                animation Other; Other.m_Clip = Q.m_Clip; Other.m_Time = Q.m_Time; Other.m_bMirror = Q.m_bMirror;
                for (int Me = 0; Me < 2; ++Me) for (float T0 = 0; T0 <= std::max(0.0f, C.m_Meet - 0.5f); T0 += 1.0f / 30)
                {
                    std::array<xanimation::pair_actor, 2> X; for (int k = 0; k < 2; ++k) { auto& Y = X[std::size_t(k)]; const bool bMe = k == Me; Y.m_Pos = bMe ? Body : Q.m_At; Y.m_Yaw = bMe ? YawOf() : Q.m_Yaw; Y.m_Root = Root(C.m_Clip[std::size_t(k)], T0); Y.m_Turn = xanimation::RootTurnAt(*pPkg, C.m_Clip[std::size_t(k)], T0); }
                    const auto P = xanimation::PlacePair(C, X, Sc); const float H = C.m_Meet - 0.1f - T0; float D = 0, Dy = 0, Tn = 0;
                    for (int k = 0; k < 2; ++k) { const auto& O = P.m_Off[std::size_t(k)]; D = std::max(D, std::hypot(O.m_X, O.m_Z) / Sc); Dy = std::max(Dy, std::fabs(O.m_Y) / Sc); Tn = std::max(Tn, std::fabs(P.m_YawOff[std::size_t(k)])); }
                    if (T0 == 0 && Dy < 0.35f)      // (how far this one is from its place; the last steps are walked for it, below)
                    { auto By = P.m_Off[std::size_t(1 - Me)] - P.m_Off[std::size_t(Me)]; By.m_Y = 0; if (const float M = By.Length() / Sc; M < Walk) { Walk = M; WalkBy = By; WalkYaw = YawOf() - P.m_YawOff[std::size_t(Me)]; } }
                    Near = std::min(Near, std::max(D, Dy)); if (D > std::min(0.25f, 1.5f * H) || Dy > 0.35f || Tn > 1.6f) continue;      // (a foot that stands is not dragged: from 0.64 m away the leg trailed 60 cm behind, then snapped)
                    const float Pa = std::max(0.0f, SwitchError(A, pPkg, pSkin, C.m_Clip[std::size_t(Me)], T0, false)), Pb = std::max(0.0f, SwitchError(Other, pPkg, pSkin, C.m_Clip[std::size_t(1 - Me)], T0, false));
                    if (const float Cost = D + Dy + 0.3f * Tn + Pa + Pb; Cost < Best) { Best = Cost; BestPose = Pa; OtherPose = Pb; Off = D; Who = Id; Mine.Begin(C, P, Me, T0, xmath::fvec3(0, 0, 0), Sc); Call.m_Path.Begin(C, P, 1 - Me, T0, xmath::fvec3(0, 0, 0), Sc); }
                }
            }
            if (pLoco->m_bButtonAct && Walk < 1.6f)
            {
                const float M = std::max(1e-4f, WalkBy.Length());
                pLoco->m_Steer = WalkBy * (std::min(1.2f * Sc, 3.0f * M) / M); pLoco->m_SteerFace = xmath::fvec3(std::sin(WalkYaw), 0, std::cos(WalkYaw)); pLoco->m_SteerT = 0.1f;
            }
            if (!Who) { A.m_PairNear = 1e9f; Say(nFree ? "waits, not in its place yet" : "waits, nobody is free", std::min(99.0f, Near)); return; }
            if (Off > 0.08f && Off < A.m_PairNear - 0.002f) { A.m_PairNear = Off; return; }      // (still getting nearer)
            if (C.m_Rise[0] < 1e8f && C.m_Rise[1] < 1e8f)       // (both go up: how high it really is, under where they end)
            {
                float Lift = 0; for (int k = 0; k < 2; ++k)
                {
                    const auto& Path = Mine.m_Role == k ? Mine : Call.m_Path; const auto End = Path.At(C.m_Length - 1.0f / 30, [&](float t) { return Root(C.m_Clip[std::size_t(k)], t); });
                    const auto H = xlioncore::physics::CastRayClosest(getGameMgr(), End + xmath::fvec3(0, 0.6f * Sc, 0), xmath::fvec3(0, -1.2f * Sc, 0), true); if (!H.m_bHit || H.m_Normal.m_Y < 0.7f) { Say("waits, there is no ledge where it ends", End.m_Y); return; }
                    Lift += 0.5f * (H.m_Point.m_Y - End.m_Y);
                }
                Mine.SetLift(C, Lift); Call.m_Path.SetLift(C, Lift);
            }
            A.m_PairAsk.clear();
            float Hold1 = C.m_Meet; for (const auto& H : C.m_Holds) Hold1 = std::max(Hold1, H.m_T1);
            Call.m_From = Ent.m_Value; Call.m_Since = Now; Call.m_Hold1 = Hold1; Call.m_Pose = OtherPose; m_PairCalls[Who] = Call; Begin(Mine, Mine.m_T0, Who, Now, Hold1, BestPose); Post();
            std::printf("[AnimPair] %s: entity 0x%llX is %s, with 0x%llX, from %.2f s; %.2f m to move into place, the ledge %.2f m higher than theirs, poses %.1f and %.1f cm off\n", Ask.c_str(), (unsigned long long)Ent.m_Value, Mine.m_Role ? "the second" : "the first", (unsigned long long)Who, Mine.m_T0, Off, Mine.m_Lift, BestPose * 100, OtherPose * 100); std::fflush(stdout);
        }
        // TRAVERSAL, once a frame on a FollowParent character. Armed: look for a ledge, take the clip and the frame of it that reach it best; on
        // the way: the capsule is guided along the bent path (the drawn body stands on it exactly: the root offset)
        void Traverse(const xecs::component::entity& Ent, animation& A, const xmath::fvec3& V, const xmath::fvec3& Capsule, const xmath::fquat& Rp, xlioncore::locomotion* pLoco, const xanim_package::anim_package* pPkg, const skinned_mesh* pSkin, xlioncore::transform* pT, float Dt) noexcept
        {
            if (A.m_bPair) return;                              // (a scene for two: Pair has the guide)
            const bool bOn = A.m_bTrav && pLoco && pPkg && A.m_bOneShot && A.m_ReturnClip >= 0 && A.m_Clip == A.m_TravPath.m_C.m_Clip;
            if (A.m_bTrav && !bOn) { A.m_bTrav = false; if (pLoco) pLoco->m_bGuide = false; }
            if (!pLoco || !pPkg || !pT || !pSkin || Dt <= 0) return;
            const int c = A.m_TravPath.m_C.m_Clip; auto Root = [&](float t) { return xanimation::RootMotionAt(*pPkg, c, t) * pT->m_Scale.m_X; };
            if (bOn && A.m_TravPath.m_C.m_bFalls && A.m_bAirClips && A.m_Time >= A.m_TravPath.m_C.m_Land)
            {   // (over it, and a drop behind: from here the physics has him, at the path's own speed; the clip goes on as his fall until a landing takes over. Air has the rest)
                const auto& Cv = A.m_TravPath.m_C; A.m_AirClip = {}; A.m_AirClip.m_Clip = c; A.m_AirClip.m_Length = Cv.m_Length; A.m_AirClip.m_bFalls = true; A.m_AirPart = animation::air_part::FALL; A.m_AirFace = Rp * (pT->m_Rotation * xmath::fvec3(0, 0, 1));
                A.m_AirT = Dt; A.m_AirUp = A.m_AirWait = 0; A.m_AirTop = A.m_TravFrom.m_Y + Cv.m_Height + A.m_TravPath.m_Up; A.m_bTrav = false; pLoco->m_bGuide = false; pLoco->m_bAir = true;
                std::printf("[AnimTraverse] entity 0x%llX: over it, he falls on from %.2f s of clip %d, %.1f m/s down\n", (unsigned long long)Ent.m_Value, A.m_Time, c, -pLoco->m_GuideVel.m_Y); std::fflush(stdout); return;
            }
            if (bOn)
            {
                const float Rate = A.m_TravPath.m_Rate, t = A.m_Time, h = 1.0f / 120;
                pLoco->m_GuideAt = A.m_TravPath.At(t, Root); pLoco->m_GuideVel = [&] { const float b = std::min(t + h, A.m_TravPath.m_C.m_Length - 1.0f / 30); return (A.m_TravPath.At(b, Root) - A.m_TravPath.At(b - 2 * h, Root)) * (Rate / (2 * h)); }();      // (inside the clip: past its last frame it stands still, and the body left the vault with no speed)
                pLoco->m_bGuide = true; pLoco->m_DriveT = 0;
                // (faces the ledge by the time the hand is on it)
                const auto F = Rp * (pT->m_Rotation * xmath::fvec3(0, 0, 1)), D = A.m_TravPath.m_Dir;
                const float Err = std::remainder(std::atan2(D.m_X, D.m_Z) - std::atan2(F.m_X, F.m_Z), 6.2831853f), Left = std::max(Dt, (A.m_TravPath.m_C.m_Hand0 - t) / std::max(0.1f, Rate)), Turn = Err * std::min(1.0f, Dt / Left);
                pT->m_Rotation = (pT->m_Rotation * xmath::fquat(0.0f, std::sin(0.5f * Turn), 0.0f, std::cos(0.5f * Turn))).NormalizeSafeCopy();
                return;
            }
            if (A.m_TravArm <= 0 || A.m_bOneShot || !A.m_bMatching || A.m_Clip < 0) return;
            A.m_TravArm -= Dt;
            auto* pGeom = pSkin->m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(xlioncore::resources::GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<xskeleton::skeleton*>(xlioncore::resources::GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            if (!pSkel) return;
            const auto& Clips = Traversals(*pPkg, *pSkel); if (Clips.empty()) return;
            const auto Body = Capsule + RootOffsetOf(A);
            const auto Dir = V.Length() > 0.5f ? V : Rp * (pT->m_Rotation * xmath::fvec3(0, 0, 1));
            xanimation::ledge_params Lp; for (const auto& Q : Clips) Lp.m_MaxHeight = std::max(Lp.m_MaxHeight, Q.m_Height + 0.3f);      // (as high as its clips go)
            const auto L = xanimation::FindLedge(Body, Dir, [&](const xmath::fvec3& O, const xmath::fvec3& D)
                { const auto H = xlioncore::physics::CastRayClosest(getGameMgr(), O, D, true); return xanimation::ledge_hit{ H.m_bHit, H.m_Point, H.m_Normal }; }, Lp);
            const int k = xanimation::ChooseTraversal(Clips, L, V.Length()); if (k < 0) return;
            // (of those that suit it as well - the same one off the other foot, another way over - the one whose pose and distance fit now)
            const float Lim = xanimation::TraversalCost(Clips[std::size_t(k)], L, V.Length()) + 0.1f; float Best = 1e9f, T0 = 0, Near = 1e9f, Pose = 0, End = -1e9f; int kBest = k;
            struct start { int m_i; float m_T, m_Stretch, m_Cost; }; thread_local std::vector<start> Starts; Starts.clear();
            for (int i = 0; i < int(Clips.size()); ++i) if (const float Ct = xanimation::TraversalCost(Clips[std::size_t(i)], L, V.Length()); Ct >= 0 && Ct <= Lim)
            {
            const auto& C = Clips[std::size_t(i)]; auto RootK = [&](float t) { return xanimation::RootMotionAt(*pPkg, C.m_Clip, t) * pT->m_Scale.m_X; };
            xanimation::traversal_path Path; Path.m_C = C; Path.m_Dir = L.m_Dir;
            const float Last = std::max(0.0f, std::min({ C.m_Off - 0.1f, C.m_Hand0 - 0.35f * A.m_Speed, C.meet() - 0.25f * A.m_Speed }));      // (0.35 s: the pose has blended in before the hand is down - later, the hand slid 35 cm)
            for (float t = 0; t <= Last; t += 1.0f / 30)
            {
                const float Str = Path.Stretch(L, t, RootK), Pe = std::max(0.0f, SwitchError(A, pPkg, pSkin, C.m_Clip, t, C.m_bMirror)); Near = std::min(Near, std::fabs(Str));
                if (const float Q = std::fabs(Str) + Pe + Ct; Q < Best) { Best = Q; T0 = t; Pose = Pe; kBest = i; }
                Starts.push_back({ i, t, Str, Ct });
            }
            End = std::max(End, Path.Stretch(L, Last, RootK));
            }
            const auto& C = Clips[std::size_t(kBest)]; auto RootK = [&](float t) { return xanimation::RootMotionAt(*pPkg, C.m_Clip, t) * pT->m_Scale.m_X; };
            xanimation::traversal_path Path; Path.m_C = C; Path.m_Dir = L.m_Dir;
            static const bool s_bAtOnce = [] { const char* e = xlionrender::Env("XLION_ANIM_TRAVWAIT"); return e && *e == '0'; }();      // (0: at the first frame within 0.3 m, else at the last one, as before 2026-12-25)
            const float Toward = V.Dot(L.m_Dir);
            if (s_bAtOnce || Toward < 1.0f) { if (Best > 0.3f && End > 0.1f) return; }              // (not yet: a better frame may come, the last one is still ahead)
            else if (End > 0.1f && (Near > 0.5f || xanimation::BetterLater(Best, std::min(1.0f, End / Toward), [&](float s)
                {
                    float Q = 1e9f; for (const auto& St : Starts) if (const float Str = std::fabs(St.m_Stretch - Toward * s); Str < 0.25f && Str + St.m_Cost < Q)
                        Q = std::min(Q, Str + St.m_Cost + std::max(0.0f, SwitchError(A, pPkg, pSkin, Clips[std::size_t(St.m_i)].m_Clip, St.m_T, Clips[std::size_t(St.m_i)].m_bMirror, s)));
                    return Q;
                }))) return;
            if (Near > 0.5f) { A.m_TravArm = 0; return; }       // (too close to take off)
            std::printf("[AnimTraverse] a ledge %.2f m high, %.2f m deep, %.2f m ahead: clip %d%s from %.2f s, reach bent %.2f m, pose %.1f cm off\n", L.m_Top, L.m_Depth, L.m_Distance, C.m_Clip, C.m_bMirror ? " mirrored" : "", T0, Path.Stretch(L, T0, RootK), Pose * 100); std::fflush(stdout);
            Path.Begin(C, L, T0, A.m_Speed, V, RootK);
            for (int h = 0; h < 2; ++h) A.m_TravHand[std::size_t(h)] = Body + Path.Hand(h, L);
            A.m_TravPath = Path; A.m_TravFrom = Body; A.m_TravArm = 0; A.m_bTrav = true;
            A.m_ReturnClip = A.m_Clip; A.m_ReturnTime = A.m_Time; A.m_bOneShot = true; LeaveSpace(A);
            Switch(Ent, A, animation::switch_reason::REQUEST, C.m_Clip, T0, Pose); A.m_bMirror = C.m_bMirror;
            pLoco->m_bGuide = true; ++pLoco->m_GuideSerial; pLoco->m_GuideAt = xmath::fvec3(0, 0, 0); pLoco->m_GuideVel = V; pLoco->m_DriveT = 0;
        }
        // How hard a landing brakes what the body came down with, over what he can do himself: feet that stop a fall in a tenth of a second hold sideways 0.6 of that. World units/s^2
        static float Blow(const animation& A) noexcept { return A.m_AirPart == animation::air_part::LAND && !A.m_bAirNow && A.m_Time < A.m_AirClip.m_Touch + 0.2f ? 6.0f * A.m_AirHit : 0.0f; }
        // IN THE AIR, once a frame on a FollowParent character: thrown up by a jump or off an edge, the take-off that goes the way it goes, at the time in it where the
        // body is; a long way down, the fall; before the floor, the landing that goes on the way asked and gives as much as the height wants, entered so that its
        // feet and the body touch together. The capsule is the physics' until it stands: then the landing leads it as its own feet go. true: it set the clip's time
        bool Air(const xecs::component::entity& Ent, animation& A, const xmath::fvec3& V, float Vy, const xmath::fvec3& Body, const xmath::fquat& Rp, xlioncore::locomotion* pLoco, const xanim_package::anim_package* pPkg, const skinned_mesh* pSkin, xlioncore::transform* pT, float Dt) noexcept
        {
            using part = animation::air_part; constexpr float G = 9.81f, Ahead = 0.2f;      // (s before the floor the landing begins: its blend)
            const bool bAir = pLoco && pLoco->m_bAir; A.m_bAirNow = bAir;
            // (its legs give at a landing, GiveLegs: whether it has a jump's clips or not. XLION_ANIM_LEGSLAND=0, diag: only with clips, the ground spring under the others)
            static const bool s_bLegsLand = [] { const char* e = xlionrender::Env("XLION_ANIM_LEGSLAND"); return !(e && *e == '0'); }(); if (pLoco) pLoco->m_bLegsLand = s_bLegsLand && A.m_bFootLock && A.m_Clip >= 0;
            if (!bAir) A.m_AirFloor = Body.m_Y; A.m_AirRise = pT ? std::max(0.0f, Body.m_Y - A.m_AirFloor) / std::max(1e-6f, pT->m_Scale.m_X) : 0.0f;
            const bool bMine = A.m_AirPart != part::NONE && pPkg && A.m_bOneShot && A.m_ReturnClip >= 0 && A.m_Clip == A.m_AirClip.m_Clip && !A.m_bDown && !A.m_bTrav && !A.m_bPair && A.m_Fight == animation::fight::NONE;
            if (A.m_AirPart != part::NONE && !bMine) A.m_AirPart = part::NONE;
            const bool bMay = A.m_bAirClips && pLoco && pPkg && pT && pSkin && Dt > 0 && A.m_bMatching && !A.m_bDown && !A.m_bTrav && !A.m_bPair && A.m_Fight == animation::fight::NONE && A.m_InteractPhase == 0 && A.m_Clip >= 0;
            const bool bIdle = !bAir && A.m_AirPart == part::NONE && A.m_AirT <= 0;
            if (!bMay || (bIdle && m_Airs.contains(pPkg))) { A.m_AirT = 0; A.m_AirTop = Body.m_Y; return false; }      // (measured before the first jump: it is as high as the clips')
            auto* pGeom = pSkin->m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(xlioncore::resources::GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<xskeleton::skeleton*>(xlioncore::resources::GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            if (!pSkel) return false;
            const auto& Set = Airs(*pPkg, *pSkel); if (Set.m_Clips.empty() || bIdle) { A.m_AirT = 0; A.m_AirTop = Body.m_Y; return false; }
            const float Sc = std::max(1e-6f, pT->m_Scale.m_X); const auto Rw = Rp * pT->m_Rotation; const auto Mine = [&](const xmath::fvec3& W) { auto L = Rw.ConjugateCopy() * W * (1.0f / Sc); L.m_Y = 0; return L; };
            if (bAir) { if (A.m_AirT <= 0) { A.m_AirUp = std::max(0.0f, Vy); A.m_AirTop = Body.m_Y; A.m_AirWait = 0; } A.m_AirT += Dt; A.m_AirTop = std::max(A.m_AirTop, Body.m_Y); }
            // (the floor where it comes down, not the one it is leaving)
            const auto Under = [&](const xmath::fvec3& P) { const float Up = 0.3f * Set.m_Hips * Sc, Far = 40 * Set.m_Hips * Sc; const auto H = xlioncore::physics::CastRayClosest(getGameMgr(), P + xmath::fvec3(0, Up, 0), xmath::fvec3(0, -Far, 0), true); return H.m_bHit ? P.m_Y - H.m_Point.m_Y : 1e6f; };
            float High = 0, In = 0; if (bAir) { High = Under(Body); In = xanimation::TouchIn(High, Vy, G); for (int i = 0; i < 2; ++i) { High = Under(Body + V * std::min(In, 2.0f)); In = xanimation::TouchIn(High, Vy, G); } }
            const auto Begin = [&](int k, part Part, float t)
            {
                const auto& C = Set.m_Clips[std::size_t(k)]; const float Pe = SwitchError(A, pPkg, pSkin, C.m_Clip, t, false);
                if (A.m_AirPart == part::NONE) A.m_AirFace = Rw * xmath::fvec3(0, 0, 1);
                if (!(A.m_bOneShot && A.m_ReturnClip >= 0)) { A.m_ReturnClip = A.m_Clip; A.m_ReturnTime = A.m_Time; LeaveSpace(A); }
                if (A.m_bTip) { A.m_bMirror = A.m_bTipMirrorWas; A.m_bTip = false; A.m_TipScale = 1; A.m_TipRate = 1; A.m_bTipStart = false; A.m_bTipTravel = false; }
                A.m_bMirror = false; A.m_ClipName.clear(); A.m_RequestHash = 0; A.m_bOneShot = true; A.m_bPlaying = true; A.m_SpaceB = -1; A.m_AirHold = 0;
                std::printf("[AnimAir] entity 0x%llX: %s with clip %d from %.2f s (%.2f s off the floor, up at %.1f, going %.1f %.1f m/s; the floor %.2f m down, in %.2f s; fell %.2f m), pose %.1f cm off\n", (unsigned long long)Ent.m_Value, Part == part::LEAVE ? "leaves the floor" : Part == part::FALL ? "falls" : "lands", C.m_Clip, t, A.m_AirT, A.m_AirUp, Mine(V).m_X, Mine(V).m_Z, std::min(High, 999.0f), std::min(In, 99.0f), A.m_AirTop - Body.m_Y + (bAir ? High : 0.0f), Pe * 100); std::fflush(stdout);
                A.m_AirClip = C; A.m_AirPart = Part; Switch(Ent, A, animation::switch_reason::AIR, C.m_Clip, t, Pe);
            };
            const auto Fit = [&](int k, float t) { const float e = SwitchError(A, pPkg, pSkin, Set.m_Clips[std::size_t(k)].m_Clip, t, false); return e < 0 ? 0.5f : std::min(3.0f, e / (0.35f * Set.m_Hips)); };      // (a hip's third: the other foot in front)
            const auto Land = [&](float t, float Fell) { const int k = xanimation::ChooseLand(Set.m_Clips, Fell / Sc, Mine(V), Mine(A.m_Ask), Set.m_Hips, [&](int i) { return 0.5f * Fit(i, xanimation::LandTime(Set.m_Clips[std::size_t(i)], t)); });      // (half: where he goes on counts more. By the pose, a jump on the spot landed in a run to the side)
                if (k >= 0) Begin(k, part::LAND, xanimation::LandTime(Set.m_Clips[std::size_t(k)], t)); return k >= 0; };
            const auto Done = [&] { A.m_AirPart = part::NONE; if (A.m_ReturnClip >= 0) A.m_Time = 1e6f; };      // (no such clip: back to the movement)
            if (bAir)
            {
                if (A.m_AirPart == part::NONE)
                {
                    const bool bJumped = A.m_AirUp > 0.25f * std::sqrt(2 * G * Set.m_Hips * Sc);
                    if (A.m_bOneShot && !A.m_bTip && A.m_AirT < 0.35f) return false;      // (an action that leaves the floor by itself: its own, unless it falls on)
                    if (!bJumped && In < 0.25f) return false;                              // (a step down: the feet reach for it)
                    const auto T0 = [&](int i) { const auto& C = Set.m_Clips[std::size_t(i)]; return C.leaves() ? std::min(xanimation::LeaveTime(C, A.m_AirT, A.m_AirUp, G), C.m_AirEnd) : 0.0f; };
                    int k = xanimation::ChooseLeave(Set.m_Clips, bJumped, Mine(V), Set.m_Hips, [&](int i) { return Fit(i, T0(i)); });
                    if (k < 0) k = xanimation::ChooseLeave(Set.m_Clips, !bJumped, Mine(V), Set.m_Hips, [&](int i) { return Fit(i, T0(i)); });
                    if (k < 0) return false;
                    Begin(k, Set.m_Clips[std::size_t(k)].leaves() ? part::LEAVE : part::FALL, T0(k));
                }
                if (A.m_AirPart == part::LEAVE)
                {
                    const float t = xanimation::LeaveTime(A.m_AirClip, A.m_AirT, A.m_AirUp, G), End = A.m_AirClip.m_AirEnd - 0.05f; int k = -1;
                    if (t >= End) for (int i = 0; i < int(Set.m_Clips.size()) && k < 0; ++i) if (Set.m_Clips[std::size_t(i)].m_bFalls) k = i;
                    if (k >= 0) Begin(k, part::FALL, 0); else A.m_Time = std::min(t, End);
                }
                else if (int k = -1; A.m_AirPart == part::FALL && !A.m_AirClip.m_bLoop && A.m_Time > A.m_AirClip.m_Length - 0.35f && [&] { for (int i = 0; i < int(Set.m_Clips.size()) && k < 0; ++i) if (Set.m_Clips[std::size_t(i)].m_bFalls && Set.m_Clips[std::size_t(i)].m_Clip != A.m_AirClip.m_Clip) k = i; return k >= 0; }()) Begin(k, part::FALL, 0);      // (a vault's fall is as long as its clip)
                else if (A.m_AirPart == part::FALL) A.m_Time = std::fmod(std::max(0.0f, A.m_Time), std::max(0.1f, A.m_AirClip.m_Length - (A.m_AirClip.m_bLoop ? 0.0f : 0.1f)));
                if (A.m_AirPart != part::LAND) { if (In <= Ahead && Vy < 0.5f) (void)Land(In, A.m_AirTop - Body.m_Y + High); }
                else
                {   // (the last of the way: its feet reach the floor when the body does; the floor not where it was, it waits, and falls on)
                    A.m_Time = std::min(A.m_AirClip.m_Touch, std::max(A.m_Time, A.m_AirClip.m_Touch - In)); A.m_AirWait = A.m_Time >= A.m_AirClip.m_Touch - 1e-3f ? A.m_AirWait + Dt : 0.0f;
                    if (A.m_AirWait > 0.12f && In > Ahead) for (int i = 0; i < int(Set.m_Clips.size()); ++i) if (Set.m_Clips[std::size_t(i)].m_bFalls) { A.m_AirWait = 0; Begin(i, part::FALL, 0); break; }
                }
                A.m_ActVel = V; return true;
            }
            // on the floor
            bool bSet = false;
            if (A.m_AirT > 0)
            {
                const bool bLong = A.m_AirPart != part::NONE; const float Fell = A.m_AirTop - Body.m_Y; A.m_AirT = 0;
                if (bLong && A.m_AirPart != part::LAND && !Land(0, Fell)) { Done(); return true; }
                if (A.m_AirPart == part::LAND) { if (A.m_AirClip.m_Touch - A.m_Time > 0.04f) { bSet = true; A.m_Time = A.m_AirClip.m_Touch; } A.m_ActWant = xmath::fvec3(1e9f, 0, 0); A.m_ActVel = V; A.m_AirTop = Body.m_Y; A.m_AirHit = std::sqrt(2 * G * std::max(0.0f, Fell)); }
            }
            if (A.m_AirPart != part::LAND) return bSet;
            // (the landing leads: the body goes as its feet go, from moment to moment: the legs that take the fall brake for a tenth of a second, and over half a second that was gone - the body ran
            // 12 cm ahead of the planted foot, until its leg was straight and the knee snapped 7 cm. What it came down with is taken up at LeadAccel, and in the first tenth by the
            // blow itself: feet that stop a fall hold sideways 0.6 of it; as fast as he asks, a fifth either way)
            constexpr float Near = 0.1f;
            const auto Out = Rw * A.m_AirClip.m_VelOut * Sc; const xmath::fvec3 Ask(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z); A.m_ActTravel = Out;
            const float So = Out.Length(), s = So > 0.5f * Sc && Ask.Length() > 0.3f * Sc ? std::clamp(Ask.Length() / So, 0.8f, 1.2f) : 1.0f; auto Vc = xanimation::ClipVelocityAt(*pPkg, A.m_Clip, xanimation::GroundTime(A.m_AirClip, A.m_Time, Near), Near); Vc.m_Y = 0; const auto Want = Rw * Vc * (Sc * s);
            if (A.m_ActWant.m_X > 1e8f) A.m_ActWant = Want;
            if ((V - A.m_ActVel).Length() > 0.8f * Sc) A.m_ActVel = V;
            auto Left = A.m_ActVel - A.m_ActWant; Left.m_Y = 0; const float Can = std::max(1e-3f, A.m_LeadAccel * Sc), Mx = (Can + Blow(A)) * Dt, L = Left.Length(); Left = L > Mx ? Left * ((L - Mx) / L) : xmath::fvec3(0, 0, 0);
            A.m_ActWant = Want; A.m_ActVel = Want + Left; pLoco->m_Drive = A.m_ActVel; pLoco->m_DriveT = 0.1f; pLoco->m_DrivePush = 1 + Blow(A) / Can; return bSet;
        }
        // (a landing opens once it has taken the fall: to another action soon after the touch, to the stick when he is half up again)
        static xanimation::action_windows WindowsOf(const animation& A, const xanim_package::anim_package& Pkg) noexcept
        {
            if (A.m_AirPart == animation::air_part::NONE || A.m_Clip != A.m_AirClip.m_Clip) return ActionWindowsOf(Pkg, A.m_Clip);
            const auto& C = A.m_AirClip; return A.m_AirPart == animation::air_part::LAND ? xanimation::ActionWindows(C.m_Length, C.m_Touch + 0.12f, C.m_Touch + 0.5f * std::max(0.2f, C.m_Up - C.m_Touch)) : xanimation::ActionWindows(1e3f, 1e3f, 1e3f);
        }
        // (the clip's Cancel and Exit markers, else the defaults)
        static xanimation::action_windows ActionWindowsOf(const xanim_package::anim_package& Pkg, int c) noexcept
        {
            if (c < 0 || c >= int(Pkg.getClips().size())) return {};
            static const std::uint32_t Cancel = xstrtool::CRC32("Cancel"), Exit = xstrtool::CRC32("Exit");
            const auto& C = Pkg.getClips()[std::size_t(c)]; float Tc = -1, Te = -1;
            for (const auto& E : Pkg.getClipEvents(c)) if (E.m_Kind == xanim_package::event_kind::MARKER) { if (E.m_NameHash == Cancel) Tc = E.m_Time; else if (E.m_NameHash == Exit) Te = E.m_Time; }
            return xanimation::ActionWindows(C.m_FPS > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 0.0f, Tc, Te);
        }
        // ACTION CONTROL: a committed action holds its own travel - the way it was asked, at its clip's own speed - whatever the stick does; let
        // go in a roll, the capsule stopped and the body rolled on the spot. From its exit window on, a move that agrees steers again
        void ActionTravel(animation& A, const xmath::fvec3& V, xlioncore::locomotion* pLoco, const xanim_package::anim_package* pPkg, const xlioncore::transform* pT, float Dt) noexcept
        {
            const bool bCan = A.m_bActionControl && pLoco && pPkg && pT && Dt > 0 && A.m_bMatching && A.m_bOneShot && !A.m_bTip && A.m_ReturnClip >= 0 && A.m_InteractPhase == 0 && !A.m_bTrav && A.m_AirPart == animation::air_part::NONE && A.m_Fight == animation::fight::NONE && A.m_Clip >= 0 && A.m_Clip < int(pPkg->getClips().size());
            if (!bCan) { A.m_bActTravel = false; return; }
            const float Sc = std::max(1e-6f, pT->m_Scale.m_X);
            const xmath::fvec3 Ask(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z);
            if (!A.m_bActTravel || A.m_ActSwitch != A.m_nSwitches)
            {
                const float S = pPkg->getClips()[std::size_t(A.m_Clip)].m_Speed * Sc * A.m_Speed;
                const bool  bPiece = A.m_bActTravel && S < 0.5f * Sc && A.m_LocoAction.size() && A.m_LocoAction.front() == '+';      // (a chain's piece with no travel of its own - an air loop - keeps the one before)
                if (!bPiece)
                {
                    auto Dir = Ask.Length() > 0.3f ? Ask : V.Length() > 0.3f ? V : pT->m_Rotation * xmath::fvec3(0, 0, 1); Dir.m_Y = 0;
                    A.m_ActTravel = S >= 0.5f * Sc && Dir.Length() > 1e-4f ? Dir * (S / Dir.Length()) : xmath::fvec3(0, 0, 0);
                }
                if (!A.m_bActTravel) A.m_ActVel = V;
                A.m_bActTravel = true; A.m_ActSwitch = A.m_nSwitches; A.m_ActWant = xmath::fvec3(1e9f, 0, 0);
            }
            // (it goes as its clip goes from moment to moment, not at its average: a roll slows as he goes over his back and speeds up as he comes to his feet. Held
            // to one speed, its legs were made to step from 0.79 to 1.34 of their own and turned 22 degrees either way to keep up)
            auto Want = A.m_ActTravel;
            static const bool s_Pace = [] { const char* e = xlionrender::Env("XLION_ANIM_ACT_PACE"); return !(e && *e == '0'); }();
            if (const auto Vo = xanimation::ClipVelocity(*pPkg, A.m_Clip), Vc = xanimation::ClipVelocityAt(*pPkg, A.m_Clip, A.m_Time); s_Pace && A.m_ActTravel.LengthSq() > 0 && std::hypot(Vo.m_X, Vo.m_Z) >= 0.5f)
            {
                const float So = std::hypot(Vo.m_X, Vo.m_Z), Sn = std::min(2 * So, std::hypot(Vc.m_X, Vc.m_Z)), L = A.m_ActTravel.Length();
                float Aside = Sn > 0.1f * So ? std::atan2(Vo.m_Z * Vc.m_X - Vo.m_X * Vc.m_Z, Vo.m_X * Vc.m_X + Vo.m_Z * Vc.m_Z) : 0.0f; if (A.m_bMirror) Aside = -Aside;
                if (std::fabs(Aside) > 0.8f) Aside = 0;      // (a clip that turns: its speed only)
                Want = xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), Aside) * A.m_ActTravel * (Sn * Sc * A.m_Speed / L);
            }
            if (A.m_ActWant.m_X > 1e8f) A.m_ActWant = Want;
            if ((V - A.m_ActVel).Length() > 0.8f * Sc) A.m_ActVel = V;            // (held back by the world)
            if (A.m_Time >= ActionWindowsOf(*pPkg, A.m_Clip).m_Exit && !xanimation::MoveDisagrees(A.m_ActTravel, Ask)) { A.m_ActVel = V; pLoco->m_DriveT = 0; return; }
            // (what he brought into it is taken up at LeadAccel; the clip's own speeding up and slowing down is followed)
            auto Left = A.m_ActVel - A.m_ActWant; Left.m_Y = 0; const float Mx = A.m_LeadAccel * Sc * Dt, L = Left.Length();
            Left = L > Mx ? Left * ((L - Mx) / L) : xmath::fvec3(0, 0, 0); A.m_ActWant = Want; A.m_ActVel = Want + Left;
            pLoco->m_Drive = A.m_ActVel; pLoco->m_DriveT = 0.1f; pLoco->m_DrivePush = 1;
        }
        // (BALANCE: a push, taken by the feet or by steps. The feet hold it while the capture point - where the body comes to rest, v sqrt(h / g) on - stays over them,
        // people step from about 0.4 m/s)
        // Can his feet catch it? Go: the speed he is given, in his own frame, against CatchSpeed (weaker to a side and backward). He catches himself with his feet: on hands
        // and knees, getting up or in a roll, hardly at all. Brace: ready for it
        static bool Fells(const animation& A, const xmath::fvec3& Go, float Scale, float Brace = 1, const xanimation::warp_rig* pRig = nullptr) noexcept
        {
            const float Back = pRig && pRig->m_Level > 0 ? 1.0f : 0.7f;      // (on all fours it has as much behind it as ahead)
            const float Most = std::max(0.1f, Brace * A.m_CatchSpeed * Scale * std::clamp((A.m_HipsUp - 0.4f) / 0.5f, 0.2f, 1.0f));
            return std::hypot(Go.m_Z / (Go.m_Z >= 0 ? Most : Back * Most), Go.m_X / (0.8f * Most)) > 1;
        }
        static void TakeShove(animation& A, const xlioncore::locomotion* pLoco, const xlioncore::transform* pT, float Dt, const xanimation::warp_rig* pRig = nullptr) noexcept      // (sway, step or fall)
        {
            const bool bAsked = pLoco && std::hypot(pLoco->m_Move.m_X, pLoco->m_Move.m_Z) > 0.1f;
            if (A.m_ShoveT > 0) { A.m_ShoveT -= Dt; A.m_ShoveAge += Dt; }
            if (A.m_ShoveT <= 0 || bAsked || A.m_bOneShot) A.m_bShoveStep = false;
            if (A.m_Shove.m_X == 0 && A.m_Shove.m_Z == 0) return;
            auto Sh = A.m_Shove; A.m_Shove = xmath::fvec3(0, 0, 0); Sh.m_Y = 0;
            if (A.m_bCanFall && !A.m_bDown && !A.m_bTrav && !A.m_bPair && pT)
            {   // (what the push adds to the speed he is still stepping out of, not to the speed he runs at)
                const auto Go = pT->m_Rotation.ConjugateCopy() * ((A.m_bShoveStep ? A.m_LeadVel : xmath::fvec3(0, 0, 0)) + Sh);
                if (Fells(A, Go, pT->m_Scale.m_X, 1, pRig)) { A.m_bDown = true; A.m_FallV = Sh; A.m_bShoveStep = false; A.m_ShoveT = 0; }
            }
            if (A.m_bDown) return;
            if (!pLoco || !pT || A.m_ClipLead <= 0 || !A.m_bLeading || A.m_bOneShot || A.m_bTrav || A.m_bPair || A.m_Fight != animation::fight::NONE) return;      // (an action holds its own travel)
            const float Sc = std::max(1e-6f, pT->m_Scale.m_X); if (const float L = Sh.Length(); L > 3.5f * Sc) Sh = Sh * (3.5f * Sc / L);
            A.m_ShoveT = 1.5f; A.m_ShoveAge = 0;
            // (on all fours the feet stand over more ground, most of it lengthways: the push that takes its weight past them, v = how far they reach that way / sqrt(h / g))
            float Holds = 0.4f * Sc;
            if (pRig && pRig->m_Level > 0 && pRig->m_Base.m_Y > 0) { const auto V = pT->m_Rotation.ConjugateCopy() * (A.m_LeadVel + Sh); const float a = std::atan2(std::fabs(V.m_X), std::fabs(V.m_Z)), Reach = std::min(pRig->m_Base.m_X / std::max(1e-3f, std::sin(a)), pRig->m_Base.m_Z / std::max(1e-3f, std::cos(a))); Holds = std::max(Holds, Reach * Sc / std::sqrt(pRig->m_Base.m_Y * Sc / 9.81f)); }
            const bool bStep = (A.m_LeadVel + Sh).Length() > Holds;
            if (!bStep && !bAsked) { A.m_RootCatchV = A.m_RootCatchV - Sh; return; }      // (a sway: the drawn body goes, the feet stay)
            A.m_LeadVel = A.m_LeadVel + Sh; A.m_LeadStop = -1;
            if (!bAsked && !A.m_bShoveStep) { A.m_ShoveFace = pT->m_Rotation * xmath::fvec3(0, 0, 1); A.m_ShoveFace.m_Y = 0; A.m_bShoveStep = true; }
        }
        // How far a foot would be swept by going from his stride at its time now to clip c at T0: one of the two has that foot down, the other only later, and the
        // body goes on meanwhile
        static float SweepOf(const animation& A, const xanim_package::anim_package& Pkg, const xanimation::skeleton_data& Sd, int c, float T0, bool m) noexcept
        {
            if (Sd.m_Warp.m_Legs.size() != 2) return 0.0f;
            const auto NextDown = [&](int k, int Foot, float t, float L, bool bLoop) noexcept
            {
                float Next = 1e9f; bool bAny = false;
                for (const auto& E : Pkg.getClipEvents(k)) if (E.m_iBone == Foot && (E.m_Kind == xanim_package::event_kind::FOOTSTEP || E.m_Kind == xanim_package::event_kind::CONTACT))
                { bAny = true; if (t >= E.m_Time && t <= E.m_Time + E.m_Duration) return 0.0f; if (E.m_Time > t) Next = std::min(Next, E.m_Time - t); else if (bLoop) Next = std::min(Next, E.m_Time + L - t); }
                return bAny ? Next : -1.0f;
            };
            const auto& Co = Pkg.getClips()[std::size_t(A.m_Clip)]; const float Lo = Co.m_FPS > 0 ? float(Co.m_nFrames) / float(Co.m_FPS) : 0.0f; float Sum = 0;
            for (std::size_t l = 0; l < 2; ++l)
            {
                const float His = NextDown(A.m_Clip, Sd.m_Warp.m_Legs[A.m_bMirror ? 1 - l : l].m_Foot, A.m_Time, Lo, Co.m_bLoop), Its = NextDown(c, Sd.m_Warp.m_Legs[m ? 1 - l : l].m_Foot, T0, 0, false);
                if (His < 0 || Its < 0 || (His > 0) == (Its > 0)) continue;
                Sum += std::min(0.3f, His + Its) * A.m_LeadVel.Length();
            }
            return Sum;
        }

        // TURNED BACK FACING ONE WAY (motion/xanimation_reversal.h, 2026-12-24): a lock-on, a strafe asked more than 35 degrees off the way it goes takes the clip that
        // comes in his way and goes out the asked one, on the stride just before it brakes; the capsule goes as the clip does, and it is left once it goes the new way
        void Reverse(const xecs::component::entity& Ent, animation& A, const xanim_package::anim_package* pPkg, const skinned_mesh* pSkin, const xlioncore::transform* pT, const xlioncore::locomotion* pLoco) noexcept
        {
            if (!(A.m_bMatching && A.m_bFollowParent && pLoco && pT && pSkin && pPkg && !A.m_bOneShot && !A.m_bRootMotion && A.m_Clip >= 0 && A.m_ClipLead > 0 && A.m_bLeading && !A.m_bLeadHold && !A.m_bTip && !A.m_FacePlan.m_bMayTipStart)) return;
            const auto Im = m_Match.find(pPkg); if (Im == m_Match.end() || Im->second.m_Flips.empty()) return;
            const auto& M = Im->second; const float Sc = std::max(1e-6f, pT->m_Scale.m_X); const auto Mine = [&](const xmath::fvec3& W) { auto L = pT->m_Rotation.ConjugateCopy() * W * (1.0f / Sc); L.m_Y = 0; return L; };
            const auto V = Mine(A.m_LeadVel), W = Mine(A.m_MoveAhead); if (V.Length() < 0.4f * M.m_Map.gait(0) || W.Length() < 0.4f * M.m_Map.gait(0) || V.Dot(W) > 0.82f * V.Length() * W.Length()) return;
            const xanimation::skeleton_data* pSd = nullptr;
            if (auto* pGeom = pSkin->m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(xlioncore::resources::GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value)))
                if (auto* pSkel = static_cast<xskeleton::skeleton*>(xlioncore::resources::GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value))) if (const auto Is = m_Skeletons.find(pSkel); Is != m_Skeletons.end()) pSd = &Is->second;
            const auto P = xanimation::PickReversal(M.m_Flips, V, W, A.m_bLow, std::any_of(M.m_MirOf.begin(), M.m_MirOf.end(), [](int i) { return i >= 0; }), M.m_Map.m_Stand,
                [&](int c, float t, bool m) { const float e = SwitchError(A, pPkg, pSkin, c, t, m); return e < 0 ? e : e + (pSd ? 0.5f * SweepOf(A, *pPkg, *pSd, c, t, m) : 0.0f); });
            if (P.m_Index < 0) return;
            const auto& F = M.m_Flips[std::size_t(P.m_Index)]; const float s = P.m_bMirror ? -1.0f : 1.0f, Pe = SwitchError(A, pPkg, pSkin, F.m_Clip, P.m_Time, P.m_bMirror);
            if (A.m_SpaceB >= 0) { A.m_RetSpaceB = A.m_SpaceB; A.m_RetSpaceW = A.m_SpaceW; A.m_RetSpaceOff = A.m_SpaceOff; A.m_SpaceB = -1; }
            A.m_ReturnClip = A.m_Clip; A.m_ReturnTime = A.m_Time; Switch(Ent, A, animation::switch_reason::TURN, F.m_Clip, P.m_Time, Pe); A.m_bOneShot = A.m_bPlaying = true;
            A.m_bTip = A.m_bTipStart = A.m_bTipTravel = A.m_bTipBend = A.m_bTipFlip = true; A.m_bIdleBreak = false; A.m_TipScale = 0; A.m_TipRate = 1; A.m_bTipMirrorWas = A.m_bMirror; A.m_bMirror = P.m_bMirror; A.m_TipAsk = A.m_MoveAhead; A.m_BendOff = 0;
            A.m_FlipFrom = P.m_Time; A.m_FlipGoes = F.m_Goes; A.m_FlipOff[0] = xanimation::WrapAngle(std::atan2(V.m_X, V.m_Z) - s * F.m_DirIn); A.m_FlipOff[1] = xanimation::WrapAngle(std::atan2(W.m_X, W.m_Z) - s * F.m_DirOut);
            if (static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }(); bLog)
                std::printf("[AnimTurn] turned back facing one way: going %.1f m/s at %.0f deg, asked %.0f deg: clip %d%s from %.2f s (brakes at %.2f, goes at %.2f), pose %.1f cm off, cost %.2f\n", V.Length(), std::atan2(V.m_X, V.m_Z) * 57.29578f, std::atan2(W.m_X, W.m_Z) * 57.29578f, F.m_Clip, P.m_bMirror ? " (mirrored)" : "", P.m_Time, F.m_Slows, F.m_Goes, Pe * 100, P.m_Cost);
        }

        // Standing with nothing asked of him
        static bool Idles(const animation& A, const xlioncore::locomotion* pLoco) noexcept
        {
            return pLoco && pLoco->m_Action.empty() && std::hypot(pLoco->m_Move.m_X, pLoco->m_Move.m_Z) < 0.05f && std::hypot(A.m_Move.m_X, A.m_Move.m_Z) < 0.1f && pLoco->m_Face.m_X == 0 && pLoco->m_Face.m_Z == 0 && !pLoco->m_bAir && pLoco->m_bLow == A.m_bLow
                && !A.m_bTrav && !A.m_bPair && A.m_Fight == animation::fight::NONE && A.m_AirPart == animation::air_part::NONE && A.m_InteractPhase == 0 && A.m_ShoveT <= 0;
        }
        void VaryIdle(const xecs::component::entity& Ent, animation& A, const xanim_package::anim_package* pPkg, const skinned_mesh* pSkin, const xlioncore::transform* pT, const xlioncore::locomotion* pLoco, float Dt) noexcept
        {
            if (A.m_bOneShot || A.m_bTip) return;
            if (!(A.m_bMatching && A.m_IdleVary > 0 && pPkg && pSkin && pT && A.m_Clip >= 0 && Idles(A, pLoco))) { A.m_StillT = 0; return; }
            const auto Im = m_Match.find(pPkg); if (Im == m_Match.end() || Im->second.m_Breaks.empty() || A.m_Clip >= int(Im->second.m_Map.m_Spots.size()) || Im->second.m_Map.m_Spots[std::size_t(A.m_Clip)].m_Kind != xanimation::clip_kind::STAND) { A.m_StillT = 0; return; }
            const auto& M = Im->second; const auto Dice = [&](std::uint32_t k) { std::uint32_t h = std::uint32_t(Ent.m_Value ^ (Ent.m_Value >> 32)) * 0x9E3779B1u + std::uint32_t(A.m_nBreaks) * 0x85EBCA77u + k * 0xC2B2AE3Du; h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; return float(h & 0xFFFF) / 65536.0f; };      // (each one his own, the same every run)
            A.m_StillT += Dt; if (A.m_StillT < A.m_IdleVary * (0.6f + 0.8f * Dice(1))) return;
            int Best = -1; float Least = 1e9f, BestE = 0;
            for (int c : M.m_Breaks)
            {
                if (c == A.m_BreakLast && M.m_Breaks.size() > 1) continue;
                if (const auto& S = M.m_Map.m_Spots[std::size_t(c)]; M.m_Map.isLow(S) != A.m_bLow) continue;
                const float e = SwitchError(A, pPkg, pSkin, c, 0.0f, A.m_bMirror); if (e < 0 || e > 0.12f * std::max(0.1f, M.m_Map.m_Stand)) continue;      // (it begins as he stands)
                if (const float r = Dice(100 + std::uint32_t(c)); r < Least) { Least = r; Best = c; BestE = e; }
            }
            A.m_StillT = 0; ++A.m_nBreaks; if (Best < 0) return;
            A.m_BreakLast = Best; A.m_ReturnClip = A.m_Clip; A.m_ReturnTime = A.m_Time; Switch(Ent, A, animation::switch_reason::TURN, Best, 0.0f, BestE); A.m_bOneShot = A.m_bPlaying = true; A.m_SpaceB = -1;
            A.m_bTip = A.m_bIdleBreak = true; A.m_bTipStart = A.m_bTipTravel = A.m_bTipBend = A.m_bTipFlip = false; A.m_TipScale = 0; A.m_TipRate = 1; A.m_bTipMirrorWas = A.m_bMirror;
            if (static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }(); bLog) std::printf("[AnimIdle] an idle variation: clip %d, pose %.1f cm off\n", Best, BestE * 100);
        }

        static bool MixLate() noexcept { static const bool b = [] { const char* e = xlionrender::Env("XLION_ANIM_MIXLATE"); return e && *e == '1'; }(); return b; }      // (1: as before 2026-12-25)
        static float ShareNow(const animation& A, const xanim_package::anim_package& Pkg, int Slow, int Fast, float Scale) noexcept      // (of the faster loop, at the speed he goes)
        { return xanimation::ShareOfFast(std::hypot(A.m_Move.m_X, A.m_Move.m_Z) / std::max(1e-6f, A.m_Speed * Scale), xanimation::ClipVelocity(Pkg, Slow).Length(), xanimation::ClipVelocity(Pkg, Fast).Length()); }
        // XLION_LOOKLEAD_CLIP (the Animator 2027-01-02, the slow start): in Locomotion.LookLead's wait the capsule sped up by the controller's
        // own rate (0 to 0.78 m/s in 0.15 s), then the start clip took over at 0.3 m/s and braked it: a lurch. Now the lead drives it in the
        // wait too, at the start clips' own rate; it still goes from the first picture (R253: no input lag).
        static bool LookLeadByClip(void) noexcept { static const bool b = [] { const char* e = xlionrender::Env("XLION_LOOKLEAD_CLIP"); return !(e && *e == '0'); }(); return b; }
        // the start clips' rate: of the clips that play once and begin at rest, the fastest speed-up over their first 0.3 s (m/s2; 4.5 without one)
        float StartRate(const xanim_package::anim_package& Pkg) noexcept
        {
            static std::unordered_map<const void*, float> s_Rate; if (const auto It = s_Rate.find(&Pkg); It != s_Rate.end()) return It->second;
            float R = 0; for (int c = 0; c < int(Pkg.getClips().size()); ++c) { const auto& C = Pkg.getClips()[std::size_t(c)]; if (C.m_bLoop || C.m_FPS <= 0 || float(C.m_nFrames) / float(C.m_FPS) < 0.4f) continue;
                if (xanimation::ClipVelocityAt(Pkg, c, 0.0f).Length() < 0.1f) R = std::max(R, xanimation::ClipVelocityAt(Pkg, c, 0.3f).Length() / 0.3f); }
            R = R > 0.2f ? std::min(R, 8.0f) : 4.5f; std::printf("[AnimStart] the start clips' rate %.2f m/s2 (XLION_LOOKLEAD_CLIP)\n", R); return s_Rate[&Pkg] = R;
        }
        void LeadTravel(animation& A, const xmath::fvec3& V, xlioncore::locomotion* pLoco, const xanim_package::anim_package* pPkg, const xlioncore::transform* pT, float Dt, float Long = 0, float* pHeldT = nullptr, float* pHeldYaw = nullptr, anim_poser::anim_track* pTr = nullptr, const xmath::fvec3& At = xmath::fvec3(0, 0, 0), std::uint64_t Self = 0) noexcept      // (At: its capsule, Self's. Long: an animal's front feet from its hips, in the world; 0: an upright body)
        {
            const bool bCan = A.m_ClipLead > 0 && pLoco && pPkg && pT && Dt > 0 && A.m_bMatching && ((!A.m_bOneShot && !A.m_bTip) || (A.m_bTip && A.m_bTipStart)) && (!A.m_bLeadHold || A.m_bTip || (A.m_LeadT > 0 && !A.m_bDown && LookLeadByClip())) && A.m_Clip >= 0 && A.m_Clip < int(pPkg->getClips().size());
            if (pTr) { pTr->m_Swing = xmath::fvec3(0, 0, 0); pTr->m_FeetAsk = pTr->m_FeetGo = 0; if (!bCan || A.m_bTip) pTr->m_Pivot = 0; }
            if (!bCan) { A.m_bLeading = false; if (pLoco) pLoco->m_DriveT = 0; return; }
            const bool bLookHold = A.m_bLeadHold && A.m_LeadT > 0 && !A.m_bTip;      // (Locomotion.LookLead's wait, XLION_LOOKLEAD_CLIP: the capsule goes at once, at the start clips' rate; the drawn body still waits)
            const bool bShoved = A.m_ShoveT > 0 && A.m_ShoveAge < 0.1f && A.m_bLeading;            // (the capsule is still being given the speed)
            // (a wall it goes along, or into, and which way it holds: by over 0.8 m/s, or by a quarter for a tenth of a second)
            float NoT = 0, NoYaw = 0; float &HeldT = pHeldT ? *pHeldT : NoT, &HeldYaw = pHeldYaw ? *pHeldYaw : NoYaw;
            const bool bHeldWas = HeldT >= 0.1f, bAlong = pTr && Long > 0 && xlionrender::WallAlong();
            if (auto Held = A.m_LeadVel - V; !A.m_bLeading || bShoved || A.m_bTip || !xlionrender::WallHolds()) HeldT = 0;
            else { Held.m_Y = 0; const float h = Held.Length(); HeldT = h > 0.8f ? 1.0f : h > 0.25f ? HeldT + Dt : HeldT < 0.1f ? 0.0f : HeldT; if (HeldT >= 0.1f && h > (bAlong || (pTr && pTr->m_WallStand.Stands()) ? 0.25f : 0.02f)) { const float Yaw = std::atan2(Held.m_X, Held.m_Z); if (bAlong && bHeldWas && std::fabs(std::remainder(Yaw - HeldYaw, 6.2831853f)) > 0.6f) { pTr->m_bCorner = true; pTr->m_HeldYaw2 = HeldYaw; } HeldYaw = Yaw; } } if (pTr && HeldT < 0.1f) pTr->m_bCorner = false;
            if (!A.m_bLeading || (!bShoved && (V - A.m_LeadVel).Length() > 0.8f)) { A.m_LeadVel = V; A.m_LeadDebt = 0; A.m_LeadIdle = 0; A.m_LeadStop = -1; }     // (taken over from the controller, or held back by the world)
            A.m_bLeading = true;
            const float Sc = std::max(1e-6f, pT->m_Scale.m_X);
            const auto  Ask = xmath::fvec3(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z) * (std::max(0.0f, pLoco->m_ActionSpeed) * m_LeadTop);      // (what it carries: R277)
            const float Sa = Ask.Length(), Sv = A.m_LeadVel.Length();
            const auto& C = pPkg->getClips()[std::size_t(A.m_Clip)];
            const float Sclip = xanimation::ClipVelocityAt(*pPkg, A.m_Clip, A.m_Time).Length() * Sc * A.m_Speed;
            auto Want = Ask;
            if (A.m_bTip && A.m_bTipTravel)
            {   // (a turn-around at a run: the capsule goes as the clip goes, at the clip's own braking and push-off)
                auto Vc = xanimation::ClipVelocityAt(*pPkg, A.m_Clip, A.m_Time, 0.1f) * (Sc * A.m_Speed * A.m_TipRate); Vc.m_Y = 0; if (A.m_bMirror) Vc.m_X = -Vc.m_X;
                if (A.m_bTipFlip) { const float w = std::clamp((A.m_Time - A.m_FlipFrom) / std::max(0.05f, A.m_FlipGoes - A.m_FlipFrom), 0.0f, 1.0f), a = A.m_FlipOff[0] + (A.m_FlipOff[1] - A.m_FlipOff[0]) * w, c = std::cos(a), s = std::sin(a); Vc = xmath::fvec3(Vc.m_X * c + Vc.m_Z * s, 0, Vc.m_Z * c - Vc.m_X * s); }
                Vc = pT->m_Rotation * Vc; Vc.m_Y = 0;
                auto dV = Vc - A.m_LeadVel; const float Mx = 20.0f * Sc * Dt, L = dV.Length();
                A.m_LeadVel = A.m_LeadVel + (L > Mx ? dV * (Mx / L) : dV); A.m_LeadIdle = A.m_LeadDebt = 0; A.m_LeadStop = -1;
                pLoco->m_Drive = A.m_LeadVel; pLoco->m_DriveT = 0.1f; pLoco->m_DrivePush = 4;
                A.m_Move = A.m_LeadVel; A.m_MoveAhead = Ask;
                return;
            }
            if (A.m_bTip) { Want = xmath::fvec3(0, 0, 0); A.m_LeadIdle = 0; }       // (a turn into a start: the turn clip has no travel, so neither has the capsule; the start clip is found from rest when the turn ends. Moving under the turn, the body stood, then went 0 -> 1.5 m/s in 0.1 s into the steady loop: 1.3 g)
            else if (!C.m_bLoop)                                                    // (a transition: its speed now, a step longer when the ask is faster - inside the stride warp)
            {
                const auto Dir = Sa > 0.05f ? Ask * (1.0f / Sa) : Sv > 0.05f ? A.m_LeadVel * (1.0f / Sv) : xmath::fvec3(0, 0, 0);
                Want = Dir * (Sa > 0.05f ? std::min(Sa, Sclip * 1.2f) : std::min(Sclip, Sv));      // (stopping, a clip never speeds it up)
            }
            else if (Sa > 0.05f && Sv < 0.1f && Sclip < 0.1f && A.m_LeadIdle < 0.12f && !bLookHold) { Want = xmath::fvec3(0, 0, 0); A.m_LeadIdle += Dt; }      // (standing, just asked: a search is due - the start clip is found from rest)
            if (Sa < 0.05f || Sv > 0.3f) A.m_LeadIdle = Sa < 0.05f ? 0.0f : A.m_LeadIdle;
            // (an animal that goes where it faces: which way that is, and how far it has yet to turn)
            auto Fw = pT->m_Rotation * xmath::fvec3(0, 0, 1); Fw.m_Y = 0; Fw = Fw.NormalizeSafeCopy(); const bool bFaces = Long > 0 && !A.m_bTip && !A.m_bShoveStep && A.m_FacePlan.m_bMayTipStart;
            // (or it stands and is asked to face another way: it steps round where it is, at its walk's pace)
            const auto Fc = xmath::fvec3(pLoco->m_Face.m_X, 0, pLoco->m_Face.m_Z); const bool bStands = Long > 0 && !A.m_bTip && !A.m_bShoveStep && !A.m_FacePlan.m_bMayTipStart && Sa < 0.05f && Fc.LengthSq() > 1e-6f; const auto& Wa = bStands ? Fc : Ask;
            const float Left = (bFaces && Sa > 0.05f) || bStands ? std::fabs(std::atan2(Fw.m_Z * Wa.m_X - Fw.m_X * Wa.m_Z, Fw.Dot(Wa))) : 0.0f;
            // the budget
            const float Behind = Sa > 0.05f && Left < 0.35f ? Sa - A.m_LeadVel.Dot(Ask) / Sa : 0.0f;
            A.m_LeadDebt = Sa > 0.05f ? std::max(0.0f, A.m_LeadDebt + Behind * Dt) : 0.0f;
            if (Behind < 0.05f * Sa || A.m_bTip) A.m_LeadDebt = 0;                  // (a turn is not lag: the budget starts when it ends)
            if (Sa > 0.05f) { const float w = std::clamp((A.m_LeadDebt - 0.7f * A.m_ClipLead) / (0.3f * A.m_ClipLead), 0.0f, 1.0f); Want = Want + (Ask - Want) * w; }
            // (a stop has a budget too: from the speed it had, the ground a person needs at 0.7 x LeadAccel and a hand's breadth; the clip may stop
            // sooner, never later)
            if (Sa > 0.05f) A.m_LeadStop = -1;
            else
            {
                if (A.m_LeadStop < 0) A.m_LeadStop = Sv * Sv / (1.4f * A.m_LeadAccel * m_LeadK * Sc) + 0.1f * Sc;
                const float Vm = std::sqrt(std::max(0.0f, 1.4f * A.m_LeadAccel * m_LeadK * Sc * A.m_LeadStop));
                if (const float Wl = Want.Length(); Wl > Vm) Want = Want * (Vm / Wl);
                A.m_LeadStop = std::max(0.0f, A.m_LeadStop - Sv * Dt);
                // (a person does not creep: under 10 cm/s with nothing asked it stands. Held at the clip's speed and let a hand's breadth more, the body
                // crept on at 7 cm/s for a second after a door use; the matcher took that for a step, played a side step turned to where it crept, and
                // its knee went 5 cm into the shut door, 2027-01-02)
                static const bool s_bCreeps = [] { const char* p = xlionrender::Env("XLION_ANIM_CREEP"); return p && *p == '1'; }();
                if (!s_bCreeps && Sv < 0.1f * Sc) Want = xmath::fvec3(0, 0, 0);
            }
            if (A.m_bShoveStep) Want = xmath::fvec3(0, 0, 0);
            if (bFaces || bStands)      // (its speed the way it faces, less while there is much to turn; what it still goes to the side its feet take away as hard as they grip)
            {
                // (coming about: it brakes and turns round its middle, so its hips - the capsule's place - go aside meanwhile. That is no speed of the body's: it is given to the capsule and to the steps, and taken out of what
                // the capsule went before anything reads it)
                const auto It = m_Match.find(pPkg); const auto* pMap = pTr && It != m_Match.end() && xlionrender::ComesAbout() ? &It->second.m_Map : nullptr;
                const auto Cm = pMap ? xanimation::ComeAbout(Long, bStands ? 0.0f : Sa > 0.05f ? Sa : Sv, Sv, Left, pMap->gait(0) * Sc, xlionrender::TurnFeet(pMap->gait(0), pMap->gait(bStands ? 0 : 1)) * Sc) : xanimation::coming_about{ .m_Speed = xanimation::SpeedInTurn(Long, Sa, Left) };
                if (pMap)
                {
                    const float w = pTr->m_TurnWas; pTr->m_Pivot += (Cm.m_Pivot - pTr->m_Pivot) * (1 - std::exp(-Dt / 0.05f)); 
                    // (the line from its hips to its chest: its front is ahead of that by two thirds of the bend of its back. By the front alone the middle of the back went to and fro at 1.8 g)
                    const float Line = std::atan2(Fw.m_X, Fw.m_Z) - 0.66f * A.m_WarpBack, dL = std::remainder(Line - pTr->m_LineWas, 6.2831853f), wl = std::fabs(dL) < 0.35f ? dL / Dt : 0.0f; pTr->m_LineWas = Line;
                    pTr->m_Swing = xmath::fvec3(std::cos(Line), 0, -std::sin(Line)) * (-pTr->m_Pivot * wl);
                    pTr->m_FeetGo = xanimation::FeetIn(Long, pTr->m_Pivot, Sv, w); pTr->m_FeetAsk = Left > (bStands ? 0.1745f : 0.5236f) ? std::max(pTr->m_FeetGo, Cm.m_Feet) : pTr->m_FeetGo;
                }
                if (bFaces) Want = Fw * (Sa > 0.05f ? std::min(Want.Length(), Cm.m_Speed) : Want.Length());
                if (bFaces) { const auto Along = Fw * A.m_LeadVel.Dot(Fw), Aside = A.m_LeadVel - Along; const float l = Aside.Length(), Most = xanimation::turn_grip_v * Dt; A.m_LeadVel = Along + (l > Most ? Aside * (1 - Most / l) : xmath::fvec3(0, 0, 0)); }
            }
            // (round a curve he turns as hard as the set's own curves do; what is left of the change is speeding up or braking. Held to the brake's 4.5 m/s2 he ran no curve
            // tighter than 52 degrees a second, fell 50 degrees behind and turned in steps, 2026-12-24)
            if (!A.m_bTip && !A.m_bShoveStep && A.m_CurveAccel > A.m_LeadAccel && std::fabs(A.m_Curve.m_Rate) > 0.35f && Sa > 0.05f && Sv > 0.5f * Sc)
            {
                const auto& L = A.m_LeadVel; const float Off = std::atan2(L.m_Z * Want.m_X - L.m_X * Want.m_Z, L.m_X * Want.m_X + L.m_Z * Want.m_Z), Mt = A.m_CurveAccel * Sc / Sv * Dt, a = std::clamp(Off, -Mt, Mt), c = std::cos(a), s = std::sin(a);
                A.m_LeadVel = xmath::fvec3(L.m_X * c + L.m_Z * s, 0, L.m_Z * c - L.m_X * s);
            }
            auto dV = Want - A.m_LeadVel; dV.m_Y = 0;
            const float Mx = (A.m_bShoveStep ? 2.5f : bLookHold ? StartRate(*pPkg) * m_LeadK : A.m_LeadAccel * m_LeadK) * Sc * Dt, L = dV.Length();      // (caught in steps, not on a brake: people come to rest at 2 to 3 m/s2)
            A.m_LeadVel = A.m_LeadVel + (L > Mx ? dV * (Mx / L) : dV);
            // (held there: asked for a step's worth more than it goes, so it is off again when the wall ends. Asked for all of it, it went from nothing to 0.8 m/s and back five times a second)
            if (HeldT >= 0.1f) { const xmath::fvec3 n(std::sin(HeldYaw), 0, std::cos(HeldYaw)); const float In = V.Dot(n); const bool bStood = pTr && pTr->m_WallStand.Stands();
                // (room again: a hand's width further than where it was held. By its speed, an animal its own long body pushes back from a wall came forward into that gap at 0.8 m/s and met the wall anew, 11 g, time after time)
                bool bRoom = In > 0.3f * Sc; if (pTr && xlionrender::WallStands()) { auto& Gone = pTr->m_HeldGone; Gone = bHeldWas ? Gone + In * Dt : 0.0f; if (Gone > 0) Gone *= std::exp(-Dt); bRoom = Gone > 0.12f * Sc; }
                // (alongside: is the wall still there beside it. As it turns its hips come up to a metre and a half nearer, which was taken for room)
                if (bAlong && pTr->m_HeldInto > 0) bRoom = !xlioncore::physics::CastShapeClosest(getGameMgr(), At, xlioncore::physics::query_shape::Capsule(xmath::fvec3(0, 0.75f * Sc, 0), xmath::fvec3(0, 1.1f * Sc, 0), 0.2f * Sc), n * (Long + 0.8f * Sc), Self, true).m_bHit;
                if ((bStood ? pTr->m_WallStand.Past(At, n, Sc) : bRoom) || Ask.Dot(n) + (bAlong ? pTr->m_HeldInto : 0.0f) < 0.05f * Sc) HeldT = 0; else A.m_LeadVel = xanimation::HeldBack(A.m_LeadVel, n, bStood ? std::min(In, 0.1f * Sc) : In, 1.5f * Mx); }
            // (all of it held: it stands. Its capsule goes on asking for that step's worth, so it goes on when there is room)
            bool bStopped = false; if (pTr && xlionrender::WallStands()) { const auto Mi = m_Match.find(pPkg); if (HeldT >= 0.1f && (Sa > 0.05f || (bAlong && pTr->m_HeldInto > 0.05f)) && Mi != m_Match.end()) { const xmath::fvec3 n(std::sin(HeldYaw), 0, std::cos(HeldYaw)), nWas(std::sin(pTr->m_HeldYaw2), 0, std::cos(pTr->m_HeldYaw2)); bStopped = pTr->m_WallStand.Tick(bAlong && pTr->m_bCorner ? xanimation::AlongWall(Ask, n, &nWas) : Ask, n, pTr->m_WallStand.Stands() ? 0.0f : V.Dot(n), Mi->second.m_Map.gait(0) * Sc, Dt, At, pTr->m_DrawnV); } else pTr->m_WallStand.Off(); }
            const auto Swing = pTr ? pTr->m_Swing : xmath::fvec3(0, 0, 0); pLoco->m_Drive = A.m_LeadVel + Swing; pLoco->m_DriveT = 0.1f; pLoco->m_DrivePush = bShoved ? 30.0f : Swing.LengthSq() > 1e-4f ? 4.0f : 1.0f;
            A.m_Move = bStopped || bLookHold ? xmath::fvec3(0, 0, 0) : A.m_LeadVel; A.m_MoveAhead = bStopped ? xmath::fvec3(0, 0, 0) : bFaces ? Fw * Sa : Ask;         // (the warp and the search: the body as it goes now, and where it is asked to go)
        }

        // (the ladder: how much a climbing clip's rise is stretched - the loop's own rise a pass made two rungs; the way on and the step off by the
        // same factor, so the three stay one climb. Without a loop named, the clip's own rise)
        static float RungStretch(const xanim_package::anim_package& Pkg, const animation& A, float ScaleY) noexcept
        {
            if (A.m_Clip == A.m_LadderEnd && A.m_LadderEndRise > 0) return A.m_LadderEndRise;      // (the step off lands on the floor at the top, not where two rungs a pass left it)
            const int L = A.m_LadderLoop >= 0 && A.m_LadderLoop < Pkg.m_nClips ? A.m_LadderLoop : A.m_Clip; const auto& C = Pkg.getClips()[L];
            if (C.m_nFrames <= 0 || C.m_FPS <= 0) return 1;
            const float R = xanimation::RootStep(Pkg, L, 0, float(C.m_nFrames) / float(C.m_FPS)).m_Move.m_Y * ScaleY;
            return R > 0.05f ? 2 * A.m_RungSpacing / R : 1;
        }

        void Switch(const xecs::component::entity& Ent, animation& A, animation::switch_reason Why, int Clip, float Time, float PoseErr) noexcept
        {
            // (not the matcher's own jumps: tried, G9/G10 vs G7/G8 - its entries are chosen near (p50 20 cm) and longer blends there slid the
            // feet: strafe 0.10 -> 0.32 m/s, roll 0.13 -> 0.28, run_jump 0.12 -> 0.35, a pop on the walk. Its blend stays the Animation's)
            if (PoseErr >= 0 && Why != animation::switch_reason::MATCH) if (const float B = BlendFor(A.m_BlendTime, PoseErr); B > A.m_BlendTime) m_Poser.LongerBlend(Ent.m_Value, B);
            SwitchClip(A, Why, Clip, Time, PoseErr);
        }

        // (an action asked in the middle of a walk and a run blended comes back to that blend: come back to the walk alone, a run went on from a climb at its walk)
        static bool BackSpace(void) noexcept { static const bool b = [] { const char* e = xlionrender::Env("XLION_ANIM_BACKSPACE"); return !(e && *e == '0'); }(); return b; }
        static void LeaveSpace(animation& A) noexcept { A.m_RetSpaceB = BackSpace() ? A.m_SpaceB : -1; if (A.m_RetSpaceB >= 0) { A.m_RetSpaceW = A.m_SpaceW; A.m_RetSpaceOff = A.m_SpaceOff; } A.m_SpaceB = -1; }

        // An action that began in a walk or a run goes back into the two mixed, as his speed is now and not as it was: a jump asked at a walk of 1.3 m/s and landed at 3.8 went on as
        // a walk at twice its speed until the matcher looked again, 2026-12-25
        void BackInMix(animation& A, const xanim_package::anim_package& Pkg, const xskeleton::skeleton* pSkel, float Scale) noexcept
        {
            const auto It = m_Match.find(&Pkg); if (MixLate() || !BackSpace() || !A.m_bMatching || A.m_bTip || A.m_ReturnClip < 0 || It == m_Match.end() || It->second.m_SpN <= 0) return;
            const auto& M = It->second; const auto Len = [&](int c) { const auto& C = Pkg.getClips()[std::size_t(c)]; return C.m_FPS > 0 && C.m_nFrames > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 1.0f; };
            if (A.m_RetSpaceB < 0 && (A.m_ReturnClip == M.m_SpA || A.m_ReturnClip == M.m_SpB))
            {
                const float La = Len(M.m_SpA), Lb = Len(M.m_SpB); float t = A.m_ReturnClip == M.m_SpA ? A.m_ReturnTime : (A.m_ReturnTime - M.m_SpOff) / Lb * La; if (BackMirror(A)) t += pSkel ? OtherFoot(Pkg, *pSkel, M.m_SpA) : 0.5f * La;
                t = std::fmod(t, La); A.m_ReturnTime = t < 0 ? t + La : t; A.m_ReturnClip = M.m_SpA; A.m_RetSpaceB = M.m_SpB; A.m_RetSpaceOff = M.m_SpOff;
            }
            if (A.m_ReturnClip == M.m_SpA && A.m_RetSpaceB == M.m_SpB) A.m_RetSpaceW = ShareNow(A, Pkg, M.m_SpA, M.m_SpB, Scale);
        }

        // How far on in a loop the other foot does the same (s): half a stride, and how many strides a loop holds is the clip's own affair (one in some sets, four in others: half of
        // THAT loop is the same foot again). Found from its poses: the shift at which the loop is most like itself mirrored
        float OtherFoot(const xanim_package::anim_package& Pkg, const xskeleton::skeleton& Skel, int c) noexcept
        {
            const auto Key = std::pair<const void*, int>{ &Pkg, c }; if (const auto it = m_OtherFoot.find(Key); it != m_OtherFoot.end()) return it->second;
            const auto& C = Pkg.getClips()[std::size_t(c)]; const float Fps = std::max(1.0f, float(C.m_FPS)), L = float(C.m_nFrames) / Fps; float Best = 0.5f * L, Err = 1e9f;
            if (const auto *pM = PosesOf(Pkg, Skel, c, true), *pC = PosesOf(Pkg, Skel, c); pM && pC)
                for (int s = 1; s < int(C.m_nFrames); ++s)
                {
                    float E = 0; for (int k = 0; k < 16; ++k) E += xlocomotion::motion::PoseErrorAt(*pM, Fps, true, k * L / 16, *pC, Fps, true, std::fmod(k * L / 16 + s / Fps, L), true, xlocomotion::motion::turned_apart_v);
                    if (E < 0.95f * Err) { Err = E; Best = s / Fps; }      // (the first of the strides, but for one clearly better)
                }
            return m_OtherFoot[Key] = Best;
        }

        // Where a one-shot's return clip starts, from the pose it leaves (xlocomotion::motion::ChooseStart), and how far off that is. Coming back to a walk and a run
        // blended, the poses compared are those of the one that is more of it: a run entered where the WALK fits put its other foot down, 0.15 s of both feet sliding after a jump
        // (played mirrored or not, what a one-shot goes back to: as it was before a turn; not, into a walk and run mixed or after a vault played mirrored - a set's walk and run have both feet)
        static bool BackMirror(const animation& A) noexcept { return A.m_bTip ? A.m_bTipMirrorWas : A.m_bMirror && (A.m_RetSpaceB < 0 || MixLate()) && !(A.m_TravPath.m_C.m_bMirror && A.m_Clip == A.m_TravPath.m_C.m_Clip); }
        static bool BackByBones() noexcept { static const bool b = [] { const char* e = xlionrender::Env("XLION_ANIM_BACKBONES"); return !(e && *e == '0'); }(); return b; }      // (0: where the body heads weighs too, as before 2026-12-25)
        xlocomotion::motion::start_choice BackAt(const animation& A, const xanim_package::anim_package& Pkg, const xskeleton::skeleton& Skel, float Time, bool bMirror, bool bSay = false) noexcept
        {
            const auto Clips = Pkg.getClips(); const auto& Co = Clips[std::size_t(A.m_Clip)]; const auto Len = [&](int c) { const auto& C = Clips[std::size_t(c)]; return C.m_FPS > 0 && C.m_nFrames > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 1.0f; };
            const bool bB = BackSpace() && A.m_RetSpaceB >= 0 && A.m_RetSpaceB < int(Clips.size()) && A.m_RetSpaceW > 0.5f; const int c = bB ? A.m_RetSpaceB : A.m_ReturnClip; const auto& Cn = Clips[std::size_t(c)];
            const float La = Len(A.m_ReturnClip), Lb = Len(c), Half = A.m_RetSpaceB >= 0 && A.m_bMirror && !bMirror ? OtherFoot(Pkg, Skel, c) : 0.0f, In = std::fmod((bB ? A.m_ReturnTime / La * Lb + A.m_RetSpaceOff : A.m_ReturnTime) - Half + 2 * Lb, Lb);      // (out of a clip played mirrored into a walk and run that are not: compared as mirrored too, and entered half a stride on, where the other foot does the same)
            auto Ch = xlocomotion::motion::ChooseStart(In, true, PosesOf(Pkg, Skel, A.m_Clip, A.m_bMirror), float(Co.m_FPS), false, Time, PosesOf(Pkg, Skel, c, bMirror || Half > 0), float(Cn.m_FPS), Cn.m_bLoop, Cn.m_bLoop && BackByBones());
            if (Half > 0 && Ch.m_Time >= 0) Ch.m_Time = std::fmod(Ch.m_Time + Half, Lb);
            if (static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }(); bLog && bSay)
            {
                std::printf("[AnimBack] clip %d at %.2f s%s into clip %d%s: %s %.2f s (left at %.2f s, %.1f cm; best %.1f cm)", A.m_Clip, Time, A.m_bMirror ? " (mirrored)" : "", c, Half > 0 ? " (its other foot)" : "", Ch.m_bPoseMatched ? "best" : "kept", Ch.m_Time, In, Ch.m_InStepError * 100, Ch.m_PoseError * 100);
                if (const auto *pO = PosesOf(Pkg, Skel, A.m_Clip, A.m_bMirror), *pN = PosesOf(Pkg, Skel, c, bMirror || Half > 0); pO && pN) for (int k = 0; k < 16; ++k) std::printf(" %.0f", 100 * xlocomotion::motion::PoseErrorAt(*pO, float(Co.m_FPS), false, Time, *pN, float(Cn.m_FPS), Cn.m_bLoop, k * Lb / 16, true, xlocomotion::motion::turned_apart_v));
                std::printf("\n");
            }
            if (bB && Ch.m_Time >= 0) { Ch.m_Time = std::fmod((Ch.m_Time - A.m_RetSpaceOff) / Lb * La, La); if (Ch.m_Time < 0) Ch.m_Time += La; }
            return Ch;
        }

        // (bMirror: the clip's poses as it plays mirrored - each bone its mirror source's position reflected across the clip's mirror plane,
        // the trajectory too; nullptr when the skeleton has no mirror. Before, a mirrored side was never compared: no pose-matched start, no
        // blend from the distance - the leap's mirrored take-off popped until a 0.4 s rule for it alone, 2026-12-21)
        const xlocomotion::motion::clip_poses* PosesOf(const xanim_package::anim_package& P, const xskeleton::skeleton& S, int c, bool bMirror = false) noexcept
        {
            if (c < 0 || c >= int(P.getClips().size()) || P.m_nBones != S.getBones().size()) return nullptr;
            const auto Key = std::pair<const void*, int>{ &P, bMirror ? -1 - c : c };
            if (auto it = m_PoseBakes.find(Key); it != m_PoseBakes.end()) return &it->second;
            if (bMirror)
            {
                auto& SD = m_Skeletons[&S]; if (SD.m_Parent.size() != S.getBones().size()) SD = xanimation::MakeSkeleton(S);
                if (SD.m_Mirror.empty() || SD.m_Mirror.m_Bones.size() != S.getBones().size()) return nullptr;
                const auto* pSrc = PosesOf(P, S, c, false); if (!pSrc) return nullptr;
                // (the bones reflect across the skeleton's own plane - the pose is mirrored in its local frame (SampleLocalMirrored); the
                // trajectory, root motion, across the clip's plane (ClipMirrorNormal: turned with its facing) as the root motion plays)
                const auto Nb = SD.m_Mirror.m_Normal, Nt = xanimation::ClipMirrorNormal(SD, P, c);
                auto Ref = [&](const xmath::fvec3& V) { return V - Nb * (2.0f * V.Dot(Nb)); };
                auto RefT = [&](const xmath::fvec3& V) { return V - Nt * (2.0f * V.Dot(Nt)); };
                xlocomotion::motion::clip_poses M; M.m_bTrajectory = pSrc->m_bTrajectory; M.m_Frames.resize(pSrc->m_Frames.size());
                const std::size_t nB = S.getBones().size();
                for (std::size_t f = 0; f < M.m_Frames.size(); ++f)
                {
                    const auto& Fs = pSrc->m_Frames[f]; auto& Fm = M.m_Frames[f]; Fm.resize(Fs.size());
                    for (std::size_t i = 0; i < nB && i < Fs.size(); ++i) { const int s = SD.m_Mirror.m_Bones[i].m_Src; Fm[i] = Ref(Fs[std::size_t(s >= 0 && std::size_t(s) < nB ? s : int(i))]); }
                    for (std::size_t i = nB; i < Fs.size(); ++i) Fm[i] = RefT(Fs[i]);      // (the trajectory)
                }
                return &(m_PoseBakes[Key] = std::move(M));
            }
            return &(m_PoseBakes[Key] = xlocomotion::motion::GroundedPoses(P, S.getBones(), c));
        }

        static float ClipLen(const xanim_package::anim_package& Pkg, int c) noexcept { if (c < 0) return 0.0f; const auto& C = Pkg.getClips()[std::size_t(c)]; return C.m_FPS > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 0.0f; }
        // A blend space's weights at a sample (the axis inputs, or the smoother's)
        static std::vector<float> SpaceWeights(const xlocomotion::state_play& P, xanimation::blend_space::point At) noexcept
        {
            std::vector<xanimation::blend_space::point> Pt; for (auto& Q : P.m_Points) Pt.push_back({ Q.m_X, Q.m_Y });
            std::vector<float> W(Pt.size()); xanimation::blend_space::Weights(Pt, At, W); return W;
        }
        // A blend space's heaviest point: its clip, that clip's length over the first point's (the clock the renderer runs the space on), its
        // point index; { -1, 1, 0 }: none
        struct heaviest { int m_Clip = -1; float m_Scale = 1; std::size_t m_Point = 0; };
        static heaviest Heaviest(const xlocomotion::state_play& P, const std::vector<float>& W, const xanim_package::anim_package& Pkg) noexcept
        {
            if (W.empty() || W.size() != P.m_Points.size()) return {};
            const auto k = std::size_t(std::max_element(W.begin(), W.end()) - W.begin());
            const int c = Pkg.findClipIndex(xstrtool::CRC32(P.m_Points[k].m_Clip)); const float L0 = ClipLen(Pkg, Pkg.findClipIndex(xstrtool::CRC32(P.m_Points[0].m_Clip)));
            return { c, c >= 0 && L0 > 0 ? ClipLen(Pkg, c) / L0 : 1.0f, k };
        }
        // A blend space state: Clip = its first point's clip, the other points mixed in by their weights at the inputs now (the renderer
        // samples them at Clip's phase; the clock runs at the blend's cycle length). Main / Scale: its heaviest clip (Heaviest)
        static void StatesMix(animation& A, const xlocomotion::state_play& P, const xanimation::state::snapshot& Snap, const xanim_package::anim_package* pPkg, std::string& Words, xanimation::blend_space::smoother& Sm, float Dt, states_run& Run) noexcept
        {
            A.m_nMix = 0; A.m_MixLength = 0; Words.clear(); Run.m_Main = -1; Run.m_MainScale = 1; Run.m_MainName.clear();
            if (P.m_AxisX < 0 || P.m_Points.empty() || !pPkg) return;
            const auto V = [&](int i) { return i >= 0 && i < int(Snap.m_Values.size()) ? Snap.m_Values[std::size_t(i)] : 0.0f; };
            const auto W = SpaceWeights(P, Sm.Step({ V(P.m_AxisX), V(P.m_AxisY) }, Dt, P.m_AxisSmoothing));
            if (const auto H = Heaviest(P, W, *pPkg); H.m_Clip >= 0) { Run.m_Main = H.m_Clip; Run.m_MainScale = H.m_Scale; Run.m_MainName = P.m_Points[H.m_Point].m_Clip; }
            const auto Len = [&](int c) { return ClipLen(*pPkg, c); };
            const int c0 = pPkg->findClipIndex(xstrtool::CRC32(P.m_Points[0].m_Clip));
            A.m_MixLength = W[0] * Len(c0);
            for (std::size_t k = 1; k < W.size(); ++k)
            {
                if (W[k] < 1e-3f) continue;
                const int c = pPkg->findClipIndex(xstrtool::CRC32(P.m_Points[k].m_Clip)); if (c < 0) continue;
                if (A.m_nMix == A.m_MixClip.size()) break;      // ponytail: 8 clips mixed at once (a 9-point grid gives at most 4)
                A.m_MixClip[A.m_nMix] = std::int16_t(c); A.m_MixW[A.m_nMix] = W[k]; ++A.m_nMix; A.m_MixLength += W[k] * Len(c);
            }
            for (std::size_t k = 0; k < W.size(); ++k) if (W[k] >= 1e-3f) Words += std::format("{}{} {:.0f}%", Words.empty() ? "" : ", ", P.m_Points[k].m_Clip, W[k] * 100);
        }

        void RunStates(const xecs::component::entity& Ent, animation& A, const xlioncore::locomotion* pLoco, const xanim_package::anim_package* pPkg, const xskeleton::skeleton* pSkel, float Dt, double Now) noexcept
        {
            auto* pC = static_cast<const xlocomotion::controller*>(xlioncore::resources::GetResource(xrsc::locomotion_controller_type_guid_v.m_Value, A.m_States.m_Instance.m_Value));
            if (!pC) { A.m_StatesNow = "(the Locomotion is not loaded)"; return; }
            auto& Run = m_States[Ent.m_Value];
            namespace st = xanimation::state;
            bool bEnter = false;
            if (Now < Run.m_GameTime) Run.m_pRes = nullptr;     // (Play again: the game's clock started over)
            Run.m_GameTime = Now;
            if (Run.m_pRes != pC)          // (new or recompiled: read its table, start in its initial path)
            {
                Run = {}; Run.m_pRes = pC; Run.m_GameTime = Now; std::string Txt;
                if (!pC->Read(xlocomotion::states_file_v, Txt)) Run.m_Why = "the Locomotion has no states (compile it again?)";
                else if (!Run.m_S.FromText(Txt, Run.m_Why)) Run.m_Why = "its states could not be read: " + Run.m_Why;
                if (Run.m_Why.empty()) { Run.m_R.Begin(Run.m_S.m_Table); Run.m_Snap.Init(Run.m_S.m_Table); bEnter = true; }
            }
            if (pLoco) const_cast<xlioncore::locomotion*>(pLoco)->m_Events.clear();     // (an event lasts one update)
            if (!Run.m_Why.empty()) { A.m_StatesNow = Run.m_Why; return; }
            const auto& T = Run.m_S.m_Table;
            // a named exit opens on its clip event (fired last update) - at any level of the path - or at a rhythm channel's touch-down on the
            // clip playing (baked over it, as the editor does; ponytail: live channels from a physical body later - RagdollRhythm)
            Run.m_ExitHow.clear();      // (said only with the switch it lets through this update)
            // the clip the rhythm and the pose are read off: a blend space's heaviest (at its own time, by the shared phase), else the clip playing
            const int Cp = Run.m_Main >= 0 ? Run.m_Main : A.m_Clip; const float Sc = Run.m_Main >= 0 ? Run.m_MainScale : 1.0f;
            const std::string CpOf = Run.m_Main >= 0 && Run.m_Main != A.m_Clip ? ", read off " + Run.m_MainName : std::string{};
            for (std::size_t i = 0; i < T.m_Inputs.size(); ++i) { const float* p = pLoco ? pLoco->Find(T.m_Inputs[i].m_Name) : nullptr; Run.m_Snap.m_Values[i] = p ? *p : T.m_Inputs[i].m_Default; }     // (before the exits: a touch-down asks where the switch would go)
            // the clip a state starts from: its clip, or a blend space's heaviest at the inputs now (m_Scale: its length over the first point's)
            const auto StartClip = [&](const xlocomotion::state_play& P) -> heaviest
            {
                if (!pPkg) return {};
                const auto In = [&](int i) { return i >= 0 && i < int(Run.m_Snap.m_Values.size()) ? Run.m_Snap.m_Values[std::size_t(i)] : 0.0f; };
                if (P.m_AxisX >= 0 && !P.m_Points.empty())
                {
                    if (const auto H = Heaviest(P, SpaceWeights(P, { In(P.m_AxisX), In(P.m_AxisY) }), *pPkg); H.m_Clip >= 0) return H;
                    return { pPkg->findClipIndex(xstrtool::CRC32(P.m_Points[0].m_Clip)), 1.0f, 0 };
                }
                return { P.m_Clip.empty() ? -1 : pPkg->findClipIndex(xstrtool::CRC32(P.m_Clip)), 1.0f, 0 };
            };
            for (std::size_t k = 0; k < Run.m_R.m_Levels.size(); ++k)
            {
                const auto* pL = Run.m_R.Level(T, k); const int a = pL ? pL->Find(Run.m_R.m_Levels[k].m_Active) : -1;
                if (a < 0 || pL->m_States[std::size_t(a)].m_Exit != st::exit_kind::named) continue;
                const auto* pP = Run.m_S.Play(pL->m_States[std::size_t(a)].m_Id);
                bool bOpen = false;
                if (pP && pP->m_ExitEvent) { for (int i = 0; i < int(A.m_nFired); ++i) bOpen |= A.m_Fired[std::size_t(i)].m_NameHash == pP->m_ExitEvent; }
                else if (const auto* pTr = pP && pPkg && pSkel ? RhythmOf(*pPkg, *pSkel, Cp, pP->m_ExitBone) : nullptr)
                {   // a touch-down between last update's clip time and this one's (a loop that wrapped: past the last or up to the new); on a
                    // looping clip a moment: closed again first, so the switch happens at a touch-down, not any time after the first
                    if (A.m_bLoop) Run.m_R.m_Levels[k].Rearm(*pL, pL->m_States[std::size_t(a)].m_ExitMarker);
                    const float tNow = A.m_Time * Sc, tLast = Run.m_LastTime * Sc;
                    for (std::size_t i = 0; i < pTr->m_Down.size(); ++i)
                    {
                        const float d = pTr->m_Down[i];
                        if (!(tNow >= tLast ? d > tLast && d <= tNow : d > tLast || d <= tNow)) continue;
                        // R244: only the touch-down that lands the way the next state's clip does - the switch tried on a copy says which state
                        float Alike = 1; bool bLeave = true;
                        if (!pTr->m_DownVel.empty())
                        {
                            auto Dry = Run.m_R; Dry.m_Levels[k].Signal(*pL, pL->m_States[std::size_t(a)].m_ExitMarker); Dry.Decide(T, Run.m_Snap, Run.m_Tick + 1);
                            if (const auto* pTo = Dry.Leaf() != Run.m_R.Leaf() ? Run.m_S.Play(Dry.Leaf()) : nullptr)
                            {
                                const int New = StartClip(*pTo).m_Clip;
                                if (const auto* pN = New >= 0 ? RhythmOf(*pPkg, *pSkel, New, pP->m_ExitBone) : nullptr) bLeave = pTr->LeaveAt(i, *pN, &Alike);
                            }
                        }
                        if (bLeave) { bOpen = true; Run.m_ExitHow = std::format(", exit at the {} touch-down {:.2f} s{}, {:.0f} deg off", pP->m_ExitBone, d, CpOf, std::acos(std::clamp(Alike, -1.0f, 1.0f)) * 57.2958f); }
                    }
                }
                else bOpen = A.m_Time < Run.m_LastTime || !A.m_bPlaying;     // (no channel to bake: at the clip's end)
                if (bOpen) Run.m_R.m_Levels[k].Signal(*pL, pL->m_States[std::size_t(a)].m_ExitMarker);
            }
            Run.m_LastTime = A.m_Time;
            const auto Before = Run.m_R.Leaf(); const auto PathBefore = Run.m_R.Path(T);
            const auto D = Run.m_R.Decide(T, Run.m_Snap, ++Run.m_Tick);
            Run.m_R.Advance(T, Dt);
            const auto Leaf = Run.m_R.Leaf();
            const auto* pPlay = Run.m_S.Play(Leaf);
            if (Leaf != Before || bEnter)
            {
                Run.m_StartHow.clear();
                if (pPlay)
                {
                    const std::string& Clip = pPlay->m_AxisX >= 0 && !pPlay->m_Points.empty() ? pPlay->m_Points[0].m_Clip : pPlay->m_Clip;
                    // where the new clip starts: in step with a rhythm channel (the phase the clip playing had on it), pose matched (its frame
                    // nearest the pose now and where it heads), else at 0 - the editor's rules, xlocomotion::motion
                    float Start = 0; std::string How;
                    // the clips compared (the editor's ClipOf): the one the old state's rhythm and pose are read off, and the one the new state
                    // starts from (a blend space: its heaviest; its start goes to the first point's clock by the shared phase)
                    const auto Nw = StartClip(*pPlay); const int Old = Cp, New = Nw.m_Clip;
                    if (!bEnter && pPkg && pSkel && Old >= 0 && New >= 0)
                    {
                        const float OldT = A.m_Time * Sc;
                        // in step with a rhythm channel: R244 the plant that lands the way the old clip's foot did
                        float TIn = -1, Alike = 1;
                        if (!pPlay->m_InStepBone.empty() && !pPlay->m_bPoseMatch)
                            if (const auto *pO = RhythmOf(*pPkg, *pSkel, Old, pPlay->m_InStepBone), *pN = RhythmOf(*pPkg, *pSkel, New, pPlay->m_InStepBone); pO && pN)
                                if (const float Ph = pO->Phase(OldT); Ph >= 0) TIn = pN->TimeInStep(Ph, pO->Period(OldT), 0, pO->DownVelAt(OldT), &Alike);
                        // R245: in step unless pose match fits clearly better (the cost of motion matching: positions and where they head)
                        const auto& Co = pPkg->getClips()[std::size_t(Old)]; const auto& Cn = pPkg->getClips()[std::size_t(New)];
                        const auto Ch = TIn >= 0 || pPlay->m_bPoseMatch ? xlocomotion::motion::ChooseStart(TIn, pPlay->m_bPoseMatch, PosesOf(*pPkg, *pSkel, Old), Co.m_FPS, A.m_bLoop, OldT, PosesOf(*pPkg, *pSkel, New), Cn.m_FPS, pPlay->m_bLoop) : xlocomotion::motion::start_choice{};
                        const int Deg = int(std::lround(std::acos(std::clamp(Alike, -1.0f, 1.0f)) * 57.2958f));
                        if (Ch.m_Time >= 0)
                        {
                            Start = Ch.m_Time;
                            if (!Ch.m_bPoseMatched) How = std::format(", in step from {:.2f} s, {} deg off{}", Start, Deg, Ch.m_InStepError >= 0 ? std::format(", {:.1f} cm", Ch.m_InStepError * 100) : std::string{});
                            else if (TIn >= 0) How = std::format(", in step {:.1f} cm off: pose matched from {:.2f} s, {:.1f} cm off", Ch.m_InStepError * 100, Start, Ch.m_PoseError * 100);
                            else How = std::format(", pose matched from {:.2f} s, {:.1f} cm off", Start, Ch.m_PoseError * 100);
                            if (Nw.m_Point) How += ", started off " + pPlay->m_Points[Nw.m_Point].m_Clip;
                            if (Nw.m_Scale > 0) Start /= Nw.m_Scale;
                            How += CpOf;
                        }
                    }
                    if (!Clip.empty()) { A.m_ClipName = Clip; A.m_RequestHash = 0; A.m_RequestStart = Start; A.m_bOneShot = false; A.m_bLoop = pPlay->m_bLoop; A.m_bPlaying = true; }
                    A.m_BlendTime = bEnter ? 0 : pPlay->m_BlendIn; Run.m_R.SetBlend(A.m_BlendTime);     // (the table's "wait" reads it)
                    Run.m_StartHow = How;
                }
                if (pLoco) const_cast<xlioncore::locomotion*>(pLoco)->m_Events = xlocomotion::StateEvents(bEnter ? std::string{} : PathBefore, Run.m_R.Path(T));
                const auto& Last = D.empty() ? st::decision_trace{} : D.back();
                Run.m_Last = bEnter ? std::format("started in {}", Run.m_R.Path(T)) : std::format("{} -> {} ({}{})", PathBefore, Run.m_R.Path(T), st::ReasonName(Last.m_Reason), Run.m_ExitHow + Run.m_StartHow);
                if (pLoco && !pLoco->m_Events.empty()) { std::string Ev = pLoco->m_Events; Ev.pop_back(); for (std::size_t q; (q = Ev.find('\n')) != std::string::npos;) Ev.replace(q, 1, ", "); Run.m_Last += "; events: " + Ev; }
                std::printf("[LocoStates] entity 0x%llX: %s\n", (unsigned long long)Ent.m_Value, Run.m_Last.c_str()); std::fflush(stdout);
                Run.m_ExitHow.clear();
            }
            if (pPlay && pPlay->m_State != Run.m_SmState) { Run.m_SmState = pPlay->m_State; Run.m_Sm.Reset(); }
            if (pPlay) StatesMix(A, *pPlay, Run.m_Snap, pPkg, Run.m_Mix, Run.m_Sm, Dt, Run); else { A.m_nMix = 0; Run.m_Mix.clear(); Run.m_SmState = 0; Run.m_Main = -1; Run.m_MainScale = 1; Run.m_MainName.clear(); }
            Run.m_Snap.Next();
            const auto& L = Run.m_R.m_Levels.back();
            const bool bWait = std::any_of(D.begin(), D.end(), [](auto& X) { return X.m_Reason == st::reason::wait_blend; });
            A.m_StatesNow = std::format("{} {:.2f} s, exit {}{}{}; last: {}", Run.m_R.Path(T), L.m_TimeInState, Run.m_R.ExitOpen(0) ? "open" : "closed",
                                        bWait ? " (a switch waits for the blend)" : "", Run.m_Mix.empty() ? std::string{} : " [" + Run.m_Mix + "]", Run.m_Last);
            if (pLoco) const_cast<xlioncore::locomotion*>(pLoco)->m_State = Run.m_R.Path(T);
        }

        std::unordered_map<const xanim_package::anim_package*, match_db> m_Match;                      // K4: one database per package (ponytail: a reloaded package at the same address keeps its old database until the editor restarts)

        void operator()( const xecs::component::entity& Ent, animation& A, const skinned_mesh* pSkin, xlioncore::transform* pT, const xecs::component::parent* pParent ) noexcept
        {
            const auto* pGame = xlioncore::game::From(getGameMgr());
            if (pGame) xlionrender::FeelOff() = pGame->m_FeelOff;      // (the feel switch: what the host turned off this frame)
            xlioncore::locomotion* pLoco = nullptr;             // (G0: the game's Locomotion, on this entity or its parent: it says where to go, its feet's velocity goes back)
            if (hasComponents<xlioncore::locomotion>(Ent)) (void)findEntity(Ent, [&](xlioncore::locomotion& L) noexcept { pLoco = &L; });      // (findEntity asserts the entity has them)
            if (!pLoco && pParent && hasComponents<xlioncore::locomotion>(pParent->m_Value)) (void)findEntity(pParent->m_Value, [&](xlioncore::locomotion& L) noexcept { pLoco = &L; });
            using namespace xlioncore::resources;
            std::uint64_t Pkg = A.m_Package.m_Instance.m_Value;
            if (Pkg == 0 && pSkin && !pSkin->m_Geom.empty())
                if (auto* pGeom = static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value))) Pkg = pGeom->getAnimationRef().m_Instance.m_Value;
            auto* pPkg = Pkg ? static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, Pkg)) : nullptr;
            if (pGame && !A.m_States.empty())
            {
                const xskeleton::skeleton* pSkel = nullptr;         // (Start in step / pose matched / a touch-down exit bake over its bones)
                if (pSkin && !pSkin->m_Geom.empty()) if (auto* pGeom = static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value))) pSkel = static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value));
                RunStates(Ent, A, pLoco, pPkg, pSkel, pGame->m_Time.m_DeltaTime, pGame->m_Time.m_Time);
            }     // (before the events are cleared: a named exit reads last update's)
            else A.m_nMix = 0;
            A.m_nFired = 0; A.m_bFinished = false;              // this frame's events and result only
            A.m_WarpStride = 1; A.m_WarpAngle = 0;              // (and its warping) A.m_RootVelocity = xmath::fvec3(0, 0, 0);
            if (pGame == nullptr) return;
            // a request by name (K1 play): a new name switches the clip (from its start; the renderer eases it in); a one-shot remembers the way back
            if (pPkg) OverlayEvents(*pPkg, A, pGame->m_Time.m_DeltaTime);     // (the overlay's events, playing or paused below: the overlay has its own clock)
            if (A.m_bUpTurn) { A.m_bUpTurn = false; if (pT) pT->m_Rotation = A.m_UpTurn; m_Far[Ent.m_Value].m_Seam = far_state::TURNED; }      // (getting up: he faces the way he lay)
            if (A.m_ClipName.empty()) A.m_RequestHash = 0;     // (cleared: the same name asked again is a new request)
            if (pPkg && !A.m_ClipName.empty())
                if (const auto H = xstrtool::CRC32(A.m_ClipName); H != A.m_RequestHash)
                {
                    A.m_RequestHash = H;
                    if (const int i = pPkg->findClipIndex(H); i >= 0)
                    {
                        if (A.m_bOneShot && A.m_ReturnClip < 0) { A.m_ReturnClip = A.m_Clip; A.m_ReturnTime = A.m_Time; }      // (a one-shot asked while one plays: the way back stays the clip before the first)
                        float T0 = A.m_RequestStart;
                        { static const bool bLogQ = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
                          if (bLogQ) std::printf("[AnimAsk] %s: one-shot %d matching %d mirror %d from clip %d (%.2f m/s) at %.2f s\n", A.m_ClipName.c_str(), int(A.m_bOneShot), int(A.m_bMatching), int(A.m_bMirror), A.m_Clip, A.m_Clip >= 0 && A.m_Clip < int(pPkg->getClips().size()) ? pPkg->getClips()[std::size_t(A.m_Clip)].m_Speed : -1.0f, A.m_Time); }
                        // An action on a matching character starts where its first 0.3 s fits the pose it leaves best (ChooseStart, frame 0 its in-step
                        // start: kept unless the match is clearly better) - from frame 0 the leap's take-off popped a leg 30 cm, SmokeTests rig 2026-12-21
                        if (A.m_bOneShot && A.m_bMatching && T0 == 0 && A.m_Clip >= 0 && A.m_Clip != i && A.m_Clip < int(pPkg->getClips().size()) && pSkin && !pSkin->m_Geom.empty())
                        {
                            if (auto* pGeomS = static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value)))
                                if (auto* pSkelS = static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeomS->getSkeletonRef().m_Instance.m_Value)))
                                {
                                    const auto& Co = pPkg->getClips()[std::size_t(A.m_Clip)]; const auto& Cn = pPkg->getClips()[std::size_t(i)];
                                    const auto Ch = xlocomotion::motion::ChooseStart(0.0f, true, PosesOf(*pPkg, *pSkelS, A.m_Clip, A.m_bMirror), float(Co.m_FPS), Co.m_bLoop, A.m_Time, PosesOf(*pPkg, *pSkelS, i, A.m_bMirror), float(Cn.m_FPS), false);
                                    if (Ch.m_bPoseMatched && Ch.m_Time > 0 && Ch.m_Time <= 0.3f) T0 = Ch.m_Time;
                                    static const bool bLogS = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
                                    if (bLogS) std::printf("[AnimAction] %s: starts at %.2f s (pose match %.2f s, %.1f cm; frame 0 %.1f cm)\n", A.m_ClipName.c_str(), T0, Ch.m_Time, Ch.m_PoseError * 100, Ch.m_InStepError * 100);
                                }
                        }
                        Switch(Ent, A, animation::switch_reason::REQUEST, i, T0, SwitchError(A, pPkg, pSkin, i, T0, A.m_bMirror)); A.m_RequestStart = 0; A.m_bPlaying = true;
                    }
                    else std::printf("[Animation] no clip named '%s' in the package: the request is ignored\n", A.m_ClipName.c_str());
                }
            if (!A.m_bPlaying)                                  // (paused: the feet still stand on the ground under them)
            {
                if (A.m_bFootIK && pT && pSkin && pPkg && A.m_Clip >= 0 && A.m_Clip < int(pPkg->getClips().size()))
                    if (const auto& C = pPkg->getClips()[std::size_t(A.m_Clip)]; C.m_FPS > 0 && C.m_nFrames > 0) GroundFeet(A, *pSkin, *pT, pParent, Ent, *pPkg, float(C.m_nFrames) / float(C.m_FPS));
                return;
            }
            float Before = A.m_Time;
            A.m_Time += pGame->m_Time.m_DeltaTime * A.m_Speed * A.m_SyncRate * (A.m_bTip ? A.m_TipRate : 1.0f);
            if (pPkg == nullptr || A.m_Clip < 0 || A.m_Clip >= int(pPkg->getClips().size())) return;
            const auto& Clip = pPkg->getClips()[std::size_t(A.m_Clip)];
            const float Length = Clip.m_FPS > 0 ? float(Clip.m_nFrames) / float(Clip.m_FPS) : 0.0f;
            if (Length <= 0) return;
            // phase 2 motion space (A.m_SpaceB >= 0): Clip blended with B at SpaceW at the same phase; B's time from Clip's; the blend's cycle
            // length is lerped, so Clip's clock runs at Length / that; the weight follows the asked speed (eased 0.3 s)
            const bool bSpace = A.m_bMatching && !A.m_bOneShot && A.m_SpaceB >= 0 && A.m_SpaceB < int(pPkg->getClips().size()) && A.m_SpaceB != A.m_Clip;
            if (!bSpace)
            {
                if (A.m_bOneShot && A.m_SpaceB >= 0 && A.m_ReturnClip >= 0) { A.m_RetSpaceB = A.m_SpaceB; A.m_RetSpaceW = A.m_SpaceW; A.m_RetSpaceOff = A.m_SpaceOff; }
                else if (!A.m_bOneShot) A.m_RetSpaceB = -1;
                A.m_SpaceB = -1;
            }
            const float LenB = bSpace ? [&] { const auto& Cb = pPkg->getClips()[std::size_t(A.m_SpaceB)]; return Cb.m_FPS > 0 ? float(Cb.m_nFrames) / float(Cb.m_FPS) : Length; }() : Length;
            auto TimeB = [&](float t) { return t / Length * LenB + A.m_SpaceOff; };
            float SpaceRate = 1.0f;
            if (bSpace)
            {
                const float Va = xanimation::ClipVelocity(*pPkg, A.m_Clip).Length(), Vb = xanimation::ClipVelocity(*pPkg, A.m_SpaceB).Length();
                const float Asked = std::hypot(A.m_Move.m_X, A.m_Move.m_Z) / std::max(1e-6f, A.m_Speed * (pT ? pT->m_Scale.m_X : 1.0f));
                const float Wt = xanimation::ShareOfFast(Asked, Va, Vb);
                // (led by the clips his speed is already a person's, and the mix keeps up with it: 0.3 s late it was too slow a run as he sped up, the steps were stretched by 1.2 to make up
                // for it for 0.4 s after every running start, and the leg ran out of length, 2026-12-25)
                A.m_SpaceW += (Wt - A.m_SpaceW) * (1.0f - std::exp(-pGame->m_Time.m_DeltaTime / (A.m_bLeading && !MixLate() ? 0.1f : 0.3f)));
                const float Ls = Length + (LenB - Length) * A.m_SpaceW;
                SpaceRate = Length / std::max(1e-4f, Ls); A.m_Time = Before + (A.m_Time - Before) * SpaceRate;
            }
            if (A.m_nMix && A.m_MixLength > 1e-4f) A.m_Time = Before + (A.m_Time - Before) * (Length / A.m_MixLength);     // (a States blend space: Clip's clock at the blend's cycle)
            const xanimation::skeleton_data* pSD = nullptr;        // mirrored: the skeleton's mirror table (events' bones, root motion)
            const xanimation::skeleton_data* pBody = nullptr;      // (mirrored or not: its legs and back)
            if (pSkin && !pSkin->m_Geom.empty())
                if (auto* pGeom = static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value)))
                    if (auto* pSkel = static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)); pSkel)
                    {
                        auto& SD = m_Skeletons[pSkel]; if (SD.m_Parent.size() != pSkel->getBones().size()) SD = xanimation::MakeSkeleton(*pSkel);
                        pBody = &SD; if (A.m_bMirror && pSkel->m_nMirror && !SD.m_Mirror.empty()) pSD = &SD;
                    }
            if (pLoco)
            {
                A.m_bMoveInWorld = true; A.m_Move = xmath::fvec3(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z); A.m_bRootToVelocity = true; A.m_Ask = A.m_Move;
                if (!pLoco->m_CourseFeel.empty())
                {   // (a Course's "~Happy 0.8": as a script would set its Expression)
                    const std::string F = std::exchange(pLoco->m_CourseFeel, {}); const auto Sp = F.find(' '); const auto Md = xanimation::MoodNamed(std::string_view(F).substr(0, Sp)); const float St = Sp == F.npos ? 1.0f : float(std::atof(F.c_str() + Sp));
                    if (Md == xanimation::mood::COUNT || !hasComponents<expression>(Ent)) std::printf("[Anim] entity 0x%llX cannot feel \"%s\": %s\n", (unsigned long long)Ent.m_Value, F.c_str(), Md == xanimation::mood::COUNT ? "there is no such mood" : "it has no Expression");
                    else (void)findEntity(Ent, [&](expression& X) noexcept { X.m_Mood = mood_kind(Md); X.m_Strength = St; });
                }
                if (pLoco->m_Action.empty()) A.m_LocoAction.clear();       // (an action asked once by the game: a one-shot by clip name; asked again after it was cleared)
                if (A.m_bDown && m_Hangs.contains(Ent.m_Value) && !pLoco->m_Action.empty() && pLoco->m_Action != A.m_LocoAction) m_Uses[Ent.m_Value].m_Ask = pLoco->m_Action;      // (hanging, whatever is asked: it lets go)
                if (A.m_bDown) A.m_LocoAction = pLoco->m_Action;      // (falling or lying: what is asked now is not done, nor kept for later)
                const bool bAskAct = !pLoco->m_Action.empty() && pLoco->m_Action != A.m_LocoAction, bUrgentAct = !pLoco->m_Action.empty() && pLoco->m_Action.front() == '+';
                if (bAskAct) { A.m_LocoAction = pLoco->m_Action; A.m_ActWaitName = pLoco->m_Action.substr(bUrgentAct ? 1 : 0); }
                bool bPlayAct = bAskAct;
                if (A.m_bActionControl)
                {
                    const bool bActing = A.m_bOneShot && !A.m_bTip && A.m_ReturnClip >= 0;
                    auto Pm = xanimation::action_control_params{}; Pm.m_Buffer = A.m_ActionBuffer;
                    const auto Vd = A.m_ActWait.Update(bAskAct, bAskAct && bUrgentAct, bActing, A.m_Time, A.m_bTrav ? xanimation::ActionWindows(A.m_TravPath.m_C.m_Length, A.m_TravPath.m_C.m_Land, -1) : A.m_Fight == animation::fight::STRIKE ? xanimation::ActionWindows(A.m_FightPath.m_C.m_Length, A.m_ActWaitName == "Strike" ? A.m_FightPath.m_C.m_Back : A.m_FightPath.m_C.m_Hit + 0.08f, -1) : WindowsOf(A, *pPkg), pGame->m_Time.m_DeltaTime, Pm);
                    bPlayAct = Vd == xanimation::action_verdict::PLAY;
                    if (static const bool bLogW = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }(); bLogW && (bAskAct || bPlayAct || Vd == xanimation::action_verdict::DROP))
                        std::printf("[AnimControl] %s: %s (clip %d at %.2f s, acting %d)\n", A.m_ActWaitName.c_str(), bPlayAct ? "plays" : Vd == xanimation::action_verdict::DROP ? "asked too early, forgotten" : "waits", A.m_Clip, A.m_Time, int(bActing));
                }
                if (pLoco->m_Action.empty()) { A.m_TravArm = 0; A.m_PairAsk.clear(); }
                // (the player's one Action button, on a mount: down again. On the way up or down it says nothing new)
                const bool bOneKey = bPlayAct && RideKey() && A.m_ActWaitName == "Traverse"; if (bOneKey) { const auto Ri = m_Rides.find(Ent.m_Value); if (Ri != m_Rides.end() || m_Comes.contains(Ent.m_Value)) { if (Ri != m_Rides.end() && Ri->second.m_Phase == ride_now::SITS) m_RideAsk[Ent.m_Value] = "GetOff"; bPlayAct = false; } }
                // (nor do its other buttons roll, jump or strike in the saddle: they are for who stands on their own feet. A roll there tipped the trunk 73 degrees, the head went 38 cm in one picture. What a script asks by a clip's name plays)
                if (bPlayAct && RideKey() && pLoco->m_bButtonAct && m_Rides.contains(Ent.m_Value)) bPlayAct = false;
                if (bPlayAct && (A.m_ActWaitName == "Ride" || A.m_ActWaitName.starts_with("Ride ") || A.m_ActWaitName == "GetOff")) { m_RideAsk[Ent.m_Value] = A.m_ActWaitName; bPlayAct = false; }
                if (bPlayAct && (A.m_ActWaitName == "Use" || A.m_ActWaitName.starts_with("Use ") || A.m_ActWaitName == "Put" || A.m_ActWaitName.starts_with("Put ") || A.m_ActWaitName == "Drop" || A.m_ActWaitName == "UseTail" || A.m_ActWaitName.starts_with("UseTail ") || A.m_ActWaitName == "PutTail" || A.m_ActWaitName.starts_with("PutTail ") || A.m_ActWaitName == "DropTail" || (A.m_ActWaitName == "Traverse" && m_Carry.contains(Ent.m_Value)) || (A.m_ActWaitName == "Traverse" && pT && HandleFor(Ent.m_Value, {}, A.m_LastWorld, std::atan2((pT->m_Rotation * xmath::fvec3(0, 0, 1)).m_X, (pT->m_Rotation * xmath::fvec3(0, 0, 1)).m_Z), 1.5f * pT->m_Scale.m_X))))
                { m_Uses[Ent.m_Value].m_Ask = A.m_ActWaitName == "Traverse" ? std::string("Act") : A.m_ActWaitName; bPlayAct = false; }       // (a handle: Use, below. The player's one Action button uses what is at hand, and climbs where there is nothing)
                if (bPlayAct && bOneKey && pT && SeatAtHand(Ent.m_Value, A.m_LastWorld, std::atan2((pT->m_Rotation * xmath::fvec3(0, 0, 1)).m_X, (pT->m_Rotation * xmath::fvec3(0, 0, 1)).m_Z), pT->m_Scale.m_X)) { m_RideAsk[Ent.m_Value] = "Ride"; bPlayAct = false; }      // (nothing to use there, but a seat: on it)
                if (bPlayAct && A.m_ActWaitName == "Traverse") { A.m_TravArm = 1e9f; bPlayAct = false; }      // (not a clip: the world says which. Armed while it stays asked)
                if (bPlayAct && A.m_ActWaitName.starts_with("Pair:")) { A.m_PairAsk = A.m_ActWaitName.substr(5); A.m_PairNear = 1e9f; A.m_bPairSaid = false; bPlayAct = false; }      // (Pair: with whom, in which part, from which frame. Armed while it stays asked: it begins where they stand right)
                if (bPlayAct && A.m_ActWaitName == "Strike") { A.m_bStrikeAsk = true; bPlayAct = false; }             // (Fight: whom, with what and how)
                if (bPlayAct) { A.m_ClipName = A.m_ActWaitName; A.m_bOneShot = true; A.m_RequestHash = 0; }
                // (the upper-body LAYER: the Overlay slot, asked by clip name - a one-shot from the spine up unless a bone or role is given)
                if (pLoco->m_Layer.empty()) { if (!A.m_LocoLayer.empty() && pPkg) { A.m_LocoLayer.clear(); AskLayers(A, *pPkg); } }
                else if (pLoco->m_Layer != A.m_LocoLayer && pPkg)
                {
                    A.m_LocoLayer = pLoco->m_Layer;
                    AskLayers(A, *pPkg);
                }
                // MOMENTUM (Tomas 2026-12-21: the layer "lacks weight / momentum"): while a layer plays, the travel takes the action's own speed by
                // COMMIT (0: the player's speed, 1: the clip's) - a strike from a run slows the body, a shove carries it; the controller and the
                // legs both get it (the legs walk where the body goes). Eased with the layer's weight
                const float s_Commit = std::clamp(A.m_OverlayCommit, 0.0f, 1.0f);
                float Scale = 1.0f;
                for (int k = 0; k < xanimation::layer_slots_v && s_Commit > 0 && pPkg && !A.m_LocoLayer.empty(); ++k)      // (the first layer that holds the trunk: an arm's own layer has no momentum)
                if (const auto Y = A.Layer(k); Y.m_bEvOn && !Y.m_bLoop && !Y.m_bAdditive && (k == 0 || Y.m_From == "<spine>") && !Y.m_From.starts_with("<upperarm") && !Y.m_From.starts_with("<clavicle") && Y.m_EvClip >= 0 && Y.m_EvClip < int(pPkg->getClips().size()))
                {
                    const auto& C = pPkg->getClips()[std::size_t(Y.m_EvClip)];
                    const float Len = C.m_FPS > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 0.0f, t = Y.m_EvTime;
                    const float Ask = std::hypot(A.m_Move.m_X, A.m_Move.m_Z);
                    if (Len > 0.3f && Ask > 0.05f)
                    {
                        const float a = std::max(0.0f, t - 0.1f), b = std::min(Len, t + 0.1f);
                        const auto St = xanimation::RootStep(*pPkg, Y.m_EvClip, a, b);
                        const float V = std::hypot(St.m_Move.m_X, St.m_Move.m_Z) / std::max(1e-3f, b - a) * A.m_OverlaySpeed * (pT ? pT->m_Scale.m_X : 1.0f);
                        float w = std::clamp(std::min(t / std::max(1e-3f, A.m_OverlayBlendIn), (Len - t) / std::max(1e-3f, A.m_OverlayBlendOut)), 0.0f, 1.0f);
                        w = w * w * (3 - 2 * w);
                        Scale = 1.0f + s_Commit * w * (std::min(V / Ask, 1.2f) - 1.0f);
                    }
                    break;
                }
                pLoco->m_ActionSpeed = Scale; A.m_Move = A.m_Move * Scale;
                if (pLoco->m_Face.m_X != 0 || pLoco->m_Face.m_Z != 0) { A.m_Face = pLoco->m_Face; A.m_bFaceMove = false; } else { A.m_Face = xmath::fvec3(0, 0, 0); A.m_bFaceMove = true; }
            }
            if (A.m_bPlayer)                                    // K4: the player's stick is the move (world, camera-relative); it faces where it goes
            {
                const auto& In = pGame->m_Input;
                const float Sp = (In.m_Buttons & xlioncore::game::input::RUN) ? A.m_PlayerRunSpeed : A.m_PlayerSpeed;
                A.m_bMoveInWorld = true; A.m_bFaceMove = true;
                A.m_Move = In.m_bActive ? xmath::fvec3(In.m_MoveWorld[0] * Sp, 0, In.m_MoveWorld[1] * Sp) : xmath::fvec3(0, 0, 0);
            }
            struct restore_ask { xlioncore::locomotion* p = nullptr; xmath::fvec3 Asked{ 0, 0, 0 }, Now{ 0, 0, 0 }; ~restore_ask() { if (p && p->m_Move.m_X == Now.m_X && p->m_Move.m_Z == Now.m_Z) p->m_Move = Asked; } } RestoreAsk;
            xmath::fvec3 FollowFace(0, 0, 0);                  // G0 FollowParent: the parent's velocity (world) is the move, and where it goes is the facing asked
            if (A.m_bFollowParent && pParent && pGame->m_Time.m_DeltaTime > 0)
            {
                const xmath::fvec3 W(pParent->m_WorldPosition[0], pParent->m_WorldPosition[1], pParent->m_WorldPosition[2]);
                xmath::fvec3 V = A.m_bHasLastWorld ? (W - A.m_LastWorld) * (1.0f / pGame->m_Time.m_DeltaTime) : xmath::fvec3(0, 0, 0);
                // (a physics body's own velocity when the parent has one: the world position the hierarchy last derived is the drawn,
                // fixed-step-interpolated one of the last frame, and its difference jittered the move - SoccerAnim's players churned clips)
                if (hasComponents<xlioncore::physics::physics_dynamics>(pParent->m_Value)) (void)findEntity(pParent->m_Value, [&](const xlioncore::physics::physics_dynamics& D) noexcept { V = D.m_LinearVelocity; });
                const float Vy = V.m_Y; V.m_Y = 0; if (V.Length() > 20.0f) V = xmath::fvec3(0, 0, 0);         // (a teleport: no speed)
                A.m_LastWorld = W; A.m_bHasLastWorld = true;
                A.m_bMoveInWorld = true; A.m_bFaceMove = false; A.m_Move = V;
                // (a Face asked by the game wins - lock-on: it keeps facing it and strafes or backs up; before, the travel overrode it and a lock-on
                // walked sideways facing where it went, SmokeTests rig strafe 2026-12-21)
                A.m_bLeadHold = false;
                // (an animal goes where it faces: Long, how far its front feet are from its hips, in the world; 0: an upright body, or one whose travel no clip leads)
                const float Long = pBody && pT && A.m_ClipLead > 0 && A.m_bMatching && xlionrender::TurnsByLength() ? pBody->m_Warp.carries() * pT->m_Scale.m_X : 0.0f;
                if (Long > 0 && pLoco && xlionrender::WallAlong()) if (const auto It = m_Poser.m_Tracks.find(Ent.m_Value); It != m_Poser.m_Tracks.end())
                {   // (held by a wall: for this update what is asked of it is the way along that wall. The game's own ask is given back at the end)
                    auto& Tr = It->second; const auto Dir = [](float Yaw) { return xmath::fvec3(std::sin(Yaw), 0, std::cos(Yaw)); }; const auto n = Dir(Tr.m_HeldYaw), n2 = Dir(Tr.m_HeldYaw2); const xmath::fvec3 Ask(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z);
                    Tr.m_HeldInto = 0; if (Tr.m_HeldT >= 0.1f && Ask.Dot(n) > 0) { const auto To = xanimation::AlongWall(Ask, n, Tr.m_bCorner ? &n2 : nullptr); if (To.Length() > 0.3f * pLoco->m_ClipWalk || (Tr.m_bCorner && Tr.m_WallStand.Stands() && To.LengthSq() == 0)) { Tr.m_HeldInto = Ask.Dot(n); RestoreAsk.p = pLoco; RestoreAsk.Asked = pLoco->m_Move; pLoco->m_Move.m_X = To.m_X; pLoco->m_Move.m_Z = To.m_Z; RestoreAsk.Now = pLoco->m_Move; } }      // (hardly any of it: it stands, and comes to rest by its own brake first. In a corner it stays as it stands: it turned its nose back into the wall)
                }
                if (Long > 0) if (const auto It = m_Poser.m_Tracks.find(Ent.m_Value); It != m_Poser.m_Tracks.end() && It->second.m_Swing.LengthSq() > 0) A.m_Move = V = V - It->second.m_Swing;      // (coming about, its hips go round its middle: LeadTravel)
                {   // Locomotion.LookLead (R253 look first, then move): a start from standing toward a side - the CAPSULE goes at once (the player's
                    // control has no lag), the DRAWN body waits LookLead (its clip stays, it does not turn, the root offset takes the capsule's move
                    // up to RootLagCap) while LookAhead turns the head toward the asked Move; then it catches up. 92e93a9 held the capsule: input lag
                    float Lead = 0; xmath::fvec3 Ask(0, 0, 0);
                    (void)findEntity(pParent->m_Value, [&](const xlioncore::locomotion& L) noexcept { Lead = (xlionrender::FeelOff() & xlioncore::game::feel_off_look_lead) ? 0.0f : L.m_LookLead; Ask = xmath::fvec3(L.m_Move.m_X, 0, L.m_Move.m_Z); });
                    if (Lead > 0 && pT && !(Long > 0))      // (an animal's body begins to turn at once and its travel comes with it: held, its capsule set off sideways without it)
                    {
                        if (A.m_LeadT <= 0 && V.Length() > 0.5f * pT->m_Scale.m_X) { A.m_LeadT = -1; A.m_bLeadStand = false; }      // (on the move: nothing to wait for. A key let go for one frame at a run made him "standing": asked back, the body was held, turned on the spot, and ran in place while the capsule came back 1.2 m, Tomas 2026-12-22)
                        else if (Ask.Length() < 0.1f) { A.m_LeadT = -1; A.m_bLeadStand = true; }
                        else
                        {
                            if (A.m_bLeadStand)
                            {
                                const auto F = pT->m_Rotation.ConjugateCopy() * Ask;
                                if (std::fabs(std::atan2(F.m_X, F.m_Z)) > 0.5236f) A.m_LeadT = Lead;
                                A.m_bLeadStand = false;
                            }
                            if (A.m_LeadT > 0) { A.m_LeadT -= pGame->m_Time.m_DeltaTime; A.m_bLeadHold = true; A.m_Move = xmath::fvec3(0, 0, 0); }
                        }
                    }
                }
                if (const auto It = m_Poser.m_Tracks.find(Ent.m_Value); It != m_Poser.m_Tracks.end()) A.m_HipsUp = It->second.m_HipsUp;
                TakeShove(A, pLoco, pT, pGame->m_Time.m_DeltaTime, pBody ? &pBody->m_Warp : nullptr);
                if (A.m_bDown) { A.m_Move = xmath::fvec3(0, 0, 0); A.m_bLeadHold = true; A.m_TravArm = 0; A.m_PairAsk.clear(); A.m_bStrikeAsk = false; }
                PlanFacing(A, V, pLoco);
                // (an animal: what it turns to is what is asked, from the first moment. Its travel comes round with it, LeadTravel)
                if (Long > 0 && !A.m_bLeadHold && A.m_Face.LengthSq() == 0 && A.m_FacePlan.m_bMayTipStart && A.m_FacePlan.m_Intent.Length() > 0.1f) A.m_FacePlan.m_FollowFace = A.m_FacePlan.m_Intent;
                // (the stick let go while he goes aside or back, in the middle of a turn: he stops as he faces. Turned on toward where he slid, a stop to the left ended with its legs 90 degrees round)
                if (auto& Ff = A.m_FacePlan.m_FollowFace; pT && Ff.LengthSq() > 0 && A.m_Ask.Length() < 0.1f) if (const auto F = pT->m_Rotation.ConjugateCopy() * Ff; std::fabs(std::atan2(F.m_X, F.m_Z)) > 0.7854f) Ff = xmath::fvec3(0, 0, 0);
                FollowFace = A.m_FacePlan.m_FollowFace;
                if (A.m_bActTravel && A.m_bOneShot && A.m_ActTravel.LengthSq() > 0 && A.m_ActWant.m_X < 1e8f && pPkg && A.m_Clip >= 0 && A.m_Clip < int(pPkg->getClips().size()))
                {   // (an action faces so that its clip as a whole goes the way asked: facing wherever it went, a roll's own swing to a side turned the body with it and its legs back by 22 degrees)
                    auto Vo = xanimation::ClipVelocity(*pPkg, A.m_Clip); if (A.m_bMirror) Vo.m_X = -Vo.m_X; const float a = std::atan2(Vo.m_X, Vo.m_Z);
                    if (std::fabs(a) < 0.8f && FollowFace.LengthSq() > 0) FollowFace = xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), -a) * A.m_ActTravel;
                }
                if (A.m_AirPart != animation::air_part::NONE) FollowFace = A.m_AirFace;      // (in the air, and landing: the way it faced as it left)
                if (A.m_bShoveStep) { FollowFace = A.m_ShoveFace; A.m_FacePlan.m_FollowFace = xmath::fvec3(0, 0, 0); }      // (pushed, he keeps facing the way he did: it steps back or aside)
                {   // (where the velocity is heading: matching searched with the velocity now only and the clip lagged the body's starts and
                    // brakes - SoccerAnim feet ~130 cm/s; Fable's order: an acceleration-aware wish first)
                    const float Dt = pGame->m_Time.m_DeltaTime, K = 1.0f - std::exp(-Dt / 0.1f);
                    const auto Ac = A.m_bHasLastWorld ? (V - A.m_LastVel) * (1.0f / Dt) : xmath::fvec3(0, 0, 0);
                    A.m_Accel = A.m_Accel + (Ac - A.m_Accel) * K; A.m_LastVel = V;
                    auto Ahead = V + A.m_Accel * 0.5f; Ahead.m_Y = 0;
                    // (a parent with a Locomotion says where its velocity is heading: its asked Move. The extrapolation goes from the velocity now
                    // TOWARD that ask and never past it. Before 2026-12-21 a brake overshot zero - V + 0.5 s of a 25 m/s2 stop points backward, and
                    // a FollowParent character asks the LENGTH: a run stopped read 3.8, 1.3, 1.5, 3.2, 4.4, 2.5, 0.9 m/s, a
                    // walk stop bounced to 2.95, and a start to 3.77 asked 6.0. SmokeTests rig: stops settle in 0.94 s instead of 1.24)
                    {
                        bool bAsk = false; xmath::fvec3 Ask(0, 0, 0);
                        (void)findEntity(pParent->m_Value, [&](const xlioncore::locomotion& L) noexcept { bAsk = true; Ask = xmath::fvec3(L.m_Move.m_X, 0, L.m_Move.m_Z); });
                        if (bAsk)
                        {
                            const auto To = Ask - V, Step = A.m_Accel * 0.5f; const float L2 = To.m_X * To.m_X + To.m_Z * To.m_Z;
                            const float t = L2 > 1e-6f ? std::clamp((Step.m_X * To.m_X + Step.m_Z * To.m_Z) / L2, 0.0f, 1.0f) : 0.0f;
                            Ahead = V + To * t; Ahead.m_Y = 0;
                        }
                    }
                    if (const float L = Ahead.Length(); L > 6.0f) Ahead = Ahead * (6.0f / L);
                    A.m_MoveAhead = Ahead;
                }
                { const auto It = m_Poser.m_Tracks.find(Ent.m_Value); auto* pTr = It != m_Poser.m_Tracks.end() ? &It->second : nullptr; if (const auto Lm = m_LoadMove.find(Ent.m_Value); Lm != m_LoadMove.end()) { m_LeadTop = Lm->second.m_Top; m_LeadK = Lm->second.m_K; } else m_LeadTop = m_LeadK = 1; LeadTravel(A, V, pLoco, pPkg, pT, pGame->m_Time.m_DeltaTime, Long, pTr ? &pTr->m_HeldT : nullptr, pTr ? &pTr->m_HeldYaw : nullptr, pTr, W, pParent->m_Value.m_Value); }
                ActionTravel(A, V, pLoco, pPkg, pT, pGame->m_Time.m_DeltaTime);
                if (A.m_bDown && pLoco)      // (the capsule goes where the body goes)
                { auto To = (A.m_DownAt - W) * 10.0f; To.m_Y = 0; if (const float L = To.Length(); L > 8) To = To * (8 / L); if (A.m_DownAt.LengthSq() == 0) To = V; pLoco->m_Drive = To; pLoco->m_DriveT = 0.1f; pLoco->m_DrivePush = 30; }
                if (pLoco)
                {   // (as long as it looks: where its trunk, chest, neck and head were drawn, told to its physics body. Not lying, not hanging, not carried along a path; its neck and head not while its mouth is at a thing or holds one)
                    pLoco->m_nSolid = 0; const auto It = m_Poser.m_Tracks.find(Ent.m_Value);
                    static const bool s_bTrace = [] { const char* p = xlionrender::Env("XLION_ANIM_TRACE"); return p && *p; }();
                    if (s_bTrace && pT && It != m_Poser.m_Tracks.end())
                    {   // (a recording says what is solid within three metres of it, higher than a paw: so a reader sees when it is drawn inside something)
                        auto& Ne = It->second.m_Near; Ne.clear(); const auto& C = W; const float Sc = pT->m_Scale.m_X;
                        std::uint64_t Mount = 0, Carrier = 0; if (const auto Ri = m_Rides.find(Ent.m_Value); Ri != m_Rides.end() && Ri->second.m_Phase != ride_now::OFF) if (const auto Si = m_Seats.find(Ri->second.m_Seat); Si != m_Seats.end()) { Mount = Si->second.m_Mount; Carrier = CarrierOf(Mount); }
                        xlioncore::physics::seen_shape Sh[32]; const int n = std::min(32, xlioncore::physics::ShapesAround(getGameMgr(), C - xmath::fvec3(3, 1, 3) * Sc, C + xmath::fvec3(3, 2.5f, 3) * Sc, Sh, 32));
                        for (int i = 0; i < n; ++i) { const auto& s = Sh[i]; const bool bMe = s.m_Entity == Ent.m_Value || s.m_Entity == pParent->m_Value.m_Value; if (s.m_bMesh || (!bMe && s.m_High < C.m_Y - 1.0f * Sc + 0.05f)) continue; Ne.push_back({ float(s.m_Entity & 0xffffff), bMe ? (s.m_bPart ? 3.0f : 2.0f) : Mount && (s.m_Entity == Mount || s.m_Entity == Carrier) ? 4.0f : s.m_bLoose ? 1.0f : 0.0f, s.m_At.m_X, s.m_At.m_Z, s.m_HalfX, s.m_HalfZ, s.m_Yaw, s.m_Low, s.m_High, s.m_Tilt, 0.0f }); }
                    }
                    if (pT && It != m_Poser.m_Tracks.end() && It->second.m_nSolid > 0 && !A.m_bDown && !A.m_bTrav && !A.m_bPair && !pLoco->m_bGuide && !m_Hangs.contains(Ent.m_Value))
                    {
                        auto& Tr = It->second; const auto Us = m_Uses.find(Ent.m_Value); const bool bBusy = (Us != m_Uses.end() && Us->second.m_Phase != use_now::NONE) || m_Carry.contains(Ent.m_Value); const float St = pGame->m_Time.m_DeltaTime / 0.3f;
                        Tr.m_SolidHead = std::clamp(Tr.m_SolidHead + (bBusy ? -St : St), 0.0f, 1.0f); xmath::fquat Rp = xmath::fquat::fromIdentity(); (void)findEntity(pParent->m_Value, [&](const xlioncore::transform& PT) noexcept { Rp = PT.m_Rotation; });
                        // (held back before a wall it is drawn behind, and its chest will still come to where the capsule goes: the wall is asked about there. With its parts left behind, the capsule ran on to a fence the horse's chest was to stop at)
                        auto Off = RootOffsetOf(A); if (auto Go = pLoco->m_Move; Tr.m_BrakedAt >= 0 && pGame->m_Time.m_Time >= Tr.m_BrakedAt && pGame->m_Time.m_Time - Tr.m_BrakedAt < 0.1) { Go.m_Y = 0; if (const float L = Go.Length(); L > 0.1f) if (const float Behind = -Off.Dot(Go) / L; Behind > 0) Off = Off + Go * (Behind / L); }
                        pLoco->m_nSolid = SolidParts(Tr, Rp * pT->m_Rotation, Off + Rp * pT->m_Position, pT->m_Scale.m_X, pLoco->m_Solid);
                    }
                }
                A.m_CourseItem = -1;
                (void)findEntity(pParent->m_Value, [&](const xlioncore::locomotion& L) noexcept { if (!L.m_Course.empty() && L.m_CourseT >= 0) A.m_CourseItem = L.m_CourseI; });
                if (A.m_RootLag > 0 && !(xlionrender::FeelOff() & xlioncore::game::feel_off_root_offset) && pT && pGame->m_Time.m_DeltaTime > 0)
                {   // ROOT OFFSET (R228, locomotion roadmap item 2; the same mechanism and defaults as the Player Gym's ragdoll path on anim/frame-loop,
                    // 7de40d1 + 8950025 - the two must become one when that branch lands): the capsule stays game-fast; the drawn body moves as its clip
                    // walks (the warped root motion, RootToVelocity) and the capsule's own move is taken back, the gap closing with a half-life (RootLag),
                    // at most RootLagCatchUp x the capsule's speed or of the body's own steps, the faster (a stopped capsule and a standing body: the planted feet are not dragged; a 0.1 m/s floor glided 3 s after a jog stop),
                    // capped (RootLagCap). Lesson 5: the capsule turned 90 deg in 0.13 s and the body's travel with it, before the head could lead
                    const float Dt = pGame->m_Time.m_DeltaTime;
                    // (the capsule where it is DRAWN (W, smooth); the offset is world and is added where the body is posed and drawn - written into the
                    // child's local position it came back through the hierarchy and the fixed-step capsule: the body zigzagged, the feet skated 0.7 m/s)
                    xmath::fquat Rp = xmath::fquat::fromIdentity(); xmath::fvec3 Pc = W;
                    // (W is where the hierarchy last put it: the frame BEFORE. Posed this frame where the capsule is now, the body rode along with every
                    // fixed step for one frame and snapped back the next - 2 cm at a walk, 60 times a second, at any frame rate but the fixed step's
                    // own, so no fixed-step test saw it (2026-12-22). A root capsule's drawn pose is known now: PropagateHierarchy's own two calls)
                    if (!hasComponents<xecs::component::parent>(pParent->m_Value))
                        (void)findEntity(pParent->m_Value, [&](const xlioncore::transform& PT, const xlioncore::render_transform* pR) noexcept { Pc = xlioncore::Compose(xlioncore::DrawnPoseOf(PT, pR, pGame->m_Time.m_FixedInterpolate), *pT, pParent->m_Follow).m_Position; });
                    (void)findEntity(pParent->m_Value, [&](const xlioncore::transform& PT) noexcept { Rp = PT.m_Rotation; });
                    const auto DrawnWas = A.m_RootOffCap + A.m_RootOff; const bool bHadOff = A.m_bRootOff;
                    const bool bWasDown = A.m_bDown && BodyHasIt(Ent.m_Value);      // (felled by a blow this very frame, he is still where his clip has him: the body starts from there)
                    const bool bRides = Ride(Ent, A, Pc, pLoco, Dt); if (!bRides) Use(Ent, A, Pc, Rp, pLoco, pBody, pT, Dt, &pGame->m_Input, pPkg); { const auto nWas = A.m_nSwitches; if (!bRides) { Pair(Ent, A, V, Pc, Rp, pLoco, pPkg, pSkin, pT, Dt, pGame->m_Time.m_Time); Traverse(Ent, A, V, Pc, Rp, pLoco, pPkg, pSkin, pT, Dt); Fight(Ent, A, V, Pc, Rp, pLoco, pPkg, pSkin, pT, Dt, pGame->m_Time.m_Time); } const bool bAirT = !bRides && Air(Ent, A, V, Vy, Pc, Rp, pLoco, pPkg, pSkin, pT, Dt); if (bAirT || A.m_nSwitches != nWas) Before = A.m_Time; }      // (another clip from here on: its time does not run on from the last one's - the body turned 41 deg in a frame)
                    if (bWasDown) { if (A.m_RootOff.LengthSq() > 0) { auto& Fs = m_Far[Ent.m_Value]; Fs.m_Seam = far_state::MOVED; Fs.m_Off = A.m_RootOff; } A.m_RootOff = A.m_RootCatchV = xmath::fvec3(0, 0, 0); }
                    else if (const auto Hi = m_Hangs.find(Ent.m_Value); Hi != m_Hangs.end() && Hi->second.m_Phase != hang_now::READY) { A.m_RootOff = Hi->second.m_Now - Pc; A.m_RootCatchV = xmath::fvec3(0, 0, 0); }      // (it leaps: its body is where the leap has it, the capsule comes to it)
                    else if (const auto Oi = m_Rides.find(Ent.m_Value); Oi != m_Rides.end()) { A.m_RootOff = Oi->second.m_Now - Pc; A.m_RootCatchV = xmath::fvec3(0, 0, 0); }      // (it rides: its body is on the seat, the capsule comes along)
                    else if (A.m_bPair) { A.m_RootOff = A.m_PairPath.At(A.m_Time, [&](float t) { return (xanimation::RootMotionAt(*pPkg, A.m_Clip, t) - xanimation::RootMotionAt(*pPkg, A.m_Clip, 0.0f)) * pT->m_Scale.m_X; }) - Pc; A.m_RootCatchV = xmath::fvec3(0, 0, 0); }
                    else if (A.m_bTrav) { A.m_RootOff = A.m_TravFrom + A.m_TravPath.At(A.m_Time, [&](float t) { return xanimation::RootMotionAt(*pPkg, A.m_Clip, t) * pT->m_Scale.m_X; }) - Pc; A.m_RootCatchV = xmath::fvec3(0, 0, 0); }
                    else if (A.m_Fight != animation::fight::NONE) { A.m_RootOff = A.m_FightFrom + A.m_FightPath.At(A.m_Time, A.m_FightYaw, [&](float t) { return xanimation::RootMotionAt(*pPkg, A.m_Clip, t) * pT->m_Scale.m_X; }) + RunsOn(Ent, A, A.m_Time) - Pc; A.m_RootOff.m_Y = 0; A.m_RootCatchV = xmath::fvec3(0, 0, 0); }
                    else if (A.m_AirPart != animation::air_part::NONE && A.m_bAirNow)
                    {   // (in the air the drawn body comes to where the physics has it: a spring that starts from the speed it had, home before the landing. At once, a jump
                        // on the spot slid 20 cm sideways from its first frame, 1.9 m/s)
                        const float y = 2 * 0.69314718f / 0.15f, e = std::exp(-y * Dt); auto Vo = A.m_RootCatchV * -1.0f; const auto j = Vo + A.m_RootOff * y;
                        A.m_RootOff = (A.m_RootOff + j * Dt) * e; A.m_RootCatchV = (Vo - j * (y * Dt)) * -e;
                    }
                    else if (A.m_bRootOff)
                    {
                        const bool bTipLeft = std::exchange(A.m_bTipLeft, false);
                        auto CapD = Pc - A.m_RootOffCap; CapD.m_Y = 0;
                        // (the body: as its clip walks, warped - the eased warp turns it later than the capsule; standing: nothing)
                        auto Body = (Rp * (pT->m_Rotation * A.m_ClipVel)) * Dt; Body.m_Y = 0;     // (Move's units: world)
                        if (const auto Sw = m_Poser.m_Tracks.find(Ent.m_Value); Sw != m_Poser.m_Tracks.end()) Body = Body + Sw->second.m_Swing * Dt;
                        if ((A.m_bTip && A.m_bTipTravel) || (bTipLeft && A.m_bLeading)) { Body = A.m_LeadVel * Dt; Body.m_Y = 0; }      // (a turn-around at a run: the speed the capsule was given, the clip's own; not the capsule's move - it goes in fixed steps, and the hips jumped 5 cm over a planted foot at each)
                        if (const auto Tr = m_Poser.m_Tracks.find(Ent.m_Value); Tr != m_Poser.m_Tracks.end() && Dt > 0)
                        {   // (it gains speed as a body with a weight does. A clip that sets off has its speed at once, and the hips went from 0.1 to 1.1 m/s in one picture, 6 g; the capsule may, R228)
                            auto& T = Tr->second; auto V1 = Body * (1 / Dt); const auto dV = V1 - T.m_BodyV; const float Most = 10.0f * pT->m_Scale.m_X * Dt, L = dV.Length();
                            const bool bSlows = V1.LengthSq() <= T.m_BodyV.LengthSq(), bTurns = A.m_bTip && !A.m_bTipTravel;      // (a turn on the spot asked while it still walked: the hips stood still in one picture, 3 g)
                            if (xlionrender::StartSoft() && (!A.m_bTip || (bTurns && bSlows)) && !bTipLeft && T.m_BodyT >= 0 && pGame->m_Time.m_Time - T.m_BodyT < 2.5f * Dt && L > Most && (!bSlows || (xlionrender::StopSoft() && (bTurns || V1.Length() > 1.0f * pT->m_Scale.m_X)))) { V1 = T.m_BodyV + dV * (Most / L); Body = V1 * Dt; }
                            T.m_BodyV = V1; T.m_BodyT = float(pGame->m_Time.m_Time);
                        }
                        if (CapD.Length() > 0.5f || Body.Length() > 0.5f) Body = CapD;      // (a teleport, a jump: no offset from it)
                        A.m_RootOff = A.m_RootOff + Body - CapD;
                        const auto Want = A.m_RootOff * (1.0f - std::exp(-0.69314718f * Dt / A.m_RootLag));
                        const float Mx = A.m_bLeadHold || (A.m_bTip && !A.m_bTipTravel) ? 0.0f : A.m_RootLagCatchUp > 0 ? std::max(A.m_RootLagCatchUp * std::max(CapD.Length(), Body.Length()), A.m_ShoveT > 0 ? 0.25f * pT->m_Scale.m_X * Dt : 0.0f) : 1e9f, Lw = Want.Length();      // (LookLead: the body waits)
                        // (the catch-up is a velocity of the drawn body: it changes at a person's acceleration, not at once - a turn into a walk left the
                        // body 30 cm behind and the full catch-up came in one frame: the body lurched to 1.9 m/s, 0.9 g where people start at under 0.3 g;
                        // the weight sensors, 2026-12-21. XLION_ANIM_CATCHACCEL: m/s2, 0 = at once as before)
                        static const float s_CatchAcc = [] { const char* e = xlionrender::Env("XLION_ANIM_CATCHACCEL"); return e && *e ? float(std::atof(e)) : 2.5f; }();
                        const auto Take = Lw > Mx ? Want * (Mx / Lw) : Want;
                        if (s_CatchAcc > 0)
                        {
                            const auto Vw = Take * (1.0f / Dt); auto dV = Vw - A.m_RootCatchV; dV.m_Y = 0;
                            const float Mdv = s_CatchAcc * (pT ? pT->m_Scale.m_X : 1.0f) * Dt, L = dV.Length();
                            A.m_RootCatchV = A.m_RootCatchV + (L > Mdv ? dV * (Mdv / L) : dV);
                            auto Step = A.m_RootCatchV * Dt;
                            if (Step.Dot(A.m_RootOff) > A.m_RootOff.LengthSq()) { Step = A.m_RootOff; A.m_RootCatchV = xmath::fvec3(0, 0, 0); }     // (never past the capsule)
                            A.m_RootOff = A.m_RootOff - Step;
                        }
                        else A.m_RootOff = A.m_RootOff - Take;
                        if (A.m_bTipStart && !A.m_bTipTravel) A.m_TipCap = 1.2f;       // (a turn into a start: the body turns where it stands while the capsule goes; after it the cap comes
                                                                    // down only as the catch-up closes the gap - snapped back to RootLagCap it was a 15-19 cm hips pop at every hand-over, R2tt)
                        if (const float L = A.m_RootOff.Length(), Cap = std::max(A.m_RootLagCap, A.m_TipCap); L > Cap) A.m_RootOff = A.m_RootOff * (Cap / L);
                        A.m_TipCap = A.m_bTipStart ? A.m_TipCap : std::min(A.m_TipCap, A.m_RootOff.Length());
                    }
                    if (!A.m_bPair && !A.m_bTrav && !m_Hangs.contains(Ent.m_Value) && !m_Rides.contains(Ent.m_Value)) { const auto Was = A.m_RootOff; const auto Lt = m_Poser.m_Tracks.find(Ent.m_Value); const bool bLong = pLoco && pLoco->m_nSolid > 0 && Lt != m_Poser.m_Tracks.end(); xmath::fquat Rl = xmath::fquat::fromIdentity(); if (bLong) (void)findEntity(pParent->m_Value, [&](const xlioncore::transform& PT) noexcept { Rl = PT.m_Rotation; });
                        if (bHadOff && !bWasDown && !A.m_bDown && A.m_Fight == animation::fight::NONE && A.m_AirPart == animation::air_part::NONE && xlionrender::WallBrake() && BrakeAtWalls(A, Pc, DrawnWas, pLoco ? pParent->m_Value : Ent, pT->m_Scale.m_X, Dt, bLong ? &Lt->second : nullptr, Rl * pT->m_Rotation, Rl * pT->m_Position) && bLong) Lt->second.m_BrakedAt = pGame->m_Time.m_Time;
                        KeepOffWalls(A, Pc, pLoco ? pParent->m_Value : Ent, pT->m_Scale.m_X, Dt, bLong ? &Lt->second : nullptr, Rl * pT->m_Rotation, Rl * pT->m_Position); if (Lt != m_Poser.m_Tracks.end()) { auto Went = Pc + A.m_RootOff - DrawnWas; Went.m_Y = 0; Lt->second.m_DrawnV = bHadOff ? Went.Length() / Dt : 0.0f; } if (A.m_Fight != animation::fight::NONE) A.m_FightFrom = A.m_FightFrom + (A.m_RootOff - Was); }      // (a blow's path is moved with it)
                    A.m_bRootOff = true; A.m_RootOffCap = Pc;
                }
                else if ((xlionrender::FeelOff() & xlioncore::game::feel_off_root_offset) && A.m_bRootOff && pGame && pGame->m_Time.m_DeltaTime > 0)
                {   // (the feel switch turned the root offset off: it eases out, 0.1 s half-life - no jump of its own; and the capsule's last position
                    // follows it, else turning it back on took the whole walk since as one frame's capsule move - a 90 m/s pop, f8_check 2026-12-20)
                    A.m_RootOff = A.m_RootOff * std::exp(-0.69314718f * pGame->m_Time.m_DeltaTime / 0.1f);
                    A.m_RootOffCap = W;
                }
                static const bool s_NoAhead = [] { const char* e = xlionrender::Env("XLION_ANIM_LOOKAHEAD"); return e && *e == '0'; }();   // (experiments: off)
                if (A.m_bLookAhead && !(xlionrender::FeelOff() & xlioncore::game::feel_off_look_ahead) && !s_NoAhead && pT)
                {   // look first (Tomas 2026-12-19): the head turns toward the INTENT - the parent's Locomotion Move, which the game sets now - while the
                    // body (its facing, below) follows the velocity the controller builds up: the gaze leads the hips, the feet and the travel
                    xmath::fvec3 Want = A.m_FacePlan.m_Head;      // (the facing arbiter's)
                    if (Want.Length() < 0.1f) Want = A.m_MoveAhead.Length() > 0.3f ? A.m_MoveAhead : xmath::fvec3(0, 0, 0);
                    if (RidesAlong(Ent.m_Value)) Want = xmath::fvec3(0, 0, 0);
                    float Yaw = 0;
                    if (Want.LengthSq() > 0) { const auto F = pT->m_Rotation.ConjugateCopy() * Want; Yaw = xanimation::SameSide(std::atan2(F.m_X, F.m_Z), A.m_bTip ? 0.0f : A.m_AheadYaw); }      // (a clip that turns goes round its own way)
                    if (const auto Lt = m_Poser.m_Tracks.find(Ent.m_Value); pLoco && pLoco->m_nSolid > 0 && Lt != m_Poser.m_Tracks.end() && !A.m_bTip && pBody)
                    {
                        auto& Tr = Lt->second; xmath::fquat Rl = xmath::fquat::fromIdentity(); (void)findEntity(pParent->m_Value, [&](const xlioncore::transform& PT) noexcept { Rl = PT.m_Rotation; });
                        RoomToTurn(A, Tr, W, Rl * pT->m_Rotation, RootOffsetOf(A) + Rl * pT->m_Position, pT->m_Scale.m_X, Want, pBody->m_Warp.carries() * pT->m_Scale.m_X, Ent.m_Value, pParent->m_Value.m_Value); if (Tr.m_WayRound * Yaw < 0) Yaw += 6.2831853f * Tr.m_WayRound;
                    }
                    A.m_AheadYaw = std::clamp(Yaw, -1.2217305f, 1.2217305f);        // (the look-at chain's 70 deg)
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
                        return !xlioncore::physics::CastRayClosest(getGameMgr(), O, U * (L - Skip), true).m_bHit; };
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
                        SwitchClip(A, animation::switch_reason::INTERACT, pE->m_iTake, 0); A.m_bOneShot = true; A.m_bPlaying = true; A.m_SpaceB = -1; A.m_bMirror = false;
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
            if (m_Hangs.contains(Ent.m_Value) || m_Rides.contains(Ent.m_Value)) A.m_Move = A.m_MoveAhead = A.m_FacePlan.m_Intent = xmath::fvec3(0, 0, 0);      // (it leaps to a branch from a stand and hangs there: where that takes its body is no walk. A monkey sat down in the air)
            if (A.m_bMoveInWorld && pT) A.m_Move = pT->m_Rotation.ConjugateCopy() * A.m_Move;
            struct restore_move { animation& A; xmath::fvec3 M; ~restore_move() { A.m_Move = M; } } RestoreMove{ A, MoveAsked };
            if (pT && pGame) LoadMove(Ent.m_Value, A, *pT, pGame->m_Time.m_DeltaTime, pPkg, pBody ? int(pBody->m_Warp.m_Legs.size()) : 2);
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
            if (A.m_bCollide && pT && (A.m_Move.m_X != 0 || A.m_Move.m_Z != 0) && pGame->m_Time.m_DeltaTime > 0)
            {
                const float Dt = pGame->m_Time.m_DeltaTime;
                auto Out = Collide(Ent.m_Value, A, *pT, pT->m_Rotation * (A.m_Move * Dt), true) * (1.0f / Dt);
                Out = pT->m_Rotation.ConjugateCopy() * Out; A.m_Move = xmath::fvec3(Out.m_X, 0, Out.m_Z);
            }
            // stride and orientation warping (K2): the game asks a velocity (Move), the clip walks at its own; the clip's time runs at the Rate,
            // its root motion turns by the Angle and stretches by the Stride, and the renderer warps the pose the same way (the feet stay planted)
            xanimation::warp_params Wp;
            // (an animal that takes a small step back or aside, pushed or on its own: its legs step that way under a straight back. Bent toward it as for a new way to go, a fox curled up on a step of 30 cm back)
            // It stays so until it has stopped and those legs have come back, if nothing else is asked. What is asked now is the steer, that Move has a step later; and one that is left over from a use that has ended asks nothing
            const auto Ui = m_Uses.find(Ent.m_Value); const bool bUses = Ui != m_Uses.end() && Ui->second.m_Phase != use_now::NONE; const auto Asked = !pLoco ? A.m_Move : pLoco->m_SteerT <= 0 ? pLoco->m_Move : bUses || m_Comes.contains(Ent.m_Value) ? pLoco->m_Steer : xmath::fvec3(0, 0, 0);
            const bool bAside = A.m_bShoveStep || (bUses && Ui->second.m_bAside && pBody && pBody->m_Warp.m_Level > 0) || (A.m_WarpAside > 0.02f && std::fabs(A.m_WarpAngleEased) > 0.05f && std::hypot(Asked.m_X, Asked.m_Z) < 0.05f);
            // (one that stands and steps round goes a fiftieth of what its feet do, straight on: so its clip steps with the pace of its feet, and next to no stride)
            auto Move = A.m_Move; if (const auto Ft = m_Poser.m_Tracks.find(Ent.m_Value); Ft != m_Poser.m_Tracks.end() && !A.m_bOneShot && Ft->second.m_FeetGo > 0.05f && std::hypot(Move.m_X, Move.m_Z) < 0.02f * Ft->second.m_FeetGo) Move = xmath::fvec3(0, 0, 0.02f * Ft->second.m_FeetGo);
            xmath::fvec3 ClipDir(0, 0, 0); float ClipSpeed = 0;  // (the clip's travel, unit, before the turn: the eased turn is applied to it below)
            if (pT && !A.m_bTip && !A.m_bTrav && !(A.m_AirPart != animation::air_part::NONE && A.m_bAirNow) && A.m_Fight == animation::fight::NONE && (A.m_bRootMotion || A.m_bFollowParent) && A.m_Speed > 0 && Clip.m_RootMotionMode != xanim_package::root_motion_mode::NONE && (Move.m_X != 0 || Move.m_Z != 0))
            {
                auto CV = (A.m_bMatching ? (bSpace ? xanimation::ClipVelocityAt(*pPkg, A.m_Clip, Before) * (1 - A.m_SpaceW) + xanimation::ClipVelocityAt(*pPkg, A.m_SpaceB, TimeB(Before)) * A.m_SpaceW : xanimation::ClipVelocityAt(*pPkg, A.m_Clip, A.m_AirPart == animation::air_part::LAND ? xanimation::GroundTime(A.m_AirClip, Before) : Before)) : xanimation::ClipVelocity(*pPkg, A.m_Clip)) * (A.m_Speed * pT->m_Scale.m_X);      // (matching: around the frame playing - starts and stops do not walk evenly)      // ponytail: a uniform scale (X) for the clip's world speed
                if (pSD) { const auto N = xanimation::ClipMirrorNormal(*pSD, *pPkg, A.m_Clip); CV = CV - N * (2.0f * CV.Dot(N)); }
                xanimation::warp_limits Lim; if (bAside) Lim.m_MaxAngle = 3.14159265f; if (pBody && pBody->m_Warp.m_Level > 0 && xlionrender::ShortSteps()) { Lim.m_MinStride = 0.15f; Lim.m_Share = 0.6f; }
                if (pBody && pBody->m_Warp.m_Level > 0 && xlionrender::StepsAsLong()) if (const auto It = m_Match.find(pPkg); It != m_Match.end() && A.m_Clip >= 0 && A.m_Clip < int(It->second.m_Longest.size()) && It->second.m_Longest[std::size_t(A.m_Clip)] > 0) Lim.m_MaxStride = It->second.m_Longest[std::size_t(A.m_Clip)];      // (the rest of its speed is the pace)
                Wp = xanimation::WarpFor(CV, Move, Lim, SideOf(A));
                // (an animal that turns: its clip and its pace by how fast its feet go, its stride by how fast its body does. What each foot goes aside, StepsInTurn)
                if (const auto Ft = m_Poser.m_Tracks.find(Ent.m_Value); Ft != m_Poser.m_Tracks.end() && !A.m_bOneShot) if (const float Go = std::hypot(Move.m_X, Move.m_Z), Fg = Ft->second.m_FeetGo; Go > 1e-3f && Fg > 1.001f * Go)
                { const float k = Go / Fg; Wp = xanimation::WarpFor(CV, Move * (1 / k), Lim, SideOf(A)); Wp.m_Stride *= k; Wp.m_Slide = Wp.m_Slide * k; }
                // (an action has its own time, a leap falls no faster because the body still slides: a jump on the spot asked as a run ended played at twice its
                // speed, up at 11 m/s. A roll may still give a little)
                // (an action on the spot, asked while he still slides: its legs do not step the way he goes. A jump's were turned 84 degrees)
                if (A.m_bOneShot && (A.m_AirPart != animation::air_part::NONE ? A.m_AirClip.m_VelOut.Length() : std::hypot(xanimation::ClipVelocity(*pPkg, A.m_Clip).m_X, xanimation::ClipVelocity(*pPkg, A.m_Clip).m_Z)) < 0.5f) { Wp.m_Stride = 1; Wp.m_Angle = 0; Wp.m_Slide = xmath::fvec3(0, 0, 0); }
                if (A.m_bOneShot) Wp.m_Rate = CV.Length() > 0.5f * pT->m_Scale.m_X ? std::clamp(Wp.m_Rate, 0.8f, 1.25f) : 1.0f;
                if (const float L = CV.Length(); L > 1e-4f) { ClipDir = CV * (1.0f / L); ClipSpeed = L; }
                A.m_Time = Before + pGame->m_Time.m_DeltaTime * A.m_Speed * A.m_SyncRate * Wp.m_Rate * SpaceRate;
            }
            // (eased, not snapped: a matching jump changes the clip's travel and with it the angle - up to 90 deg in a frame swung the legs:
            // the AnimDemo pops, seen in the motion trace. The pose and the root motion both take the eased values)
            {
                const bool bWas = A.m_bWarpEased; const float K = bWas ? 1.0f - std::exp(-pGame->m_Time.m_DeltaTime / 0.15f) : 1.0f;
                const auto Fw = pT ? pT->m_Rotation * xmath::fvec3(0, 0, 1) : xmath::fvec3(0, 0, 1); const float Body = std::atan2(Fw.m_X, Fw.m_Z), Turned = A.m_bWarpEased ? std::remainder(Body - A.m_WarpBody, 6.2831853f) : 0.0f; A.m_WarpBody = Body;
                static const bool s_bPast = [] { const char* e = xlionrender::Env("XLION_ANIM_BENDPAST"); return e && *e == '1'; }();      // (1: the bend goes past the way asked, as before 2026-12-25)
                const auto TrackAt = m_Poser.m_Tracks.find(Ent.m_Value); auto* pTrack = TrackAt != m_Poser.m_Tracks.end() ? &TrackAt->second : nullptr;
                // (an animal that has stopped goes nowhere, and nowhere has no direction: its last steps go on the way they went while they get short. Straight ahead at once, a hind foot was swept 25 cm in the middle of a step aside and the hips jumped 3 cm, 12 g)
                const bool bLast = bWas && pBody && pBody->m_Warp.m_Level > 0 && !A.m_bOneShot && xlionrender::LastSteps() && std::hypot(A.m_Move.m_X, A.m_Move.m_Z) < 1e-3f && A.m_WarpStrideEased > 0.17f && A.m_WarpStrideEased < 1.0f;
                if (bLast) { if (pTrack) pTrack->m_WarpAngleV = 0; }
                else A.m_WarpAngleEased = xanimation::EaseBend(A.m_WarpAngleEased, Wp.m_Angle, s_bPast ? 0.0f : Turned, K, pBody && pBody->m_Warp.m_Level > 0 && xlionrender::SoftFront() && pTrack ? &pTrack->m_WarpAngleV : nullptr, pGame->m_Time.m_DeltaTime); A.m_WarpStrideEased += (Wp.m_Stride - A.m_WarpStrideEased) * K; A.m_bWarpEased = true;
                Wp.m_Angle = A.m_WarpAngleEased; Wp.m_Stride = A.m_WarpStrideEased;
                // (the stride's direction turned by the EASED angle, as the legs and the root motion are: from the target angle, during every turn
                // the feet were stretched along one direction while they travelled along another - SoccerAnim's feet slid 250 cm/s at warp 15-75 deg)
                if (ClipDir.LengthSq() > 0) Wp.m_Dir = xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), Wp.m_Angle) * ClipDir;
                A.m_WarpStride = Wp.m_Stride; A.m_WarpAngle = Wp.m_Angle;
                // (on all fours: the hips follow the front, by the way gone. Stood or slower than a back's length a second, by time: a back bent on the spot comes straight in a second or two)
                {
                    // (at once where what the legs have to turn starts at nothing; where it does not, no faster than a body turns: a horse that slowed down into a step aside had its front turned 45 degrees in two frames)
                    const float Most = 3.0f * pGame->m_Time.m_DeltaTime / std::max(1e-3f, std::fabs(A.m_WarpAngleEased)); A.m_WarpAside += std::clamp(((bAside ? 1.0f : 0.0f) - A.m_WarpAside) * (1 - std::exp(-pGame->m_Time.m_DeltaTime / (bAside ? 0.02f : 0.15f))), -Most, Most);
                    const float Front = Body + Wp.m_Angle * (1 - A.m_WarpAside), Level = pBody && pT && xlionrender::BackFollows() ? pBody->m_Warp.m_Level * pT->m_Scale.m_X : 0.0f, Dt = pGame->m_Time.m_DeltaTime;
                    const float Went = bWas ? std::remainder(Front - A.m_WarpFront, 6.2831853f) : 0.0f, Way = std::max({ ClipSpeed * Wp.m_Stride * Wp.m_Rate, Level, pTrack && Level > 0 ? pTrack->m_FeetGo : 0.0f }) * Dt; A.m_WarpFront = Front;      // (turning on the spot its hind feet step round as well: the way they go)
                    A.m_WarpBack = xanimation::FollowBack(A.m_WarpBack, Went, Way, Level, xlionrender::BackMost() > 0 ? xlionrender::BackMost() : 0.52f, xlionrender::BackMost() > 0); A.m_WarpLead = xanimation::LeadBack(A.m_WarpLead, A.m_WarpCurve, A.m_WarpBack, Went, Way, Level, Dt);
                }
                // (the line the feet are stretched along, for the pose: the clip's own travel eased like the angle, held while the clip has none. It
                // snapped with the clip, and to straight ahead the frame the ask reached zero: a planted-looking foot jumped 7-9 cm, SmokeTests PlayTest1
                // 2026-12-22. A line, not an arrow: the nearer of its two ways)
                if (ClipDir.LengthSq() > 0)
                {
                    const auto To = ClipDir.Dot(A.m_WarpClipDir) < 0 ? ClipDir * -1.0f : ClipDir;
                    A.m_WarpClipDir = A.m_WarpClipDir.LengthSq() > 0.5f && K < 1.0f ? (A.m_WarpClipDir + (To - A.m_WarpClipDir) * K).NormalizeSafeCopy() : ClipDir;
                }
                A.m_WarpDir = A.m_WarpClipDir.LengthSq() > 0.5f ? xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), Wp.m_Angle) * A.m_WarpClipDir : Wp.m_Dir;
                const auto VelWas = A.m_Fight != animation::fight::NONE && pT ? pT->m_Rotation.ConjugateCopy() * A.m_FightVel : A.m_bTrav && pLoco && pT ? pT->m_Rotation.ConjugateCopy() * xmath::fvec3(pLoco->m_GuideVel.m_X, 0, pLoco->m_GuideVel.m_Z) : A.m_ClipVel;      // (a traversal: its path's)
                A.m_ClipVel = ClipDir.LengthSq() > 0 ? Wp.m_Dir * (ClipSpeed * Wp.m_Stride * Wp.m_Rate) : xmath::fvec3(0, 0, 0);
                // (a change of clip blends the pose; the body's speed must not step either: a run stop took it from 2.97 to 1.86 m/s in one frame,
                // 1.5 g. The difference is carried over and fades at VelCarry x LeadAccel)
                static const float s_Carry = [] { const char* e = xlionrender::Env("XLION_ANIM_VELCARRY"); return e && *e ? float(std::atof(e)) : 1.0f; }();
                if (A.m_ClipLead > 0 && s_Carry > 0 && A.m_bFollowParent && pGame->m_Time.m_DeltaTime > 0)
                {
                    if (A.m_VelClip != A.m_Clip || A.m_VelJumps != std::uint32_t(A.m_MatchJumps)) { if (A.m_VelClip >= 0 && !A.m_bTip) A.m_VelCarry = VelWas - A.m_ClipVel; A.m_VelClip = A.m_Clip; A.m_VelJumps = std::uint32_t(A.m_MatchJumps); }
                    if (A.m_bTip) A.m_VelCarry = xmath::fvec3(0, 0, 0);
                    const float L = A.m_VelCarry.Length(), Dn = (s_Carry * A.m_LeadAccel * (pT ? pT->m_Scale.m_X : 1.0f) + Blow(A)) * pGame->m_Time.m_DeltaTime;
                    A.m_VelCarry = L > Dn ? A.m_VelCarry * ((L - Dn) / L) : xmath::fvec3(0, 0, 0);
                    A.m_ClipVel = A.m_ClipVel + A.m_VelCarry;
                    if (A.m_bTrav || A.m_Fight != animation::fight::NONE) { A.m_ClipVel = VelWas; A.m_VelCarry = xmath::fvec3(0, 0, 0); }
                    // (in the air he goes as fast as he flies, and the landing takes it up from there: with none, the drawn body stood still in the frame of the touch, 7 cm at a run)
                    if (A.m_AirPart != animation::air_part::NONE && A.m_bAirNow && pT) { A.m_ClipVel = pT->m_Rotation.ConjugateCopy() * xmath::fvec3(A.m_LastVel.m_X, 0, A.m_LastVel.m_Z); A.m_VelCarry = xmath::fvec3(0, 0, 0); A.m_VelJumps = std::uint32_t(A.m_MatchJumps) - 1; }
                }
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
                if (A.m_RungSpacing > 0 && Length > 0)      // (the ladder, 2027-01-02: the clip's rise a pass made two rungs - our mannequin climbs the Unreal
                {                                           // loop 57 cm a pass, not the 60 of its two 30 cm rungs, and its hands landed 3 cm lower each pass)
                    D.m_Y *= RungStretch(*pPkg, A, pT->m_Scale.m_Y);
                }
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
                    if (A.m_bCollide) WD = Collide(Ent.m_Value, A, *pT, WD);
                    pT->m_Position = pT->m_Position + WD;
                    // (walking by Collide with nothing to carry it: it stands on what is under it, up a step of at most 0.35 m, down as far. It kept its
                    // height, walked into the Walking Gym's steps, and its ragdoll's legs were dragged up over them and the feet flipped round, 2027-01-02)
                    static const bool s_bGround = [] { const char* p = xlionrender::Env("XLION_ANIM_COLLIDE_GROUND"); return !(p && *p == '0'); }();
                    if (A.m_bCollide && s_bGround && !A.m_bFollowParent && pLoco == nullptr)
                        if (const auto G = xlioncore::physics::CastRayClosest(getGameMgr(), pT->m_Position + xmath::fvec3(0, 0.45f, 0), xmath::fvec3(0, -0.8f, 0), true); G.m_bHit && G.m_Normal.m_Y > 0.6f)
                        { const float K = 1.0f - std::exp(-pGame->m_Time.m_DeltaTime / 0.06f); pT->m_Position.m_Y += (G.m_Point.m_Y - pT->m_Position.m_Y) * K; }
                }
                if (Turn != 0) pT->m_Rotation = (pT->m_Rotation * xmath::fquat(0.0f, std::sin(0.5f * Turn), 0.0f, std::cos(0.5f * Turn))).NormalizeSafeCopy();     // (after the move: the move is in the facing it had)
            }
            // a one-shot on a FollowParent body (an action: Locomotion.Action): the clip's root TURN turns the drawn body, its root move stays the
            // capsule's (the compiler took the turn out of the pose; with RootMotion off nothing gave it back: Turn_180 asked on the spot played
            // its steps and the body faced the old way - SmokeTests PlayerRig skills, 2026-12-21)
            if (A.m_bOneShot && A.m_bFollowParent && !A.m_bRootMotion && pT && Clip.m_RootMotionMode != xanim_package::root_motion_mode::NONE)
            {
                float Turn = xanimation::RootTurnAt(*pPkg, A.m_Clip, std::clamp(A.m_Time, 0.0f, Length)) - xanimation::RootTurnAt(*pPkg, A.m_Clip, std::clamp(Before, 0.0f, Length));
                if (pSD) Turn = -Turn;                                  // (a vertical mirror turns the other way)
                if (A.m_bTip) Turn *= A.m_TipScale;                     // (turn in place: the clip's turn made the one asked)
                if (std::abs(Turn) > 1e-6f && std::abs(Turn) < 1.0f) pT->m_Rotation = (pT->m_Rotation * xmath::fquat(0.0f, std::sin(0.5f * Turn), 0.0f, std::cos(0.5f * Turn))).NormalizeSafeCopy();     // (< 57 deg a frame: a time that wrapped is not a turn)
            }
            A.m_ClipTurnDt = 0;                                 // (the clip's root turn this frame, for the trace's turn sensor: what the feet step through)
            if (Clip.m_RootMotionMode != xanim_package::root_motion_mode::NONE)
            {
                const float Ta = Clip.m_bLoop ? A.m_Time : std::clamp(A.m_Time, 0.0f, Length), Tb = Clip.m_bLoop ? Before : std::clamp(Before, 0.0f, Length);
                const float d = xanimation::RootTurnAt(*pPkg, A.m_Clip, Ta) - xanimation::RootTurnAt(*pPkg, A.m_Clip, Tb);
                if (std::abs(d) < 1.0f) A.m_ClipTurnDt = pSD ? -d : d;
            }
            // turn in place (a turn animation chosen by the angle, its rotation landing on the yaw asked): a FollowParent
            // matching character standing, asked to face more than 60 deg off its body (Locomotion.Face), plays the package's turn clip that fits
            // best - a clip that does not loop, travels under 0.5 m/s and turns more than 57 deg, or its mirror - as a one-shot whose root turn is
            // scaled (0.6-1.5x) to land on the facing asked; the code's in-place turn waits for it. Before, the body spun on planted feet at up to
            // 270 deg/s, and the turn clips never played: they are shorter than the matcher's 1 s look-ahead (SmokeTests rig, 2026-12-21)
            // Into a start (2026-12-21): a body standing (its clip under 0.3 m/s) asked a Move more than 110 deg behind it turns with the same clip,
            // (it was 1.8x quicker, a 180 in 0.48 s: a spin nobody can do, Tomas 2026-12-22 - now at the clip's own speed), while the capsule already goes (the root offset holds the body where it stands, up to 1.2 m); before, it walked off
            // warped up to 71 deg while the code spun it at 270 deg/s - the turn-around starts that crossed its legs
            // At a run (2026-12-22): asked back the way it came (more than 135 deg off its travel), it plays a turn clip that TRAVELS - runs on, plants,
            // turns, pushes off - and the capsule goes as the clip does (LeadTravel). A clip that travels is never the turn of a body that stands
            // Round a bend (2026-12-24): asked 35 to 135 deg off its travel at a run, a clip that takes the body round by about as much, if the set has one
            Reverse(Ent, A, pPkg, pSkin, pT, pLoco);
            VaryIdle(Ent, A, pPkg, pSkin, pT, pLoco, pGame->m_Time.m_DeltaTime);
            xmath::fvec3 TipAsk(0, 0, 0); bool bTipStart = false, bTipTravel = false, bTipBend = false, bTipAside = false;      // (Aside: to the side, not behind - only a start that turns does it, never a turn on the spot first)
            if (A.m_bMatching && A.m_bFollowParent && pParent && pT && !A.m_bOneShot && !A.m_bRootMotion && A.m_Clip >= 0 && A.m_ClipLead > 0 && A.m_bLeading && !A.m_bTip && A.m_FacePlan.m_bMayTipStart)
            {
                static const bool s_bBends = [] { const char* e = xlionrender::Env("XLION_ANIM_BENDS"); return !(e && *e == '0'); }();
                const float Sr = A.m_LeadVel.Length(), Sa = A.m_MoveAhead.Length();
                if (Sr > 2.0f * std::max(1e-6f, pT->m_Scale.m_X) && Sa > 1.0f && A.m_LeadVel.Dot(A.m_MoveAhead) < (s_bBends ? (A.m_CurveAccel > A.m_LeadAccel && std::fabs(A.m_Curve.m_Rate) > 0.35f ? 0.26f : 0.82f) : -0.7071f) * Sr * Sa) { TipAsk = A.m_MoveAhead; bTipStart = bTipTravel = true; bTipBend = A.m_LeadVel.Dot(A.m_MoveAhead) >= -0.7071f * Sr * Sa; }
            }
            if (A.m_bMatching && A.m_bFollowParent && pParent && pT && !A.m_bOneShot && !A.m_bRootMotion && A.m_Clip >= 0
                && !bTipTravel && (A.m_ClipLead <= 0 || A.m_LastVel.Length() < 0.5f * pT->m_Scale.m_X)      // (a turn on the spot is for a body that stands, whatever its clip)
                && (pPkg->getClips()[std::size_t(A.m_Clip)].m_Speed < 0.3f || (A.m_ClipLead > 0 && !A.m_bTip && A.m_ClipVel.Length() < 1.2f && std::hypot(A.m_Move.m_X, A.m_Move.m_Z) < 0.5f)))      // (a loop braked to nothing still steps at its slowest, 0.77 of its stride: at 0.3 he shuffled through the change of way and no turn came)
            {   // (under ClipLead the body's own speed says it stands: a stop clip's tail stands still but its average speed is a walk's, and a start
                // asked behind during it got no turn - the body spun 180 deg inside a forward run start, 2.5 g (2026-12-22))
                xmath::fvec3 Mv(0, 0, 0); (void)findEntity(pParent->m_Value, [&](const xlioncore::locomotion& L) noexcept { if (A.m_FacePlan.m_bMayTipStart) Mv = xmath::fvec3(L.m_Move.m_X, 0, L.m_Move.m_Z); });     // (not with a Face asked: a lock-on backs up)
                if (Mv.Length() > 0.3f) { const auto F = pT->m_Rotation.ConjugateCopy() * Mv; const float To = std::fabs(std::atan2(F.m_X, F.m_Z)); if (To > 0.7f) { TipAsk = Mv; bTipStart = true; bTipAside = To <= 1.9199f; } }
            }
            if (!bTipStart && A.m_bMatching && A.m_bFollowParent && pLoco && pT && !A.m_bOneShot && !A.m_bRootMotion && (A.m_Face.m_X != 0 || A.m_Face.m_Z != 0) && std::hypot(A.m_Move.m_X, A.m_Move.m_Z) < 0.1f) TipAsk = A.m_Face;
            if (TipAsk.LengthSq() > 0)
            {
                const auto F = pT->m_Rotation.ConjugateCopy() * TipAsk; const float Err = std::atan2(F.m_X, F.m_Z);
                if (std::fabs(Err) > (bTipBend ? 0.6f : bTipAside ? 0.7f : 1.0472f))
                {
                    bool bCanMirror = false; const xanimation::skeleton_data* pSd = nullptr;
                    if (pSkin && !pSkin->m_Geom.empty())
                        if (auto* pGeom = static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value)))
                            if (auto* pSkel = static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value))) { bCanMirror = pSkel->m_nMirror > 0; auto& Sd = m_Skeletons[pSkel]; if (Sd.m_Parent.size() != pSkel->getBones().size()) Sd = xanimation::MakeSkeleton(*pSkel); if (Sd.m_Warp.m_Legs.size() == 2) pSd = &Sd; }
                    const auto Sweep = [&](int c, float T0, bool m) noexcept { return pSd ? SweepOf(A, *pPkg, *pSd, c, T0, m) : 0.0f; };
                    int Best = -1; bool bMir = false, bBestSetsOff = false; float BestT0 = 0, BestTurn = 0, BestAsk = Err, BestCost = 1e9f;
                    for (int c = 0; c < int(pPkg->getClips().size()); ++c)
                    {
                        const auto& Cc = pPkg->getClips()[std::size_t(c)];
                        if (Cc.m_bLoop || Cc.m_FPS <= 0 || Cc.m_nFrames <= 0 || (!bTipTravel && !bTipStart && Cc.m_Speed >= 0.5f) || Cc.m_RootMotionMode == xanim_package::root_motion_mode::NONE) continue;
                        const float Tt = xanimation::RootTurnAt(*pPkg, c, float(Cc.m_nFrames) / float(Cc.m_FPS)) - xanimation::RootTurnAt(*pPkg, c, 0.0f);
                        if (std::fabs(Tt) < (bTipBend ? 0.6f : 1.0f)) continue;
                        if (const auto Im = m_Match.find(pPkg); Im != m_Match.end() && Im->second.m_Map.m_Low > 0 && c < int(Im->second.m_Map.m_Spots.size()) && Im->second.m_Map.endsLow(Im->second.m_Map.m_Spots[std::size_t(c)]) != A.m_bLow) continue;      // (crouched, only a turn made crouched)
                        int kTo = bTipTravel ? 6 : 0; float TurnsAt = 0;
                        bool bSetsOff = false; float Gait = 0;        // (a START THAT TURNS: from rest it turns while it already goes, and leaves the way it then faces)
                        {   // (how far it goes before it comes back)
                            const float Lc = float(Cc.m_nFrames) / float(Cc.m_FPS); float Out = 0; const auto R0 = xanimation::RootMotionAt(*pPkg, c, 0.0f);
                            for (float t = 0; t <= Lc; t += 0.1f) { const auto Dr = xanimation::RootMotionAt(*pPkg, c, t) - R0; Out = std::max(Out, std::hypot(Dr.m_X, Dr.m_Z)); }
                            if (!bTipTravel && bTipStart && Out > 0.6f && A.m_ClipLead > 0)      // (also while the body waits for the head: it does not lead yet)
                            {
                                const auto In = xanimation::RootMotionAt(*pPkg, c, 0.1f) - R0, Ve = xanimation::ClipVelocityAt(*pPkg, c, std::max(0.0f, Lc - 0.3f), 0.1f); const float Le = std::hypot(Ve.m_X, Ve.m_Z);
                                bSetsOff = std::hypot(In.m_X, In.m_Z) < 0.08f && Le > 0.5f && Ve.m_Z > 0.8f * Le; Gait = Le * pT->m_Scale.m_X; if (static const bool s_bSet = xlionrender::Env("XLION_TURN_FIT") != nullptr; s_bSet) std::printf("[TurnSet] clip %d: %.3f m in 0.1 s, leaves at %.2f %.2f, turns %.0f, pose %.2f: %s%c", c, std::hypot(In.m_X, In.m_Z), Ve.m_X, Ve.m_Z, Tt * 57.29578f, SwitchError(A, pPkg, pSkin, c, 0, false), bSetsOff ? "a start that turns" : "no", 10);
                            }
                            if (((Out > 0.6f) != bTipTravel || bTipAside) && !bSetsOff) continue;
                            if (bTipTravel)     // (it comes in running and leaves back the way it came: not a start that turns)
                            {
                                const auto In = xanimation::RootMotionAt(*pPkg, c, 0.1f) - R0, Back = xanimation::RootMotionAt(*pPkg, c, Lc) - xanimation::RootMotionAt(*pPkg, c, Lc - 0.1f);
                                const float Along = In.m_X * Back.m_X + In.m_Z * Back.m_Z, Li = std::hypot(In.m_X, In.m_Z), Lb = std::hypot(Back.m_X, Back.m_Z);
                                if (Li < 0.15f || (bTipBend ? Lb < 0.15f || std::fabs(std::remainder(std::atan2(In.m_Z * Back.m_X - In.m_X * Back.m_Z, Along) - Tt, 6.2831853f)) > 0.5f : Along > -0.5f * Li * Lb)) continue;
                                // (and it is for one who goes on as fast as the clip does: asked to walk to a point a step away, he ran 5 m/s turns round and round it)
                                if (const auto Ve = xanimation::ClipVelocityAt(*pPkg, c, Lc - 0.15f, 0.1f); bTipBend && std::fabs(TipAsk.Length() - std::hypot(Ve.m_X, Ve.m_Z) * pT->m_Scale.m_X) > 0.35f * TipAsk.Length()) continue;
                                if (bTipBend)      // (a clip runs straight on before it turns, up to 0.7 s of it: entered at its start, he answered the stick that much late. It may be entered on any stride before it slows or turns)
                                {
                                    const auto V0 = xanimation::ClipVelocityAt(*pPkg, c, 0.1f, 0.1f); const float L0 = std::hypot(V0.m_X, V0.m_Z);
                                    for (TurnsAt = 0.1f; TurnsAt < 0.6f * Lc; TurnsAt += 1.0f / 30.0f)
                                    { const auto V = xanimation::ClipVelocityAt(*pPkg, c, TurnsAt, 0.1f); const float L = std::hypot(V.m_X, V.m_Z); if (L < 0.92f * L0 || V.m_X * V0.m_X + V.m_Z * V0.m_Z < 0.985f * L * L0) break; }
                                    kTo = std::max(kTo, int(TurnsAt * 30.0f));
                                }
                            }
                        }
                        for (int m = 0; m < (bCanMirror ? 2 : 1); ++m)
                        {
                          // (a turn at a run is entered where its stride is his: its first 0.2 s are still running. From its first frame, whatever leg he stood
                          // on, the standing foot was swept 1 m along the floor, 2026-12-22)
                          for (int k = 0; k <= kTo; ++k)
                          {
                            const float T0 = float(k) / 30.0f, Left = Tt - (k ? xanimation::RootTurnAt(*pPkg, c, T0) - xanimation::RootTurnAt(*pPkg, c, 0.0f) : 0.0f);
                            const float Te = m ? -Left : Left, Fit = 2.0f * std::max(0.0f, SwitchError(A, pPkg, pSkin, c, T0, m != 0)) + (bTipTravel ? Sweep(c, T0, m != 0) : 0.0f) + (bTipBend ? 0.6f * std::max(0.0f, TurnsAt - T0) : 0.0f);      // (and the sooner it turns the better)
                            for (const float Ea : { Err, Err - std::copysign(6.2831853f, Err) })     // (nearly behind it, both ways round are open: the one whose first pose is nearer)
                            {
                                const float Sc = Ea / Te;
                                if (std::fabs(Ea) > 3.7f || Sc < (bTipBend ? 0.75f : 0.6f) || Sc > (bTipBend ? 1.3f : 1.5f)) continue;
                                const float Cost = std::fabs(Ea - Te) + (m ? 0.05f : 0.0f) + Fit + (bSetsOff ? 0.3f * std::fabs(Gait - TipAsk.Length()) - 1.0f : 0.0f);     // (the clip as authored when both fit)
                                if (Cost < BestCost) { BestCost = Cost; Best = c; bMir = m != 0; bBestSetsOff = bSetsOff; BestT0 = T0; BestTurn = Te; BestAsk = Ea; }
                            }
                          }
                        }
                    }
                    if (Best >= 0)
                    {
                        if (static const bool s_bFit = xlionrender::Env("XLION_TURN_FIT") != nullptr; s_bFit && bTipTravel)      // (what waiting for a better stride would give)
                            for (int m = 0; m < 2; ++m) { std::printf("[TurnFit] pose + sweep%s, entered at %.2f:", m ? " mirrored" : "", BestT0); for (int k = 0; k <= 6; ++k) std::printf(" %.2f+%.2f", 2 * SwitchError(A, pPkg, pSkin, Best, float(k) / 30.0f, m != 0), Sweep(Best, float(k) / 30.0f, m != 0)); std::printf("%c", 10); }
                        // (out of the motion space now, not at the next update: the turn's first frame was drawn mixed with the space's second loop,
                        // and the blend took the difference, 0.9 rad in one frame, for a speed of 200-340 rad/s and threw a leg, 2026-12-22)
                        if (A.m_SpaceB >= 0) { A.m_RetSpaceB = A.m_SpaceB; A.m_RetSpaceW = A.m_SpaceW; A.m_RetSpaceOff = A.m_SpaceOff; A.m_SpaceB = -1; }
                        A.m_ReturnClip = A.m_Clip; A.m_ReturnTime = A.m_Time; Switch(Ent, A, animation::switch_reason::TURN, Best, BestT0, SwitchError(A, pPkg, pSkin, Best, BestT0, bMir)); A.m_bOneShot = true; A.m_bPlaying = true;
                        A.m_bTip = true; A.m_TipScale = BestAsk / BestTurn; A.m_bTipMirrorWas = A.m_bMirror; A.m_bMirror = bMir; A.m_bTipStart = bTipStart; A.m_bTipTravel = bTipTravel || bBestSetsOff; A.m_TipRate = 1.0f; A.m_bTipBend = bTipBend; A.m_bTipFlip = A.m_bIdleBreak = false; A.m_TipAsk = TipAsk; A.m_BendOff = 0;
                        static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
                        if (bLog) std::printf(bBestSetsOff ? "[AnimTurn] a start that turns: %.0f deg asked, clip %d%s turning %.0f deg, scaled %.2f\n" : bTipTravel ? "[AnimTurn] turn-around at a run: %.0f deg asked, clip %d%s turning %.0f deg, scaled %.2f\n" : bTipStart ? "[AnimTurn] turn into a start: %.0f deg asked, clip %d%s turning %.0f deg, scaled %.2f\n" : "[AnimTurn] turn in place: %.0f deg asked, clip %d%s turning %.0f deg, scaled %.2f\n", Err * 57.29578f, Best, bMir ? " (mirrored)" : "", BestTurn * 57.29578f, A.m_TipScale);
                    }
                }
            }
            struct restore_face { animation& A; xmath::fvec3 F; bool b; ~restore_face() { if (b) A.m_Face = F; } } RestoreFace{ A, A.m_Face, FollowFace.LengthSq() > 0 };
            if (FollowFace.LengthSq() > 0) A.m_Face = FollowFace;  // (FollowParent: it turns toward where it goes, as Face; given back after the frame)
            // (whether the GAME asks a face, not whether one is followed: in the frame a landing hands over he still faced the way he took off, which read as "he only faces where he
            // goes". Backing up from a jump, the search was told straight ahead for that frame, took a sidestep and bent the legs 85 deg for a second, 2026-12-24)
            PlanFacingLate(A, !A.m_bShoveStep && RestoreFace.F.m_X == 0 && RestoreFace.F.m_Z == 0);
            // (one owner of the facing: in a fight and on a ledge the action turns the body. Both at it, they pulled 4.5 deg a frame against each other and
            // the body jumped 10 deg whenever the difference changed sides - the fight test, 2026-12-22)
            if (pT && (!A.m_bTip || A.m_bTipFlip) && !A.m_bTrav && A.m_Fight == animation::fight::NONE && (A.m_Face.m_X != 0 || A.m_Face.m_Z != 0))      // Face: what the clips' turn did not do, in place (at most 180 deg/s); not while a turn in place plays
            {
                const auto F = pT->m_Rotation.ConjugateCopy() * A.m_Face;
                // (an animal, where its travel comes round with it: by how far its front feet are from its hips, how fast it is asked to go, and the grip of its feet at the speed it has. Which way round, its head
                // says, then its back: the bend of its legs is toward its travel, which is behind, and asked right about a horse went 18 degrees one way and back for two and a half seconds)
                const float Long = pBody && A.m_bLeading && xlionrender::TurnsByLength() ? pBody->m_Warp.carries() * pT->m_Scale.m_X : 0.0f, Side = !A.m_FacePlan.m_bFaceIsTravel ? 0.0f : !(Long > 0) ? SideOf(A) : std::fabs(A.m_AheadYaw) > 0.0175f ? A.m_AheadYaw : A.m_WarpBack;
                float Err = xanimation::SameSide(std::atan2(F.m_X, F.m_Z), Side), Max = 3.14159265f * pGame->m_Time.m_DeltaTime;
                // (an animal with something solid beside it: the other way round, RoomToTurn; and no faster than what it leans against pushes it away)
                auto* pRoom = Long > 0 && pLoco && pParent && pLoco->m_nSolid > 0 ? [&] { const auto Lt = m_Poser.m_Tracks.find(Ent.m_Value); return Lt != m_Poser.m_Tracks.end() ? &Lt->second : nullptr; }() : nullptr; float Slow = 1;
                if (pRoom && pRoom->m_WayRound * Err < 0) Err += 6.2831853f * pRoom->m_WayRound;
                if (pRoom && std::fabs(Err) > 0.1f)
                {
                    const xmath::fvec3 W(pParent->m_WorldPosition[0], pParent->m_WorldPosition[1], pParent->m_WorldPosition[2]); xmath::fquat Rl = xmath::fquat::fromIdentity(); (void)findEntity(pParent->m_Value, [&](const xlioncore::transform& PT) noexcept { Rl = PT.m_Rotation; });
                    const auto Meets = [&](float Less) { return HeadMeets(*pRoom, W, Rl * pT->m_Rotation, RootOffsetOf(A) + Rl * pT->m_Position, pT->m_Scale.m_X, std::copysign(0.06f, Err), pRoom->m_Pivot, Less, Ent.m_Value, pParent->m_Value.m_Value); };
                    if (!Meets(0.02f)) pRoom->m_TurnHeld = 0; else { const bool bDeep = Meets(0.05f); pRoom->m_TurnHeld = bDeep ? pRoom->m_TurnHeld + pGame->m_Time.m_DeltaTime : 0.0f; Slow = !bDeep ? 0.5f : pRoom->m_TurnHeld < 0.3f ? 0.1f : 0.3f; }
                }
                // (held back at once and let go softly: touching in one picture and not in the next, it shook)
                if (pRoom) Slow = pRoom->m_TurnSlow = Slow < pRoom->m_TurnSlow ? Slow : pRoom->m_TurnSlow + (Slow - pRoom->m_TurnSlow) * (1.0f - std::exp(-pGame->m_Time.m_DeltaTime / 0.15f));
                if (Long > 0) { const auto It = m_Match.find(pPkg); const float Walk = It != m_Match.end() ? It->second.m_Map.gait(0) * pT->m_Scale.m_X : 0.0f; const float Is = A.m_FacePlan.m_Intent.Length() * (pLoco ? std::max(0.0f, pLoco->m_ActionSpeed) : 1.0f); const bool bStill = !A.m_FacePlan.m_bFaceIsTravel && Is < 0.05f; Max = (It != m_Match.end() && xlionrender::ComesAbout() && (A.m_FacePlan.m_bFaceIsTravel || bStill) ? xanimation::ComeAbout(Long, Is, A.m_LeadVel.Length(), Err, Walk, xlionrender::TurnFeet(Walk, It->second.m_Map.gait(bStill ? 0 : 1) * pT->m_Scale.m_X)).m_Rate : xanimation::TurnsAt(Long, std::max(Walk, Is), A.m_LeadVel.Length())) * pGame->m_Time.m_DeltaTime; }
                Max *= Slow; float Wait = 1;      // (the share of its turn it may do while the head has to lead)
                static const bool s_NoAheadTurn = [] { const char* e = xlionrender::Env("XLION_ANIM_LOOKAHEAD"); return e && *e == '0'; }();
                if (A.m_bLookAhead && !(xlionrender::FeelOff() & xlioncore::game::feel_off_look_ahead) && !s_NoAheadTurn)
                {   // look first: the body starts turning once the head has had LookLead to lead, then its rate eases in over TurnEase (the head's
                    // look-at closes 63 % of its gap in 0.06 s); a small correction (< 10 deg) turns at once. 100STYLE: when the head leads, by 0.23 s at p50.
                    // The body then turns up to 270 deg/s, not 180: the wait is made up (a turn-around waited and walked sideways, the warp at 64 deg)
                    constexpr float LookLead = 0.08f, TurnEase = 0.15f;
                    if (!(Long > 0)) Max *= 1.5f;
                    const float Dt = pGame->m_Time.m_DeltaTime;
                    if (std::fabs(Err) > 0.1745f) A.m_AheadT += Dt; else { A.m_AheadT = 0; A.m_TurnRamp = 1; }
                    if (A.m_AheadT > 0 && A.m_AheadT <= Dt * 1.5f) A.m_TurnRamp = 0;                   // (a new gap: the body waits for the head)
                    if (A.m_AheadT > LookLead) A.m_TurnRamp = std::min(1.0f, A.m_TurnRamp + Dt / TurnEase);
                    Wait = A.m_TurnRamp * A.m_TurnRamp * (3 - 2 * A.m_TurnRamp);
                }
                if (A.m_bLeadHold) Wait = 0; if (A.m_bDown) Max = 0;                        // (LookLead: the body waits for the head)
                // (it goes with the way asked as that turns, and closes what is between them softly: at once, a turning start that ended 4 degrees past the travel was put back in one frame,
                // legs and all, and every turn stopped dead from 270 degrees a second)
                const float To = std::atan2(A.m_Face.m_X, A.m_Face.m_Z), With = A.m_FaceToT > 0 ? std::remainder(To - A.m_FaceTo, 6.2831853f) : 0.0f; float w = std::fabs(With) < 0.1f ? With : 0.0f; A.m_FaceTo = To; A.m_FaceToT = 2;
                // (a long body: evened out over 0.1 s. Its way is also where a wall pushes it, and how it is turned is how the wall pushes: turned with every push it swung to and fro from picture to picture, its feet 6 cm)
                if (pRoom) { auto& Rt = pRoom->m_WithRate; const float Dt = pGame->m_Time.m_DeltaTime; Rt += (w / std::max(1e-5f, Dt) - Rt) * (1.0f - std::exp(-Dt / 0.1f)); w = Rt * Dt; }
                const float Full = std::clamp(w + (Err - w) * (1.0f - std::exp(-pGame->m_Time.m_DeltaTime / (Long > 0 && xlionrender::ComesAbout() ? xlionrender::TurnEaseOf(Long) : 0.05f))), -Max, Max);
                // (its speed of turning carries over from the clip that turned him, and changes no faster than his turning clips set off: TurnOn. Not in a frame in which something else turns him. XLION_ANIM_TURNON=0, diag: from one speed to another at once)
                static const bool s_bTurnOn = [] { const char* e = xlionrender::Env("XLION_ANIM_TURNON"); return !(e && *e == '0'); }();
                const auto Tw = m_Poser.m_Tracks.find(Ent.m_Value); const auto Mm = m_Match.find(pPkg); const auto Fw = pT->m_Rotation * xmath::fvec3(0, 0, 1);
                const bool bAlone = Tw != m_Poser.m_Tracks.end() && std::fabs(std::remainder(std::atan2(Fw.m_X, Fw.m_Z) - Tw->second.m_YawWas, 6.2831853f)) < 1e-3f;
                const float Turn = s_bTurnOn && bAlone ? xanimation::TurnOn(Full, Max * Wait, Tw->second.m_TurnWas, Mm != m_Match.end() ? Mm->second.m_Map.m_TurnGain : 40.0f, pGame->m_Time.m_DeltaTime) : std::clamp(Full, -Max * Wait, Max * Wait);
                if (std::abs(Turn) > 1e-5f) pT->m_Rotation = (pT->m_Rotation * xmath::fquat(0.0f, std::sin(0.5f * Turn), 0.0f, std::cos(0.5f * Turn))).NormalizeSafeCopy();
            }
            A.m_FaceToT = std::max(0, A.m_FaceToT - 1);
            if (const float Dt = pGame->m_Time.m_DeltaTime; pT && Dt > 0) if (const auto Tw = m_Poser.m_Tracks.find(Ent.m_Value); Tw != m_Poser.m_Tracks.end())      // (how fast he turned, whatever turned him; put somewhere: not at all)
            { const auto Fw = pT->m_Rotation * xmath::fvec3(0, 0, 1); const float Y = std::atan2(Fw.m_X, Fw.m_Z), d = std::remainder(Y - Tw->second.m_YawWas, 6.2831853f); Tw->second.m_TurnWas = std::fabs(d) < 0.35f ? d / Dt : 0.0f; Tw->second.m_YawWas = Y; }
            A.m_bLow = pLoco && pLoco->m_bLow;
            if (A.m_bMatching && pT && pSkin && !A.m_bOneShot) Match(A, *pSkin, *pPkg, pT, Ent, pParent, A.m_FacePlan.m_bFaceIsTravel);     // (an action requested as a one-shot plays out; matching resumes after)
            if (pLoco && pT && A.m_bMatching) if (const auto It = m_Match.find(pPkg); It != m_Match.end() && !It->second.m_Map.m_Gaits.empty()) { const float Sc = std::max(1e-6f, pT->m_Scale.m_X); const auto& Fa = pLoco->m_Face; const auto& Mo = pLoco->m_Move; const float To = (Fa.m_X != 0 || Fa.m_Z != 0) && (Mo.m_X != 0 || Mo.m_Z != 0) ? std::atan2(Mo.m_X, Mo.m_Z) - std::atan2(Fa.m_X, Fa.m_Z) : 0.0f; const auto& Ws = It->second.m_Ways;      // (facing one way, back and aside go slower than ahead)
                if (m_MountAt.contains(Ent.m_Value)) m_FastOf[Ent.m_Value] = It->second.m_Map.m_Gaits.back() * Sc;
                pLoco->m_ClipWalk = xanimation::SpeedToward(Ws[0], To) * Sc; pLoco->m_ClipRun = xanimation::SpeedToward(Ws[1], To) * Sc; pLoco->m_ClipLow = It->second.m_Map.m_Low > 0 ? xanimation::SpeedToward(Ws[2], To) * Sc : 0.0f; A.m_bLowClip = !A.m_bOneShot && A.m_Clip >= 0 && A.m_Clip < It->second.m_nPkg && It->second.m_Clips[std::size_t(A.m_Clip)].m_bLow; if (const auto Ai = m_Airs.find(pPkg); Ai != m_Airs.end()) pLoco->m_ClipJump = A.m_bAirClips ? Ai->second.m_Up * std::sqrt(Sc) : 0.0f; }      // (the game moves it as fast as its clips go)
            if (pLoco && pT && pPkg && A.m_Clip >= 0 && m_LiveClips.Wanted())      // (the package editor's clip map lights up while the game plays)
            {
                const auto F = pT->m_Rotation.ConjugateCopy() * A.m_Ask; const float Sc = std::max(1e-6f, pT->m_Scale.m_X), V = std::hypot(F.m_X, F.m_Z) / Sc;
                m_LiveClips.Tell({ Ent.m_Value, GuidOf(anim_package_type_guid_v.m_Value, Pkg), A.m_Clip, A.m_Time, A.m_bMirror, A.m_SpaceB, A.m_SpaceB >= 0 ? A.m_SpaceW : 0.0f, A.m_bPlayer || !pLoco->m_PlayerActions.empty(), V > 1e-3f ? std::atan2(F.m_X, F.m_Z) : 0.0f, V });
            }
            // (Match may have jumped: the clip is another one and the time is the matcher's entry in it - from here on its OWN length. With the
            // length of the clip it left, a jump to a time past that length played the new clip somewhere else: Run_Forward (0.77 s) to
            // Walk_Forward at 1.03 s played it at 0.27 s, the opposite leg, and the walk (1.13 s) to Idle at 2.80 s played 0.53 s -
            // SmokeTests rig 2026-12-21: the lifted foot slammed down at 12-14 m/s on stops from a run, a toe 8 cm under the floor)
            const float LengthNow = [&] { if (A.m_Clip < 0 || A.m_Clip >= int(pPkg->getClips().size())) return Length; const auto& Cn = pPkg->getClips()[std::size_t(A.m_Clip)]; return Cn.m_FPS > 0 && Cn.m_nFrames > 0 ? float(Cn.m_nFrames) / float(Cn.m_FPS) : Length; }();
            if (A.m_bFootIK && pT && pSkin) GroundFeet(A, *pSkin, *pT, pParent, Ent, *pPkg, LengthNow, A.m_bTrav || A.m_bAirNow);      // (over a fence its top is no ground; off a ledge, whatever he plays, his feet do not reach down for it)
            else A.m_nGround = 0;
            if (A.m_bOneShot && A.m_ReturnClip >= 0)            // a one-shot: at its end the clip before it comes back where it was (Finished this frame)
            {
                if (A.m_bTip && !A.m_bTipStart && std::hypot(A.m_Move.m_X, A.m_Move.m_Z) > 0.3f) A.m_Time = LengthNow;     // (a turn in place gives way to a move asked)
                if (A.m_bTip && A.m_bIdleBreak && !Idles(A, pLoco)) A.m_Time = LengthNow;      // (and an idle variation to anything)
                // (a turn-around at a run ends moving, and past its last frame there is no pose: held to its length its legs stood still for 3 frames and the
                // body for 1, then the run snapped in - a 10 cm jump of a shin, 2026-12-24. It ends just before its last frame; a turn on the spot ends standing)
                const float TipEnd = [&] { const auto& Ct = pPkg->getClips()[std::size_t(std::clamp(A.m_Clip, 0, int(pPkg->getClips().size()) - 1))]; return A.m_bTipTravel && Ct.m_FPS > 0 && Ct.m_nFrames > 2 ? LengthNow - 1.0f / float(Ct.m_FPS) - 2e-3f : LengthNow; }();
                // (and it is left as soon as it has turned, not at its last frame: the rest of the clip is running, which the matcher may keep or leave for what fits
                // better. Played to its end it had nothing to go to - poses 13 to 42 cm off - and it ran on at 3.8 m/s for 2 s after the stick was let go. The stick
                // let go: with less than a quarter turn left)
                const bool bTurned = [&]
                {
                    if (!A.m_bTipStart || !A.m_bMatching || !A.m_bTipTravel || A.m_Time >= TipEnd) return false;
                    if (A.m_bTipBend && pLoco)      // (a bend picked for one way is dropped when the stick goes another, or asks for a walk)
                    {
                        const auto Now = xmath::fvec3(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z) * std::max(0.0f, pLoco->m_ActionSpeed); const float Ln = Now.Length(), Lt = A.m_TipAsk.Length();
                        A.m_BendOff = (Ln > 0.1f || A.m_bTipFlip) && (Ln < 0.6f * Lt || Now.Dot(A.m_TipAsk) < 0.7071f * Ln * Lt) ? A.m_BendOff + pGame->m_Time.m_DeltaTime : 0.0f;
                        if (A.m_BendOff > 0.08f) return true;
                    }
                    if (A.m_bTipFlip) return A.m_Time >= A.m_FlipGoes + 0.1f;      // (he goes the new way: the rest of the clip is running on)
                    const float Left = std::fabs(xanimation::RootTurnAt(*pPkg, A.m_Clip, LengthNow) - xanimation::RootTurnAt(*pPkg, A.m_Clip, A.m_Time));
                    const float Rate = 30 * std::fabs(xanimation::RootTurnAt(*pPkg, A.m_Clip, std::min(LengthNow, A.m_Time + 1.0f / 30)) - xanimation::RootTurnAt(*pPkg, A.m_Clip, A.m_Time));
                    return xanimation::HasTurned(Left, Rate) || (Left < 1.5708f && pLoco && std::hypot(pLoco->m_Move.m_X, pLoco->m_Move.m_Z) < 0.1f);
                }();
                if (A.m_bTipStart && A.m_bMatching && (bTurned || A.m_Time >= TipEnd))
                {   // (a turn into a start hands straight to the matcher from its last frame: back to the idle first, then the matcher's start the
                    // next frame, was two new sources in two frames - a 28 cm pop on 51 of 51 such starts, R2ts)
                    A.m_bTipLeft = A.m_bTipTravel; if (!bTurned) A.m_Time = TipEnd; A.m_ReturnClip = -1; A.m_bOneShot = false; A.m_bFinished = true; A.m_MatchSince = 1e9f;
                    A.m_bTip = false; A.m_TipScale = 1; A.m_TipRate = 1; A.m_bTipStart = false; A.m_bTipTravel = false;      // (the mirror stays as the turn played: the matcher reads its last frame so)
                    return;
                }
                // (ActionControl: the stick asks for something else, the exit window is open and the pose is near the locomotion's: it takes over here)
                bool bExit = false; const xskeleton::skeleton* pSkelB = nullptr;
                if (BackMirror(A) && pSkin && !pSkin->m_Geom.empty()) if (auto* pG = static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value))) pSkelB = static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pG->getSkeletonRef().m_Instance.m_Value));
                BackInMix(A, *pPkg, pSkelB, pT ? pT->m_Scale.m_X : 1.0f);
                const bool bUp = A.m_AirPart == animation::air_part::LAND && A.m_Time >= A.m_AirClip.m_Up && A.m_Ask.Length() > 0.3f;      // (landed and up: running on, he runs)
                // (over it and on his feet again: asked to go on, or still moving, he goes on by himself. The path held him to the clip's end, a run's two seconds, into the next box)
                const bool bThru = A.m_bTrav && !A.m_bPair && pLoco && A.m_Time >= A.m_TravPath.m_C.m_Land + 0.15f && (A.m_Ask.Length() > 0.3f || std::hypot(pLoco->m_GuideVel.m_X, pLoco->m_GuideVel.m_Z) > 1.0f);
                if ((bThru || A.m_bActTravel || A.m_AirPart == animation::air_part::LAND || (A.m_bActionControl && A.m_Fight == animation::fight::STRIKE)) && pLoco && A.m_Time < LengthNow && A.m_ReturnClip < int(pPkg->getClips().size()) && pSkin && !pSkin->m_Geom.empty())
                    if (const auto W = A.m_Fight == animation::fight::STRIKE ? xanimation::ActionWindows(LengthNow, -1, A.m_FightPath.m_C.m_Hit + 0.2f) : bThru ? xanimation::ActionWindows(LengthNow, -1, A.m_TravPath.m_C.m_Land + 0.15f) : WindowsOf(A, *pPkg); A.m_Time >= W.m_Exit && (A.m_Fight == animation::fight::STRIKE ? A.m_Ask.Length() > 0.3f : bUp || bThru || xanimation::MoveDisagrees(A.m_ActTravel, A.m_Ask)))
                        if (auto* pGeomE = static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value)))
                            if (auto* pSkelE = static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeomE->getSkeletonRef().m_Instance.m_Value)))
                            {
                                const auto Ch = BackAt(A, *pPkg, *pSkelE, A.m_Time, BackMirror(A));
                                xanimation::action_control_params Pe; if (bUp || bThru) Pe.m_PoseNear *= 1 + 3 * std::max(0.0f, A.m_Time - W.m_Exit - 0.2f);      // (a walk's landing never comes near a run's pose: he walked on for 3 s, asked to run. The longer he waits the less it asks, and the fade does the rest)
                                bExit = xanimation::MayExit(A.m_Time, W, A.m_Fight == animation::fight::STRIKE || bUp || bThru ? xmath::fvec3(0, 0, 0) : A.m_ActTravel, bThru ? xmath::fvec3(1, 0, 0) : A.m_Ask, Ch.m_PoseError, Pe);
                                if (static const bool bLogX = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }(); bLogX && bExit) std::printf("[AnimControl] the stick takes over: clip %d at %.2f of %.2f s, pose %.1f cm off\n", A.m_Clip, A.m_Time, LengthNow, Ch.m_PoseError * 100);
                            }
                // (a clip that plays once has no pose between its last frame and its length: it stood still there, the body with it - out of a vault at
                // 3 m/s the drawn body stopped for 3 frames and then ran after its capsule at 4 m/s, 2.9 g. With ClipLead it ends ON the last frame)
                const float Held = [&] { if ((!A.m_bTrav && A.m_ClipLead <= 0) || A.m_bTip) return 0.0f; const auto& Ce = pPkg->getClips()[std::size_t(A.m_Clip)]; return Ce.m_FPS > 0 && Ce.m_nFrames > 1 ? 1.0f / float(Ce.m_FPS) : 0.0f; }();
                // (knocked down: it lies on its last frame until another action is asked)
                if (A.m_Fight != animation::fight::NONE && (A.m_Fight == animation::fight::DOWN || (A.m_Fight == animation::fight::REACT && A.m_bStruck)) && A.m_Time >= LengthNow - 1.0f / 30 - 2e-3f)
                { A.m_Fight = animation::fight::DOWN; A.m_Time = LengthNow - 1.0f / 30 - 1e-3f; return; }
                // (ActionControl: ended in the AIR, the pose stays until the next piece of the chain or the ground: a leap whose air loop was asked
                // 3 frames after its take-off ended ran two steps on nothing. At most 0.3 s: a long fall is the game's to answer)
                if (Held > 0 && !bExit && A.m_bActionControl && !A.m_bTrav && pLoco && pLoco->m_bAir && A.m_Time >= LengthNow - Held && A.m_AirHold < 0.3f)
                { A.m_AirHold += pGame->m_Time.m_DeltaTime; A.m_Time = LengthNow - Held - 1e-3f; return; }
                if (A.m_Time < LengthNow - Held - 2e-3f) A.m_AirHold = 0;
                if (((A.m_Time >= LengthNow - Held || A.m_Time < 0) && !(A.m_bAirNow && A.m_AirPart != animation::air_part::NONE)) || bExit)      // (in the air nothing ends by itself)
                {
                    const bool bAsked = A.m_RequestHash == 0 && !A.m_ClipName.empty();     // (an action asked this very frame: it stays asked - a Course's leap lost its air loop)
                    // (back to the matched locomotion, pose matched: the frame of the clip before whose pose, and where it heads, is nearest the
                    // action's last one. At the time it left, a landing handed a run its other foot: the roll popped and a foot dipped 12-15 cm
                    // under the floor - SmokeTests rig skills, 2026-12-21. The editor's rule for a state's start, xlocomotion::motion::ChooseStart: the
                    // time it left unless pose match fits clearly better - always pose matched, a turn handed to the idle popped)
                    if (A.m_bMatching && A.m_ReturnClip >= 0 && A.m_ReturnClip < int(pPkg->getClips().size()) && pSkin && !pSkin->m_Geom.empty())
                        if (auto* pGeomR = static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, pSkin->m_Geom.m_Instance.m_Value)))
                            if (auto* pSkelR = static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeomR->getSkeletonRef().m_Instance.m_Value)))
                            {
                                const auto Ch = BackAt(A, *pPkg, *pSkelR, std::clamp(A.m_Time, 0.0f, LengthNow), BackMirror(A), true);
                                if (Ch.m_Time >= 0) A.m_ReturnTime = Ch.m_Time;
                            }
                    const bool bMirBack = BackMirror(A);
                    Switch(Ent, A, animation::switch_reason::RETURN, A.m_ReturnClip, A.m_ReturnTime, SwitchError(A, pPkg, pSkin, A.m_ReturnClip, A.m_ReturnTime, bMirBack)); A.m_ReturnClip = -1; A.m_bMirror = bMirBack;
                    if (A.m_ReturnEase > 0) { m_Poser.LongerBlend(Ent.m_Value, A.m_ReturnEase); A.m_ReturnEase = 0; }
                    if (A.m_RetSpaceB >= 0 && A.m_bMatching) { A.m_SpaceB = A.m_RetSpaceB; A.m_SpaceW = A.m_RetSpaceW; A.m_SpaceOff = A.m_RetSpaceOff; }      // (back into the space it left)
                    A.m_RetSpaceB = -1;
                    A.m_bOneShot = bAsked; if (!bAsked) { A.m_ClipName.clear(); A.m_RequestHash = 0; } A.m_bFinished = true;
                    if (A.m_bTip) { A.m_bMirror = A.m_bTipMirrorWas; A.m_bTip = false; A.m_TipScale = 1; A.m_TipRate = 1; A.m_bTipStart = false; A.m_bTipTravel = false; if (A.m_bMatching) A.m_MatchSince = 1e9f; }     // (a turn into a start: the matcher picks the start from where it ends)
                }
                return;
            }
            // (the ladder, 2027-01-02: on, up, off - the way on played once, then the loop pass by pass, then the step off when one more pass would
            // climb past the top. The Unreal clips join exactly, pose for pose, so each goes on from where the last ended, at the time it ran over)
            if (A.m_RungSpacing > 0 && A.m_LadderLoop >= 0 && A.m_LadderLoop < pPkg->m_nClips && A.m_Time >= LengthNow && pT)
            {
                if (A.m_Clip != A.m_LadderLoop && A.m_Clip != A.m_LadderEnd) { Switch(Ent, A, animation::switch_reason::REQUEST, A.m_LadderLoop, A.m_Time - LengthNow, -1); A.m_bLoop = true; return; }
                if (A.m_Clip == A.m_LadderLoop && A.m_LadderEnd >= 0 && A.m_LadderEnd < pPkg->m_nClips)
                {
                    const auto& Ce = pPkg->getClips()[A.m_LadderEnd]; const float Le = Ce.m_FPS > 0 ? float(Ce.m_nFrames) / float(Ce.m_FPS) : 0;
                    const float F = RungStretch(*pPkg, A, pT->m_Scale.m_Y), Off = xanimation::RootStep(*pPkg, A.m_LadderEnd, 0, Le).m_Move.m_Y * pT->m_Scale.m_Y * F;
                    if (pT->m_Position.m_Y + Off + A.m_RungSpacing > A.m_LadderTop)      // (one more pass, two rungs, would land it more than a rung past the top)
                    {
                        static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
                        if (bLog) std::printf("[Ladder] entity 0x%llX steps off at %.3f m: at the loop's stretch it would land at %.3f, the top is %.3f: stretched to it\n", (unsigned long long)Ent.m_Value, pT->m_Position.m_Y, pT->m_Position.m_Y + Off, A.m_LadderTop);
                        const float Raw = Off / std::max(1e-6f, F); A.m_LadderEndRise = Raw > 0.05f ? (A.m_LadderTop - pT->m_Position.m_Y) / Raw : 0;      // (first try, 2027-01-02: the passes' two rungs put the landing 25 to 32 cm off the top)
                        Switch(Ent, A, animation::switch_reason::REQUEST, A.m_LadderEnd, A.m_Time - LengthNow, -1); A.m_bLoop = false; return;
                    }
                }
            }
            if (A.m_bLoop)
            {
                const float Prev = A.m_Time;
                A.m_Time = std::fmod(A.m_Time, LengthNow); if (A.m_Time < 0) A.m_Time += LengthNow;
                if (A.m_bResetPushed && A.m_nPushed && A.m_Time < Prev - 0.5f * LengthNow)       // (the clip started again: a drill's pushed bodies go back)
                {
                    for (int k = 0; k < A.m_nPushed; ++k)
                        { xecs::component::entity E; E.m_Value = A.m_Pushed[std::size_t(k)].m_Entity; xlioncore::physics::TeleportDynamicBody(getGameMgr(), E, A.m_Pushed[std::size_t(k)].m_Position, A.m_Pushed[std::size_t(k)].m_Rotation); }
                    A.m_nPushed = 0;
                }
            }
            else if (A.m_Time >= LengthNow || A.m_Time < 0) { A.m_Time = std::clamp(A.m_Time, 0.0f, LengthNow); A.m_bPlaying = false; }
        }

        // Collide (plan 13.4): the root motion's world step through Box3D's character mover (LIONCore MoveCapsule), with the other colliding
        // characters as planes (their capsules where they stood last; a vertical-axis pair: the plane between them).
        // ponytail: other characters by a list under a lock, all against all; a grid when crowds collide
        struct mover_info { xmath::fvec3 m_Pos; float m_Radius; std::chrono::steady_clock::time_point m_T; };
        std::mutex                                       m_MoversLock;
        std::unordered_map<std::uint64_t, mover_info> m_Movers;      // (by entity: the component handed to operator() may not keep its address)
        xmath::fvec3 Collide(std::uint64_t Entity, const animation& A, const xlioncore::transform& T, const xmath::fvec3& Step, bool bProbe = false) noexcept      // (bProbe: only asks, nothing recorded)
        {
            const auto Now = xlioncore::test_clock::Now();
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
        // The facing arbiter (2026-12-21): which way the drawn body faces, decided here only (see animation::facing_plan). The first stage reads the
        // intent - the capsule's travel V and the game's Locomotion (its Face, its Move) - before the head and the turns run; the late stage,
        // after turn in place may have started and an interaction may have asked a facing, settles the mode and what the matcher is asked.
        static void PlanFacing(animation& A, const xmath::fvec3& V, const xlioncore::locomotion* pLoco) noexcept
        {
            auto& P = A.m_FacePlan;
            const bool bFace = A.m_Face.m_X != 0 || A.m_Face.m_Z != 0, bMoving = V.Length() > 0.3f;
            const bool bLocoFace = pLoco && (pLoco->m_Face.m_X != 0 || pLoco->m_Face.m_Z != 0);
            P.m_Travel       = V;
            P.m_FollowFace   = bMoving && !bFace && !A.m_bLeadHold ? V : xmath::fvec3(0, 0, 0);     // (LookLead: the body waits for the head)
            P.m_Head         = !pLoco ? xmath::fvec3(0, 0, 0) : bLocoFace ? xmath::fvec3(pLoco->m_Face.m_X, 0, pLoco->m_Face.m_Z) : xmath::fvec3(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z);
            P.m_bMayTipStart = !bLocoFace;
            P.m_Intent       = pLoco ? xmath::fvec3(pLoco->m_Move.m_X, 0, pLoco->m_Move.m_Z) : xmath::fvec3(0, 0, 0);
        }
        static void PlanFacingLate(animation& A, bool bNoGameFace) noexcept
        {
            using fm = animation::facing_mode;
            auto& P = A.m_FacePlan;
            const fm Was = P.m_Mode;
            const bool bFace = P.m_FollowFace.LengthSq() == 0 && (A.m_Face.m_X != 0 || A.m_Face.m_Z != 0), bMoving = P.m_Travel.Length() > 0.3f;
            P.m_Mode = A.m_bTip && !A.m_bTipFlip && !A.m_bIdleBreak ? fm::TURN_IN_PLACE : A.m_bOneShot ? fm::ACTION : P.m_FollowFace.LengthSq() > 0 ? fm::FREE_MOVE
                     : bMoving ? (bFace ? fm::LOCK_ON : fm::FREE_MOVE) : bFace ? fm::STAND_FACE : fm::STAND;
            P.m_bFaceIsTravel = A.m_bFollowParent && bNoGameFace;
            P.m_TurnCost      = A.m_bFollowParent && !P.m_bFaceIsTravel ? 4.0f : 0.0f;
            P.m_MaxTurn       = A.m_bFollowParent && !P.m_bFaceIsTravel ? 1.0472f : 0.0f;    // (60 deg: past it the pelvis was 90-100 deg off the chest, S8-F1)
            // (a lock-on asks the stick's direction at once: asked where the capsule's velocity was heading, the clip changed ~0.4 s after each
            // change of direction and the old clip was bent up to 75 deg meanwhile - F4. The root offset holds the gap while the capsule speeds up)
            P.m_bAskIntent    = P.m_Mode == fm::LOCK_ON && P.m_Intent.Length() > 0.3f;
            static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
            if (bLog && P.m_Mode != Was && A.m_bFollowParent)
            {
                static constexpr const char* Names[] = { "stand", "stand, face asked", "free move", "lock-on", "turn in place", "action" };
                std::printf("[AnimFace] %s -> %s\n", Names[int(Was)], Names[int(P.m_Mode)]); std::fflush(stdout);
            }
        }

        // Which way round he goes when what is asked is behind him: the way his legs bend already, or before they do, the way his head looks (radians, 0: not chosen)
        static float SideOf(const animation& A) noexcept { return std::fabs(A.m_WarpAngleEased) > 0.0175f ? A.m_WarpAngleEased : A.m_AheadYaw; }

        void Match(animation& A, const skinned_mesh& Skin, const xanim_package::anim_package& Pkg, const xlioncore::transform* pT, const xecs::component::entity& Ent, const xecs::component::parent* pParent, bool bFaceIsTravel = false) noexcept
        {
            using namespace xlioncore::resources;
            auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            if (!pSkel || Pkg.m_nBones != pSkel->getBones().size()) return;
            auto& SD = m_Skeletons[pSkel]; if (SD.m_Parent.size() != pSkel->getBones().size()) SD = xanimation::MakeSkeleton(*pSkel);
            if (!SD.m_Warp.valid()) return;
            auto& M = m_Match[&Pkg];
            if (M.m_nPkg != int(Pkg.m_nClips) || M.m_pOf != Pkg.m_pClips)      // (a package compiled again while the game plays is another one in the same place)
            {
                M = {}; M.m_pOf = Pkg.m_pClips;
                M.m_Clips.clear(); std::vector<xanimation::matching_clip> AsMade;
                for (int c = 0; c < int(Pkg.m_nClips); ++c)
                {
                    auto Mc = xanimation::PackageClip(SD, Pkg, c);      // (an action - NoMatch, Traverse, Aim, Strike, React - has no length: played on request, never a candidate)
                    xanimation::MeasureUse(Mc); AsMade.push_back(Mc);
                    if (Mc.m_bOpenEnd) { xanimation::StraightenClip(Mc); xanimation::MeasureTrend(Mc); }
                    M.m_Clips.push_back(std::move(Mc));
                }
                M.m_nPkg = int(Pkg.m_nClips);
                {   // THE CLIP MAP: what each clip is for and the speeds the set goes at, from the clips themselves
                    M.m_Map = xanimation::MapPackage(SD, AsMade);
                    if (SD.m_Mouth.valid())
                    {
                        M.m_Mouth = xanimation::MouthHabit(SD, Pkg); const auto& H = M.m_Mouth; const auto& R = SD.m_Mouth;
                        std::printf("[AnimUse] it takes things with its mouth: neck and head %.2f long, jaw %d; to the ground %s: %.2f of that ahead, stretched to %.2f, the hips %.2f\n", R.m_Length, R.m_Jaw, H.m_bOwn ? std::format("as in its clip {} at {:.1f} s", H.m_Clip, 0.1f * float(H.m_Pose)).c_str() : "(no clip of its own that goes there)", H.m_Ahead, H.m_Long, H.m_Hips);
                    }
                    int n[8]{}; for (const auto& S : M.m_Map.m_Spots) ++n[int(S.m_Kind)];
                    for (const auto& S : M.m_Map.m_Spots) { M.m_Clips[std::size_t(S.m_Clip)].m_bLow = M.m_Map.endsLow(S); if (S.m_bOff) M.m_Clips[std::size_t(S.m_Clip)].m_bTurns = true; }      // (a sleep, a swim, a death: played when asked for, never found by a search)
                    for (const auto& S : M.m_Map.m_Spots)      // (a reversal is asked for, not searched: a search entered them half way while he walked straight on)
                        if (const auto R = xanimation::MeasureReversal(S, M.m_Clips[std::size_t(S.m_Clip)].m_Length, M.m_Map.isLow(S), [&](float t) { return xanimation::ClipVelocityAt(Pkg, S.m_Clip, t, 0.1f); }); R.valid()) { M.m_Flips.push_back(R); M.m_Clips[std::size_t(S.m_Clip)].m_bTurns = true; }
                    for (const auto& S : M.m_Map.m_Spots)      // (an idle variation: it stands at both ends, on the spot, and is not marked for anything)
                        if (auto& C = M.m_Clips[std::size_t(S.m_Clip)]; xanimation::isIdleVariation(S, C.m_Length, C.m_bLoop, M.m_Map.gait(0))) { M.m_Breaks.push_back(S.m_Clip); C.m_bTurns = true; }
                    if (!M.m_Breaks.empty()) std::printf("[ClipMap] %d idle variations\n", int(M.m_Breaks.size()));
                    // (an animal: how much longer the steps of each loop can get before its hips come down for them)
                    if (SD.m_Warp.m_Level > 0) for (const auto& S : M.m_Map.m_Spots) if (S.m_Kind == xanimation::clip_kind::MOVE && S.m_Clip >= 0)
                    {
                        const float Len = M.m_Clips[std::size_t(S.m_Clip)].m_Length; const auto V = xanimation::ClipVelocity(Pkg, S.m_Clip); if (Len <= 0 || V.Length() < 1e-3f) continue;
                        std::vector<xanimation::pose> Loop(24); xanimation::pose Scr; bool bAll = true; for (std::size_t i = 0; i < Loop.size(); ++i) bAll = bAll && xanimation::SampleClip(SD, Pkg, S.m_Clip, Len * float(i) / float(Loop.size()), false, Loop[i], Scr); if (!bAll) continue;
                        M.m_Longest.resize(std::size_t(M.m_nPkg), 0.0f); auto& Lg = M.m_Longest[std::size_t(S.m_Clip)]; Lg = xanimation::LongestStride(SD.view(), SD.m_Warp, Loop, xmath::fvec3(V.m_X, 0, V.m_Z).NormalizeSafeCopy()); std::printf("[ClipMap] clip %d at %.2f units/s: its steps can get %.2f times as long\n", S.m_Clip, S.m_Speed, Lg);
                    }
                    for (int g = 0; g < 3; ++g) M.m_Ways[g] = xanimation::GaitSpeeds(M.m_Map, g, g == 2);
                    for (const auto& S : M.m_Map.m_Spots) if (S.m_Kind == xanimation::clip_kind::MOVE && std::fabs(S.m_Turn) > 0.35f) M.m_CurveAccel = std::max(M.m_CurveAccel, S.m_Speed * std::fabs(S.m_Turn) / std::max(0.1f, M.m_Clips[std::size_t(S.m_Clip)].m_Length));
                    if (M.m_CurveAccel > 0) std::printf("[ClipMap] its tightest curve pulls %.1f units/s2 to the side\n", M.m_CurveAccel);
                    if (!M.m_Flips.empty()) std::printf("[ClipMap] %d of them turn back facing one way\n", int(M.m_Flips.size()));
                    std::printf("[ClipMap] %d clips: %d stand, %d move, %d start, %d stop, %d pivot, %d turn, %d change speed, %d actions; the set goes at", int(M.m_Map.m_Spots.size()), n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[0]);
                    for (float g : M.m_Map.m_Gaits) std::printf(" %.2f", g); if (M.m_Map.m_Low > 0) std::printf(", low %.2f", M.m_Map.m_Low); std::printf(" units/s (hips at %.2f)\n", M.m_Map.m_Stand);
                    static const bool s_List = [] { const char* e = xlionrender::Env("XLION_CLIP_MAP"); return e && *e == '1'; }();
                    if (s_List) for (const auto& S : M.m_Map.m_Spots) std::printf("[ClipMap] clip %d name %08X kind %d dir %.0f speed %.2f in %.2f out %.2f turn %.0f hips %.2f gait %d%s\n", S.m_Clip, Pkg.getClips()[std::size_t(S.m_Clip)].m_NameHash, int(S.m_Kind), S.m_Dir * 57.29578f, S.m_Speed, S.m_In, S.m_Out, S.m_Turn * 57.29578f, S.m_Height, S.m_Gait, S.m_bOff ? " off" : "");
                }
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
                    M.m_MirSrc.assign(M.m_Clips.size(), -1); M.m_MirOf.assign(std::size_t(M.m_nPkg), -1);
                    M.m_SideOn = xanimation::StandsSideOn(SD, AsMade, M.m_Map); if (M.m_SideOn != 0) std::printf("[ClipMap] it stands side on, %.0f deg: nothing mirrored\n", M.m_SideOn * 57.29578f);
                    if (!SD.m_Mirror.empty() && M.m_SideOn == 0)
                        for (int c = 0; c < M.m_nPkg; ++c)
                        {
                            if (M.m_Clips[std::size_t(c)].m_Length <= 0) continue;
                            if (!xanimation::isMirrorable(SD, Pkg, c)) continue;
                            xanimation::matching_clip Mc = M.m_Clips[std::size_t(c)];
                            const auto N = xanimation::ClipMirrorNormal(SD, Pkg, c);
                            Mc.m_Sample = [pPkg = &Pkg, c, pS = &SD](float t, xanimation::pose& P) { xanimation::pose Scr; xanimation::SampleClip(*pS, *pPkg, c, t, true, P, Scr); };
                            if (M.m_Clips[std::size_t(c)].m_Root) Mc.m_Root = [pPkg = &Pkg, c, N](float t) { const auto Rm = xanimation::RootMotionAt(*pPkg, c, t); return Rm - N * (2.0f * Rm.Dot(N)); };
                            Mc.m_Turn = [pPkg = &Pkg, c](float t) { return -xanimation::RootTurnAt(*pPkg, c, t); };
                            Mc.m_WayOut = -Mc.m_WayOut;
                            if (Mc.m_bOpenEnd) xanimation::StraightenClip(Mc);
                            Mc.m_Group = 100 + c; M.m_Clips[std::size_t(c)].m_Group = 100 + c;
                            M.m_MirOf[std::size_t(c)] = int(M.m_Clips.size()); M.m_Clips.push_back(std::move(Mc)); M.m_MirSrc.push_back(c);
                        }
                }
                xanimation::matching_weights Wt; if (const char* e = xlionrender::Env("XLION_ANIM_TRUNK")) Wt.m_Trunk = float(std::atof(e));      // (0: the search without the trunk, for comparing)
                M.m_Db = xanimation::BuildMatchingDb(SD.view(), SD.m_Warp, SD.m_Rest, M.m_Clips, Wt);
                if (M.m_SideOn != 0) for (float& y : M.m_Db.m_EntryHipsYaw) y = std::remainder(y - M.m_SideOn, 6.2831853f);      // (the twist a lock-on counts: from how it stands)
                M.m_Limits = xanimation::MeasureVehicleLimits(Pkg);
                std::printf("[AnimMatch] limits (R114): top speed %.2f m/s, acceleration %.2f m/s2, turn %.0f deg/s\n", M.m_Limits.m_Speed, M.m_Limits.m_Accel, M.m_Limits.m_Turn * 57.29578f);
                std::printf("[AnimMatch] database: %zu entries of %d floats from %d clips; travel directions (deg@m/s):", M.m_Db.m_Entries.size(), M.m_Db.m_Dim, int(Pkg.m_nClips));
                for (std::size_t i = 0; i < M.m_Db.m_TravelYaws.size(); ++i) std::printf(" %.0f@%.2f", M.m_Db.m_TravelYaws[i] * 57.29578f, M.m_Db.m_TravelSpeeds[i]);
                std::printf("\n");
                for (int c = 0; c < int(Pkg.m_nClips); ++c) { const auto& C = Pkg.getClips()[std::size_t(c)]; std::printf("[AnimMatch]   clip %d: %.2f m/s at %.0f deg, turning %.0f deg/s, %.2f s%s\n", c, C.m_Speed, C.m_Direction, C.m_TurnRate, float(C.m_nFrames) / float(std::max<int>(1, C.m_FPS)), C.m_bLoop ? " loop" : ""); }
                // the sensor (animation sensors, 2026-12-19): each matching clip as the database reads it - its entries' trajectory 1 s ahead,
                // raw (the stored value / scale + mean), averaged: the travel the matcher will look for. A clip whose root motion goes straight
                // ahead but whose database travel is off by tens of degrees is warped by that much at run time (the lesson 5 humanoid: 90 deg)
                for (int c = 0; c + 1 < int(M.m_Db.m_ClipFirst.size()); ++c)
                {
                    const int a0 = M.m_Db.m_ClipFirst[std::size_t(c)], a1 = M.m_Db.m_ClipFirst[std::size_t(c) + 1]; if (a1 <= a0) continue;
                    const int j = M.m_Db.TrajPos() + 2 * (xanimation::matching_db::traj_count_v - 1); float X = 0, Z = 0, Lo = 1e9f, Hi = -1e9f;
                    for (int i = a0; i < a1; ++i)
                    {
                        const float* F = M.m_Db.At(i); auto Raw = [&](int d) { const float Sc = M.m_Db.m_Scale[std::size_t(d)]; return (std::abs(Sc) > 1e-12f ? F[d] / Sc : 0.0f) + M.m_Db.m_Mean[std::size_t(d)]; };
                        const float x = Raw(j), z = Raw(j + 1); X += x; Z += z; if (x * x + z * z > 0.09f) { const float y = std::atan2(x, z) * 57.29578f; Lo = std::min(Lo, y); Hi = std::max(Hi, y); }
                    }
                    const float n = float(a1 - a0);
                    std::printf("[AnimMatch]   db clip %d%s: %d entries, travel %.2f m/s at %.0f deg (entries %.0f..%.0f deg)\n", c, c < int(M.m_MirSrc.size()) && M.m_MirSrc[std::size_t(c)] >= 0 ? " (mirrored)" : "", a1 - a0,
                                std::hypot(X, Z) / n, std::atan2(X, Z) * 57.29578f, Lo < 1e8f ? Lo : 0.0f, Hi > -1e8f ? Hi : 0.0f);
                }
            }
            if (M.m_Db.m_Entries.empty()) return;
            const auto* pGame = xlioncore::game::From(getGameMgr());
            const float Dt = pGame ? pGame->m_Time.m_DeltaTime * std::max(0.0f, A.m_Speed) : 0.0f;
            const float Yaw0 = xanimation::details::Yaw(M.m_Db.m_RestForward);
            // the wish is the speed asked, straight ahead: the direction is orientation warping's (up to 90 deg). (A clip's root motion DOES carry
            // its turn - the compiler takes the root yaw out with XZ Only / XYZ, RootTurnAt - and FaceMove uses it below; a FollowParent character
            // (Lesson 5: the capsule owns the facing) asks straight ahead, so its turning clips are matched as if they went straight - stage 2,
            // 2026-12-20)
            // FaceMove: the whole move in the character's frame and a facing asked toward it (the turn clips win; their root turn turns it)
            xmath::fvec3 Wish(0, 0, std::hypot(A.m_Move.m_X, A.m_Move.m_Z));
            float YawAsked = 0;
            if (A.m_bFaceMove && Wish.m_Z > 1e-3f)
            {
                const auto M = xanimation::details::TurnY(A.m_Move, -Yaw0); Wish = xmath::fvec3(M.m_X, 0, M.m_Z);
                YawAsked = std::atan2(M.m_X, M.m_Z);
            }
            // bFaceIsTravel (a FollowParent character with no Face asked by the game: the Face is only where it goes, and operator() turns the entity toward
            // it in place - no clip does that turn): the ask stays straight ahead at the speed asked, no facing. Asked the move as it is in its
            // frame instead, the half second of the turn read as 'walk sideways and turn': on an 8-way set a strafe or a sideways stop won it and
            // then stayed, the legs warped 60-86 deg (SmokeTests PlayerRig, 2026-12-21: the pelvis over 45 deg off the travel on 27 % of the
            // moving frames, 23 crossed legs, a facing overshoot of 83 deg; straight ahead: 2 %, 0, 37 deg, and Lesson 5 unchanged)
            if (!bFaceIsTravel && pT && (A.m_Face.m_X != 0 || A.m_Face.m_Z != 0))     // Face wins: the move as it is in the character's frame, the facing asked
            {
                const auto M = xanimation::details::TurnY(A.m_Move, -Yaw0); Wish = xmath::fvec3(M.m_X, 0, M.m_Z);
                const auto F = xanimation::details::TurnY(pT->m_Rotation.ConjugateCopy() * A.m_Face, -Yaw0);
                YawAsked = std::atan2(F.m_X, F.m_Z);
            }
            xmath::fvec3 WishNow = Wish;                            // (FollowParent: the velocity now, and the wish where it is heading)
            if (A.m_bFollowParent && pT)
            {
                const auto Ah = xanimation::details::TurnY(pT->m_Rotation.ConjugateCopy() * (A.m_FacePlan.m_bAskIntent && A.m_MoveAhead.LengthSq() > 0 ? A.m_FacePlan.m_Intent : A.m_MoveAhead), -Yaw0);      // (facing somebody, a wall behind: it stands too)
                Wish = bFaceIsTravel ? xmath::fvec3(0, 0, std::hypot(Ah.m_X, Ah.m_Z)) : xmath::fvec3(Ah.m_X, 0, Ah.m_Z);
                WishNow = xanimation::ReachableWish(M.m_Db, WishNow);
            }
            {   // R114 (XLION_ANIM_VEHICLE=1): the request held to what the body can do, from where it goes now - the intent follows the body
                static const bool s_Vehicle = [] { const char* e = xlionrender::Env("XLION_ANIM_VEHICLE"); return e && *e == '1'; }();
                if (s_Vehicle) { const auto Sc = pT ? pT->m_Scale.m_X : 1.0f; xanimation::LimitWish(M.m_Limits.m_Speed * xanimation::warp_limits{}.m_MaxStride * Sc, M.m_Limits.m_Accel * Sc, M.m_Limits.m_Turn, WishNow, Wish, YawAsked); }
            }
            // (an animal that comes about: a clip whose feet go as fast as its feet have to, straight on; each foot's own way is StepsInTurn's)
            const auto Ft = m_Poser.m_Tracks.find(Ent.m_Value); const float FeetAsk = Ft != m_Poser.m_Tracks.end() ? Ft->second.m_FeetAsk : 0.0f; const bool bAbout = FeetAsk > 1.05f * std::hypot(A.m_Move.m_X, A.m_Move.m_Z) && FeetAsk > 0.1f && (A.m_MoveAhead.LengthSq() > 0 || !bFaceIsTravel);
            if (bAbout) WishNow = Wish = xmath::fvec3(0, 0, FeetAsk);
            Wish = xanimation::ReachableWish(M.m_Db, Wish);        // (toward a direction the clips walk; warping turns them the rest)
            if (!A.m_bFollowParent) WishNow = Wish;
            if (!A.m_nSwitches) A.m_Clip = m_Poser.ShownClip(*pSkel, Pkg, A);      // (it starts as it was drawn before the game began)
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
            if (A.m_bLeading || (A.m_bLeadHold && A.m_ClipLead > 0))
            {   // (which way the speed is asked to go: the transitions that go the other way are no candidates. Also while the body waits for the head:
                // the search runs then, and without this a start began with 0.2 s of a stop's tail - lock-on starts, 2026-12-22)
                const float d = bAbout ? 0.0f : std::hypot(A.m_MoveAhead.m_X, A.m_MoveAhead.m_Z) - std::hypot(A.m_Move.m_X, A.m_Move.m_Z); Pm.m_bTrend = true; Pm.m_Trend = d > 0.2f ? 1 : d < -0.2f ? -1 : 0;
                static const float s_StartBias = [] { const char* e = xlionrender::Env("XLION_ANIM_STARTBIAS"); return e && *e ? float(std::atof(e)) : 6.0f; }();
                if (d > 0.2f && std::hypot(A.m_Move.m_X, A.m_Move.m_Z) < 0.3f) Pm.m_StartBias = s_StartBias;
                static const int s_Commit = [] { const char* e = xlionrender::Env("XLION_ANIM_COMMIT"); return e && *e ? std::atoi(e) : 2; }();      // (0 off, 1 commit, 2 commit and stops preferred)
                static const bool s_Situation = [] { const char* e = xlionrender::Env("XLION_ANIM_SITUATION"); return !e || *e != '0'; }();      // (0: every clip a candidate, as before 2026-12-24)
                Pm.m_bSituation = s_Situation; Pm.m_AskSpeed = bAbout ? FeetAsk : std::hypot(A.m_MoveAhead.m_X, A.m_MoveAhead.m_Z);
                // (an animal: slowing down by how fast it still goes, coming about by how fast its feet go)
                if (SD.m_Warp.m_Level > 0 && (bFaceIsTravel || bAbout)) Pm.m_GaitSpeed = bAbout ? FeetAsk : std::max(Pm.m_AskSpeed, std::hypot(A.m_Move.m_X, A.m_Move.m_Z));
                if (Pm.m_Trend > 0 && A.m_bFollowParent) Pm.m_AskSpeed = std::max(Pm.m_AskSpeed, std::hypot(A.m_FacePlan.m_Intent.m_X, A.m_FacePlan.m_Intent.m_Z));      // (setting off: the speed the player asks, not where the capsule is on its way to it - asked to run, the first look saw a walk and the walk's start played, stretched by a third)
                Pm.m_AskWay = std::hypot(Wish.m_X, Wish.m_Z) > 0.05f ? std::atan2(Wish.m_X, Wish.m_Z) : 0.0f;
                Pm.m_bCommit = s_Commit > 0; if (s_Commit > 0) Pm.m_SpeedNow = std::hypot(WishNow.m_X, WishNow.m_Z);
                if (s_Commit > 1 && d < -0.2f && std::hypot(A.m_MoveAhead.m_X, A.m_MoveAhead.m_Z) < 0.05f) Pm.m_StartBias = s_StartBias;
            }
            if (M.m_Map.m_Low > 0) Pm.m_Stance = A.m_bLow;
            static const bool s_Bend = [] { const char* e = xlionrender::Env("XLION_ANIM_MAXBEND"); return !e || *e != '0'; }();      // (0: a loop to the side may be bent round, as before 2026-12-25)
            if (bFaceIsTravel && s_Bend) Pm.m_MaxBend = 1.0472f;      // (he turns to where he goes: only what goes ahead)
            Pm.m_TurnCost = A.m_FacePlan.m_TurnCost; Pm.m_MaxTurn = A.m_FacePlan.m_MaxTurn;           // (the facing arbiter's: a lock-on - the body may not turn, so the warp's turn costs)
            if (const auto Fi = m_Far.find(Ent.m_Value); Fi != m_Far.end() && Fi->second.m_Step > 0)
            {   // (small in the picture: it looks for a better clip less often, down to every 0.3 s; at once when what is asked of it changes)
                auto& F = Fi->second; const float Ask = std::hypot(Wish.m_X, Wish.m_Z), Way = Ask > 0.05f ? std::atan2(Wish.m_X, Wish.m_Z) : 0.0f;
                if (std::fabs(Ask - F.m_AskSpeed) < 0.3f && std::fabs(std::remainder(Way - F.m_AskWay, 6.2831853f)) < 0.35f && std::fabs(YawAsked) < 0.35f) Pm.m_Interval = std::clamp(0.1f + 0.2f * (100 - F.m_Pixels) / 70, 0.1f, 0.3f); else if (St.m_Since >= Pm.m_Interval) { F.m_AskSpeed = Ask; F.m_AskWay = Way; }
            }
            if (m_Searches >= SearchBudget()) { Pm.m_Interval = 1e9f; ++m_SearchWaits; }       // (over the budget: no search unless the clip is ending)
            auto PW = xanimation::PredictWish(WishNow, Wish, YawAsked, A.m_bLeading ? 0.3f : 0.2f);
            // (round a curve - the stick swept round, the camera turned over a held key - the path ahead is a curve too: the loops that turn fit it, the straight one no longer.
            // Asked straight ahead at every moment, their running curves never played, 2026-12-24)
            static const bool s_bCurves = [] { const char* e = xlionrender::Env("XLION_ANIM_CURVES"); return !(e && *e == '0'); }();
            A.m_CurveAccel = M.m_CurveAccel;
            if (const float Rate = A.m_Curve.Update(A.m_MoveAhead, Dt); s_bCurves && bFaceIsTravel && std::fabs(Rate) > 0.35f && Wish.m_Z > 0.3f && WishNow.Length() > 0.6f * Wish.m_Z) PW = xanimation::CurveWish(WishNow.Length(), Wish.m_Z, Rate);
            xanimation::matching_decision Dec;
            const bool bJumped = xanimation::UpdateMatching(M.m_Db, M.m_Clips, St, PW, 0, Pm, nullptr, &Dec);
            RecordDecision(Ent, A, M.m_Db, Dec, PW, pT, pParent, pGame->m_Time.m_Time);
            if (St.m_Since == 0) ++m_Searches;
            if (bJumped)
            {
                static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
                const int FromClip = A.m_Clip; const float FromTime = A.m_Time;
                if (St.m_Clip < int(M.m_MirSrc.size()) && M.m_MirSrc[std::size_t(St.m_Clip)] >= 0)      // (a mirrored entry: its source clip, played mirrored)
                { const int Src = M.m_MirSrc[std::size_t(St.m_Clip)]; Switch(Ent, A, animation::switch_reason::MATCH, Src, St.m_Time, SwitchError(A, &Pkg, &Skin, Src, St.m_Time, true)); A.m_SpaceB = -1; A.m_bMirror = true; }
                else if (St.m_Clip >= M.m_nPkg && M.m_SpN > 0)       // (a space sample: its first loop plays, the second blended at the sample's weight)
                {
                    const float W = float(St.m_Clip - M.m_nPkg) / float(M.m_SpN - 1), Ls = M.m_Clips[std::size_t(St.m_Clip)].m_Length;
                    SwitchClip(A, animation::switch_reason::MATCH, M.m_SpA, A.m_Time); A.m_SpaceB = M.m_SpB; A.m_SpaceW = W; A.m_SpaceOff = M.m_SpOff; A.m_bMirror = false;
                    if (A.m_bLeading && !MixLate()) A.m_SpaceW = ShareNow(A, Pkg, M.m_SpA, M.m_SpB, pT ? pT->m_Scale.m_X : 1.0f);      // (at the speed he has: the switch is blended)
                    A.m_Time = St.m_Time / std::max(1e-4f, Ls) * M.m_Clips[std::size_t(M.m_SpA)].m_Length;
                }
                else { Switch(Ent, A, animation::switch_reason::MATCH, St.m_Clip, St.m_Time, SwitchError(A, &Pkg, &Skin, St.m_Clip, St.m_Time, false)); A.m_SpaceB = -1; A.m_bMirror = false; }
                A.m_bPlaying = true;
                if (bLog) std::printf("[AnimMatch] jump %d: clip %d at %.2f s -> clip %d at %.2f s%s\n", St.m_Jumps, FromClip, FromTime, St.m_Clip, St.m_Time
                                     , A.m_SpaceB >= 0 ? std::format(" (motion space: clip {} <-> {} at weight {:.2f} from {:.2f} s)", A.m_Clip, A.m_SpaceB, A.m_SpaceW, A.m_Time).c_str() : A.m_bMirror ? " (mirrored)" : "");      // (design item 6: the space and its coordinate inspectable)
            }
            A.m_MatchSince = St.m_Since; A.m_MatchSinceJump = St.m_SinceJump; A.m_MatchJumps = std::uint32_t(St.m_Jumps);
            for (std::size_t g = 0; g < St.m_Played.size(); ++g) A.m_MatchPlayed[g] = { float(St.m_Played[g].m_Clip), St.m_Played[g].m_From, St.m_Played[g].m_To, St.m_Played[g].m_Age };
            A.m_MatchSegFrom = St.m_SegFrom;
            static const bool bDbg = xlionrender::Env("XLION_ANIM_MATCH_DEBUG") != nullptr;      // (each search: the wish and every clip's best cost)
            if (bDbg && St.m_Since == 0)
            {
                std::vector<float> Q(std::size_t(M.m_Db.m_Dim));
                xanimation::MakeQuery(M.m_Db, xanimation::PlayingEntry(M.m_Db, St), xanimation::PredictWish(WishNow, Wish, YawAsked, A.m_bLeading ? 0.3f : 0.2f), Q.data());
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
                std::printf("[AnimMatchWish] clip %d intent (%.2f %.2f) ahead (%.2f %.2f) move (%.2f %.2f) face (%.2f %.2f) ask intent %d face is travel %d yaw0 %.0f\n", A.m_Clip, A.m_FacePlan.m_Intent.m_X, A.m_FacePlan.m_Intent.m_Z, A.m_MoveAhead.m_X, A.m_MoveAhead.m_Z, A.m_Move.m_X, A.m_Move.m_Z, A.m_Face.m_X, A.m_Face.m_Z, int(A.m_FacePlan.m_bAskIntent), int(bFaceIsTravel), Yaw0 * 57.29578f);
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

        // Does its capsule stand? Grounded says so from 35 cm over the floor on: its spring takes it down from there. A character put into a level 20 cm over the floor reached down for it with its
        // feet and sank 9 cm in the hips while the capsule came down (2026-12-25). So the fit begins once the capsule is there, or near it (it rides 6 to 9 cm over a steep hill) and no longer going down
        bool Stands(const xecs::component::entity& Ent, const xecs::component::parent* pParent) noexcept
        {
            bool bOut = true; const auto Ask = [&](const xlioncore::physics::character_controller& C) noexcept { bOut = C.m_bGrounded && (C.m_GroundDistance < 0.02f || (C.m_GroundDistance < C.m_RideGap && (C.m_Velocity - C.m_GroundVelocity).Dot(C.m_GroundNormal) > -0.2f)); };
            if (pParent && hasComponents<xlioncore::physics::character_controller>(pParent->m_Value)) (void)findEntity(pParent->m_Value, Ask); else if (hasComponents<xlioncore::physics::character_controller>(Ent)) (void)findEntity(Ent, Ask);
            return bOut;
        }

        // The ground under each foot (K3): the pose this frame (the clip at its time, mirrored and warped as the renderer will draw it), a ray
        // down at each foot from half the hips' height above it (Box3D, the game's physics world), the hit's height and normal in the
        // character's frame, a break in it eased (xanimation::ground_ease: a foot crossing a step's edge does not pop). The renderer fits the legs to it (FitGround).
        // From where the character stands in the world, a child under its capsule too (until 2026-12-25 the child's own Transform was taken for its place: every playable character's rays
        // hit the floor at the world's origin, height 0 on any hill or stair, and nothing was ever fitted). Another character is no ground to stand on
        void GroundFeet(animation& A, const skinned_mesh& Skin, const xlioncore::transform& Local, const xecs::component::parent* pParent, const xecs::component::entity& Ent, const xanim_package::anim_package& Pkg, float Length, bool bOff = false) noexcept      // (bOff: his feet are off it, what they had is given back softly)
        {
            if (pParent && !xlionrender::GroundsChildren()) { A.m_nGround = 0; return; }
            if (!bOff && !A.m_nGround && !Stands(Ent, pParent)) return;
            if (bOff) m_FromAir.insert(Ent.m_Value); if (bOff && !A.m_nGround) return;
            auto T = xlioncore::WorldOf(Local, pParent); T.m_Position = T.m_Position + RootOffsetOf(A);
            using namespace xlioncore::resources;
            auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            if (!pSkel || Pkg.m_nBones != pSkel->getBones().size()) { A.m_nGround = 0; return; }
            auto& SD = m_Skeletons[pSkel]; if (SD.m_Parent.size() != pSkel->getBones().size()) SD = xanimation::MakeSkeleton(*pSkel);
            const auto& Rig = SD.m_Warp;
            if (!Rig.valid() || Rig.m_Legs.size() > A.m_Ground.size()) { A.m_nGround = 0; return; }
            const float t = A.m_bLoop ? A.m_Time - Length * std::floor(A.m_Time / Length) : std::clamp(A.m_Time, 0.0f, Length);
            xanimation::warp_params Wp; Wp.m_Stride = A.m_WarpStride; Wp.m_Angle = A.m_WarpAngle; Wp.m_Dir = A.m_WarpDir; Wp.m_Whole = A.m_bOneShot && !A.m_bTip ? 1.0f : 0.0f; Wp.m_Back = A.m_WarpBack; Wp.m_Lead = A.m_WarpLead; Wp.m_Aside = A.m_WarpAside; Wp.m_bFollow = xlionrender::BackFollows();
            m_GroundJobs.push_back({ &A, &SD, &Pkg, T, Ent.m_Value, Wp, &m_GroundEase[Ent.m_Value], t, A.m_Clip, A.m_bMirror, bOff, !bOff && m_FromAir.contains(Ent.m_Value) });
        }
        // What GroundFeet asked for this update, by all cores together before the poses (each job writes only its own character: the same to the last digit whoever does it)
        void GroundMany(void) noexcept
        {
            const int n = int(m_GroundJobs.size()), nWork = std::min(PoseWorkers(), n / 2);
            const auto All = [&] { if (nWork <= 1) for (auto& J : m_GroundJobs) GroundOne(J); else { std::atomic<int> Next{ 0 }; gi::ParallelFor(nWork, [&](int) noexcept { for (int i; (i = Next++) < n;) GroundOne(m_GroundJobs[std::size_t(i)]); }); } };
            if (static const bool bCheck = [] { const char* e = xlionrender::Env("XLION_ANIM_WORKERS_CHECK"); return e && *e == '1'; }(); bCheck)
            {   // (one after another first, then again from the same state by all cores, as the poses)
                using feet = std::pair<std::array<animation_ground, 4>, std::uint8_t>; std::vector<feet> Was, Alone; std::vector<std::array<xanimation::ground_ease, 4>> Ease;
                for (auto& J : m_GroundJobs) { Was.push_back({ J.m_pA->m_Ground, J.m_pA->m_nGround }); Ease.push_back(*J.m_pEased); }
                for (auto& J : m_GroundJobs) { GroundOne(J); Alone.push_back({ J.m_pA->m_Ground, J.m_pA->m_nGround }); }
                for (std::size_t i = 0; i < Was.size(); ++i) { auto& J = m_GroundJobs[i]; J.m_pA->m_Ground = Was[i].first; J.m_pA->m_nGround = Was[i].second; *J.m_pEased = Ease[i]; J.m_bDone = J.m_bGone = false; }
                All(); static int nAll = 0, nOther = 0, nTimes = 0; nAll += n;
                for (std::size_t i = 0; i < Alone.size(); ++i)
                {
                    const auto& A = *m_GroundJobs[i].m_pA; bool bSame = A.m_nGround == Alone[i].second;
                    for (std::size_t k = 0; bSame && k < A.m_nGround; ++k) { const auto &a = A.m_Ground[k], &b = Alone[i].first[k]; bSame = a.m_bHit == b.m_bHit && a.m_Height == b.m_Height && a.m_Normal.m_X == b.m_Normal.m_X && a.m_Normal.m_Y == b.m_Normal.m_Y && a.m_Normal.m_Z == b.m_Normal.m_Z; }
                    nOther += !bSame;
                }
                if (++nTimes % 60 == 0) { std::printf("[AnimCheck] %d grounds worked out twice, by %d cores: %d came out otherwise%c", nAll, nWork, nOther, 10); std::fflush(stdout); }
            }
            else All();
            static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
            for (const auto& J : m_GroundJobs)
            {
                if (J.m_bDone && J.m_bLands) m_FromAir.erase(J.m_Entity);
                m_Poser.m_Tracks[J.m_Entity].m_GroundAt = J.m_bDone && !J.m_bLands ? J.m_T.m_Position.m_Y : 1e30f;
                if (J.m_bGone) { m_GroundEase.erase(J.m_Entity); continue; }
                if (static int s_n = 0; J.m_bDone && bLog && (s_n++ % 30) == 0)
                {
                    const auto& A = *J.m_pA; std::printf("[AnimGround] legs %u:", unsigned(A.m_nGround));
                    for (std::size_t i = 0; i < A.m_nGround; ++i) std::printf(" %s %.3f (n %.2f %.2f %.2f)", A.m_Ground[i].m_bHit ? "hit" : "none", A.m_Ground[i].m_Height, A.m_Ground[i].m_Normal.m_X, A.m_Ground[i].m_Normal.m_Y, A.m_Ground[i].m_Normal.m_Z);
                    std::printf("\n");
                }
            }
            m_GroundJobs.clear();
        }
        void GroundOne(ground_job& J) noexcept
        {
            auto& A = *J.m_pA; const auto& SD = *J.m_pSD; const auto& Rig = SD.m_Warp; const auto& T = J.m_T; const bool bOff = J.m_bOff;
            thread_local xanimation::pose P, Scratch;
            if (!xanimation::SampleClip(SD, *J.m_pPkg, J.m_Clip, J.m_Time, J.m_bMirror, P, Scratch)) { A.m_nGround = 0; return; }
            xanimation::WarpPose(SD.view(), Rig, P, J.m_Wp);
            std::array<xanimation::ground_contact, 4> Now; std::array<xmath::fvec3, 4> At{}, Hits{}, Ns{}; int iLeg = 0;
            xanimation::details::rigid_worlds W; xanimation::details::Worlds(SD.view(), P, W);
            xanimation::CastFeet(SD.view(), Rig, P, T.m_Position, T.m_Rotation, T.m_Scale, 0.5f * W.m_P[Rig.m_Hips].m_Y * T.m_Scale.m_Y
                , [&](const xmath::fvec3& O, const xmath::fvec3& D, xmath::fvec3& Hit, xmath::fvec3& N)
                  { const auto H = xlioncore::physics::CastRayClosest(getGameMgr(), O, D, true); Hit = H.m_Point; N = H.m_Normal;
                    const auto k = std::size_t(iLeg++); At[k] = O; Hits[k] = Hit; Ns[k] = N;
                    return !bOff && H.m_bHit && H.m_Entity != J.m_Entity && !(H.m_Entity && hasComponents<xlioncore::physics::character_controller>(xecs::component::entity{ H.m_Entity })); }
                , std::span<xanimation::ground_contact>(Now.data(), Rig.m_Legs.size()));
            const auto* pGame = xlioncore::game::From(getGameMgr());
            const float Dt = pGame ? pGame->m_Time.m_DeltaTime : 0.0f; const auto Up = T.m_Rotation * xmath::fvec3(0, 1, 0), Yp = xmath::fvec3(0, 1, 0); const auto Back = T.m_Rotation.ConjugateCopy(); const float Sc = std::max(1e-6f, T.m_Scale.m_Y), Floor = T.m_Position.Dot(Up);
            auto& Eased = *J.m_pEased; float Stands = Floor;      // (Stands: the height the body stands at as it is drawn)
            const bool bLands = J.m_bLands; J.m_bDone = true; if (!A.m_nGround || bLands)
            {   // (from his own floor: what is under his feet comes in softly. Just down from the air that is the floor under his middle, and he is drawn standing on it: where he was a picture ago is still some way
                // over it, and the feet of a monkey that landed at 5 m/s went 7 cm up as they touched and came down for a quarter of a second)
                if (bLands) if (const float h = 0.5f * W.m_P[Rig.m_Hips].m_Y * Sc; true) if (const auto H = xlioncore::physics::CastRayClosest(getGameMgr(), T.m_Position + Up * h, Up * (-2 * h), true); H.m_bHit && H.m_Entity != J.m_Entity) Stands = H.m_Point.Dot(Up);
                for (std::size_t i = 0; i < Rig.m_Legs.size(); ++i) if (A.m_nGround) { if (Eased[i].m_bOwn) Eased[i].m_Height = Stands; } else { Eased[i] = {}; (void)Eased[i].Step(At[i], Stands, Up, Up, 1, 0, true); }
            }
            float Most = 0;
            for (std::size_t i = 0; i < Rig.m_Legs.size(); ++i)        // (where nothing is under a foot it is on his own floor)
            {
                auto& G = A.m_Ground[i]; const bool bHit = Now[i].m_bHit; auto& E = Eased[i];
                G.m_Height = (E.Step(At[i], bHit ? Hits[i].Dot(Up) : Stands, bHit ? Ns[i] : Up, Up, Sc, Dt, !bHit) - Stands) / Sc; G.m_Normal = (Back * E.m_Soft).NormalizeSafeCopy(); G.m_bHit = true;
                Most = std::max(Most, std::fabs(G.m_Height) + (Yp - G.m_Normal).Length());
            }
            if (bOff && Most < 1e-3f) { A.m_nGround = 0; J.m_bGone = true; return; }
            A.m_nGround = std::uint8_t(Rig.m_Legs.size());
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
          for (int k = 0; k < xanimation::layer_slots_v; ++k) LayerEvents(Pkg, A, A.Layer(k), Dt);
        }
        void LayerEvents(const xanim_package::anim_package& Pkg, animation& A, const animation::layer_ref& Y, float Dt) noexcept
        {
            if (Y.m_Play != Y.m_EvPlay) { Y.m_EvPlay = Y.m_Play; Y.m_EvTime = -1e-6f; Y.m_bEvOn = Y.m_Clip >= 0; Y.m_EvClip = Y.m_Clip; }     // (just before 0: an event at the start fires)
            if (!Y.m_bEvOn || Y.m_Clip != Y.m_EvClip || Y.m_Clip < 0 || Y.m_Clip >= int(Pkg.getClips().size())) { Y.m_bEvOn = false; return; }
            const auto& C = Pkg.getClips()[std::size_t(Y.m_Clip)];
            const float Len = C.m_FPS > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 0.0f;
            if (Len <= 0) { Y.m_bEvOn = false; return; }
            const float Before = Y.m_EvTime;
            Y.m_EvTime += Dt * std::max(0.0f, A.m_OverlaySpeed);
            if (!Y.m_bLoop && Y.m_EvTime >= Len) { Y.m_EvTime = Len; Y.m_bEvOn = false; }
            FireClipEvents(Pkg, A, Y.m_Clip, Before, Y.m_EvTime, Len, Y.m_bLoop, nullptr);
        }
        // the line of layers the game asks for (Locomotion.Layer), put into the slots
        void AskLayers(animation& A, const xanim_package::anim_package& Pkg) noexcept
        {
            std::array<bool, xanimation::layer_slots_v> bBusy{}; for (int k = 0; k < xanimation::layer_slots_v; ++k) bBusy[std::size_t(k)] = A.Layer(k).m_bEvOn;
            const auto Do = A.m_LayerSlots->Update(xanimation::ParseLayers(A.m_LocoLayer), bBusy);
            for (int k = 0; k < xanimation::layer_slots_v; ++k)
            {
                auto Y = A.Layer(k); const auto& Q = A.m_LayerSlots->m_Slots[std::size_t(k)].m_Ask;
                if (Do[std::size_t(k)] < 0) Y.m_Clip = -1;
                if (Do[std::size_t(k)] <= 0) continue;
                if (const int i = Pkg.findClipIndex(xstrtool::CRC32(Q.m_Name)); i >= 0) { Y.m_Clip = i; Y.m_From = Q.m_From; Y.m_bAdditive = Q.m_bAdditive; Y.m_bLoop = Q.m_bLoop; ++Y.m_Play; }
                else { std::printf("[AnimOverlay] Locomotion.Layer '%s': no clip of that name in the package\n", Q.m_Name.c_str()); std::fflush(stdout); }
            }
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
            bool                m_bForced = false;          //  and a return forced by the time limit    // R3b': time since activation, of the last hit, settled for; the last tracking error
            const xanimation::body_graph* m_pGraph = nullptr;       // (the graph it was activated with: m_Graphs keeps it)
            std::vector<std::uint64_t>    m_Hits;                   // the hit events this activation took
            float                         m_ReflexAt = -1;          // D2: when the reflex pose started (-1: none) and where the threat is (world)
            xmath::fvec3                  m_Threat{ 0, 0, 0 };
            float                         m_HandStart = -1, m_HandMin = 0;
            bool                          m_bAssistLogged = false;
            // D4 catch fall (the limbs' reflex set): the hips' last position (their velocity), the reflex weight now and a step back, where the
            // hands reach (the predicted landing, world), and its measure: when a hand and the head first reached the ground, the head's speed then
            xanimation::step_clock        m_HipsClock; xmath::fvec3 m_HipsV{ 0, 0, 0 };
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
        float                                                       m_TimeShift = 0;     // (R135: AnimatedWorlds samples this far from the clock)
        struct reflex_now { xmath::fvec3 m_Threat; float m_Weight = 0, m_WeightPrev = 0; xanimation::reflex_pose_params m_Params; };
        const reflex_now*                                           m_pReflex = nullptr;    // (set around AnimatedWorlds while a reflex pose plays)
        struct reflex_rig_entry { xanimation::reflex_rig m_Rig; bool m_bInit = false; };
        std::unordered_map<const void*, reflex_rig_entry>           m_ReflexRigs;
        std::vector<xlioncore::physics::impact>                     m_Impacts;      // this frame's solid hits (TakeImpacts, read once per update)
        struct nerves { xanimation::nervous::drive_state m_Drives; xanimation::nervous::reflex m_Running = xanimation::nervous::reflex::NONE, m_RunningLimbs = xanimation::nervous::reflex::NONE; std::uint64_t m_Tick = 0; };
        std::unordered_map<std::uint64_t, nerves>                   m_Nerves;       // the nervous system of each character with a Ragdoll that reacts (its drives outlive an activation)

        // YIELD (one target, one body; plans/active_ragdoll_integration_2026-12-22.md): the Animation makes the pose, layers, feet and all; a blow makes
        // the body real for a moment, driven to that pose by a firmness per part; what its joints give is shown on the Animation (anim_poser::ShowGive).
        // A firm part shows exactly the Animation, so there is no hand-over: when every part is firm again the body is simply dropped
        std::unordered_map<std::uint64_t, xanimation::firmness> m_Firm; std::uint64_t m_BlowId = 0xB1000000ull;
        // While it stands its feet are held and its hips are free: the blow moves them too (xanimation::hips_give), the physical body hangs from them there, the legs reach to where the feet are
        struct hips_give { xanimation::hips_give m_G; float m_Most = 0; }; std::unordered_map<std::uint64_t, hips_give> m_HipsGive;
        // The ragdoll's shapes as kinematic bodies on the animated pose: what is thrown at the character bounces off its body, and the hit is told (TakeImpacts)
        void KeepHitShapes( const xecs::component::entity& Ent, ragdoll& R, const skinned_mesh& Skin, const animation* pAnim, const xlioncore::transform& T, const xecs::component::parent* pParent, const xlioncore::game& Game ) noexcept
        {
            if (R.m_bHitShapesFailed) return;
            if (R.m_pHitShapes == nullptr)
            {
                if (!Activate(Ent, R, Skin, pAnim, T, pParent, Game)) { R.m_bHitShapesFailed = true; return; }
                R.m_pHitShapes = R.m_pRuntime; R.m_pRuntime = nullptr; m_State.erase(Ent.m_Value);
                xlioncore::physics::MakeRagdollHitShapes(*R.m_pHitShapes, Ent.m_Value);
                std::printf("[Ragdoll] entity 0x%llX: hit shapes on (animated)\n", (unsigned long long)Ent.m_Value); std::fflush(stdout);
            }
            float Scale = 1; const auto EW = WorldFrame(T, pParent, Scale); std::vector<xanimation::rigid> W0, W1;
            if (AnimatedWorlds(Skin, pAnim, EW, Scale, Game.m_Time.m_FixedDeltaTime, W0, W1)) xlioncore::physics::MoveRagdollHitShapes(*R.m_pHitShapes, W1, std::max(Game.m_Time.m_FixedDeltaTime, Game.m_Time.m_DeltaTime), pAnim == nullptr || pAnim->m_Fight != animation::fight::STRIKE);
            // (at least a whole physics step: given the drawn frame's 3 ms to get there, the shapes flew on for 17 and swung metres off the body)
        }

        // A FALL is no firmness anywhere, the hips too: the pose is the body's, the capsule follows the hips (animation_system). It begins as he moved, plus the push.
        // Come to rest, he gets up by the clip for the way he lies, from where he lies
        struct falling { float m_T = 0, m_Still = 0; bool m_bOn = false; std::vector<xanimation::rigid> m_Hold; std::vector<xmath::fquat> m_Seam, m_Gave; std::array<xmath::fvec3, 2> m_Sh{}; std::array<float, 2> m_Reach{}; };
        std::unordered_map<std::uint64_t, falling> m_Falls;
        struct folk { bool m_bDown = false, m_bCapsule = false, m_bBusy = false; xmath::fvec3 m_At{ 0, 0, 0 }, m_V{ 0, 0, 0 }, m_From{ 0, 0, 0 }; double m_Seen = -1, m_FromT = -1; std::uint64_t m_On = 0; };      // (m_On: the mount it sits on)
        std::unordered_map<std::uint64_t, folk> m_Folk;      // (who has a body that yields, and its capsule. Busy: a fight, a scene of two or a ledge says how it moves)
        template<typename T_YIELD> void Fall( const xecs::component::entity& Ent, ragdoll& R, const skinned_mesh& Skin, animation& A, const xlioncore::transform& T, const xecs::component::parent* pParent, const xlioncore::game& Game, T_YIELD& Y, std::uint64_t Id, const xmath::fvec3& Point, const xmath::fvec3& Impulse ) noexcept
        {
            auto& D = m_Falls[Ent.m_Value]; const float Fixed = Game.m_Time.m_FixedDeltaTime; const auto Target = Y.m_Past.back().second; auto W1 = Target; std::vector<xanimation::rigid> W0; Y.At(Fixed, W0);
            if (!D.m_bOn)
            {
                D = {};
                if (R.m_pHitShapes) { xlioncore::physics::DeactivateRagdoll(getGameMgr(), R.m_pHitShapes); R.m_pHitShapes = nullptr; }
                if (R.m_pRuntime)      // (a part of him was yielding already: on from there)
                {
                    const auto V = m_State[Ent.m_Value].m_pSD->view(); xlioncore::physics::PoseRagdoll(*R.m_pRuntime, V, 1, Target, W1); std::vector<xanimation::rigid> Wp(Target.size()); xlioncore::physics::PoseRagdoll(*R.m_pRuntime, V, 0, Target, Wp);
                    const auto h = std::size_t(std::max(0, m_State[Ent.m_Value].m_pSD->m_Warp.m_Hips)); const float Moved = (W1[h].m_P - Wp[h].m_P).LengthSq(), Gone = (Target[h].m_P - W0[h].m_P).LengthSq();      // (asked of the hips: the part that was struck swings from its first step on)
                    // (made a moment ago it has not caught up with him: its before is as its now, or a hair off, and a runner struck so fell on the spot. Then his animation knows how he moved, and where he is: with its older place for now, one
                    // picture of his way was missing, a fifth of his speed at 300 a second)
                    if (Moved > 0.25f * Gone) W0 = std::move(Wp); else W1 = Target;
                    xlioncore::physics::DeactivateRagdoll(getGameMgr(), R.m_pRuntime); R.m_pRuntime = nullptr;
                }
                for (auto& W : W0) W.m_P = W.m_P - A.m_FallV * Fixed;
                m_Firm.erase(Ent.m_Value); m_HipsGive.erase(Ent.m_Value); Y.m_Hold.clear(); D.m_Gave = std::move(Y.m_Give); Y.m_Give.clear();      // (what the last blow still bent: he was drawn with it, and the seam starts from there)
                if (!Activate(Ent, R, Skin, &A, T, pParent, Game, &W0, &W1)) { A.m_bDown = false; m_Falls.erase(Ent.m_Value); return; }
                D.m_bOn = true; R.m_bReaction = true; D.m_Hold = Target;      // (held: the clips go on changing under him, a body on the floor does not follow them)
                std::printf("[Fall] entity 0x%llX: pushed %.1f m/s, he falls (hips up %.2f)\n", (unsigned long long)Ent.m_Value, A.m_FallV.Length(), A.m_HipsUp); std::fflush(stdout);
            }
            const auto& St = m_State[Ent.m_Value]; const auto& G = *St.m_pGraph; const auto& S = *St.m_pSD; const float Dt = Game.m_Time.m_DeltaTime; D.m_T += Dt;
            // (thrown off a mount: its body and its capsule begin round the mount's, and pass it until it is up again. Caught on it, it lost half its speed in the first picture and pushed the mount aside. Let go of sooner, the capsule, drawn after
            // the lying body, pushed a horse that was getting up, and the horse carried the body on: both slid 10 m along the floor at 8 m/s)
            if (auto* pOf = findSystem<animation_system>()) if (const auto E = pOf->ThrownOff(Ent.m_Value); E) xlioncore::physics::IgnoreThing(getGameMgr(), Ent.m_Value, E, pParent ? pParent->m_Value.m_Value : Ent.m_Value, R.m_pRuntime);
            if (D.m_Seam.empty())      // (its first frame: the legs are let go straight. Held as they ran, a shin stood up in the air on a man lying down)
            {
                xanimation::details::rigid_worlds Wl; xanimation::details::Worlds(S.view(), S.m_Rest, Wl); std::vector<std::uint8_t> In(Target.size(), 0); for (const auto& L : S.m_Warp.m_Legs) if (L.m_Thigh > 0) In[std::size_t(L.m_Thigh)] = 1;
                for (std::size_t b = 1; b < Target.size(); ++b)
                {
                    const auto p = std::size_t(std::max(0, S.m_Parent[b])); if (!In[b] && !In[p]) continue; In[b] = 1;
                    D.m_Hold[b].m_P = D.m_Hold[p].m_P + D.m_Hold[p].m_Q * (Target[p].m_Q.ConjugateCopy() * (Target[b].m_P - Target[p].m_P)); D.m_Hold[b].m_Q = (D.m_Hold[p].m_Q * (Wl.m_R[p].ConjugateCopy() * Wl.m_R[b])).NormalizeSafeCopy();
                }
            }
            if (Id != 0) (void)xlioncore::physics::HitRagdoll(getGameMgr(), *R.m_pRuntime, Id, Point, Impulse);
            std::vector<float> Tone(G.m_Joints.size(), 0.1f);      // (the limbs loose, the trunk and the neck not: a person who falls is not a cloth)
            for (int b = S.m_LookAt.m_Head; b >= 0 && b < int(G.m_BoneBody.size()); b = S.m_Parent[std::size_t(b)]) for (std::size_t j = 0; j < Tone.size(); ++j) if (G.m_Joints[j].m_BodyB == G.m_BoneBody[std::size_t(b)]) Tone[j] = 0.5f;
            std::vector<xanimation::rigid> Now(Target.size()); xlioncore::physics::PoseRagdoll(*R.m_pRuntime, S.view(), Game.m_Time.m_FixedInterpolate, Target, Now); KeepRoot(St, Target, Now);
            auto* pAS = findSystem<animation_system>(); const auto Hi = pAS ? pAS->m_Hangs.find(Ent.m_Value) : decltype(pAS->m_Hangs)::iterator{}; auto* pHang = pAS && Hi != pAS->m_Hangs.end() && Hi->second.m_Phase >= animation_system::hang_now::HANGS && S.m_TailHold.valid() ? &Hi->second : nullptr;
            auto Want = D.m_Hold; if (!pHang) ReachForGround(Skin, S, G, Now, WorldFrameY(T, pParent), Dt, D, Want, Tone);
            if (pHang)
            {   // (by its tail, that is no body of its own: two ropes from its hips to the branch. Its limbs are held a little: it is alive)
                xanimation::hang_place P; P.m_At = pHang->m_At.m_At; P.m_Bar = pHang->m_At.m_Bar.NormalizeSafeCopy(); P.m_Long = pHang->m_Long; P.m_Half = 0.25f * pHang->m_Long; for (auto& t : Tone) t = std::max(t, 0.25f); if (pHang->m_Thing) pAS->Handles(Ent, pHang->m_Thing, 0.5);      // (from its first step on: one step with the branch in its hips threw it 2 cm)
                if (pHang->m_Phase == animation_system::hang_now::HANGS && !xlioncore::physics::HangRagdoll(*R.m_pRuntime, S.m_TailHold.m_Bones[0], xmath::fvec3(0, 1, 0).Cross(S.m_TailHold.m_Forward), P)) pHang->m_Phase = animation_system::hang_now::LETS_GO;
            }
            xlioncore::physics::ragdoll_tracking P; P.m_Gain = R.m_Tracking; P.m_FeedForward = 0; P.m_bSupported = false; P.m_JointTone = Tone;
            (void)xlioncore::physics::TrackRagdoll(*R.m_pRuntime, Want, Want, Fixed, P);
            const int Hb = std::max(0, S.m_Warp.m_Hips); A.m_DownAt = Now[std::size_t(Hb)].m_P;
            if (pHang)
            {   // (where its middle is, and how that stands over its feet when it is upright, facing as it will: Upright)
                float Es = 1; (void)WorldFrame(T, pParent, Es); xanimation::details::rigid_worlds Wr; xanimation::details::Worlds(S.view(), S.m_Rest, Wr); const auto& B = Now[std::size_t(Hb)]; const auto Q = B.m_Q * Wr.m_R[std::size_t(Hb)].ConjugateCopy();
                pHang->m_Mid = B.m_P + Q * (pHang->m_C - Wr.m_P[std::size_t(Hb)]) * Es; const auto Face = FacesTurned(Q, S); pHang->m_MidUp = Face * pHang->m_C * Es;
            }
            // (a body starts inside its joints' limits, the animation he was in need not be: hands flat on the floor bend back further. What that moves is eased out)
            Y.m_Down = Now; const float Left = std::max(0.0f, 1.0f - D.m_T / 0.25f), Lw = Left * Left * (3 - 2 * Left);
            if (Left > 0)
            {
                const auto Local = [&](const std::vector<xanimation::rigid>& W, std::size_t b) { const int p = S.m_Parent[b]; return p < 0 ? W[b].m_Q : W[std::size_t(p)].m_Q.ConjugateCopy() * W[b].m_Q; };
                if (D.m_Seam.empty()) { D.m_Seam.resize(Now.size()); for (std::size_t b = 0; b < Now.size(); ++b) { auto O = (Local(Target, b) * (D.m_Gave.size() == Now.size() ? D.m_Gave[b] : xmath::fquat(0, 0, 0, 1)) * Local(Now, b).ConjugateCopy()).NormalizeSafeCopy(); D.m_Seam[b] = O.m_W < 0 ? xmath::fquat(-O.m_X, -O.m_Y, -O.m_Z, -O.m_W) : O; } }
                for (std::size_t b = std::size_t(Hb) + 1; b < Now.size(); ++b)
                {
                    const auto p = std::size_t(std::max(0, S.m_Parent[b])); const auto& O = D.m_Seam[b]; const auto Ip = Now[p].m_Q.ConjugateCopy();
                    Y.m_Down[b].m_Q = (Y.m_Down[p].m_Q * xmath::fquat(O.m_X * Lw, O.m_Y * Lw, O.m_Z * Lw, 1 + (O.m_W - 1) * Lw).NormalizeSafeCopy() * (Ip * Now[b].m_Q)).NormalizeSafeCopy();
                    Y.m_Down[b].m_P = Y.m_Down[p].m_P + Y.m_Down[p].m_Q * (Ip * (Now[b].m_P - Now[p].m_P));
                }
            }
            if (pHang) { if (pHang->m_Phase == animation_system::hang_now::LETS_GO) Upright(Ent, R, Skin, A, T, pParent, Y, S, Now, Hb, *pHang); return; }
            xlioncore::physics::ragdoll_stats Q; xlioncore::physics::RagdollStats(*R.m_pRuntime, Q);
            D.m_Still = Q.m_MaxSpeed < 0.35f || D.m_T > 4 ? D.m_Still + Dt : 0;
            if (D.m_Still < 0.5f || !S.m_LookAt.valid() || (R.m_GetUps.empty() && R.m_GetUpFaceDown.empty() && R.m_GetUpFaceUp.empty())) return;
            // up again
            using namespace xlioncore::resources; const int Hd = S.m_LookAt.m_Head;
            xanimation::details::rigid_worlds Wr; xanimation::details::Worlds(S.view(), S.m_Rest, Wr);
            const auto Front = Now[std::size_t(Hb)].m_Q * (Wr.m_R[std::size_t(Hb)].ConjugateCopy() * S.m_LookAt.m_Forward); const bool bFace = xanimation::IsFaceDown(Front);
            std::string Name = (bFace && !R.m_GetUpFaceDown.empty()) || R.m_GetUpFaceUp.empty() ? R.m_GetUpFaceDown : R.m_GetUpFaceUp; float Start = 0;
            auto* pPkg = A.m_Package.empty() ? nullptr : static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, A.m_Package.m_Instance.m_Value));
            xanimation::pose P0, Scratch; float Es = 1; auto E = WorldFrame(T, pParent, Es);
            // how a pose of a clip lies on him, over the bones of his body
            std::vector<xmath::fvec3> Lies, Pose; for (const auto& Bd : G.m_Bodies) { auto p = (Now[std::size_t(Bd.m_Bone)].m_P - xmath::fvec3(Now[std::size_t(Hb)].m_P.m_X, E.m_P.m_Y, Now[std::size_t(Hb)].m_P.m_Z)) * (1.0f / Es); Lies.push_back(p); }
            const auto Fit = [&](int iC, float Time, bool bMir, float& HipsY) -> xanimation::get_up_fit
            {
                if (!xanimation::SampleClip(S, *pPkg, iC, Time, bMir, P0, Scratch)) return {};
                xanimation::details::rigid_worlds Wp; xanimation::details::Worlds(S.view(), P0, Wp); const auto H = Wp.m_P[std::size_t(Hb)]; HipsY = H.m_Y; Pose.clear();
                for (const auto& Bd : G.m_Bodies) Pose.push_back(Wp.m_P[std::size_t(Bd.m_Bone)] - xmath::fvec3(H.m_X, 0, H.m_Z)); return xanimation::FitGetUp(Lies, Pose);
            };
            float Off = 0, RuleOff = -1; bool bMirror = false; if (pPkg && !R.m_GetUps.empty())
            {   // every clip named, ten moments a second while it still lies. Of the moments of one clip that fit as well as its best (1 cm), the last: lying there longer adds nothing
                // Each as it is and mirrored: he lies on his left as well as on his right
                if (const int iR = Name.empty() ? -1 : pPkg->findClipIndex(xstrtool::CRC32(Name)); iR >= 0) { float Hy = 0; RuleOff = Fit(iR, 0, false, Hy).m_Error; }
                float Best = 1e9f; const float Lying = 0.35f * Wr.m_P[std::size_t(Hb)].m_Y;
                for (std::size_t a = 0; a < R.m_GetUps.size();)
                {
                    const auto e = std::min(R.m_GetUps.find('|', a), R.m_GetUps.size()); const auto One = R.m_GetUps.substr(a, e - a); a = e + 1;
                    const int iC = pPkg->findClipIndex(xstrtool::CRC32(One)); if (iC < 0) { std::printf("[Fall] entity 0x%llX: no get-up '%s' in its Animation's package\n", (unsigned long long)Ent.m_Value, One.c_str()); continue; }
                    const auto& Cl = pPkg->getClips()[std::size_t(iC)]; const float Len = Cl.m_FPS > 0 ? float(Cl.m_nFrames) / float(Cl.m_FPS) : 0;
                    for (const bool bMir : { false, true })
                    {
                        float Mine = 1e9f, At = 0; std::vector<float> Err;
                        for (float t = 0; t < Len; t += 0.1f) { float Hy = 0; const auto F = Fit(iC, t, bMir, Hy); if (Hy > Lying) break; Err.push_back(F.m_Error); Mine = std::min(Mine, F.m_Error); }
                        for (std::size_t k = 0; k < Err.size(); ++k) if (Err[k] <= Mine + 0.01f) At = 0.1f * float(k);
                        if (!Err.empty() && Mine < Best) { Best = Mine; Name = One; Start = std::max(At, 1e-4f); bMirror = bMir; }
                    }
                }
            }
            const int iClip = pPkg ? pPkg->findClipIndex(xstrtool::CRC32(Name)) : -1;
            float Hy = 0; if (const auto F = iClip >= 0 ? Fit(iClip, Start, bMirror, Hy) : xanimation::get_up_fit{}; iClip >= 0) Off = F.m_Error;
            if (iClip < 0 || !xanimation::SampleClip(S, *pPkg, iClip, Start, bMirror, P0, Scratch)) { std::printf("[Fall] entity 0x%llX: no clip '%s' in its Animation's package: it stays down\n", (unsigned long long)Ent.m_Value, Name.c_str()); std::fflush(stdout); D.m_Still = -1e9f; return; }
            xanimation::details::rigid_worlds Wc; xanimation::details::Worlds(S.view(), P0, Wc);
            const float Yaw = R.m_GetUps.empty() ? xanimation::GetUpYaw(Now[std::size_t(Hd)].m_P - Now[std::size_t(Hb)].m_P, Wc.m_P[std::size_t(Hd)] - Wc.m_P[std::size_t(Hb)]) : Fit(iClip, Start, bMirror, Hy).m_Yaw;
            const xmath::fquat Face(0, std::sin(0.5f * Yaw), 0, std::cos(0.5f * Yaw));
            // (about up, all of them. The turn goes in with the clip's first pose, by the Animation system: this frame's pose is made already, and was drawn once swung round by it)
            A.m_UpTurn = (T.m_Rotation * E.m_Q.ConjugateCopy() * Face).NormalizeSafeCopy(); A.m_bUpTurn = true; E.m_Q = Face;
            std::printf("[Fall] entity 0x%llX: down %.1f s, face %s, gets up by '%s' (clip %d)%s from %.2f s, %.1f cm off%s, turned %.0f deg; the hips %.2f m from the capsule, %.2f m up, the clip's %.2f\n", (unsigned long long)Ent.m_Value, D.m_T, bFace ? "down" : "up", Name.c_str(), iClip, bMirror ? " mirrored" : "", Start, 100 * Off, RuleOff >= 0 ? std::format(" (the front or back one: {:.1f})", 100 * RuleOff).c_str() : "", Yaw * 57.29578f
                , std::hypot(A.m_DownAt.m_X - E.m_P.m_X, A.m_DownAt.m_Z - E.m_P.m_Z), A.m_DownAt.m_Y - E.m_P.m_Y, Wc.m_P[std::size_t(Hb)].m_Y * Es); std::fflush(stdout);
            std::vector<xanimation::rigid> Wa(Target.size()); std::vector<float> Sc(Target.size()); xanimation::RigidBoneWorlds(S.view(), P0, E, Es, Wa, Sc); m_P1 = P0;
            HandOverToAnimation(Ent, R, Skin, T, pParent, Wa, &E, 0.6f * std::clamp(Off / 0.35f, 1.0f, 2.0f));      // (the further he lies from the clip, the longer he takes into it: 80 cm off, a horse's front foot flew there at 11 m/s. People lie 34 cm off at most)
            xlioncore::physics::DeactivateRagdoll(getGameMgr(), R.m_pRuntime); R.m_pRuntime = nullptr; R.m_bReaction = false; R.m_bGettingUp = true; Y.m_Down.clear(); Y.m_Past.clear(); m_Falls.erase(Ent.m_Value);
            A.m_bDown = false; A.m_DownAt = A.m_RootOff = A.m_RootCatchV = A.m_LeadVel = xmath::fvec3(0, 0, 0); A.m_ClipName = Name; A.m_RequestHash = 0; A.m_RequestStart = Start; A.m_bOneShot = true; A.m_bPlaying = true;
            if (!R.m_GetUps.empty()) { auto& Rs = m_Recover[Ent.m_Value]; if (!Rs.m_bRestore) { Rs.m_SpeedWas = A.m_Speed; Rs.m_bMirrorWas = A.m_bMirror; Rs.m_bRestore = true; } A.m_bMirror = bMirror; A.m_ReturnEase = 0.8f; }      // (given back once he is up)
        }
        // Which way a body faces that is turned by Q, when it only turns over about its left axis to be upright
        static xmath::fquat FacesTurned(const xmath::fquat& Q, const xanimation::skeleton_data& S) noexcept
        {
            const auto Left = Q * xmath::fvec3(0, 1, 0).Cross(S.m_TailHold.m_Forward); auto Fw = Left.Cross(xmath::fvec3(0, 1, 0)); Fw.m_Y = 0; if (Fw.LengthSq() < 0.05f) { Fw = Q * S.m_TailHold.m_Forward; Fw.m_Y = 0; }
            const float Yaw = Fw.LengthSq() > 1e-4f ? std::atan2(Fw.m_X, Fw.m_Z) - std::atan2(S.m_TailHold.m_Forward.m_X, S.m_TailHold.m_Forward.m_Z) : 0.0f; return xmath::fquat(0, std::sin(0.5f * Yaw), 0, std::cos(0.5f * Yaw));
        }
        // It lets go of the branch: its Animation's again from where its body is. Its middle falls with the speed it has, and it turns over about that (righting): upright as its feet touch. It faces so that it only has to turn over
        template<typename T_YIELD> void Upright( const xecs::component::entity& Ent, ragdoll& R, const skinned_mesh& Skin, animation& A, const xlioncore::transform& T, const xecs::component::parent* pParent, T_YIELD& Y, const xanimation::skeleton_data& S, const std::vector<xanimation::rigid>& Now, int Hb, const animation_system::hang_now& Hg ) noexcept
        {
            using namespace xlioncore::resources; const auto n = S.m_Parent.size(); xanimation::details::rigid_worlds Wr; xanimation::details::Worlds(S.view(), S.m_Rest, Wr); float Es = 1; auto E = WorldFrame(T, pParent, Es);
            const auto Face = FacesTurned(Now[std::size_t(Hb)].m_Q * Wr.m_R[std::size_t(Hb)].ConjugateCopy(), S); A.m_UpTurn = (T.m_Rotation * E.m_Q.ConjugateCopy() * Face).NormalizeSafeCopy(); A.m_bUpTurn = true; E.m_Q = Face;
            auto* pPkg = A.m_Package.empty() ? nullptr : static_cast<xanim_package::anim_package*>(GetResource(anim_package_type_guid_v.m_Value, A.m_Package.m_Instance.m_Value)); xanimation::pose P0 = S.m_Rest, Scratch; if (pPkg && A.m_Clip >= 0 && A.m_Clip < int(pPkg->getClips().size()) && !xanimation::SampleClip(S, *pPkg, A.m_Clip, A.m_Time, A.m_bMirror, P0, Scratch)) P0 = S.m_Rest;
            // (its frame as it is turned over, now and a step ago: seen from there it only has its limbs to bring back)
            const auto H = std::size_t(Hb); const auto C = Hg.m_C * Es; const auto Frame = [&](const std::vector<xanimation::rigid>& W) { xanimation::rigid F; F.m_Q = (W[H].m_Q * Wr.m_R[H].ConjugateCopy()).NormalizeCopy(); F.m_P = W[H].m_P - F.m_Q * Wr.m_P[H] * Es; return F; };
            std::vector<xanimation::rigid> Wa(n), W1(n), W0(n); std::vector<float> Sc(n); xlioncore::physics::PoseRagdoll(*R.m_pRuntime, S.view(), 1.0f, Now, W1); xlioncore::physics::PoseRagdoll(*R.m_pRuntime, S.view(), 0.0f, Now, W0); const auto F1 = Frame(W1), F0 = Frame(W0); const auto* pGame = xlioncore::game::From(getGameMgr()); const float Step = std::max(1e-4f, pGame ? pGame->m_Time.m_FixedDeltaTime : 1.0f / 60);
            const auto Over = (Face.ConjugateCopy() * F1.m_Q).NormalizeCopy(); xanimation::rigid Et; Et.m_Q = F1.m_Q; Et.m_P = E.m_P + Face * C - F1.m_Q * C; xanimation::rigid Ew; Ew.m_Q = F0.m_Q; Ew.m_P = Et.m_P + F0.m_P - F1.m_P;
            const float Time = std::clamp(xanimation::FallTime(E.m_P.m_Y - Hg.m_From.m_Y, Hg.m_V.m_Y, Hg.m_Plan.m_Gravity), 0.25f * std::sqrt(Es), 0.6f * std::sqrt(Es));
            xanimation::RigidBoneWorlds(S.view(), P0, Et, Es, Wa, Sc); m_P1 = P0; HandOverToAnimation(Ent, R, Skin, T, pParent, Wa, &Et, 0.3f * std::sqrt(Es), &Ew);
            if (auto* pAS = findSystem<animation_system>()) pAS->m_Poser.RightItself(Ent.m_Value, Over, Face.ConjugateCopy() * xanimation::details::RotVec(F1.m_Q * F0.m_Q.ConjugateCopy()) * (1 / Step), Hg.m_C, Time);
            std::printf("[AnimHang] entity 0x%llX: lets go after %.1f s, its feet will be down in %.2f s, %.2f m lower, and it has %.0f degrees to turn; its middle %.1f cm from where it was taken to be\n", (unsigned long long)Ent.m_Value, m_Falls[Ent.m_Value].m_T, Time, E.m_P.m_Y - Hg.m_From.m_Y, 57.29578f * 2 * std::acos(std::min(1.0f, std::fabs(Over.m_W))), 100 * (F1.m_P + F1.m_Q * C - E.m_P - Face * C).Length()); std::fflush(stdout);
            xlioncore::physics::DeactivateRagdoll(getGameMgr(), R.m_pRuntime); R.m_pRuntime = nullptr; R.m_bReaction = false; Y.m_Down.clear(); Y.m_Past.clear(); m_Falls.erase(Ent.m_Value); A.m_bDown = false; A.m_DownAt = A.m_RootOff = A.m_RootCatchV = A.m_LeadVel = xmath::fvec3(0, 0, 0);
        }
        static float WorldFrameY( const xlioncore::transform& T, const xecs::component::parent* pParent ) noexcept { float S = 1; return WorldFrame(T, pParent, S).m_P.m_Y; }
        // Nobody falls on their face with the arms at their sides: while a shoulder comes down, its hand goes to where that shoulder will meet the ground, firm
        // enough to take some of the fall; down, the arm lets go. Hold is the pose the joints follow, changed for the two arms
        // ponytail: the ground is the plane he stood on; a ray down for ledges and slopes
        template<typename T_GRAPH> void ReachForGround( const skinned_mesh& Skin, const xanimation::skeleton_data& S, const T_GRAPH& G, const std::vector<xanimation::rigid>& Now, float GroundY, float Dt, falling& D, std::vector<xanimation::rigid>& Want, std::vector<float>& Tone ) noexcept
        {
            using namespace xlioncore::resources;
            auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
            auto* pSkel = pGeom ? static_cast<const xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
            const int nB = int(S.m_Parent.size()), Hb = S.m_Warp.m_Hips; if (pSkel == nullptr || Hb < 0 || Dt <= 0 || int(Now.size()) != nB) return;
            auto& Rig = m_ReflexRigs[pSkel];
            if (!Rig.m_bInit) { Rig.m_bInit = true; if (const auto Ro = pSkel->getRoles(); int(Ro.size()) == nB) Rig.m_Rig = xanimation::FindReflexRig(S.view(), Ro); }
            xanimation::details::rigid_worlds Wr; xanimation::details::Worlds(S.view(), S.m_Rest, Wr);
            const auto Front = Now[std::size_t(Hb)].m_Q * (Wr.m_R[std::size_t(Hb)].ConjugateCopy() * S.m_LookAt.m_Forward);
            const auto Hold = Want;
            for (int a = 0; a < Rig.m_Rig.m_nArms && a < 2; ++a)
            {
                const auto& A = Rig.m_Rig.m_Arms[std::size_t(a)]; if (!A.valid() || S.m_Parent[std::size_t(A.m_Upper)] < 0) continue;
                const auto U = std::size_t(A.m_Upper), L = std::size_t(A.m_Lower), H = std::size_t(A.m_Hand);
                const auto Sh = Now[U].m_P, V = D.m_T > 1.5f * Dt ? (Sh - D.m_Sh[std::size_t(a)]) * (1.0f / Dt) : xmath::fvec3(0, 0, 0); D.m_Sh[std::size_t(a)] = Sh;
                const float Len = (Now[L].m_P - Sh).Length() + (Now[H].m_P - Now[L].m_P).Length();
                auto& w = D.m_Reach[std::size_t(a)];      // (a tenth of a second to notice, as much to get there)
                w = D.m_T > 0.1f && V.m_Y < -0.5f && Sh.m_Y - GroundY > 0.3f * Len ? std::min(1.0f, w + Dt / 0.12f) : std::max(0.0f, w - Dt / 0.4f);
                if (w <= 0) continue;
                const auto To = xanimation::PredictLanding(Sh, V, GroundY) - Sh; const float Dl = To.Length(); if (Dl < 1e-4f) continue;
                const auto Goal = Sh + To * (std::min(Dl, 0.95f * Len) / Dl), Hand = Now[H].m_P;
                const auto Res = xanimation::SolveTwoBone(Sh, Now[L].m_P, Hand, Now[U].m_Q, Now[L].m_Q, Hand + (Goal - Hand) * w, Front * -1.0f);      // (an elbow bends to the back)
                const auto Pa = std::size_t(S.m_Parent[U]); const auto X = Want[Pa].m_Q * Now[Pa].m_Q.ConjugateCopy();
                std::vector<std::uint8_t> In(std::size_t(nB), 0); In[U] = 1;
                for (std::size_t b = U; b < std::size_t(nB); ++b)
                {
                    const int p = S.m_Parent[b]; if (b != U && (p < 0 || !In[std::size_t(p)])) continue;
                    In[b] = 1; const auto q = std::size_t(p), Hq = q; const auto Inv = Hold[Hq].m_Q.ConjugateCopy();
                    Want[b].m_P = Want[q].m_P + Want[q].m_Q * (Inv * (Hold[b].m_P - Hold[Hq].m_P));
                    Want[b].m_Q = b == U ? (X * Res.m_A).NormalizeSafeCopy() : b == L ? (X * Res.m_B).NormalizeSafeCopy() : (Want[q].m_Q * (Inv * Hold[b].m_Q)).NormalizeSafeCopy();
                }
                for (std::size_t j = 0; j < Tone.size(); ++j) if (const int k = G.m_Joints[j].m_BodyB; k == G.m_BoneBody[U] || k == G.m_BoneBody[L] || k == G.m_BoneBody[H]) Tone[j] = std::max(Tone[j], 0.1f + 0.4f * w);
            }
        }
        // The bones above the hips stay the animation's (they are not in the body: tilted with it, a blend back would swing the character about its feet)
        template<typename T_STATE> static void KeepRoot( const T_STATE& St, std::span<const xanimation::rigid> Target, std::vector<xanimation::rigid>& W ) noexcept
        { const auto& G = *St.m_pGraph; if (!G.m_Bodies.empty()) for (int b = St.m_pSD->m_Parent[std::size_t(G.m_Bodies[0].m_Bone)]; b >= 0; b = St.m_pSD->m_Parent[std::size_t(b)]) W[std::size_t(b)] = Target[std::size_t(b)]; }

        void YieldToBlow( const xecs::component::entity& Ent, ragdoll& R, const skinned_mesh& Skin, animation& A, const xlioncore::transform& T, const xecs::component::parent* pParent, const xlioncore::game& Game ) noexcept
        {
            auto* pAS = findSystem<animation_system>(); if (pAS == nullptr) return;
            auto& Y = pAS->m_Poser.m_Yield[Ent.m_Value];
            xmath::fvec3 Point(0, 0, 0), Impulse(0, 0, 0), Pushed(0, 0, 0); std::uint64_t Id = 0;
            if (const auto It = pAS->m_BodyHits.find(Ent.m_Value); It != pAS->m_BodyHits.end()) { Point = It->second.m_Point; Impulse = It->second.m_Impulse; Id = ++m_BlowId; pAS->m_BodyHits.erase(It); }
            else if (R.m_HitEventId != 0 && R.m_HitEventId != R.m_LastHitId) { Point = R.m_HitPoint; Impulse = R.m_HitImpulse; Id = R.m_LastHitId = R.m_HitEventId; Pushed = Impulse; }
            float Fs = 1; const double Now = Game.m_Time.m_Time; auto& Was = m_Folk[Ent.m_Value]; folk Mine; Mine.m_bDown = A.m_bDown; Mine.m_bBusy = A.m_Fight != animation::fight::NONE || A.m_bPair || A.m_bTrav; Mine.m_At = WorldFrame(T, pParent, Fs).m_P; Mine.m_V = Was.m_V; Mine.m_Seen = Now;
            Mine.m_From = Was.m_From; Mine.m_FromT = Was.m_FromT;
            if (const float Dt = float(Now - Was.m_FromT); Was.m_Seen < 0 || Dt < 0 || Dt > 0.25f) { Mine.m_From = Mine.m_At; Mine.m_FromT = Now; Mine.m_V = xmath::fvec3(0, 0, 0); }
            else if (Dt >= 0.05f) { Mine.m_V = (Mine.m_At - Was.m_From) * (1 / Dt); Mine.m_V.m_Y = 0; Mine.m_From = Mine.m_At; Mine.m_FromT = Now; }      // (over three physics steps: it moves on those, and one drawn frame's worth read 25 m/s of a jog)
            if (RideBump()) if (const auto Ri = pAS->m_Rides.find(Ent.m_Value); Ri != pAS->m_Rides.end()) if (const auto Si = pAS->m_Seats.find(Ri->second.m_Seat); Si != pAS->m_Seats.end()) Mine.m_On = Si->second.m_Mount;
            if (A.m_bLeading) { Mine.m_V = A.m_LeadVel; Mine.m_V.m_Y = 0; }      // (it says so itself: over 0.05 s there are three physics steps or four, and the same jog read 3.7 or 4.8 m/s, stepped aside or fell)
            Was = Mine; if (pParent) { auto& F = m_Folk[pParent->m_Value.m_Value]; F = Mine; F.m_bCapsule = true; }
            if (Id == 0)
            {   // (a thing that hits it or its capsule: the hardest this frame. What does not move - a wall, a platform - throws nobody. Nor does a character on its feet:
                // its limbs go where its clip puts them, with no weight a contact could tell, and the kicker was thrown by his own kick. Combat says what a strike gives; a body that falls on him counts)
                const std::uint64_t Me = Ent.m_Value, Up = pParent ? pParent->m_Value.m_Value : 0; float Most = 0.1f; bool bNudge = false;
                const auto* pRag = R.m_Ragdoll.empty() ? nullptr : static_cast<const xragdoll::ragdoll*>(xlioncore::resources::GetResource(ragdoll_type_guid_v.m_Value, R.m_Ragdoll.m_Instance.m_Value));
                const float Own = std::max(1.0f, pRag ? pRag->m_TotalMass : 60.0f);
                for (const auto& I : m_Impacts)
                {
                    const int Side = (I.m_A == Me || (Up && I.m_A == Up)) ? 0 : (I.m_B == Me || (Up && I.m_B == Up)) ? 1 : -1; if (Side < 0) continue;
                    const float Mt = Side == 0 ? I.m_MassB : I.m_MassA; if (Mt <= 0) continue;
                    if (const auto It = m_Folk.find(Side == 0 ? I.m_B : I.m_A); It != m_Folk.end() && !It->second.m_bDown) continue;
                    if (const auto It = pAS->m_Handled.find(Me); It != pAS->m_Handled.end() && It->second.first == (Side == 0 ? I.m_B : I.m_A) && Now < It->second.second) continue;      // (its own door, its own bucket)
                    if (pAS->Shut(Side == 0 ? I.m_B : I.m_A, 4)) continue;      // (a door that is shut stands as a wall does: who brushed it with an elbow was thrown)
                    const float Dv = I.m_Speed * Mt / (Own + Mt); if (Dv <= Most) continue;
                    Most = Dv; Point = I.m_Point; Impulse = I.m_Normal * ((Side == 0 ? -1.0f : 1.0f) * Dv * Own); Pushed = Impulse;
                    std::printf("[Yield] entity 0x%llX: thrown by a hit of 0x%llX on 0x%llX at %.2f m/s (masses %.1f / %.1f kg): %.2f m/s, hips up %.2f\n", (unsigned long long)Me, (unsigned long long)I.m_A, (unsigned long long)I.m_B, I.m_Speed, I.m_MassA, I.m_MassB, Dv, A.m_HipsUp); std::fflush(stdout);
                }
                // BUMPED: two on their feet, one going into the other (their places say so: two capsules that touch raise no hit). Who was not going anywhere gives way, at
                // half the speed they meet at (equal weights) and to the side he already stands on of the other's way: straight back, a runner pushed a man 20 m along
                // in front of him. Too hard to step out of, he falls
                if (Up && !Mine.m_bDown && !Mine.m_bBusy && !Mine.m_On && Now - A.m_BumpAt > 0.5)
                    for (const auto& [Who, O] : m_Folk)
                    {
                        if (Who == Up || O.m_On == Ent.m_Value || !O.m_bCapsule || O.m_bDown || O.m_bBusy || Now - O.m_Seen > 0.25) continue;
                        auto Off = Mine.m_At - O.m_At; const float Dy = std::fabs(Off.m_Y); Off.m_Y = 0; const float L = Off.Length(), Go = O.m_V.Length(); if (L > 0.7f * Fs || L < 1e-3f || Dy > 1.0f * Fs || Go < 0.3f * Fs) continue;
                        const float Meet = (O.m_V - Mine.m_V).Dot(Off) / L, Dv = 0.5f * Meet * Go / (Go + Mine.m_V.Length()); if (O.m_V.Dot(Off) <= 0 || Dv < 0.2f * Fs || Dv <= Most) continue;
                        const auto Way = O.m_V * (1 / Go); const float Sd = Off.m_X * Way.m_Z - Off.m_Z * Way.m_X < 0 ? -1.0f : 1.0f;
                        Most = Dv; Point = Mine.m_At - Off * (0.28f * Fs / L); Point.m_Y += 1.3f * Fs; Pushed = (Way * 0.64f + xmath::fvec3(Way.m_Z, 0, -Way.m_X) * (0.77f * Sd)) * (Dv * Own); Impulse = Pushed * 0.3f;      // (the shoulder that is met gives, the rest is his balance)
                        bNudge = Meet < 1.6f * Fs;      // (at walking pace nobody's shoulder gives: a push he keeps his balance against. Yielding, a man walked into slowly went soft and firm again every half second)
                        A.m_BumpAt = Now; std::printf("[Bump] entity 0x%llX: met at %.1f m/s, gives way at %.1f to the %s of the other's way%s\n", (unsigned long long)Ent.m_Value, Meet, Dv, Sd > 0 ? "right" : "left", bNudge ? " (his balance only)" : ""); std::fflush(stdout);
                    }
                if (Most > 0.1f && !bNudge) Id = ++m_BlowId;
            }
            // BALANCE: the struck part gives (below), the whole body gets the push: impulse over mass. (Not a fighter's blow: its reaction clip carries it already)
            if (Pushed.LengthSq() > 0)
            {
                const auto* pRag = R.m_Ragdoll.empty() ? nullptr : static_cast<const xragdoll::ragdoll*>(xlioncore::resources::GetResource(ragdoll_type_guid_v.m_Value, R.m_Ragdoll.m_Instance.m_Value));
                A.m_Shove = A.m_Shove + Pushed * (1.0f / std::max(1.0f, (pRag ? pRag->m_TotalMass : 60.0f) + CarriedKg(Ent)));
            }
            if (Y.m_Past.empty()) return;
            A.m_bCanFall = !R.m_Ragdoll.empty(); if (R.m_bGettingUp && !A.m_bOneShot) R.m_bGettingUp = false;
            if (A.m_bDown) { Fall(Ent, R, Skin, A, T, pParent, Game, Y, Id, Point, Impulse); return; }
            if (R.m_pRuntime == nullptr && (Id == 0 || A.m_HipsUp < 0.8f)) { KeepHitShapes(Ent, R, Skin, &A, T, pParent, Game); return; }
            if (R.m_pHitShapes) { xlioncore::physics::DeactivateRagdoll(getGameMgr(), R.m_pHitShapes); R.m_pHitShapes = nullptr; }      // (the live body takes its place until it is firm again)
            const float Fixed = Game.m_Time.m_FixedDeltaTime; std::vector<xanimation::rigid> W0, W1 = Y.m_Past.back().second; Y.At(Fixed, W0);
            if (R.m_pRuntime == nullptr && !Activate(Ent, R, Skin, &A, T, pParent, Game, &W0, &W1)) return;
            const auto& St = m_State[Ent.m_Value]; const auto& G = *St.m_pGraph; auto& F = m_Firm[Ent.m_Value]; R.m_bReaction = true;
            auto& H = m_HipsGive[Ent.m_Value]; const auto Hb = std::size_t(std::max(0, St.m_pSD->m_Warp.m_Hips));
            F.Step(Game.m_Time.m_DeltaTime); H.m_G.Step(Game.m_Time.m_DeltaTime);
            if (Id != 0)
            {
                std::vector<unsigned char> Held(G.m_Bodies.size(), 0), Trunk(St.m_pSD->m_Parent.size(), 0);      // (the legs carry it: the animation has committed them. Not the back an animal's front legs hang from)
                for (int b = St.m_pSD->m_LookAt.m_Head; b >= 0; b = St.m_pSD->m_Parent[std::size_t(b)]) Trunk[std::size_t(b)] = 1;
                for (const auto& L : St.m_pSD->m_Warp.m_Legs) for (int b = L.m_Foot; b >= 0 && b < int(G.m_BoneBody.size()) && !Trunk[std::size_t(b)]; b = St.m_pSD->m_Parent[std::size_t(b)]) if (const int k = G.m_BoneBody[std::size_t(b)]; k > 0) Held[std::size_t(k)] = 1; else break;
                const int Body = xlioncore::physics::HitRagdoll(getGameMgr(), *R.m_pRuntime, Id, Point, Impulse); const float Speed = Impulse.Length() / std::max(1.0f, St.m_Mass);
                F.Blow(G, Body, Speed, Held);
                xanimation::details::rigid_worlds Wr; xanimation::details::Worlds(St.m_pSD->view(), St.m_pSD->m_Rest, Wr); float Es = 1; (void)WorldFrame(T, pParent, Es); H.m_G.Blow(Point, Impulse, W1[Hb].m_P, Wr.m_P[Hb].m_Y * Es, St.m_Mass);
                std::printf("[Yield] entity 0x%llX: %.0f N s at %.2f m up, on body %d (bone %d): softness %.2f, firm again in %.2f s\n", (unsigned long long)Ent.m_Value, Impulse.Length(), Point.m_Y - St.m_E.m_P.m_Y, Body, Body < 0 ? -1 : G.m_Bodies[std::size_t(Body)].m_Bone
                    , Body < 0 ? 0.0f : F.Soft(std::size_t(Body)), Body < 0 ? 0.0f : F.m_Parts[std::size_t(Body)].m_Back + F.m_P.m_Hold); std::fflush(stdout);
            }
            if (F.Firm() && H.m_G.Still())
            {
                xlioncore::physics::DeactivateRagdoll(getGameMgr(), R.m_pRuntime); R.m_pRuntime = nullptr; R.m_bReaction = false; Y.m_Give.clear(); Y.m_Hold.clear(); m_Firm.erase(Ent.m_Value);
                std::printf("[Yield] entity 0x%llX: firm again, %.2f s; its hips went %.1f cm\n", (unsigned long long)Ent.m_Value, Game.m_Time.m_Time, 100 * H.m_Most); std::fflush(stdout); m_HipsGive.erase(Ent.m_Value); return;
            }
            // (what it is driven to hangs from the hips where they are now, and where they were a physics step ago)
            Y.m_Hips = H.m_G.Shown(); H.m_Most = std::max(H.m_Most, Y.m_Hips.m_P.Length()); auto Hp = H.m_G; Hp.Step(-Fixed);
            const auto Hang = [&](std::vector<xanimation::rigid>& W, const xanimation::moved& D) { const auto O = W[Hb].m_P; for (auto& B : W) B = { O + D.m_P + D.m_Q * (B.m_P - O), (D.m_Q * B.m_Q).NormalizeSafeCopy() }; };
            Hang(W1, Y.m_Hips); Hang(W0, Hp.Shown());
            Y.m_Hold.clear(); for (const auto& L : St.m_pSD->m_Warp.m_Legs) { float Loose = 0; for (const int b : { L.m_Thigh, L.m_Calf, L.m_Foot }) if (b < int(G.m_BoneBody.size())) if (const int k = G.m_BoneBody[std::size_t(b)]; k > 0) Loose = std::max(Loose, F.Share(std::size_t(k))); Y.m_Hold.push_back(1 - Loose); }
            std::vector<float> Tone(G.m_Joints.size()); for (std::size_t j = 0; j < Tone.size(); ++j) Tone[j] = F.Tone(std::size_t(G.m_Joints[j].m_BodyB));
            xlioncore::physics::ragdoll_tracking P; P.m_Gain = R.m_Tracking; P.m_FeedForward = R.m_FeedForward; P.m_bSupported = true; P.m_JointTone = Tone;
            (void)xlioncore::physics::TrackRagdoll(*R.m_pRuntime, W0, W1, Fixed, P);
            std::vector<xmath::fquat> Give(G.m_Bodies.size()); const xmath::fquat None(0, 0, 0, 1);
            Y.m_Give.assign(St.m_pSD->m_Parent.size(), None);
            if (xlioncore::physics::RagdollGive(*R.m_pRuntime, Game.m_Time.m_FixedInterpolate, Give))
                for (std::size_t i = 0; i < Give.size(); ++i) Y.m_Give[std::size_t(G.m_Bodies[i].m_Bone)] = xmath::fquat::SlerpAccurate(None, Give[i], F.Share(i)).NormalizeSafeCopy();
        }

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
            if (R.m_bYield && !R.m_bActive && pAnim && R.m_Tracking > 0) { YieldToBlow(Ent, R, Skin, *pAnim, T, pParent, *pGame); return; }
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
                if (R.m_bRecover && R.m_ReactSpeed > 0 && pAnim) KeepHitShapes(Ent, R, Skin, pAnim, T, pParent, *pGame);
                else if (R.m_pHitShapes) { xlioncore::physics::DeactivateRagdoll(GameMgr, R.m_pHitShapes); R.m_pHitShapes = nullptr; }
                return;
            }
            if (R.m_pHitShapes) { xlioncore::physics::DeactivateRagdoll(GameMgr, R.m_pHitShapes); R.m_pHitShapes = nullptr; }     // (the real ragdoll takes over)
            if (R.m_pRuntime == nullptr && !Activate(Ent, R, Skin, pAnim, T, pParent, *pGame)) { R.m_bActive = false; return; }

            auto& St = m_State[Ent.m_Value];
            St.m_Age += pGame->m_Time.m_DeltaTime;
            {   // R237 live rhythm channels: the Rhythms bones (by name, in its skeleton) to LIONCore; their state back for the Rhythm sensor
                std::vector<std::string> Names;
                for (std::size_t a = 0; a <= R.m_Rhythms.size();) { auto b = R.m_Rhythms.find(',', a); if (b == std::string::npos) b = R.m_Rhythms.size(); auto N = R.m_Rhythms.substr(a, b - a); while (!N.empty() && N.front() == ' ') N.erase(0, 1); while (!N.empty() && N.back() == ' ') N.pop_back(); if (!N.empty()) Names.push_back(N); a = b + 1; }
                if (Names != R.m_RhythmNames || std::ranges::any_of(R.m_RhythmBones, [](int b) { return b < 0; }))     // (unresolved: retried, the skeleton may load late)
                {
                    using namespace xlioncore::resources;
                    auto* pGeom = Skin.m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(GetResource(geom_skin_type_guid_v.m_Value, Skin.m_Geom.m_Instance.m_Value));
                    auto* pSkel = pGeom ? static_cast<const xskeleton::skeleton*>(GetResource(skeleton_type_guid_v.m_Value, pGeom->getSkeletonRef().m_Instance.m_Value)) : nullptr;
                    std::vector<int> Bones; for (auto& N : Names) Bones.push_back(pSkel ? pSkel->findBoneIndex(xstrtool::CRC32(N)) : -2);     // (-2: no skeleton yet)
                    if (Names != R.m_RhythmNames || Bones != R.m_RhythmBones) xlioncore::physics::RagdollRhythm(*R.m_pRuntime, Bones);
                    R.m_RhythmNames = Names; R.m_RhythmBones = std::move(Bones);
                }
                R.m_RhythmNow.resize(R.m_RhythmNames.size()); xlioncore::physics::RagdollRhythmState(*R.m_pRuntime, R.m_RhythmNow);
            }
            if (pParent) St.m_E = WorldFrame(T, pParent, St.m_Scale);       // (a child: the animation is played where its parent carries it now)
            else if (pAnim && pAnim->m_bCollide && R.m_bSupported) St.m_E = xanimation::rigid{ T.m_Position, T.m_Rotation };     // (the hips held to the animation: it walks on by its root motion - Collide moves the entity - and the bodies follow it there. Without this, the frame of the switch: an active ragdoll no controller carries walked on the spot, the Walking Gym's walkers, 2026-12-30; from xLIONRender 580da91, "locomotion gate 3", which never reached main. Needs MoveCapsule to pass over ragdoll parts)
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
                if (const float Took = St.m_HipsClock.Take((Hips - St.m_PrevHips).LengthSq() > 1e-12f, Dt, pGame->m_Time.m_FixedSteps, pGame->m_Time.m_FixedDeltaTime); Took > 0) { St.m_HipsV = St.m_bPrevHips ? (Hips - St.m_PrevHips) * (1.0f / Took) : xmath::fvec3(0, 0, 0); St.m_PrevHips = Hips; St.m_bPrevHips = true; }      // (its bodies move in steps)
                const auto Vel = St.m_HipsV;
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
                const bool bGot = AnimatedWorlds(Skin, pAnim, St.m_E, St.m_Scale, pGame->m_Time.m_FixedDeltaTime, W0, W1);
                m_pReflex = nullptr;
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
                    xlioncore::physics::ragdoll_tracking P; P.m_Gain = R.m_Tracking; P.m_bSupported = R.m_bSupported; P.m_FeedForward = R.m_FeedForward; P.m_GravityFF = R.m_bSupported ? 0.0f : R.m_Balance; P.m_RootAssist = R.m_RootAssist;
                    if (R.m_bSupported) St.m_Supported += pGame->m_Time.m_DeltaTime;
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
                    float EW = 0;
                    const float E = xlioncore::physics::TrackRagdoll(*R.m_pRuntime, W0, W1, pGame->m_Time.m_FixedDeltaTime, P, &EW);      // (a balancing body's controller runs each physics step in LIONCore: E66)
                    if (E >= 0) { St.m_TrackSum += double(E) * E; St.m_TrackSumW += double(EW) * EW; ++St.m_nTrack; St.m_TrackMax = std::max(St.m_TrackMax, E); }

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
            if (pParent == nullptr && St.m_Lead.empty() && !(pAnim && pAnim->m_bCollide && R.m_bSupported)) { T.m_Position.m_X = Hips.m_P.m_X + St.m_Offset.m_X; T.m_Position.m_Z = Hips.m_P.m_Z + St.m_Offset.m_Z; }     // (held hips with Collide: the entity leads, above)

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
        void HandOverToAnimation( const xecs::component::entity& Ent, const ragdoll& R, const skinned_mesh& Skin, const xlioncore::transform& T, const xecs::component::parent* pParent, std::span<const xanimation::rigid> Animated, const xanimation::rigid* pE = nullptr, float Blend = 0.3f, const xanimation::rigid* pEwas = nullptr ) noexcept      // (pE: its frame from now on, when it is turned to lie as the body; pEwas: that frame a fixed step ago, when it moves with the body)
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
            float Es = 1; const auto E = pE ? *pE : WorldFrame(T, pParent, Es); if (pE) (void)WorldFrame(T, pParent, Es); const auto& Sn = m_State[Ent.m_Value];
            std::vector<xanimation::rigid> W(n); std::vector<float> Sc(n, Es);
            xanimation::pose Cur = m_P1, Prev = m_P1;       // (the scales: the animation's)
            if (Cur.count() != int(n)) return; xanimation::BoneScales(S.view(), Cur, Es, Sc);
            xlioncore::physics::PoseRagdoll(*R.m_pRuntime, S.view(), 1.0f, Animated, W); if (pE) KeepRoot(Sn, Animated, W); xanimation::LocalFromRigidWorlds(S.view(), W, Sc, E, Es, Cur);
            const std::vector<xanimation::rigid> W1 = W;
            xlioncore::physics::PoseRagdoll(*R.m_pRuntime, S.view(), 0.0f, Animated, W); if (pE) KeepRoot(Sn, Animated, W); if (pEwas) { const auto Back = *pEwas * E.Inverse(); std::vector<xanimation::rigid> Aw(Animated.begin(), Animated.end()); for (auto& r : Aw) r = Back * r; KeepRoot(Sn, Aw, W); } xanimation::LocalFromRigidWorlds(S.view(), W, Sc, pEwas ? *pEwas : E, Es, Prev);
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
            pAnimSys->m_Poser.HandOver(Ent.m_Value, pSkel, Cur, Prev, pGame->m_Time.m_FixedDeltaTime, Blend);
        }

        // The animated world rigid bone frames of a character played at E (its frame) and Scale: now (W1) and Dtb back (W0); the rest pose
        // when it has no clip. False: its skin or skeleton is not loaded.
        bool AnimatedWorlds( const skinned_mesh& Skin, const animation* pAnim, const xanimation::rigid& E, float Scale, float Dtb
                           , std::vector<xanimation::rigid>& W0, std::vector<xanimation::rigid>& W1 ) noexcept
        {
            using namespace xlioncore::resources;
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
            if (m_pReflex && m_pReflex->m_Weight > 0)     // D2: a reflex pose on the animation the ragdoll tracks (protect, flinch)
            {
                auto& Rig = m_ReflexRigs[pSkel];
                if (!Rig.m_bInit) { Rig.m_bInit = true; if (const auto Ro = pSkel->getRoles(); int(Ro.size()) == nB) Rig.m_Rig = xanimation::FindReflexRig(S.view(), Ro); }
                const auto ThreatModel = E.Inverse().m_Q * (m_pReflex->m_Threat - E.m_P) * (1.0f / std::max(Scale, 1e-6f));
                xanimation::look_at_state L0, L1;
                xanimation::ApplyReflexPose(S.view(), Rig.m_Rig, S.m_LookAt, m_P0, ThreatModel, m_pReflex->m_WeightPrev, m_pReflex->m_Params, L0);
                xanimation::ApplyReflexPose(S.view(), Rig.m_Rig, S.m_LookAt, m_P1, ThreatModel, m_pReflex->m_Weight, m_pReflex->m_Params, L1);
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
            SwitchClip(A, animation::switch_reason::GET_UP, Idle, 0); A.m_ClipName.clear(); A.m_bOneShot = false; A.m_ReturnClip = -1; A.m_MatchSinceJump = 0; A.m_MatchSince = 1e9f;
            A.m_bStartStand = true; A.m_StartVel = xmath::fvec3(0, 0, 0);
            std::printf("[ClipTrack] entity 0x%llX starts standing: clip %d (root %.2f m/s), the request builds up from rest\n", (unsigned long long)Ent.m_Value, Idle, Best); std::fflush(stdout);
        }

        // How much he carries, kg
        float CarriedKg( const xecs::component::entity& Ent ) noexcept
        {
            xecs::query::instance Q; Q.m_Must.AddFromComponents<socket, xecs::component::parent>(); float Kg = 0;
            Foreach(Search(Q), [&](const socket& S, const xecs::component::parent& Par) noexcept { if (Par.m_Value.m_Value == Ent.m_Value && S.m_iBone >= 0) Kg += std::max(0.0f, S.m_Weight); });
            if (const auto* pAS = findSystem<animation_system>()) for (const auto* pC : { &pAS->m_Carry, &pAS->m_TailCarry }) if (const auto It = pC->find(Ent.m_Value); It != pC->end()) Kg += It->second.m_Kg;
            return Kg;
        }

        // What he carries (his children with a Socket that weighs something) as part of his body: his graph with a box as big as the thing's mesh at the bone it rides, and its weight there
        bool Carried( const xecs::component::entity& Ent, const xanimation::skeleton_view& View, const graph_entry& GE, float Scale, xanimation::body_graph& Out, std::vector<std::uint64_t>& Things, std::string& Note ) noexcept
        {
            xecs::query::instance Q; Q.m_Must.AddFromComponents<xlioncore::transform, socket, xecs::component::parent>(); bool bAny = false;
            Foreach(Search(Q), [&](const xecs::component::entity& E, const xlioncore::transform& T, const socket& S, const xecs::component::parent& Par, const mesh* pMesh) noexcept
            {
                if (Par.m_Value.m_Value != Ent.m_Value) return; Things.push_back(E.m_Value);
                if (S.m_Weight <= 0 || S.m_iBone < 0 || S.m_iBone >= int(GE.m_G.m_Graph.m_BoneBody.size()) || S.m_iBone >= int(View.m_Parent.size())) return;
                const int iBody = GE.m_G.m_Graph.m_BoneBody[std::size_t(S.m_iBone)]; if (iBody < 0) return;
                xmath::fvec3 C(0, 0, 0), H(0.05f, 0.05f, 0.05f);        // (nothing to see: a small box)
                if (auto* pG = pMesh && !pMesh->m_Geom.empty() ? static_cast<xgeom_static::xgpu::geom*>(xlioncore::resources::GetResource(geom_static_type_guid_v.m_Value, pMesh->m_Geom.m_Instance.m_Value)) : nullptr)
                { C = (pG->m_BBox.m_Min + pG->m_BBox.m_Max) * 0.5f * T.m_Scale; H = ((pG->m_BBox.m_Max - pG->m_BBox.m_Min) * 0.5f * T.m_Scale).AbsCopy(); }
                if (!bAny) { Out = GE.m_G.m_Graph; bAny = true; }
                const auto Turn = SocketTurn(S); const auto& B = Out.m_Bodies[std::size_t(iBody)]; const auto On = GE.m_Rest[std::size_t(S.m_iBone)] * xanimation::rigid{ S.m_Offset + Turn * C, Turn };
                if (xanimation::AddCarried(Out, iBody, (GE.m_Rest[std::size_t(B.m_Bone)] * B.m_BoneToBody).Inverse() * On, H * Scale, S.m_Weight)) Note += std::format("carries {:.1f} kg on bone {} ({:.2f} x {:.2f} x {:.2f}); ", S.m_Weight, S.m_iBone, 2 * H.m_X, 2 * H.m_Y, 2 * H.m_Z);
            });
            return bAny;
        }

        bool Activate( const xecs::component::entity& Ent, ragdoll& R, const skinned_mesh& Skin, const animation* pAnim, const xlioncore::transform& T, const xecs::component::parent* pParent, const xlioncore::game& Game
                     , const std::vector<xanimation::rigid>* pFrom = nullptr, const std::vector<xanimation::rigid>* pTo = nullptr ) noexcept      // (pFrom, pTo: the poses a fixed step back and now, instead of sampling the clip)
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
                std::printf("[Ragdoll] %u bodies, %u joints, %.1f kg; joint anchors at the skeleton's rest %.2f mm apart (0: the rest it was compiled with)\n"
                    , pRag->m_nBodies, pRag->m_nJoints, pRag->m_TotalMass, 1000 * GE.m_G.m_RestAnchorGap);
            }
            if (!GE.m_G.m_Graph.m_bOk) return Fail("its joints name bodies it does not have");

            // the animated pose now and one fixed step back (the motion it carries into the bodies)
            const float Dt = Game.m_Time.m_FixedDeltaTime;
            std::vector<xanimation::rigid> W0, W1;
            float Scale = 1; const auto EW = WorldFrame(T, pParent, Scale);       // (a child (a player's Lilly on its capsule): its world pose)
            if (pFrom && pTo && pTo->size() == std::size_t(nB)) { W0 = *pFrom; W1 = *pTo; }
            else if (!AnimatedWorlds(Skin, pAnim, EW, Scale, Dt, W0, W1)) return Fail("its skeleton is not loaded");

            xlioncore::physics::ragdoll_params Params;
            Params.m_Size = 2 * (pRag->m_Capsule.m_HalfSegment + pRag->m_Capsule.m_Radius) * Scale;
            if (Params.m_Size <= 0.01f) Params.m_Size = 1.7f;
            if (const char* p = xlionrender::Env("XLION_RAGDOLL_SUBSTEPS"); p && *p) Params.m_SubSteps = std::max(1, std::atoi(p));      // (a narrowing switch)
            Params.m_bFollowAnimation = pFrom != nullptr;     // (Yield; the others keep the rest's joints they were tuned with)
            if (pFrom) Params.m_SubSteps = 8;
            std::string Note; std::vector<std::uint64_t> Things; xanimation::body_graph With; const bool bCarries = Carried(Ent, View, GE, Scale, With, Things, Note);
            std::string Said; R.m_pRuntime = xlioncore::physics::ActivateRagdoll(getGameMgr(), bCarries ? With : GE.m_G.m_Graph, GE.m_Rest, W0, W1, Dt, GE.m_G.m_Filter, Params, &Said); Note = Said + Note;
            if (R.m_pRuntime == nullptr) return Fail("the game has no physics world");
            for (const auto E : Things) xlioncore::physics::RagdollIgnoreEntity(getGameMgr(), *R.m_pRuntime, E);      // (a body of its own the thing may have)
            if (pParent) xlioncore::physics::RagdollIgnoreEntity(getGameMgr(), *R.m_pRuntime, pParent->m_Value.m_Value);     // (its carrier's body: the same character)
            // (its live parts say whose they are: unnamed, a yielding man's arm read as a 14 kg thing thrown at the player, and a roll into him put the player down)
            xlioncore::physics::NameRagdollBodies(*R.m_pRuntime, Ent.m_Value);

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
        std::array<int, 2>                              m_PrimitivesInScene{ -1, -1 };     // (per view, the frame whose RenderScene drew the Primitives: Collect leaves them out)
        int                                             m_nScenesMade = 0;      // (how many times m_pScene was made: > 1 after a ReleaseScene)
        std::unique_ptr<scene_renderer>                 m_pGameScene;   // the same for view::GAME (the editor's Game window): its own camera, targets and history
        view                                            m_LastView = view::SCENE;     // (of the last RenderScene: GITraceMs)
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
            if (View == view::SCENE) Query.m_NoneOf.AddFromComponents<xecs::editor::no_render_tag>();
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
            const bool bRoles = pRoles && pRoles->m_nContext > 0;      // a context to fade: its Primitives are drawn here, by the roles (RenderScene leaves them out)
            if (!bRoles && m_PrimitivesInScene[View == view::GAME] >= 0 && m_Frame - m_PrimitivesInScene[View == view::GAME] <= 3) return;     // (the scene of this view draws them: RenderScene, a Collect or two ago - views collect in turn)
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

        // Gives the scene renderer's GPU memory back (the device defers each free past the frames still using it); the next RenderScene makes it
        // again. The Primitives go back to Collect meanwhile.
        void ReleaseScene(view View) noexcept
        {
            (View == view::GAME ? m_pGameScene : m_pScene).reset();
            m_PrimitivesInScene[View == view::GAME] = -1;
        }

        // The world's Meshes, lights and Environment as this frame's scene, rendered into the world's view (xlionrender_scene_renderer.h); the host
        // blits it (BlitScene). Called while the frame is built, before the UI is rendered: it records render passes.
        void RenderScene(xgpu::window& Window, xgpu::tools::view& Camera, int W, int H, view View, scene_renderer::overlay_fn pOverlay, void* pUser, const roles* pRoles) noexcept
        {
            auto* pDevice = GetDeviceInternal();
            if (!pDevice) return;
            xlioncore::resources::Initialize(*pDevice, getGameMgr().m_SceneMgr.m_ProjectPath.c_str());
            XPROFILE_MEM_OWNER("LIONRender: a world's scene renderer");        // (the profiler's memory map: its views, GI, meshes, shadows...)
            // (a renderer made again after ReleaseScene - a hidden Level shown again: how long its first frame takes, the hitch the user sees)
            struct made_report { std::chrono::steady_clock::time_point m_T0; int m_nMade; bool m_bOn = false;
                ~made_report() { if (m_bOn) std::printf("SCENE RENDERER %s: its first frame took %.1f ms\n", m_nMade > 1 ? "made again" : "made",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m_T0).count()), std::fflush(stdout); } } Made{ std::chrono::steady_clock::now(), m_nScenesMade + 1 };
            auto& pScene = View == view::GAME ? m_pGameScene : m_pScene;
            if (!pScene) { pScene = std::make_unique<scene_renderer>(); ++m_nScenesMade; Made.m_bOn = true; }
            if (auto* pAnimSys = findSystem<animation_system>(); pAnimSys && H > 0) pAnimSys->m_Eyes[View == view::GAME ? 1 : 0] = { Camera.getPosition(), 0.5f * float(H) / std::max(0.01f, std::tan(0.5f * Camera.getFov().m_Value)), pAnimSys->m_Poser.m_Update };
            m_LastView = View;
            auto& R = *pScene;
            if (!R.Init(*pDevice)) return;
            { auto* pAnimSys = findSystem<animation_system>(); R.m_pUpdated = pAnimSys ? &pAnimSys->m_Poser : nullptr; }     // (K0c: the poses the update made)

            xlioncore::PropagateHierarchy(*this);
            R.Begin();
            R.m_Scene.m_SelectedUser = View == view::GAME ? ~std::uint64_t{0} : GetSelectedInternal();     // (the game's view outlines nothing)
            const auto Interpolate = xlioncore::FixedInterpolateOf(getGameMgr());
            const auto L2WOf = [&](const xlioncore::transform& Local, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender, xmath::fmat4& L2W) noexcept
            {
                const auto T = xlioncore::WorldOf(Local, pParent, pRender, Interpolate);
                if (!T.m_Scale.isFinite() || T.m_Scale.m_X == 0.0f || T.m_Scale.m_Y == 0.0f || T.m_Scale.m_Z == 0.0f) return false;    // a degenerate scale: not drawn (as the Primitive)
                L2W.setupSRT(T.m_Scale, T.m_Rotation, T.m_Position);
                return true;
            };
            const auto Hidden = [&](std::uint64_t Entity) noexcept { return pRoles && pRoles->IsHidden(Entity); };
            // What the level calls a character: the body that walks, when its skin is a child of that; else its own name
            const auto CharacterName = [&](const xecs::component::entity& E, const xecs::component::parent* pPar) -> std::string
            {
                const auto Name = [&](std::uint64_t Id) -> std::string { for (auto& pSc : getGameMgr().m_SceneMgr.m_SceneInstances) if (auto It = pSc->m_RuntimeToLocal.find(Id); It != pSc->m_RuntimeToLocal.end()) if (auto Ni = pSc->m_EntityNames.find(It->second); Ni != pSc->m_EntityNames.end()) return Ni->second; return {}; };
                auto N = pPar && hasComponents<xlioncore::physics::character_controller>(pPar->m_Value) ? Name(pPar->m_Value.m_Value) : std::string{}; if (N.empty()) N = Name(E.m_Value); return N.empty() ? "a character" : N;
            };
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
            static const bool s_bStandIns = [] { const char* p = xlionrender::Env("XLION_STAND_INS"); return !(p && p[0] == '0'); }();      // (0: a new material's first draw waits for the driver, as it did)
            R.m_Renderer.m_bStandIns     = s_bStandIns;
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
            if (!(pRoles && pRoles->m_nContext > 0))
            {   // the Primitives, as Meshes of this scene (one depth with everything else); Collect leaves them out of the old overlay for this view.
                // Not with a context (editing in context): the overlay draws them by role - the context, the fade over it, the document over the fade (xlionrender::roles)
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
                m_PrimitivesInScene[View == view::GAME] = m_Frame;
            }
            {   // the Skinned Meshes, posed by their Animation when they have one
                xecs::query::instance Query;
                Query.m_Must.AddFromComponents<xlioncore::transform, skinned_mesh>();
                LeaveOut(Query, View);
                auto S = Search(Query);
                const float Alpha = [&] { const auto* pG = xlioncore::game::From(getGameMgr()); return pG ? pG->m_Time.m_FixedInterpolate : 1.0f; }();
                // (a Seat that is looked at in the editor: its mount's pose is kept as it is drawn)
                struct sat { std::uint64_t m_Id; const seat* m_pS; xmath::fvec3 m_At; std::uint64_t m_Mount; const skinned_mesh* m_pSkin = nullptr; std::vector<xmath::fmat4> m_Worlds; xmath::fmat4 m_L2W; }; std::vector<sat> Sat;
                if (View == view::SCENE)
                {
                    xecs::query::instance Qs; Qs.m_Must.AddFromComponents<xlioncore::transform, seat>(); auto Ss = Search(Qs);
                    Foreach(Ss, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const seat& X, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept
                        { if (X.m_bSee) Sat.push_back({ Ent.m_Value, &X, xlioncore::WorldOf(Local, pParent, pRender, Interpolate).m_Position, pParent && !hasComponents<animation>(Ent) ? pParent->m_Value.m_Value : Ent.m_Value }); });
                }
                Foreach(S, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const skinned_mesh& C, const animation* pAnim, const ragdoll* pRagdoll, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender, const expression* pFeel) noexcept
                {
                    xmath::fmat4 L2W;
                    if (Hidden(Ent.m_Value) || !L2WOf(Local, pParent, pRender, L2W)) return;
                    if (pAnim) if (const auto Ro = RootOffsetOf(*pAnim); Ro.LengthSq() > 0) L2W = xmath::fmat4::fromTranslation(Ro) * L2W;     // (R228: the body off its capsule)
                    if (!R.m_pUpdated || !R.m_pUpdated->Posed(Ent.m_Value)) R.Feel(Ent.m_Value, pFeel);      // (nothing plays: the editor's view poses it, and shows its mood while the slider is dragged)
                    R.AddSkinnedMesh(C, pAnim, L2W, Ent.m_Value, pRagdoll && pRagdoll->m_bActive ? pRagdoll->m_pRuntime : nullptr, Alpha);
                    if (pFeel && pFeel->m_bSee) R.SeeParts(C, *pFeel, L2W);
                    for (auto& O : Sat) if (O.m_Mount == Ent.m_Value) { O.m_pSkin = &C; O.m_Worlds = R.m_PoseWorlds; O.m_L2W = L2W; }
                });
                if (View == view::SCENE)
                {   // (a Handle that is looked at in the editor: who can use it, and one of them doing it)
                    struct looked { std::uint64_t m_Id; const handle* m_pH; xlioncore::world_pose m_T; std::uint64_t m_Thing; }; std::vector<looked> Seen; xecs::query::instance QH; QH.m_Must.AddFromComponents<xlioncore::transform, handle>(); auto Sh = Search(QH);
                    Foreach(Sh, [&](const xecs::component::entity& Ent, const xlioncore::transform& Local, const handle& H, const xecs::component::parent* pParent, const xlioncore::render_transform* pRender) noexcept { if (H.m_bSee) Seen.push_back({ Ent.m_Value, &H, xlioncore::WorldOf(Local, pParent, pRender, Interpolate), xlionrender::ThingOf(*this, Ent, pParent) }); });
                    std::vector<scene_renderer::onlooker> All; if (!Seen.empty() || !Sat.empty()) Foreach(S, [&](const xecs::component::entity& E, const xlioncore::transform& Lo, const skinned_mesh& C, const animation* pAnim, const ragdoll* pRd, const xecs::component::parent* pPar, const xlioncore::render_transform* pR) noexcept
                    {
                        xmath::fmat4 L2W; if (pAnim && !Hidden(E.m_Value) && L2WOf(Lo, pPar, pR, L2W)) All.push_back({ E.m_Value, CharacterName(E, pPar), &C, pAnim, L2W, LooseBody(pRd), pPar ? pPar->m_Value.m_Value : 0 });
                    });
                    for (const auto& O : Sat) R.SeeSeat(O.m_Id, *O.m_pS, O.m_At, O.m_Mount, O.m_pSkin, O.m_Worlds, O.m_L2W, All, [&](const xmath::fvec3& P, float Sc, std::uint64_t Who, std::uint64_t WhoUp) noexcept
                    {   // (as animation_system::RoomAt: only what does not move is in the way. While nothing plays there are no bodies: the colliders they will be made from. A mesh is only a box round all of it there: not asked)
                        const auto Fixed = [&](std::uint64_t Id) { const auto E = xecs::component::entity{ Id }; return Id && Id != O.m_Mount && Id != Who && Id != WhoUp && !hasComponents<xlioncore::physics::physics_dynamics>(E) && !hasComponents<xlioncore::physics::character_controller>(E); };
                        const float r = 0.3f * Sc; const xmath::fvec3 Lo = P + xmath::fvec3(-r, 0.4f * Sc, -r), Hi = P + xmath::fvec3(r, 1.6f * Sc, r); xlioncore::physics::seen_shape Sh[32]; const int nS = std::min(32, xlioncore::physics::ShapesAroundColliders(getGameMgr(), Lo, Hi, Sh, 32));
                        for (int i = 0; i < nS; ++i) if (const auto& X = Sh[i]; !X.m_bLoose && !X.m_bMesh && X.m_Low < Hi.m_Y && X.m_High > Lo.m_Y && Fixed(X.m_Entity))
                        {
                            const xanimation::footprint F{ { X.m_At.m_X, X.m_At.m_Z }, X.m_HalfX, X.m_HalfZ, X.m_Yaw }; if (xanimation::details::PointToBox(F, xanimation::details::InBox(F, { P.m_X, P.m_Z })) < r) return false;
                        }
                        std::uint64_t In[8]; const int n = std::min(8, xlioncore::physics::OverlapShape(getGameMgr(), P, xlioncore::physics::query_shape::Capsule(xmath::fvec3(0, 0.7f, 0) * Sc, xmath::fvec3(0, 1.3f, 0) * Sc, 0.3f * Sc), In, 8, true));
                        for (int i = 0; i < n; ++i) if (Fixed(In[i])) return false; return true;
                    });
                    for (const auto& O : Seen) R.SeeHandle(O.m_Id, O.m_Thing, *O.m_pH, HandlePlace(*O.m_pH, O.m_T.m_Position, O.m_T.m_Rotation), O.m_T.m_Rotation, All, [&](const xmath::fvec3& P, float Up, float Down) noexcept
                    {   // (while it plays there are bodies to ask; else the colliders they will be made from)
                        const xmath::fvec3 From(P.m_X, P.m_Y + Up, P.m_Z), Way(0, -(Up + Down), 0); auto Hit = xlioncore::physics::CastRayColliders(getGameMgr(), From, Way); if (!Hit.m_bHit) Hit = xlioncore::physics::CastRayClosest(getGameMgr(), From, Way, true); return Hit.m_bHit ? Hit.m_Point.m_Y : P.m_Y;
                    }, [](const void* pRag, const xanimation::skeleton_data& Sk) { return HangBodyOf(*static_cast<const xragdoll::ragdoll*>(pRag), Sk); }, [&](const xmath::fvec3& Lo, const xmath::fvec3& Hi, std::vector<xlioncore::physics::seen_shape>& Out) noexcept
                    {
                        Out.resize(64); int n = xlioncore::physics::ShapesAroundColliders(getGameMgr(), Lo, Hi, Out.data(), 64); if (!n) n = xlioncore::physics::ShapesAround(getGameMgr(), Lo, Hi, Out.data(), 64); Out.resize(std::size_t(std::min(n, 64)));
                    });
                }
                static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
                if (bLog && R.m_pUpdated && (R.m_pUpdated->m_Update % 300) == 1)      // (K0c: who posed the characters)
                    std::printf("[AnimPose] update %u: %d skinned meshes drawn, %d posed by the Animation system\n", R.m_pUpdated->m_Update, R.m_Stats.m_Meshes, R.m_Stats.m_PosedByUpdate);
            }
            Each.template operator()<light_sun>  ([&](std::uint64_t,   const light_sun& C,   const xmath::fmat4& L2W) { R.AddSun(C, L2W); });
            Each.template operator()<light_point>([&](std::uint64_t Id, const light_point& C, const xmath::fmat4& L2W) { R.AddPoint(C, L2W * xmath::fvec3(0, 0, 0), Id); });
            Each.template operator()<light_spot> ([&](std::uint64_t Id, const light_spot& C,  const xmath::fmat4& L2W) { R.AddSpot(C, L2W, Id); });
            Each.template operator()<fog>       ([&](std::uint64_t, const fog& C,        const xmath::fmat4& L2W) { R.AddFog(C, L2W * xmath::fvec3(0, 0, 0)); });
            Each.template operator()<fog_volume>([&](std::uint64_t, const fog_volume& C, const xmath::fmat4& L2W) { R.AddFogVolume(C, L2W * xmath::fvec3(0, 0, 0)); });
            Each.template operator()<smoke>     ([&](std::uint64_t, const smoke& C,      const xmath::fmat4& L2W) { R.AddSmoke(C, L2W * xmath::fvec3(0, 0, 0)); });
            Each.template operator()<ground_mist>([&](std::uint64_t, const ground_mist& C, const xmath::fmat4& L2W) { R.AddGroundMist(C, L2W * xmath::fvec3(0, 0, 0)); });
            Each.template operator()<model_lights>([&](std::uint64_t Id, const model_lights& C, const xmath::fmat4& L2W) { std::uint64_t i = 0; for (const auto& M : C.m_Lights) R.AddPoint({ .m_Color = M.m_Color, .m_Intensity = M.m_Intensity, .m_Radius = M.m_Radius, .m_bCastShadows = M.m_bCastShadows, .m_bGI = false }, L2W * M.m_Position, Id + 0x9E3779B97F4A7C15ull * ++i); });     // (the lamps a model carries: each as a LightPoint)
            Each.template operator()<reflection_probe_component>([&](std::uint64_t, const reflection_probe_component& C, const xmath::fmat4& L2W) { R.AddProbe(C, L2W); });
            R.Render(Window, Camera, W, H, pOverlay, pUser);
        }

        void BlitScene(xgpu::cmd_buffer& CmdBuffer, view View) noexcept { if (auto& p = View == view::GAME ? m_pGameScene : m_pScene) p->Blit(CmdBuffer); }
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
            return std::format("DescribeScene: ok\nShadersWaiting={}\nViewW={}\nViewH={}\nMeshes={}\nDrawn={}\nWaiting={}\nConstantSlots={}\nMaterials={}\nSun={}\nLights={}\nDrawsRendered={}\nGIMeshes={}\nGIUpdated={}\nGIRays={}\nGIMs={:.2f}\nGILoadMs={:.0f}\nGILoadParts={:.0f}/{:.0f}/{:.0f}\nGIBad={}\nGICaptured={}\nGIEmissive={}\nGIAlbedo={:.3f},{:.3f},{:.3f}\nGILinks={}\nGIMaxEmitted={:.4f}\nGIMaxEmitter={:.3f},{:.3f},{:.3f}\nGICapturing={}\nGIUnsupported={}\nGITraceMs={:.2f}\nGIUploadMs={:.2f}\nBoxesOnly={}\nFrameBudgetMs={:.0f}\nClustersInView={}\nClustersDrawn={}\nBoxes={}\nIndexAllowance={}\nBudgetFrameMs={:.1f}\nGPUCullCandidates={}\nGPUCullRuns={}\nGPUCullDrawn={}\nGPUCullPrepass={}\nGPUCullPass2={}\nGPUCullFrozen={}\nGPUCullTriangles={}\nGPUCullOcclusionSkipped={}\nGPUCullOccludedShare={:.2f}\nGPUCullMs={:.3f}\nGPUCullOccludeMs={:.3f}"
                              , m_pScene->m_Renderer.getPipelinesWaiting(), m_pScene->m_View.m_Width, m_pScene->m_View.m_Height, S.m_Meshes, S.m_Drawn, S.m_Waiting, S.m_ConstantSlots, S.m_Materials, S.m_bSun, S.m_Lights, m_pScene->m_Renderer.getDrawsRendered()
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
        float GITraceMs() const noexcept { const auto& p = m_LastView == view::GAME ? m_pGameScene : m_pScene; return p ? float(p->m_Renderer.getGIStats().m_UpdateGIMs) : 0.0f; }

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
            if (const auto* pBox = m_pScene ? m_pScene->SkinBox(Entity) : nullptr)      // (a character: as it was drawn last, so F frames the pose it is in)
            { Center = (pBox->m_Min + pBox->m_Max) * 0.5f; Half = (pBox->m_Max - pBox->m_Min) * 0.5f; Rotation = xmath::fquat::fromIdentity(); return true; }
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
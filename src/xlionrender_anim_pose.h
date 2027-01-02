#ifndef XLIONRENDER_ANIM_POSE_H
#define XLIONRENDER_ANIM_POSE_H
#pragma once
// K0c: the animation pose stack, out of the scene renderer: the library's pose of a skeleton (a clip's sample, the transition when its source
// changes, stride/orientation warping, the ground fit, foot locking, look-at) and the per-entity state it keeps. The Animation system owns
// one per world and poses every animated character once per update (its game time); the scene renderer is one too, for what the system
// did not pose (no update ran, a preview). Moved verbatim from xlionrender_scene_renderer.h; only the clock is new (m_GameDt).
#include "dependencies/xAnimation/source/xanimation.h"
#include "dependencies/xLIONRender/src/xlionrender_ride.h"
#include "dependencies/xAnimation/source/blend/xanimation_overlay.h"
#include "dependencies/xAnimation/source/motion/xanimation_aim_space.h"
#include "dependencies/xAnimation/source/motion/xanimation_springs.h"
#include "dependencies/xAnimation/source/motion/xanimation_moods.h"
#include "dependencies/xAnimation/source/motion/xanimation_lean.h"
#include "dependencies/xAnimation/source/motion/xanimation_reflex_pose.h"
#include "dependencies/xAnimation/source/motion/xanimation_balance_arms.h"
#include "dependencies/xAnimation/source/motion/xanimation_bone_ops.h"
#include "dependencies/xAnimation/source/motion/xanimation_stabilize.h"
#include "dependencies/xAnimation/source/motion/xanimation_action_weight.h"
#include "dependencies/xAnimation/source/ik/xanimation_spline_ik.h"
#include "dependencies/xstrtool/source/xstrtool.h"       // (the overlay's FromBone by name)
#include "dependencies/xAnimation/source/adapters/xanimation_resources.h"
#include "dependencies/xAnimation/source/adapters/xanimation_package_map.h"
#include <functional>
#include "xlionrender_env.h"                      // (the environment switches: xlionrender::Env)
#include "dependencies/xLIONCore/src/game/xlioncore_game.h"     // (the feel switch's bits)
#include "xlionrender_scene_components.h"      // (the Animation component the pose reads)
#include <array>
#include <chrono>
#include <deque>
#include <span>
#include <unordered_map>
#include <vector>

namespace xlionrender
{
    // KU3: the fix-up stages of a character's pose, and the built-in order they run in (each rule of it was a measured bug when broken:
    // warping before the feet, the feet before the upper body, lean before the aim, stabilize after it, offset before copy, springs last)
    enum class fixup : std::uint8_t { OVERLAY, WARP, GROUND, FOOT_LOCK, LEAN, AIM, STABILIZE, BONE_OPS, SPRINGS, TRAIL };
    inline constexpr std::array<const char*, 10> fixup_names_v{ "Overlay", "Warp", "Ground", "FootLock", "Lean", "Aim", "Stabilize", "BoneOps", "Springs", "Trail" };
    // (TRAIL after the feet, before the upper body: a body laid along its path, then aimed and leaned like any other)
    inline constexpr std::array<fixup, 10> builtin_stack_v{ fixup::OVERLAY, fixup::WARP, fixup::GROUND, fixup::FOOT_LOCK, fixup::TRAIL, fixup::LEAN, fixup::AIM, fixup::STABILIZE, fixup::BONE_OPS, fixup::SPRINGS };

    struct anim_poser
    {
        // Several cores pose at once (animation_system::PoseMany): what belongs to a character or a resource is in the shared part, one for all; what is only paper to work on is each poser's own.
        // While they work nobody adds to a shared map: Prepare made every entry before, and a character touches only its own
        struct shared; std::unique_ptr<shared>          m_pOwn;
        shared&                                         m_Sh;
        anim_poser(void) : m_pOwn(std::make_unique<shared>()), m_Sh(*m_pOwn) {}
        struct helper_of { anim_poser& m_Main; };
        explicit anim_poser(helper_of H) : m_Sh(H.m_Main.m_Sh) {}
        std::vector<fixup>                              m_Stack;                        // KU3: the order the fix-ups run in (empty: builtin_stack_v)
        xanimation::pose                                m_AnimPose;                     // (scratch: the library's local pose of the character being added)
        xanimation::pose                                m_AnimScratch;                  // (scratch: the unmirrored sample of a mirrored clip)
        const xanimation::pose*                         m_pAnimUsed = nullptr;          // (the pose PoseWithLibrary posed: m_AnimPose or the rest)
        std::unordered_map<const void*, xanimation::skeleton_data>& m_AnimSkeleton = m_Sh.m_AnimSkeleton;      // per skeleton resource: the library's copy of its hierarchy and rest pose
        int                                             m_GameSteps = 0; float m_GameStepDt = 1.0f / 60.0f;      // the physics steps of this frame, and how long one is (0: this character's body is drawn smoothly between them): see xanimation_step_clock.h
        double                                          m_GameClock = 0;                // the game's time these poses were made for (a recording's clock)
        float                                           m_GameDt = -1;                  // >= 0: the per-entity state advances by this (the update's game time), not the wall clock

        // What an update posed: per entity, its bone worlds (model space) and local pose, stamped with the update that made them
        // ponytail: a map keyed by entity, swept of entities not posed for 256 updates; a slot in the component if levels churn entities
        struct posed { std::uint32_t m_Update = 0; std::vector<xmath::fmat4> m_Worlds; xanimation::pose m_Local; const xskeleton::skeleton* m_pSkel = nullptr; };
        std::unordered_map<std::uint64_t, posed>       & m_Posed = m_Sh.m_Posed;
        std::uint32_t&                                  m_Update = m_Sh.m_Update;
        // A body that yields (Ragdoll/Yield): the last animated poses (world rigid bone frames, what its body is driven to) and what its joints give
        // now (per bone, on its local rotation; empty: nothing, the pose is the animation's). The Ragdoll system makes and drops the entries
        struct yielding
        {
            std::deque<std::pair<double, std::vector<xanimation::rigid>>> m_Past; std::vector<xmath::fquat> m_Give; std::vector<xanimation::rigid> m_Down;
            xanimation::moved m_Hips; std::vector<float> m_Hold;      // (the hips moved and turned by the blow, world; per leg, how much its foot stays where the animation has it. Empty: no leg is touched)
            //  (m_Down: fallen, the whole pose is the body's: every bone's world frame)
            // the pose Back seconds before the last one (between the two recorded around it)
            void At(double Back, std::vector<xanimation::rigid>& Out) const
            {
                Out = m_Past.back().second; const double t = m_Past.back().first - Back;
                for (std::size_t i = m_Past.size(); i-- > 1; )
                {
                    const auto& [ta, A] = m_Past[i - 1]; const auto& [tb, B] = m_Past[i];
                    if (t < ta && i > 1) continue;
                    const float u = tb > ta ? std::clamp(float((t - ta) / (tb - ta)), 0.0f, 1.0f) : 1.0f;
                    if (A.size() == B.size()) for (std::size_t b = 0; b < A.size(); ++b) Out[b] = { A[b].m_P + (B[b].m_P - A[b].m_P) * u, xmath::fquat::SlerpAccurate(A[b].m_Q, B[b].m_Q, u).NormalizeSafeCopy() };
                    return;
                }
            }
        };
        std::unordered_map<std::uint64_t, yielding>    & m_Yield = m_Sh.m_Yield;
        void ShowGive(std::uint64_t Entity, posed& P, const xmath::fmat4& L2W, double Now, double Keep)
        {
            const auto It = m_Yield.find(Entity); if (It == m_Yield.end() || P.m_Worlds.empty()) return;
            auto& Y = It->second; std::vector<xanimation::rigid> W(P.m_Worlds.size()); const auto Q = L2W.ExtractRotation().NormalizeSafeCopy();
            for (std::size_t b = 0; b < W.size(); ++b) W[b] = { L2W * P.m_Worlds[b].ExtractPosition(), (Q * P.m_Worlds[b].ExtractRotation().NormalizeSafeCopy()).NormalizeSafeCopy() };
            if (!Y.m_Past.empty() && (Now < Y.m_Past.back().first || Y.m_Past.back().second.size() != W.size())) Y.m_Past.clear();
            if (!Y.m_Past.empty() && Now == Y.m_Past.back().first) Y.m_Past.back().second = std::move(W); else Y.m_Past.emplace_back(Now, std::move(W));
            while (Y.m_Past.size() > 2 && Y.m_Past[1].first < Now - Keep) Y.m_Past.pop_front();
            if (Y.m_Down.size() == std::size_t(P.m_Local.count()))
            {
                const float Es = L2W.ExtractScale().m_X; std::vector<float> Sc(Y.m_Down.size()); const auto V = m_AnimSkeleton[P.m_pSkel].view(); xanimation::BoneScales(V, P.m_Local, Es, Sc);
                xanimation::LocalFromRigidWorlds(V, Y.m_Down, Sc, { L2W.ExtractPosition(), Q }, Es, P.m_Local);
                if (Hangs(Entity)) { std::swap(m_AnimPose, P.m_Local); TailOut(m_AnimSkeleton[P.m_pSkel], Entity, L2W); std::swap(m_AnimPose, P.m_Local); }      // (it hangs by its tail: that goes from where the body is to the branch)
                xanimation::ComputeBoneWorlds(V, P.m_Local, P.m_Worlds); return;
            }
            if (Y.m_Give.size() != std::size_t(P.m_Local.count())) return;
            const auto& S = m_AnimSkeleton[P.m_pSkel]; const auto& Legs = S.m_Warp.m_Legs; std::vector<xanimation::moved> Feet;
            if (Y.m_Hold.size() == Legs.size()) for (const auto& L : Legs) Feet.push_back({ P.m_Worlds[std::size_t(L.m_Foot)].ExtractPosition(), P.m_Worlds[std::size_t(L.m_Foot)].ExtractRotation().NormalizeSafeCopy() });
            for (std::size_t b = 0; b < Y.m_Give.size(); ++b) P.m_Local.m_Rotation[b] = (P.m_Local.m_Rotation[b] * Y.m_Give[b]).NormalizeSafeCopy();
            if (!Feet.empty()) { const auto Qi = Q.ConjugateCopy(); xanimation::HoldFeet(S.view(), S.m_Warp, P.m_Local, { (Qi * Y.m_Hips.m_P) * (1.0f / std::max(1e-6f, L2W.ExtractScale().m_X)), (Qi * Y.m_Hips.m_Q * Q).NormalizeSafeCopy() }, Feet, Y.m_Hold); }
            xanimation::ComputeBoneWorlds(S.view(), P.m_Local, P.m_Worlds);
        }
        // Who carries somebody gives under them: the hips go down and to their side, each foot stays where it is
        void ShowLoad(std::uint64_t Entity, posed& P, const xmath::fmat4& L2W)
        {
            const auto It = m_Sh.m_Loads.find(Entity); if (It == m_Sh.m_Loads.end() || P.m_Worlds.empty()) return; if (const auto Yi = m_Yield.find(Entity); Yi != m_Yield.end() && !Yi->second.m_Down.empty()) return;      // (it lies: its body is the physics')
            const auto M = It->second.m_G.Shown(); const auto& S = m_AnimSkeleton[P.m_pSkel]; if (S.m_Warp.m_Hips < 0 || S.m_Warp.m_Legs.empty() || P.m_Local.count() != S.view().count()) return; const auto Q = L2W.ExtractRotation().NormalizeSafeCopy(), Qi = Q.ConjugateCopy();
            std::vector<xanimation::moved> Feet; for (const auto& L : S.m_Warp.m_Legs) Feet.push_back({ P.m_Worlds[std::size_t(L.m_Foot)].ExtractPosition(), P.m_Worlds[std::size_t(L.m_Foot)].ExtractRotation().NormalizeSafeCopy() });
            xanimation::HoldFeet(S.view(), S.m_Warp, P.m_Local, { (Qi * M.m_P) * (1.0f / std::max(1e-6f, L2W.ExtractScale().m_X)), (Qi * M.m_Q * Q).NormalizeSafeCopy() }, Feet); xanimation::ComputeBoneWorlds(S.view(), P.m_Local, P.m_Worlds);
        }
        // LIMBS AND WALLS: an arm swings wider than the body's capsule and a running leg reaches ahead of it; next to a wall they went into it. From the middle of the body at each joint's
        // height (a leg: at 0.5 m at least, what is lower he steps on) a ray to the joint says whether something stands between: then the hand and the
        // elbow, the foot and the knee, go out along its normal, by the two-bone
        // solver. Ray(from, reach, point, normal): false, nothing there. Out at 3 m/s at most, back in 0.1 s; bOn false (hands with a job): only back
        template<typename T_SD, typename T_TRACK> bool OffHisFeet(const xskeleton::skeleton& Skel, T_SD& S, T_TRACK& Tr)
        {
            const int Hips = S.m_Warp.m_Hips; if (Hips < 0 || S.m_Warp.m_Legs.empty()) return false;
            thread_local xanimation::details::rigid_worlds W, Wr; const auto Par = S.view().m_Parent; const auto Height = [&](const xanimation::pose& P, int From) { return xanimation::details::BoneAt(S.view(), P, From).m_Y; };
            const float Rest = Height(S.m_Rest, Hips), Up = Height(m_AnimPose, Hips) / std::max(1e-6f, Rest); Tr.m_HipsUp = Up;
            // (a level back has two ends to stand on: a horse with its chest on the ground and its rump up is off its feet too, though its hips are not low. In the clips of a horse and a fox the front
            // legs' tops are never under 0.55 of standing on their feet, 0.12 at most lying; so fallen, 0.23. Over the ground under that leg: a hill goes down in front of it)
            bool bEnd = false; if (S.m_Warp.m_Level > 0) for (std::size_t i = 0; i < S.m_Warp.m_Legs.size(); ++i) { const int t = S.m_Warp.m_Legs[i].m_Thigh; const float G = m_pSpringAnim && i < m_pSpringAnim->m_nGround ? m_pSpringAnim->m_Ground[i].m_Height : 0.0f; bEnd |= Height(m_AnimPose, t) - G < 0.4f * Height(S.m_Rest, t); }
            if ((Up > 0.8f && !bEnd) || (m_pSpringAnim && (m_pSpringAnim->m_bTrav || (m_pSpringAnim->m_bAirNow && m_pSpringAnim->m_AirPart != animation::air_part::NONE)))) return false;      // (in the air there is no floor at his origin: a foot below it was pushed up, the knee 32 cm in a frame. Nor over a fence or up a ledge)
            const float In = std::clamp((0.8f - Up) / 0.25f, 0.0f, 1.0f);      // (the arms come under it as the hips go down: all at once, a roll's hands jumped 20 cm out of the floor in a frame)
            if (Tr.m_pArmsSkel != &Skel) { Tr.m_pArmsSkel = &Skel; const auto Ro = Skel.getRoles(); Tr.m_ArmsRig = int(Ro.size()) == S.view().count() ? xanimation::FindReflexRig(S.view(), Ro) : xanimation::reflex_rig{}; xanimation::SetElbowBends(S.view(), Tr.m_ArmsRig, S.m_Rest); }
            const auto Keep = [&](int a, int b, int c, float w)
            {
                xanimation::details::Worlds(S.view(), m_AnimPose, W);
                float Low = W.m_P[std::size_t(c)].m_Y - 0.03f * Rest; for (int k = c + 1; k < int(Par.size()); ++k) { int p = k; while (p > c) p = Par[std::size_t(p)]; if (p == c) Low = std::min(Low, W.m_P[std::size_t(k)].m_Y); }      // (the end with its fingers or toes)
                const float UpC = w * std::max(0.0f, 0.01f * Rest - Low), UpB = std::max(0.6f * UpC, w * (0.05f * Rest - W.m_P[std::size_t(b)].m_Y)); if (UpC <= 0 && UpB <= 0) return;
                const auto R = xanimation::SolveTwoBonePole(W.m_P[std::size_t(a)], W.m_P[std::size_t(b)], W.m_P[std::size_t(c)], W.m_R[std::size_t(a)], W.m_R[std::size_t(b)], W.m_P[std::size_t(c)] + xmath::fvec3(0, UpC, 0), W.m_P[std::size_t(b)] + xmath::fvec3(0, std::max(0.0f, UpB), 0));
                const auto Wp = Par[std::size_t(a)] >= 0 ? W.m_R[std::size_t(Par[std::size_t(a)])] : xmath::fquat::fromIdentity(); auto& Q = m_AnimPose.m_Rotation;
                Q[std::size_t(a)] = (Wp.ConjugateCopy() * R.m_A).NormalizeSafeCopy(); Q[std::size_t(b)] = (R.m_A.ConjugateCopy() * R.m_B).NormalizeSafeCopy(); Q[std::size_t(c)] = (R.m_B.ConjugateCopy() * W.m_R[std::size_t(c)]).NormalizeSafeCopy();
            };
            for (int h = 0; h < Tr.m_ArmsRig.m_nArms; ++h) if (const auto& A = Tr.m_ArmsRig.m_Arms[std::size_t(h)]; A.valid()) Keep(A.m_Upper, A.m_Lower, A.m_Hand, In * In * (3 - 2 * In));
            if (Up > 0.55f && !bEnd) return false;
            for (const auto& L : S.m_Warp.m_Legs) Keep(L.m_Thigh, L.m_Calf, L.m_Foot, 1);
            return true;
        }
        // How much of the speed the hips came down with was taken from them in this frame, down from the air (model units/s): the physics body stops on the floor in one step, 22 cm a
        // frame to 7, whatever the landing clip gives. The drawn body may meet the floor a frame or two after the physics': looked for until 0.06 s after it
        template<typename T_SD, typename T_TRACK> float BlowOf(const T_SD& S, T_TRACK& Tr, const animation& A, const xmath::fmat4& L2W, float Dt) const
        {
            const int Hips = S.m_Warp.m_Hips; if (Hips < 0 || Dt <= 0 || Dt > 0.1f) { Tr.m_GiveT = 0; Tr.m_Fell = {}; return 0; }
            const auto At = xanimation::details::BoneAt(S.view(), m_AnimPose, Hips);
            const bool bLook = !(A.m_bAirNow && !A.m_bDown && !A.m_bTrav) && Tr.m_GiveT > 0; if (!bLook && A.m_bAirNow && !A.m_bDown && !A.m_bTrav) Tr.m_GiveT = 0.06f;
            if (bLook) Tr.m_GiveT -= Dt;
            return Tr.m_Fell.Update(L2W.ExtractPosition().m_Y / std::max(1e-6f, L2W.ExtractScale().m_Y), At.m_Y, Dt, m_GameSteps, m_GameStepDt, bLook && !A.m_bDown);
        }
        template<typename T_SD, typename T_TRACK> void GiveLegs(const xskeleton::skeleton& Skel, T_SD& S, T_TRACK& Tr, float Blow, float Dt)
        {
            xanimation::landing_give_params Pm; if (m_pSpringAnim && m_pSpringAnim->m_AirPart == animation::air_part::LAND) Pm.m_Time *= 1 - 0.45f * std::clamp((m_pSpringAnim->m_AirClip.m_Give - 0.5f) / 0.3f, 0.0f, 1.0f);      // (a roll takes the most of it itself, and needs the arms' length to the floor)
            xanimation::GiveToLanding(S.view(), S.m_Warp, m_AnimPose, Tr.m_Give, Blow, Dt, Pm);
            if (Tr.m_Gather > 0 && Tr.m_Give.m_Drawn <= 0) (void)xanimation::GatherLegs(S.view(), S.m_Warp, m_AnimPose, Tr.m_Gather, Pm);      // (before a leap)
            if (Tr.m_Give.m_Drawn > 0) { const float Up = Tr.m_HipsUp; (void)OffHisFeet(Skel, S, Tr); Tr.m_HipsUp = Up; }      // (the hands he puts down: the arms bend)
        }
        // Fallen, the body is what is seen and this pose, still standing, is not: what has a memory rests, and starts anew when he is up. Going on unseen, it showed in the frame he got up: a
        // horse's tail swung to its limit (81 cm), its head was turned to where the body still slid (48 cm; 2026-12-25). So did the feet, held where the unseen legs stood: a horse that lay on its
        // chest with the rump up, too high to be lying, had its front feet pulled there (119 cm). FOOT_LOCK holds nothing while he is down
        bool RestWhileDown(std::uint64_t Entity) noexcept
        {
            const auto It = m_Yield.find(Entity); if (It == m_Yield.end() || It->second.m_Down.empty()) return false; auto& Tr = m_Tracks[Entity];
            Tr.m_Look = {}; Tr.m_bAheadBody = false; Tr.m_AimSt = {}; Tr.m_Lean = {}; Tr.m_bLeanPos = false; Tr.m_Stab = {}; Tr.m_bStabPrev = false; Tr.m_Arms = {}; Tr.m_Spring = {}; Tr.m_Trail.m_Points.clear(); Tr.m_GroundHips = {}; Tr.m_GroundLack = {}; Tr.m_Right = {};
            Tr.m_FlinchAge = 1e9f; if (m_pSpringAnim) Tr.m_FlinchSerial = m_pSpringAnim->m_FlinchSerial;      // (the blow that felled him is not flinched at once he is up)
            return true;
        }
        // On his feet or off them, another rule holds the legs: what the change moves is carried over and eased out in a fifth of a second
        template<typename T_SD, typename T_TRACK> void CarryLegs(T_SD& S, T_TRACK& Tr, std::uint64_t Entity, bool bOff, float Dt)
        {
            if (const auto It = m_Yield.find(Entity); It != m_Yield.end() && !It->second.m_Down.empty())       // (fallen: the body is what is seen, these legs are not: up again, they go on from the body's)
            {
                const auto& Dn = It->second.m_Down; const auto Par = S.view().m_Parent; Tr.m_LegFade = 0; Tr.m_LegClipWas.clear(); Tr.m_bOffFeet = false; Tr.m_LegWas.resize(S.m_Warp.m_Legs.size() * 3);
                for (std::size_t i = 0; i < Tr.m_LegWas.size(); ++i) { const auto& L = S.m_Warp.m_Legs[i / 3]; const auto b = std::size_t(i % 3 == 0 ? L.m_Thigh : i % 3 == 1 ? L.m_Calf : L.m_Foot); Tr.m_LegWas[i] = (Dn[std::size_t(Par[b])].m_Q.ConjugateCopy() * Dn[b].m_Q).NormalizeSafeCopy(); }
                return;
            }
            const auto n = S.m_Warp.m_Legs.size() * 3; auto& Q = m_AnimPose.m_Rotation; const auto At = [&](std::size_t i) { const auto& L = S.m_Warp.m_Legs[i / 3]; return std::size_t(i % 3 == 0 ? L.m_Thigh : i % 3 == 1 ? L.m_Calf : L.m_Foot); };
            if (bOff != Tr.m_bOffFeet && Tr.m_LegWas.size() == n && Dt > 0 && Dt < 0.1f)
            {   // (what the rules make of the clip's legs, before and now - not what the clip itself did in this frame: held for a fifth of a second, the knees that bend as he lands
                // stayed straight and pushed the feet 17 cm into the floor)
                const bool bClipWas = Tr.m_LegClipWas.size() == n && Tr.m_LegClip.size() == n; Tr.m_LegOff.resize(n); Tr.m_LegFade = 1;
                // (and the hips: they stand a little lower than the clip's so that the legs reach, and rose 2 cm at once as he left the floor)
                Tr.m_HipOff = bClipWas && S.m_Warp.m_Hips >= 0 ? (Tr.m_HipWas - Tr.m_HipClipWas) - (m_AnimPose.m_Position[std::size_t(S.m_Warp.m_Hips)] - Tr.m_HipClip) : xmath::fvec3(0, 0, 0);
                for (std::size_t i = 0; i < n; ++i) Tr.m_LegOff[i] = bClipWas ? (Tr.m_LegWas[i] * Tr.m_LegClipWas[i].ConjugateCopy()) * (Q[At(i)] * Tr.m_LegClip[i].ConjugateCopy()).ConjugateCopy() : Tr.m_LegWas[i] * Q[At(i)].ConjugateCopy();
            }
            Tr.m_bOffFeet = bOff;
            if (Tr.m_LegFade > 0 && Tr.m_LegOff.size() == n)
            {
                const float f = Tr.m_LegFade, w = f * f * (3 - 2 * f); Tr.m_LegFade = std::max(0.0f, f - Dt / 0.2f);
                if (bOff && S.m_Warp.m_Hips >= 0) { auto& Ph = m_AnimPose.m_Position[std::size_t(S.m_Warp.m_Hips)]; Ph = Ph + Tr.m_HipOff * w; }
                for (std::size_t i = 0; i < n; ++i) { auto O = Tr.m_LegOff[i]; if (O.m_W < 0) O = xmath::fquat(-O.m_X, -O.m_Y, -O.m_Z, -O.m_W); Q[At(i)] = (xmath::fquat(O.m_X * w, O.m_Y * w, O.m_Z * w, 1 + (O.m_W - 1) * w).NormalizeSafeCopy() * Q[At(i)]).NormalizeSafeCopy(); }
            }
            Tr.m_LegWas.resize(n); for (std::size_t i = 0; i < n; ++i) Tr.m_LegWas[i] = Q[At(i)];
            Tr.m_LegClipWas = Tr.m_LegClip; if (S.m_Warp.m_Hips >= 0) { Tr.m_HipWas = m_AnimPose.m_Position[std::size_t(S.m_Warp.m_Hips)]; Tr.m_HipClipWas = Tr.m_HipClip; }
        }
        struct arm_keep { xmath::fvec3 m_Hand{ 0, 0, 0 }, m_Elbow{ 0, 0, 0 }; float m_Late = 0; xanimation::pole_side m_Side; };
        template<typename T_RAY> void KeepLimbsOut(const xskeleton::skeleton& Skel, std::uint64_t Entity, posed& P, const xmath::fmat4& L2W, bool bOn, T_RAY&& Ray)
        {
            auto& Tr = m_Tracks[Entity]; if (!bOn && !Tr.m_bKeep) { Tr.m_bLimbWas = false; return; }
            auto& S = m_AnimSkeleton[&Skel]; const auto Par = S.view().m_Parent; const int Hips = S.m_Warp.m_Hips;
            if (Hips < 0 || P.m_Local.count() != S.view().count()) return;
            if (Tr.m_pArmsSkel != &Skel) { Tr.m_pArmsSkel = &Skel; const auto Ro = Skel.getRoles(); Tr.m_ArmsRig = int(Ro.size()) == S.view().count() ? xanimation::FindReflexRig(S.view(), Ro) : xanimation::reflex_rig{}; xanimation::SetElbowBends(S.view(), Tr.m_ArmsRig, S.m_Rest); }
            const auto Pos = L2W.ExtractPosition(); const auto Rot = L2W.ExtractRotation().NormalizeSafeCopy(); const float Sc = std::max(1e-6f, L2W.ExtractScale().m_X), Dt = m_GameDt >= 0 ? std::min(m_GameDt, 0.1f) : 1.0f / 60.0f;
            thread_local xanimation::details::rigid_worlds W; bool bMoved = false, bLeft = false;
            const auto ToW = [&](const xmath::fvec3& p) { return Pos + Rot * (p * Sc); };
            for (int h = 0; h < 4; ++h)
            {
                const bool bLeg = h >= 2; xanimation::reflex_arm Arm; int Toe = -1;
                if (!bLeg) { if (h < Tr.m_ArmsRig.m_nArms) Arm = Tr.m_ArmsRig.m_Arms[std::size_t(h)]; }
                else if (std::size_t(h - 2) < S.m_Warp.m_Legs.size()) { const auto& L = S.m_Warp.m_Legs[std::size_t(h - 2)]; Arm = { L.m_Thigh, L.m_Calf, L.m_Foot }; for (int k = L.m_Foot + 1; k < int(Par.size()) && Toe < 0; ++k) if (Par[std::size_t(k)] == L.m_Foot) Toe = k; }
                if (!Arm.valid()) continue;
                xanimation::details::Worlds(S.view(), P.m_Local, W);
                const std::size_t a = std::size_t(Arm.m_Upper), b = std::size_t(Arm.m_Lower), c = std::size_t(Arm.m_Hand); const auto Mid = ToW(W.m_P[std::size_t(Hips)]);
                const auto Push = [&](xmath::fvec3 J, float Clear)
                {
                    if (bLeg) J.m_Y = std::max(J.m_Y, Pos.m_Y + 0.5f * Sc);
                    xmath::fvec3 O(Mid.m_X, J.m_Y, Mid.m_Z), D = J - O, At, N; const float L = D.Length(); if (L < 1e-3f) return xmath::fvec3(0, 0, 0);
                    // (a ball as thick as the room it keeps, to the limb itself: where it begins to touch nothing is asked yet, and round a corner the way out turns. A ray made longer by that room reached a post's face from one
                    // picture to the next, and all of it was asked at once: a standing paw jumped 1.6 cm)
                    if (float At01 = 0; xlionrender::RoundPush() && (!Ray(O, D, Clear, At, N, At01) || At01 > 0))
                    {
                        if (At01 <= 0) return xmath::fvec3(0, 0, 0); const float Deep = std::clamp((At - J).Dot(N) + Clear, 0.0f, 0.6f * Sc); N.m_Y = 0; const float Ln = N.Length(); if (Ln < 0.3f) return xmath::fvec3(0, 0, 0);
                        const float s = std::min(1.0f, (Ln - 0.3f) / 0.3f); return N * (s * s * (3 - 2 * s) * std::min(Deep / Ln, 0.6f * Sc) / Ln);
                    }
                    float Far = 0; if (!Ray(O, D * ((L + Clear) / L), 0.0f, At, N, Far)) return xmath::fvec3(0, 0, 0);      // (the ball began inside something: the ray)
                    N.m_Y = 0; const float Ln = N.Length(); if (Ln < 0.3f) return xmath::fvec3(0, 0, 0); N = N * (1 / Ln);
                    return N * std::clamp((At - J).Dot(N) + Clear, 0.0f, 0.6f * Sc);
                };
                arm_keep Want; float MovedHand = 3 * Sc * Dt, MovedElbow = MovedHand;
                {
                    const auto E = ToW(W.m_P[b]), H = ToW(W.m_P[c]); const auto Tip = Toe >= 0 ? ToW(W.m_P[std::size_t(Toe)]) : H + (H - E) * (0.13f * Sc / std::max(1e-3f, (H - E).Length()));
                    // (how far the clip and the body moved them since the last picture, before anything pushed them)
                    auto& Was = Tr.m_LimbWas[std::size_t(h)]; if (PushPaced()) { MovedHand = Tr.m_bLimbWas ? std::max((H - Was[0]).Length(), (Tip - Was[1]).Length()) : 0; MovedElbow = Tr.m_bLimbWas ? (E - Was[2]).Length() : 0; } Was = { H, Tip, E };
                    if (bOn) {
                    const auto P0 = Push(H, 0.06f * Sc), P1 = Push(Tip, 0.07f * Sc); Want.m_Hand = P0.LengthSq() > P1.LengthSq() ? P0 : P1; Want.m_Elbow = Push(E, 0.07f * Sc);
                    if (!bLeg)
                    {   // (a hand on its way to a place is not held off what that place is on: a cup stands on a table, and its fingers are lower than its edge. What it carries does keep off the walls, once it is off the table)
                        const auto Hi = m_Holds.find(Entity); const auto& R = Tr.m_ReachOut; const auto& C = Tr.m_HoldOut; const bool bOwn = Hi != m_Holds.end() && Hi->second.m_bOwn && C.m_Phase != xanimation::reach_phase::BACK;
                        if (R.m_Bone == Arm.m_Hand) Want.m_Hand = Want.m_Hand * (1 - R.m_W); if (C.m_Bone == Arm.m_Hand) Want.m_Hand = Want.m_Hand * (bOwn ? C.m_W : 1 - C.m_W);
                    } }
                }
                if (!Tr.m_bKeep) { if (Want.m_Hand.LengthSq() + Want.m_Elbow.LengthSq() <= 0) continue; Tr.m_bKeep = true; Tr.m_Keep = {}; }
                auto& K = Tr.m_Keep[std::size_t(h)];
                K.m_Hand = xanimation::PushOn(K.m_Hand, Want.m_Hand, MovedHand, Dt, 0.4f * Sc, 3 * Sc); K.m_Elbow = xanimation::PushOn(K.m_Elbow, Want.m_Elbow, MovedElbow, Dt, 0.4f * Sc, 3 * Sc); K.m_Late = (Want.m_Hand - K.m_Hand).Length();
                if (K.m_Hand.LengthSq() + K.m_Elbow.LengthSq() < 1e-6f && K.m_Side.Home()) { K = {}; continue; }
                bLeft = bMoved = true; const auto ToM = [&](const xmath::fvec3& v) { return Rot.ConjugateCopy() * v * (1 / Sc); };
                const auto R = xanimation::SolveTwoBonePole(W.m_P[a], W.m_P[b], W.m_P[c], W.m_R[a], W.m_R[b], W.m_P[c] + ToM(K.m_Hand), W.m_P[b] + ToM(K.m_Elbow), &K.m_Side, Dt);
                const auto Wp = Par[a] >= 0 ? W.m_R[std::size_t(Par[a])] : xmath::fquat::fromIdentity();
                P.m_Local.m_Rotation[a] = (Wp.ConjugateCopy() * R.m_A).NormalizeSafeCopy(); P.m_Local.m_Rotation[b] = (R.m_A.ConjugateCopy() * R.m_B).NormalizeSafeCopy(); P.m_Local.m_Rotation[c] = (R.m_B.ConjugateCopy() * W.m_R[c]).NormalizeSafeCopy();
            }
            if (bMoved) xanimation::ComputeBoneWorlds(S.view(), P.m_Local, P.m_Worlds);
            if (!bLeft) Tr.m_bKeep = false; Tr.m_bLimbWas = true;
        }
        const posed* Posed(std::uint64_t Entity) const noexcept
        {
            const auto It = m_Posed.find(Entity);
            return It != m_Posed.end() && It->second.m_Update == m_Update ? &It->second : nullptr;
        }
        void SweepPosed(void) noexcept
        {
            if ((m_Update & 255) != 0) return;
            for (auto It = m_Posed.begin(); It != m_Posed.end(); ) if (m_Update - It->second.m_Update > 256) It = m_Posed.erase(It); else ++It;
        }

        // The clip a character is drawn in: its own. Until the game has chosen one for a character that finds its clips by itself, the one it stands in: the package's first one can be
        // anything (a horse's was its death: it lay there until Play was pressed)
        int ShownClip(const xskeleton::skeleton& Skel, const xanim_package::anim_package& Pkg, const animation& A) noexcept
        {
            if (!A.m_bMatching || A.m_nSwitches || A.m_Clip != 0 || !A.m_ClipName.empty()) return A.m_Clip;
            auto& K = m_StandClip[&Pkg]; if (K.first != Pkg.m_pClips) K = { Pkg.m_pClips, xanimation::StandClip(SkeletonOf(Skel), Pkg) }; return std::max(0, K.second);
        }
        std::unordered_map<const xanim_package::anim_package*, std::pair<const void*, int>>& m_StandClip = m_Sh.m_StandClip;

        xanimation::skeleton_data& SkeletonOf(const xskeleton::skeleton& Skel) noexcept
        {
            auto& S = m_AnimSkeleton[&Skel]; const auto Bones = Skel.getBones();
            bool bSame = S.m_Parent.size() == Bones.size(); for (std::size_t i = 0; bSame && i < Bones.size(); ++i) bSame = S.m_Parent[i] == Bones[i].m_iParent;
            if (const auto Ro = Skel.getRoles(); bSame) bSame = std::ranges::equal(S.m_Roles, Ro);      // (the same bones with another tail: somebody has just said which it is)
            if (!bSame) S = xanimation::MakeSkeleton(Skel); return S;
        }

        // A skinned character's pose from its Animation component as the renderer always made it: the clip at its time, the transition, the
        // Animation system's warp and ground casts, foot locking and look-at in the frame L2W. Entity 0: no per-entity state (no transitions).
        void PoseEntity(const xskeleton::skeleton& Skel, const xanim_package::anim_package* pPkg, bool bClip, const animation* pAnim, const xmath::fmat4& L2W
                       , std::uint64_t Entity, std::vector<xmath::fmat4>& Out) noexcept
        {
            xanimation::warp_params Wp;          // K2: the Animation system's warping this frame
            if (bClip) { Wp.m_Stride = pAnim->m_WarpStride; Wp.m_Angle = pAnim->m_WarpAngle; Wp.m_Dir = pAnim->m_WarpDir; Wp.m_Back = pAnim->m_WarpBack; Wp.m_Lead = pAnim->m_WarpLead; Wp.m_Aside = pAnim->m_WarpAside; Wp.m_bFollow = xlionrender::BackFollows(); }
            std::array<xanimation::ground_contact, 4> Ground; std::size_t nGround = 0;        // K3: the Animation system's casts this frame
            if (bClip && pAnim->m_bFootIK) for (; nGround < pAnim->m_nGround && nGround < Ground.size(); ++nGround)
                Ground[nGround] = { pAnim->m_Ground[nGround].m_bHit, pAnim->m_Ground[nGround].m_Height, pAnim->m_Ground[nGround].m_Normal };
            // (the ground was measured from where the game has the body; it is drawn between two of the game's steps. Up a hill at a gallop that is 2.5 cm, gone from one picture to the next at the top)
            if (nGround && Entity && xlionrender::DrawnGround()) if (const auto Ti = m_Tracks.find(Entity); Ti != m_Tracks.end() && Ti->second.m_GroundAt < 1e29f)
            { const float Off = (Ti->second.m_GroundAt - L2W.ExtractPosition().m_Y) / std::max(1e-6f, L2W.ExtractScale().m_Y); if (std::abs(Off) < 0.25f) for (std::size_t i = 0; i < nGround; ++i) Ground[i].m_Height += Off; }
            m_pOverlayAnim = bClip ? pAnim : nullptr; m_pSpringAnim = pAnim;
            m_Stack.clear();
            if (pAnim && !pAnim->m_Stack.empty() && Entity)       // KU3: its own order (parsed when it changes; what it breaks said once)
            {
                auto& Tr = m_Tracks[Entity];
                if (Tr.m_StackText != pAnim->m_Stack) { Tr.m_StackText = pAnim->m_Stack; Tr.m_Stack = ParseStack(pAnim->m_Stack, Entity); }
                m_Stack = Tr.m_Stack;
            }
            PoseWithLibrary(Skel, bClip ? pPkg : nullptr, bClip ? ShownClip(Skel, *pPkg, *pAnim) : 0, bClip ? pAnim->m_Time : 0.0f, bClip && pAnim->m_bMirror, Out
                           , pAnim ? Entity : 0, pAnim ? pAnim->m_BlendTime : 0.0f, &Wp, std::span<const xanimation::ground_contact>(Ground.data(), nGround)
                           , pAnim ? pAnim->m_MatchJumps : 0u, bClip && pAnim->m_bFootLock ? &L2W : nullptr
                           , &L2W, pAnim ? pAnim->m_LookAt : xmath::fvec3(0, 0, 0), pAnim ? pAnim->m_LookAtWeight : 0.0f);
        }
        float Elapsed(std::chrono::steady_clock::time_point Last, std::chrono::steady_clock::time_point Now) const noexcept
            { return m_GameDt >= 0 ? std::min(m_GameDt, 0.1f) : std::clamp(std::chrono::duration<float>(Now - Last).count(), 0.0f, 0.1f); }

        // The library's pose of a skeleton at a clip's time (no clip: its rest pose) as bone worlds. The skeleton's parent array is copied once
        // per skeleton resource (re-checked against the resource each time: a reload with other parents rebuilds it).
        // Entity / BlendTime (K1): when what poses the entity changes (another clip or package, mirrored or not, the rest), the new pose starts
        // from the one shown and eases into the new source over BlendTime (inertialization: the old clip is not sampled any more; 0: a cut).
        void PoseWithLibrary(const xskeleton::skeleton& Skel, const xanim_package::anim_package* pPkg, int iClip, float Time, bool bMirror, std::vector<xmath::fmat4>& Out, std::uint64_t Entity = 0, float BlendTime = 0, const xanimation::warp_params* pWarp = nullptr
                            , std::span<const xanimation::ground_contact> Ground = {}, std::uint32_t Jumps = 0      // (Jumps: motion matching's jump count - a jump within a clip is a new source too)
                            , const xmath::fmat4* pLockL2W = nullptr                                                  // (set: foot locking, in this world frame)
                            , const xmath::fmat4* pL2W = nullptr, const xmath::fvec3& LookAt = {}, float LookAtWeight = 0)    // (look-at: a world point, in the frame pL2W)
        {
            auto& S = SkeletonOf(Skel); const auto Bones = Skel.getBones();
            Out.resize(Bones.size());
            const bool bClip = pPkg && xanimation::SampleClip(S, *pPkg, iClip, Time, bMirror, m_AnimPose, m_AnimScratch);
            if (bClip && m_pOverlayAnim && m_pOverlayAnim->m_SpaceB >= 0 && m_pOverlayAnim->m_Clip == iClip && m_pOverlayAnim->m_Time == Time && m_pOverlayAnim->m_SpaceB < int(pPkg->getClips().size()))
            {   // (a motion space: the second loop at the same phase, blended; motion_space_with_matching_2026-11-25.md)
                const auto& Ca = pPkg->getClips()[std::size_t(iClip)]; const auto& Cb = pPkg->getClips()[std::size_t(m_pOverlayAnim->m_SpaceB)];
                const float La = Ca.m_FPS > 0 ? float(Ca.m_nFrames) / float(Ca.m_FPS) : 0.0f, Lb = Cb.m_FPS > 0 ? float(Cb.m_nFrames) / float(Cb.m_FPS) : 0.0f;
                thread_local xanimation::pose Pb, Mix;
                if (La > 0 && Lb > 0 && xanimation::SampleClip(S, *pPkg, m_pOverlayAnim->m_SpaceB, std::fmod(Time / La * Lb + m_pOverlayAnim->m_SpaceOff + 2 * Lb, Lb), bMirror, Pb, m_AnimScratch))
                { xanimation::Blend(m_AnimPose, Pb, m_pOverlayAnim->m_SpaceW, Mix); m_AnimPose = Mix; }
            }
            if (bClip && m_pOverlayAnim && m_pOverlayAnim->m_nMix && m_pOverlayAnim->m_Clip == iClip && m_pOverlayAnim->m_Time == Time)
            {   // a blend space of the Locomotion's States: its other clips at the same phase, mixed in by their weights (a running weighted mean)
                const auto& Ca = pPkg->getClips()[std::size_t(iClip)]; const float La = Ca.m_FPS > 0 ? float(Ca.m_nFrames) / float(Ca.m_FPS) : 0.0f;
                float wAcc = 1; for (int k = 0; k < m_pOverlayAnim->m_nMix; ++k) wAcc -= m_pOverlayAnim->m_MixW[std::size_t(k)];
                wAcc = std::max(0.0f, wAcc);
                thread_local xanimation::pose Pb, Mix;
                for (int k = 0; k < m_pOverlayAnim->m_nMix && La > 0; ++k)
                {
                    const int c = m_pOverlayAnim->m_MixClip[std::size_t(k)]; const float w = m_pOverlayAnim->m_MixW[std::size_t(k)];
                    if (c < 0 || c >= int(pPkg->getClips().size()) || w <= 0) continue;
                    const auto& Cb = pPkg->getClips()[std::size_t(c)]; const float Lb = Cb.m_FPS > 0 ? float(Cb.m_nFrames) / float(Cb.m_FPS) : 0.0f;
                    if (Lb > 0 && xanimation::SampleClip(S, *pPkg, c, std::fmod(std::fmod(Time, La) / La * Lb, Lb), bMirror, Pb, m_AnimScratch))
                    { wAcc += w; xanimation::Blend(m_AnimPose, Pb, w / wAcc, Mix); m_AnimPose = Mix; }
                }
            }
            if (Entity == 0) { xanimation::ComputeBoneWorlds(S.view(), bClip ? m_AnimPose : S.m_Rest, Out); m_pAnimUsed = bClip ? &m_AnimPose : &S.m_Rest; return; }
            if (!bClip) m_AnimPose = S.m_Rest;
            // (the incoming clip one frame earlier: its own velocity at the switch - without it the inertializer took the new source as standing
            // still, the old pose's velocity was ADDED to the new one's and every matcher jump moved the bones about twice as fast for the
            // blend's first frames: 7-13 m/s pose pops within 0.1 s of a jump, 39 of 56 in a Lesson 5 course, 2026-12-21)
            // (a motion space's source is the two loops blended: its velocity too - from the first loop alone, a jump into or within the space
            // eased from the wrong velocity: pops at 1-3 per skill on leap, leap2, tip and turn_180 with the walk<->run space, 2026-12-21)
            const auto NewPrev = [&](float Dt, xanimation::pose& Q) noexcept
            {
                if (bClip && Dt > 0 && Time < Dt && !pPkg->getClips()[std::size_t(iClip)].m_bLoop)
                {   // (a clip played once has nothing before its start: its speed there is the one it sets off with, so the frame before is the pose
                    // carried back by the next Dt - held at the first frame it read as standing still, and the old pose's speed was added to the new's)
                    if (!xanimation::SampleClip(S, *pPkg, iClip, Time + Dt, bMirror, Q, m_AnimScratch) || Q.count() != m_AnimPose.count()) return false;
                    for (int i = 0; i < Q.count(); ++i)
                    {
                        Q.m_Position[std::size_t(i)] = m_AnimPose.m_Position[std::size_t(i)] * 2.0f - Q.m_Position[std::size_t(i)];
                        Q.m_Rotation[std::size_t(i)] = (Q.m_Rotation[std::size_t(i)] * m_AnimPose.m_Rotation[std::size_t(i)].InverseCopy()).InverseCopy() * m_AnimPose.m_Rotation[std::size_t(i)];
                    }
                    return true;
                }
                if (!(bClip && Dt > 0 && xanimation::SampleClip(S, *pPkg, iClip, Time - Dt, bMirror, Q, m_AnimScratch))) return false;
                if (m_pOverlayAnim && m_pOverlayAnim->m_SpaceB >= 0 && m_pOverlayAnim->m_Clip == iClip && m_pOverlayAnim->m_Time == Time && m_pOverlayAnim->m_SpaceB < int(pPkg->getClips().size()))
                {
                    const auto& Ca = pPkg->getClips()[std::size_t(iClip)]; const auto& Cb = pPkg->getClips()[std::size_t(m_pOverlayAnim->m_SpaceB)];
                    const float La = Ca.m_FPS > 0 ? float(Ca.m_nFrames) / float(Ca.m_FPS) : 0.0f, Lb = Cb.m_FPS > 0 ? float(Cb.m_nFrames) / float(Cb.m_FPS) : 0.0f;
                    thread_local xanimation::pose Qb, QMix;
                    if (La > 0 && Lb > 0 && xanimation::SampleClip(S, *pPkg, m_pOverlayAnim->m_SpaceB, std::fmod((Time - Dt) / La * Lb + m_pOverlayAnim->m_SpaceOff + 2 * Lb, Lb), bMirror, Qb, m_AnimScratch))
                    { xanimation::Blend(Q, Qb, m_pOverlayAnim->m_SpaceW, QMix); Q = QMix; }
                }
                return true;
            };
            CrossFade(S, Skel, Entity, bClip ? pPkg : nullptr, iClip, Time, bMirror, bClip ? (std::uint64_t(reinterpret_cast<std::uintptr_t>(pPkg)) * 1000003u + std::uint64_t(iClip) * 2 + (bMirror ? 1 : 0) + std::uint64_t(Jumps) * 0x9E3779B97F4A7C15ull) : 1, m_AnimPose);
            Transition(Entity, bClip ? (std::uint64_t(reinterpret_cast<std::uintptr_t>(pPkg)) * 1000003u + std::uint64_t(iClip) * 2 + (bMirror ? 1 : 0) + std::uint64_t(Jumps) * 0x9E3779B97F4A7C15ull) : 1, &Skel, BlendTime, m_AnimPose, NewPrev);
            // KU3 step 1 (areas/animation/plans/fixup_stack_as_data.md): the fix-ups run from an ordered stack - the built-in one is exactly the order
            // they always ran in (equivalence first); a recipe resource will give another order and several instances (step 2)
            const bool bDown = RestWhileDown(Entity);
            // (it sits on another's back: that has its hips and legs; what steps, finds the ground or holds feet has nothing to do, and remembers nothing for when it stands again)
            const auto Si = m_Sh.m_Sits.find(Entity); const bool bSits = !bDown && Si != m_Sh.m_Sits.end() && Si->second.m_pBack && Si->second.m_pRig;
            if (bSits) { const auto& X = Si->second; xanimation::ride_params Pm; Pm.m_Rise = X.m_Rise; Pm.m_Stand = X.m_Stand; Pm.m_StandOff = X.m_StandOff; Pm.m_Hold = X.m_Hold; Pm.m_HoldOut = X.m_HoldOut; Pm.m_HoldAt = X.m_HoldAt; Pm.m_HoldLeft = X.m_HoldLeft; Pm.m_Lean = X.m_Lean; Pm.m_bCalm = X.m_bCalm; Pm.m_Calm = X.m_Calm; // (on its way up it begins with the pose it was drawn in: the clip's own was a foot 20 cm away, its last step was not over)
                if (X.m_pWay && X.m_pStood && X.m_pStood->count() == m_AnimPose.count()) { const float k = std::max(X.m_Left, xanimation::mount_way::Ease(X.m_WayT / X.m_pWay->m_TEnd)); for (std::size_t b = 0; b < m_AnimPose.m_Rotation.size(); ++b) { m_AnimPose.m_Rotation[b] = X.m_pStood->m_Rotation[b].SlerpAccurate(m_AnimPose.m_Rotation[b], k).NormalizeCopy(); m_AnimPose.m_Position[b] = X.m_pStood->m_Position[b] + (m_AnimPose.m_Position[b] - X.m_pStood->m_Position[b]) * k; } }
                if (X.m_pWay) (void)xanimation::MountOn(S.view(), *X.m_pRig, m_AnimPose, *X.m_pWay, X.m_WayT, X.m_Seat, X.m_Tilt, *X.m_pBack, X.m_Scale, Pm); else (void)xanimation::SitOn(S.view(), *X.m_pRig, m_AnimPose, X.m_Seat, X.m_Tilt, *X.m_pBack, X.m_Scale, 1, Pm); auto& Tr = m_Tracks[Entity]; Tr.m_GroundHips = {}; Tr.m_GroundLack = {}; Tr.m_GroundDid = {}; Tr.m_Lock = {}; Tr.m_LegWas.clear(); Tr.m_LegClipWas.clear(); Tr.m_LegFade = 0; Tr.m_Give = {}; Tr.m_Lean = {}; Tr.m_bLeanPos = false; }
            for (const fixup F : m_Stack.empty() ? std::span<const fixup>(builtin_stack_v) : std::span<const fixup>(m_Stack))
            {
                if (bDown && (F == fixup::LEAN || F == fixup::AIM || F == fixup::STABILIZE || F == fixup::TRAIL || F == fixup::SPRINGS)) continue;
                if (bSits && (F == fixup::WARP || F == fixup::GROUND || F == fixup::FOOT_LOCK || F == fixup::LEAN)) continue;
                switch (F)
                {
                case fixup::OVERLAY:
                            if (bClip && m_pOverlayAnim) ApplyOverlaySlot(Skel, S, *pPkg, Entity, *m_pOverlayAnim);     // (S1: after the blend, before the fix-ups: warping and the feet see the overlaid pose)
                    break;
                case fixup::WARP:
                            if (bClip)                     // (after the blend: the blend's poses stay the clip's own)
                            {   // (at a change of clip the warp goes over in the fade's time: a walk started by a turn took its 9 degrees in the first frame, every joint of the legs 4-5 cm)
                                auto& Tr = m_Tracks[Entity]; xanimation::warp_params Wp; if (pWarp) Wp = *pWarp;
                                static const bool s_Whole = [] { const char* e = xlionrender::Env("XLION_ANIM_ACT_WHOLE"); return !(e && *e == '0'); }();
                                // (an action: a roll's legs were turned 22 degrees off its body, upside down, and stretched by a third. Eased by its own clock: the action is
                                // flagged a frame before its clip plays, and the chest took 41 degrees in that frame, a hand 19 cm)
                                { const bool bWhole = s_Whole && m_pSpringAnim && m_pSpringAnim->m_bOneShot && !m_pSpringAnim->m_bTip; const float St = Tr.m_PoseDt < 0 ? 1.0f : Tr.m_PoseDt / 0.3f; Tr.m_Whole = std::clamp(Tr.m_Whole + (bWhole ? St : -St), 0.0f, 1.0f); }
                                if (const float w = FadeWeight(Tr.m_WarpAge, true); w < 1) { const auto& Wf = Tr.m_WarpFrom; if (!Wp.active()) Wp.m_Dir = Wf.m_Dir; Wp.m_Angle = xanimation::FadeBend(Wf.m_Angle, Wp.m_Angle, w, Tr.m_WarpAge <= 0, Tr.m_WarpGap); Wp.m_Stride = Wf.m_Stride + (Wp.m_Stride - Wf.m_Stride) * w; Wp.m_Back = Wf.m_Back + (Wp.m_Back - Wf.m_Back) * w; Wp.m_Lead = Wf.m_Lead + (Wp.m_Lead - Wf.m_Lead) * w; }
                                Wp.m_Whole = Tr.m_Whole * Tr.m_Whole * (3 - 2 * Tr.m_Whole);
                                Tr.m_WarpNow = Wp;
                                // (which feet stand: by how high the clip has them over the floor, all of it gone at a fifth of the leg. At a twelfth the hips came up 4 cm in one frame)
                                static const bool s_Free = [] { const char* e = xlionrender::Env("XLION_ANIM_WARP_FREE"); return !(e && *e == '0'); }();
                                const std::size_t nLeg = S.m_Warp.m_Legs.size(); std::array<float, 8> On; const bool bOn = s_Free && Wp.active() && nLeg == 2 && S.m_FootHeights.size() >= nLeg;      // ponytail: two legs only. Whether it is better on four is not known: a fox's jolts differ as much between two recordings of the same code
                                if (bOn)
                                {
                                    thread_local xanimation::details::rigid_worlds Ws; xanimation::details::Worlds(S.view(), m_AnimPose, Ws);
                                    for (std::size_t l = 0; l < nLeg; ++l)
                                    {
                                        const auto& G = S.m_Warp.m_Legs[l]; const float Leg = (Ws.m_P[std::size_t(G.m_Calf)] - Ws.m_P[std::size_t(G.m_Thigh)]).Length() + (Ws.m_P[std::size_t(G.m_Foot)] - Ws.m_P[std::size_t(G.m_Calf)]).Length();
                                        float C = Ws.m_P[std::size_t(G.m_Foot)].m_Y - S.m_FootHeights[l];
                                        if (S.m_FootHeights.size() >= 2 * nLeg && S.m_FootHeights[nLeg + l] >= 0) if (const int b = xanimation::BallOf(S.view(), G); b >= 0) { const float Cb = Ws.m_P[std::size_t(b)].m_Y - S.m_FootHeights[nLeg + l]; C = G.m_bToes ? Cb : std::min(C, Cb); }
                                        const float x = std::clamp(C / std::max(1e-3f, Leg / 5), 0.0f, 1.0f); On[l] = 1 - x * x * (3 - 2 * x);
                                    }
                                }
                                // (an animal's back goes with its steps, before the warp: it reads the legs as the clip and the blend have them. An action has its own back)
                                { xanimation::live_back_params Lb; Lb.m_Amount = xlionrender::LiveBackAmount() * (1 - Wp.m_Whole); Lb.m_Sway = xlionrender::Sway() > 0 ? xlionrender::Sway() : xanimation::SwayOf(S.m_Warp) * ((1 + 4 * Tr.m_Lively) / 3); xanimation::LiveBack(S.view(), S.m_Warp, m_AnimPose, Lb, Entity ? &Tr.m_LiveBack : nullptr, Tr.m_PoseDt); }
                                if (Entity && !S.m_Tail.empty()) { auto& Tw = m_Tracks[Entity]; Tw.m_TowTurn = 0; if (Wp.active()) { xanimation::details::rigid_worlds Wt; xanimation::details::Worlds(S.view(), m_AnimPose, Wt); Tw.m_TowTurn = xanimation::details::HipsTurn(S.m_Warp, Wp, Wt); } }
                                // (in a turn each foot of an animal steps the way its own place goes. An action has its own steps)
                                const xanimation::turn_steps* pTurn = nullptr;
                                if (Entity && pL2W && m_pSpringAnim && S.m_Warp.m_Level > 0 && xlionrender::TurnSteps())
                                {
                                    thread_local xanimation::details::rigid_worlds Ws; xanimation::details::Worlds(S.view(), m_AnimPose, Ws); const auto Fw = pL2W->ExtractRotation().NormalizeSafeCopy() * xmath::fvec3(0, 0, 1);
                                    const float Travel = m_pSpringAnim->m_ClipVel.Dot(Wp.m_Dir) / (std::max(0.02f, Wp.m_Stride) * std::max(1e-6f, pL2W->ExtractScale().m_X)) * (1 - Wp.m_Whole);
                                    const float Of = 1 / std::max(1e-6f, std::hypot(Fw.m_X, Fw.m_Z) * pL2W->ExtractScale().m_X); const xmath::fvec3 Sw((Fw.m_Z * Tr.m_Swing.m_X - Fw.m_X * Tr.m_Swing.m_Z) * Of, 0, (Fw.m_X * Tr.m_Swing.m_X + Fw.m_Z * Tr.m_Swing.m_Z) * Of);
                                    pTurn = &xanimation::StepsInTurn(m_Tracks[Entity].m_TurnSteps, S.m_Warp, Wp, Ws, std::atan2(Fw.m_X, Fw.m_Z), Travel, Tr.m_PoseDt, Sw);
                                }
                                if (Wp.active() || pTurn) xanimation::WarpPose(S.view(), S.m_Warp, m_AnimPose, Wp, bOn ? std::span<const float>(On.data(), nLeg) : std::span<const float>(), pTurn);
                            }
                    break;
                case fixup::GROUND:
                            if (bClip && Ground.size() == S.m_Warp.m_Legs.size() && !Ground.empty()) { xanimation::ground_params Gp; Gp.m_pHips = Entity ? &m_Tracks[Entity].m_GroundHips : nullptr; Gp.m_pLack = Entity && xlionrender::SoftLack() ? &m_Tracks[Entity].m_GroundLack : nullptr; Gp.m_pCarry = Entity && xlionrender::CarriesRise() ? &m_Tracks[Entity].m_GroundCarry : nullptr; Gp.m_pTilt = Entity && xlionrender::CarriesRise() ? &m_Tracks[Entity].m_GroundTilt : nullptr; Gp.m_Dt = m_GameDt >= 0 ? std::min(m_GameDt, 0.1f) : 1.0f / 60.0f;
                                if (Gp.m_pCarry)      // (told the body as it is drawn, in the picture it is drawn in: told the game's own a picture earlier or later, the hips answered the crest a picture late and it kicked twice)
                                { if (pL2W) Gp.m_Body = pL2W->ExtractPosition().m_Y / std::max(1e-6f, pL2W->ExtractScale().m_Y); if (!pL2W || !m_pSpringAnim || m_pSpringAnim->m_bAirNow || m_pSpringAnim->m_bTrav || m_pSpringAnim->m_bDown) { m_Tracks[Entity].m_GroundCarry.Off(); m_Tracks[Entity].m_GroundTilt.Off(); Gp.m_pCarry = Gp.m_pTilt = nullptr; } }
                                const auto Gr = xanimation::FitGround(S.view(), S.m_Warp, m_AnimPose, Ground, S.m_FootHeights, Gp); if (Entity) m_Tracks[Entity].m_GroundDid = { Gr.m_Hips, Gr.m_LackAsk, Gr.m_Lack }; if (Entity) { auto& Tk = m_Tracks[Entity]; Tk.m_GroundPitch = Gr.m_Pitch; Tk.m_GroundUnder.clear(); if (Gr.m_Pitch != 0 || Gr.m_Hips != 0) for (std::size_t i = 0; i < Ground.size(); ++i) if (Ground[i].m_bHit) Tk.m_GroundUnder.push_back({ float(S.m_Warp.m_Legs[i].m_Foot), Ground[i].m_Height }); } }
                            else if (Entity) { auto& Tk = m_Tracks[Entity]; Tk.m_GroundHips = {}; Tk.m_GroundLack = {}; Tk.m_GroundCarry.Off(); Tk.m_GroundTilt.Off(); Tk.m_GroundDid = {}; Tk.m_GroundPitch = 0; Tk.m_GroundUnder.clear(); }
                    break;
                case fixup::FOOT_LOCK:
                            if (bClip && pLockL2W)                     // foot locking: last, on the pose as drawn (per entity: its pins and when it was last drawn)
                            {
                                auto& Tr = m_Tracks[Entity];
                                Tr.m_LegClip.clear(); for (const auto& L : S.m_Warp.m_Legs) for (const int b : { L.m_Thigh, L.m_Calf, L.m_Foot }) Tr.m_LegClip.push_back(m_AnimPose.m_Rotation[std::size_t(b)]);
                                if (S.m_Warp.m_Hips >= 0) Tr.m_HipClip = m_AnimPose.m_Position[std::size_t(S.m_Warp.m_Hips)];
                                const auto Now = std::chrono::steady_clock::now();
                                const float Dt = Tr.m_LockT.time_since_epoch().count() ? Elapsed(Tr.m_LockT, Now) : 0.0f;
                                Tr.m_LockT = Now;
                                const float Blow = m_pSpringAnim ? BlowOf(S, Tr, *m_pSpringAnim, *pLockL2W, Dt) : 0.0f;
                                // (FEET CARRY HIM ONLY WHEN THE HIPS ARE UP: lying, rolling or on hands and knees a foot on the floor is not a stance - held as one, it folded the
                                // legs of a man getting up. Then nothing is locked, and hands, elbows, feet and knees are only kept out of the floor)
                                const bool bLying = !(m_pSpringAnim && m_pSpringAnim->m_bLowClip) && OffHisFeet(Skel, S, Tr), bOff = bLying || bDown || (m_pSpringAnim && m_pSpringAnim->m_bAirNow && m_pSpringAnim->m_AirPart != animation::air_part::NONE); if (bOff) { Tr.m_Lock = {}; CarryLegs(S, Tr, Entity, bOff, Dt); GiveLegs(Skel, S, Tr, Blow, Dt); break; }
                                // (through a transition's blend a planted foot is held farther: the blend moves the pose's foot between two clips while the body
                                // goes on, and at the usual 25 cm the lock let go mid-blend - SoccerAnim's feet slid ~125 cm/s around matching jumps)
                                xanimation::foot_lock_params LockPm; { static const float s_Long = [] { const char* e = xlionrender::Env("XLION_LEG_LETGO"); return e && *e ? float(std::atof(e)) : 0.95f; }(); LockPm.m_LetLong = s_Long; }
                                { static const bool s_Ball = [] { const char* e = xlionrender::Env("XLION_BALL_HOLD"); return !(e && *e == '0'); }(); LockPm.m_bBallHold = s_Ball; }
                                if (Tr.m_In.m_bActive || !Tr.m_Fade.empty()) LockPm.m_MaxPull = 0.6f;
                                // (a foot that still moves as the clip puts it down slides to a stand over at most this far, and is caught only once it is slow enough for that)
                                { static const float s_Brake = [] { const char* e = xlionrender::Env("XLION_ANIM_BRAKE"); return e && *e ? float(std::atof(e)) : 0.05f; }(); LockPm.m_BrakeDist = s_Brake; LockPm.m_BrakeHalf = 0.03f; }
                                { static const bool s_Ease = [] { const char* e = xlionrender::Env("XLION_ANIM_EASEENGAGE"); return e && *e == '1'; }(); LockPm.m_bEaseEngage = s_Ease; }   // (E71 experiment)
                                if (m_pSpringAnim && m_pSpringAnim->m_bFootSteps) LockPm.m_StepAt = 0.12f;      // (KS5: model units; Lilly's metres)
                                if (xlionrender::FeelOff() & xlioncore::game::feel_off_settle) LockPm.m_bSettle = false;        // (the feel switch: the stop planner's settle steps off)
                                if (xlionrender::FeelOff() & xlioncore::game::feel_off_soft_ik) LockPm.m_bSoftOff = true;       // (and the soft reach - eased out, no pop of its own)
                                { static const float s_StepAt = [] { const char* e = xlionrender::Env("XLION_ANIM_STEPAT"); return e && *e ? float(std::atof(e)) : -1.0f; }(); if (s_StepAt >= 0) LockPm.m_StepAt = s_StepAt; }   // (E71: LAFAN1 bench, steps at 0.2 m pull: slide p95 ~3.8 cm)
                                // (the clip's own Footstep/Contact events say which feet are down: a foot locks when it lands, however fast the body goes - by
                                // world speed alone a foot that landed while the body moved never locked; clips without such events keep the speed test)
                                std::array<std::uint8_t, 8> Down{}; std::size_t nDown = 0;
                                // (a paused clip is a standing pose: its events say nothing about which feet are down now - the speed test decides; KS5's turn on
                                // the spot found it: paused on a frame between steps, no foot ever locked)
                                // (a MIRRORED clip's events name the other side's foot: this leg's foot is drawn from its mirror partner, so that partner's events
                                // are its contacts. Before 2026-12-21 a mirrored clip's events were skipped and the speed test never locked a running foot:
                                // SmokeTests rig R2d, Run_Forward mirrored - its left contacts slid 55 cm/s unlocked, the tail of the skate p90)
                                const auto EvFoot = [&](std::size_t l) { const int f = S.m_Warp.m_Legs[l].m_Foot; return bMirror && f >= 0 && std::size_t(f) < S.m_Mirror.m_Bones.size() && S.m_Mirror.m_Bones[std::size_t(f)].m_Src >= 0 ? int(S.m_Mirror.m_Bones[std::size_t(f)].m_Src) : f; };
                                if (m_pSpringAnim == nullptr || m_pSpringAnim->m_bPlaying)
                                {
                                    const auto Ev = pPkg->getClipEvents(iClip);
                                    bool bAny = false;
                                    for (const auto& E : Ev) bAny |= E.m_Kind == xanim_package::event_kind::FOOTSTEP || E.m_Kind == xanim_package::event_kind::CONTACT;
                                    if (bAny) for (; nDown < S.m_Warp.m_Legs.size() && nDown < Down.size(); ++nDown)
                                        for (const auto& E : Ev)
                                            if (E.m_iBone == EvFoot(nDown) && (E.m_Kind == xanim_package::event_kind::FOOTSTEP || E.m_Kind == xanim_package::event_kind::CONTACT)
                                                && Time >= E.m_Time && Time <= E.m_Time + E.m_Duration) Down[nDown] = 1;
                                }
                                // (a motion space: a foot is down only when BOTH loops have it down at their phases - one sample planting while the other
                                // swings slides in the blend, the lock pinned it and let go 26-31 cm off: MM-20)
                                if (nDown && m_pOverlayAnim && m_pOverlayAnim->m_SpaceB >= 0 && m_pOverlayAnim->m_Clip == iClip && m_pOverlayAnim->m_SpaceB < int(pPkg->getClips().size()))
                                {
                                    const auto& Ca = pPkg->getClips()[std::size_t(iClip)]; const auto& Cb = pPkg->getClips()[std::size_t(m_pOverlayAnim->m_SpaceB)];
                                    const float La = Ca.m_FPS > 0 ? float(Ca.m_nFrames) / float(Ca.m_FPS) : 0.0f, Lb = Cb.m_FPS > 0 ? float(Cb.m_nFrames) / float(Cb.m_FPS) : 0.0f;
                                    const auto EvB = pPkg->getClipEvents(m_pOverlayAnim->m_SpaceB); bool bAnyB = false;
                                    for (const auto& E : EvB) bAnyB |= E.m_Kind == xanim_package::event_kind::FOOTSTEP || E.m_Kind == xanim_package::event_kind::CONTACT;
                                    if (La > 0 && Lb > 0 && bAnyB)
                                    {
                                        const float Tb = std::fmod(Time / La * Lb + m_pOverlayAnim->m_SpaceOff + 2 * Lb, Lb);
                                        for (std::size_t l = 0; l < nDown; ++l)
                                        {
                                            bool bB = false;
                                            for (const auto& E : EvB) if (E.m_iBone == EvFoot(l) && (E.m_Kind == xanim_package::event_kind::FOOTSTEP || E.m_Kind == xanim_package::event_kind::CONTACT) && Tb >= E.m_Time && Tb <= E.m_Time + E.m_Duration) bB = true;
                                            Down[l] = Down[l] && bB;
                                        }
                                    }
                                }
                                // (SOON: the clip plants it again within 0.15 s: a planted foot stays where it is. A change of clip mid-stance let it go for the two frames
                                // before the new clip's contact and flung it 60 cm along the floor at 8 m/s; gaps of a few frames in a turn's contacts made it twitch)
                                if (!(m_pOverlayAnim && m_pOverlayAnim->m_SpaceB >= 0)) for (std::size_t l = 0; l < nDown; ++l) if (!Down[l])
                                    for (const auto& E : pPkg->getClipEvents(iClip)) if (E.m_iBone == EvFoot(l) && (E.m_Kind == xanim_package::event_kind::FOOTSTEP || E.m_Kind == xanim_package::event_kind::CONTACT) && E.m_Time > Time && E.m_Time < Time + 0.15f) Down[l] = 2;
                                // (a cross-fade: a foot is down when the clips that make most of its leg have it down. By the new clip alone a foot still swinging
                                // in the old one was pinned the moment the fade began)
                                if (nDown && !Tr.m_Fade.empty())
                                {
                                    const auto& L = Tr.m_Fade.back(); const float w = FadeWeight(Tr.m_FadeNow.m_Age, true, Tr.m_FadeNow.m_T);
                                    const auto Marked = [&](int Clip, float T, int Bone) { int n = 0; for (const auto& E : pPkg->getClipEvents(Clip)) if (E.m_Kind == xanim_package::event_kind::FOOTSTEP || E.m_Kind == xanim_package::event_kind::CONTACT) { if (E.m_iBone == Bone && T >= E.m_Time && T <= E.m_Time + E.m_Duration) return 1; n = -1; } return n; };     // (1: down, -1: the clip has marks, none now, 0: it has none)
                                    // (the old one a walk and a run mixed: down where both have it down, as above. By the walk alone the run's foot, 40 cm up behind him, was taken for standing as he stopped)
                                    float Tb = -1; if (L.m_SpaceB >= 0 && L.m_SpaceB < int(pPkg->getClips().size())) { const auto Len = [&](int c) { const auto& C = pPkg->getClips()[std::size_t(c)]; return C.m_FPS > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 0.0f; }; if (const float La = Len(L.m_Clip), Lb = Len(L.m_SpaceB); La > 0 && Lb > 0) Tb = std::fmod(L.m_Time / La * Lb + L.m_SpaceOff + 2 * Lb, Lb); }
                                    for (std::size_t l = 0; l < nDown; ++l)
                                    {
                                        const int f = S.m_Warp.m_Legs[l].m_Foot, fo = L.m_bMirror && f >= 0 && std::size_t(f) < S.m_Mirror.m_Bones.size() && S.m_Mirror.m_Bones[std::size_t(f)].m_Src >= 0 ? int(S.m_Mirror.m_Bones[std::size_t(f)].m_Src) : f;
                                        const bool bOld = L.m_Out > 0 ? Down[l] != 0 : Marked(L.m_Clip, L.m_Time, fo) == 1 && (Tb < 0 || Marked(L.m_SpaceB, Tb, fo) >= 0);
                                        // (only the old clip has it down: then it is that clip's floor the foot is held over. By the new one's, which has it higher still, a foot 27 cm up was
                                        // taken for standing, 2026-12-24)
                                        if (!Down[l] && l < Tr.m_nFadeHeld) Tr.m_FadeHeld[l] = Tr.m_FadeHeldOld[l];
                                        if ((Down[l] ? w : 0.0f) + (bOld ? 1 - w : 0.0f) < 0.5f) Down[l] = 0; else if (!Down[l]) Down[l] = nDown == 2 ? 3 : 1;      // (3: only the clip he leaves has it down: held, but not until its leg is straight)
                                    }
                                }
                                // (the blend's hold on each foot, model space: the settle plans against the pose the blend is going to)
                                std::array<xmath::fvec3, 8> BlendOff{}; std::array<float, 8> ToeOff{}; std::size_t nOff = 0;
                                if (Tr.m_bInPair && Tr.m_In.m_bActive && Tr.m_InPre.count() == m_AnimPose.count() && Tr.m_InPost.count() == m_AnimPose.count())
                                {
                                    thread_local xanimation::details::rigid_worlds Wa, Wb;
                                    xanimation::details::Worlds(S.view(), Tr.m_InPre, Wa); xanimation::details::Worlds(S.view(), Tr.m_InPost, Wb);
                                    for (; nOff < S.m_Warp.m_Legs.size() && nOff < BlendOff.size(); ++nOff) { const int f = S.m_Warp.m_Legs[nOff].m_Foot; BlendOff[nOff] = Wb.m_P[f] - Wa.m_P[f]; ToeOff[nOff] = BlendOff[nOff].m_Y;
                                        const auto Par = S.view().m_Parent; for (std::size_t b = std::size_t(f) + 1; b < Par.size(); ++b) if (Par[b] == f) { ToeOff[nOff] = Wb.m_P[b].m_Y - Wa.m_P[b].m_Y; break; } }      // (its toe: the foot's first child, as LockFeet's)
                                }
                                // (THE STANCE: standing, nothing asked, in a clip that is not itself a stand (a stop, a turn's end): the feet go to where the package's
                                // idle has them - the looped clip whose root moves least, as rest is found elsewhere)
                                std::array<xmath::fvec3, 8> Stance{}; std::size_t nStance = 0;
                                if (const auto* pA = m_pSpringAnim; pA && pA->m_bMatching && !pA->m_bTrav && !pA->m_bPair && S.m_Warp.m_Legs.size() <= Stance.size())
                                {
                                    const auto Clips = pPkg->getClips(); const auto Still = [&](int c) { return Clips[std::size_t(c)].m_bLoop ? xanimation::ClipVelocity(*pPkg, c).Length() : 1e9f; };
                                    if (Tr.m_pStancePkg != pPkg)
                                    {
                                        Tr.m_pStancePkg = pPkg; Tr.m_StanceClip = -1; float Best = 0.05f;
                                        for (int c = 0; c < int(Clips.size()); ++c) if (const float V = Still(c); V < Best - 1e-3f) { Best = V; Tr.m_StanceClip = c; }
                                        for (int m = 0; m < 2 && Tr.m_StanceClip >= 0; ++m)
                                        {
                                            thread_local xanimation::pose Ps; thread_local xanimation::details::rigid_worlds Ws;
                                            if (!xanimation::SampleClip(S, *pPkg, Tr.m_StanceClip, 0, m == 1, Ps, m_AnimScratch)) { Tr.m_StanceClip = -1; break; }
                                            xanimation::details::Worlds(S.view(), Ps, Ws);
                                            for (std::size_t l = 0; l < S.m_Warp.m_Legs.size(); ++l) Tr.m_Stance[std::size_t(m)][l] = Ws.m_P[std::size_t(S.m_Warp.m_Legs[l].m_Foot)];
                                        }
                                    }
                                    // (and never much closer than the idle's, in a turn on the spot, a blow, a stop)
                                    if (const bool bAct = pA->m_bOneShot && !pA->m_bTip && pA->m_Fight == animation::fight::NONE; Tr.m_StanceClip >= 0 && !bAct && S.m_Warp.m_Legs.size() == 2) LockPm.m_MinWide = 0.7f * std::fabs(Tr.m_Stance[0][0].m_X - Tr.m_Stance[0][1].m_X);
                                    if (Tr.m_StanceClip >= 0 && !pA->m_bOneShot && !pA->m_bTip && pA->m_Fight == animation::fight::NONE && pA->m_Move.LengthSq() < 0.01f && pA->m_Ask.LengthSq() < 0.01f && Tr.m_Lock.m_YawRate < 0.3f && Still(iClip) > 0.05f) { Stance = Tr.m_Stance[bMirror ? 1 : 0]; nStance = S.m_Warp.m_Legs.size(); }
                                }
                                if (const auto* pA = m_pSpringAnim; pA && (pA->m_Ask.LengthSq() > 0.01f || pA->m_Move.LengthSq() > 0.01f || (pA->m_bOneShot && pA->m_ReturnClip >= 0) || pA->m_bTip || pA->m_bTrav)) LockPm.m_bMoving = true;
                                const int nStepsBefore = Tr.m_Lock.m_nSteps, nUncrossBefore = Tr.m_Lock.m_nUncross;
                                xanimation::LockFeet(S.view(), S.m_Warp, m_AnimPose, pLockL2W->ExtractPosition(), pLockL2W->ExtractRotation().NormalizeSafeCopy(), pLockL2W->ExtractScale(), S.m_FootHeights, Dt, Tr.m_Lock, LockPm
                                                    , std::span<const std::uint8_t>(Down.data(), nDown), std::span<const xmath::fvec3>(BlendOff.data(), nOff), std::span<const xmath::fvec3>(Stance.data(), nStance), std::span<const float>(ToeOff.data(), nOff), std::span<const float>(Tr.m_FadeHeld.data(), Tr.m_nFadeHeld));
                                if (Tr.m_Lock.m_nSteps != nStepsBefore) { char Why[96] = ""; if (Tr.m_Lock.m_nUncross != nUncrossBefore) std::snprintf(Why, sizeof(Why), " (uncross: %.2f from the pose, %.2f past the other foot)", Tr.m_Lock.m_UncrossErr, Tr.m_Lock.m_UncrossPast);
                                    std::printf("[AnimSteps] entity %llu: step %d%s%c", (unsigned long long)Entity, Tr.m_Lock.m_nSteps, Why, 10); std::fflush(stdout); }
                                CarryLegs(S, Tr, Entity, bOff, Dt);
                                GiveLegs(Skel, S, Tr, Blow, Dt);
                            }
                            if (bClip && xlionrender::LegsPart()) { std::span<float> Turned; float PartDt = 0; if (Entity && xlionrender::PartPaced()) { auto& Pt = m_Tracks[Entity]; Pt.m_Parted.resize(S.m_Warp.m_Legs.size()); Turned = Pt.m_Parted; PartDt = Pt.m_PoseDt < 0 ? 1.0f : Pt.m_PoseDt; } xanimation::PartLegs(S.view(), S.m_Warp, m_AnimPose, Turned, PartDt); }        // (an animal's legs, once the feet are where they stay)
                    break;
                case fixup::LEAN:
                            if (m_pSpringAnim && pL2W && m_pSpringAnim->m_LeanAmount > 0) ApplyLeanTo(Skel, S, Entity, *m_pSpringAnim, *pL2W);
                            if (m_pSpringAnim && pL2W && m_pSpringAnim->m_FlinchSerial) ApplyFlinch(Skel, S, Entity, *m_pSpringAnim, *pL2W);       // (KN3: with the lean, the same chain)
                            if (m_pSpringAnim && pL2W) ApplyArms(Skel, S, Entity, *m_pSpringAnim, *pL2W);       // (v2 stage 2: balance arms, after the spine moved)
                    break;
                case fixup::AIM:
                            if (bClip && pL2W && m_pSpringAnim && ApplyAimPoses(Skel, S, *pPkg, Entity, *m_pSpringAnim, *pL2W, LookAt, LookAtWeight)) break;
                            if (bClip && pL2W && S.m_LookAt.valid())  // look-at: after the feet (the chain is above the hips), toward a world point in the entity's frame
                            {
                                auto& Tr = m_Tracks[Entity];
                                const bool bAhead = LookAtWeight <= 0 && Tr.m_HipsUp > 0.8f && m_pSpringAnim && m_pSpringAnim->m_bLookAhead && m_pSpringAnim->m_Fight == animation::fight::NONE && !m_pSpringAnim->m_bPair && !(xlionrender::FeelOff() & xlioncore::game::feel_off_look_ahead);     // (look first: the intent's yaw. On his feet: on hands and knees the turned chest took a hand off the floor)
                                if (!bAhead) Tr.m_bAheadBody = false;        // (what the body turned while the head looked at something is not taken off it after: the head jumped by as much, 2026-12-25)
                                if (LookAtWeight > 0 || Tr.m_Look.m_W > 0 || bAhead)
                                {
                                    const auto Now = std::chrono::steady_clock::now();
                                    const float Dt = Tr.m_LookT.time_since_epoch().count() ? Elapsed(Tr.m_LookT, Now) : 0.0f;
                                    Tr.m_LookT = Now;
                                    const auto Inv = pL2W->InverseSRT();
                                    // S2: onto another bone (the spine turns it) and/or from angles; the head's chain otherwise
                                    const auto* pChain = &S.m_LookAt;
                                    if (m_pSpringAnim && !m_pSpringAnim->m_AimBone.empty())
                                    {
                                        if (Tr.m_AimBone != m_pSpringAnim->m_AimBone || (Tr.m_AimAxis - m_pSpringAnim->m_AimAxis).LengthSq() > 0)
                                        {
                                            Tr.m_AimBone = m_pSpringAnim->m_AimBone; Tr.m_AimAxis = m_pSpringAnim->m_AimAxis;
                                            const auto Ro = Skel.getRoles();
                                            Tr.m_AimChain = xanimation::FindAimChain(S.view(), Ro, S.m_LookAt, S.m_Rest, Skel.findBoneIndex(xstrtool::CRC32(Tr.m_AimBone)), Tr.m_AimAxis);
                                            std::printf("[AnimAim] entity %llu: aiming %s (axis %.2f %.2f %.2f) with %zu spine bones%s%c", (unsigned long long)Entity, Tr.m_AimBone.c_str(), Tr.m_AimAxis.m_X, Tr.m_AimAxis.m_Y, Tr.m_AimAxis.m_Z
                                                , Tr.m_AimChain.m_Bones.size(), Tr.m_AimChain.valid() ? "" : ": NO such bone or no spine - the head aims instead", 10);
                                            std::fflush(stdout);
                                        }
                                        if (Tr.m_AimChain.valid()) pChain = &Tr.m_AimChain;
                                    }
                                    if (bAhead)
                                    {   // (quick: the head is there in ~0.1 s; weight 0 when there is nothing to look at - the clip's own head comes back)
                                        xanimation::look_at_params Lp; Lp.m_EaseTime = 0.06f; if (xlionrender::HeadPace()) Lp.m_MostSpeed = 10.5f;      // (600 deg/s: chosen by us, what our other looks reach)
                                       
                                        const float Yw = m_pSpringAnim->m_AheadYaw; Tr.m_LookCalm = std::max(0.0f, Tr.m_LookCalm - Dt); if (Tr.m_LookCalm > 0 && std::fabs(Yw) <= 0.05f) Lp.m_EaseTime = 0.15f;      // (back from what it looked at, with nowhere to go: no hurry)
                                        {   // (the head eased in the WORLD: as the body turns under it, its angle off the body is taken back by as much - eased
                                            // off the body, it lagged the body's turn and looked ~10 deg past the new direction)
                                            const auto F = pL2W->ExtractRotation() * xmath::fvec3(0, 0, 1); const float By = std::atan2(F.m_X, F.m_Z);
                                            if (Tr.m_bAheadBody && Tr.m_Look.m_bInit) Tr.m_Look.m_Yaw -= std::remainder(By - Tr.m_AheadBody, 6.2831853f);
                                            Tr.m_AheadBody = By; Tr.m_bAheadBody = true;
                                        }
                                        xanimation::LookAtAngles(S.view(), S.m_LookAt, m_AnimPose, Yw, 0.0f, std::fabs(Yw) > 0.05f ? 1.0f : 0.0f, Dt, Tr.m_Look, Lp);
                                    }
                                    else if (Tr.m_LookCalm = 0.8f; m_pSpringAnim && m_pSpringAnim->m_bLookAngles)
                                        xanimation::LookAtAngles(S.view(), *pChain, m_AnimPose, m_pSpringAnim->m_LookYaw * 0.017453293f, m_pSpringAnim->m_LookPitch * 0.017453293f, LookAtWeight, Dt, Tr.m_Look);
                                    else
                                        xanimation::LookAt(S.view(), *pChain, m_AnimPose, Inv * LookAt, LookAtWeight, Dt, Tr.m_Look);
                                    if (pChain != &S.m_LookAt && !m_pSpringAnim->m_bLookAngles)      // (S2's measure: how far the aimed axis is from the target, every 120 frames)
                                    {
                                        xanimation::details::rigid_worlds Wa; xanimation::details::Worlds(S.view(), m_AnimPose, Wa);
                                        const auto Ax = (Wa.m_R[std::size_t(pChain->m_Head)] * Tr.m_AimAxis).NormalizeSafeCopy(), To = (Inv * LookAt - Wa.m_P[std::size_t(pChain->m_Head)]).NormalizeSafeCopy();
                                        Tr.m_AimErr = std::max(Tr.m_AimErr, std::acos(std::clamp(Ax.Dot(To), -1.0f, 1.0f)) * 57.29578f);
                                        if (++Tr.m_AimN % 120 == 0) { std::printf("[AnimAim] entity %llu: %s points %.1f deg from the target at most over 120 frames%c", (unsigned long long)Entity, Tr.m_AimBone.c_str(), Tr.m_AimErr, 10); std::fflush(stdout); Tr.m_AimErr = 0; }
                                    }
                                }
                            }
                    break;
                case fixup::STABILIZE:
                            if (m_pSpringAnim && pL2W && m_pSpringAnim->m_StabilizeWeight > 0 && S.m_LookAt.valid()) ApplyStabilize(S, Entity, *m_pSpringAnim, *pL2W);     // (KN4: after the aim: it eases what the look-at made)
                    break;
                case fixup::BONE_OPS:
                            if (m_pSpringAnim && (!m_pSpringAnim->m_OffsetBone.empty() || !m_pSpringAnim->m_CopyTo.empty())) ApplyBoneOps(Skel, S, Entity, *m_pSpringAnim);
                    break;
                case fixup::TRAIL:
                            if (m_pSpringAnim && pL2W && !m_pSpringAnim->m_TrailFrom.empty() && !m_pSpringAnim->m_TrailTo.empty()) ApplyTrail(Skel, S, Entity, *m_pSpringAnim, *pL2W);
                    break;
                case fixup::SPRINGS:
                            if (Entity && !bDown) if (auto& Tr = m_Tracks[Entity]; Tr.m_Right.on()) { const auto Now = std::chrono::steady_clock::now(); const auto Q = Tr.m_Right.Step(Elapsed(Tr.m_RightT, Now)); Tr.m_RightT = Now; xanimation::TurnWhole(S.view(), m_AnimPose, Q, Tr.m_Right.m_C); }      // (it lets go of a branch, head down, and lands on its feet)
                            if (m_pSpringAnim && pL2W && !S.m_Tail.empty() && Entity && xlionrender::TailTows()) ApplyTow(S, Entity, *pL2W);
                            if (m_pSpringAnim && pL2W && m_pSpringAnim->m_SpringWeight > 0 && (!m_pSpringAnim->m_SpringFrom.empty() || (!S.m_Tail.empty() && xlionrender::TailSwings()))) ApplySprings(Skel, S, Entity, *m_pSpringAnim, *pL2W);
                            if (m_pSpringAnim && pL2W && Entity) ShowMood(S, Entity, !bDown && !m_pSpringAnim->m_bAirNow && !m_pSpringAnim->m_bTrav);
                    break;
                }
            }
            if (m_pSpringAnim && pL2W && Entity && m_pSpringAnim->m_RungSpacing > 0 && !m_pSpringAnim->m_bTrav && !bDown) RungHands(Skel, S, Entity, *m_pSpringAnim, *pL2W);
            if (m_pSpringAnim && pL2W && m_pSpringAnim->m_bTrav) HoldHands(Skel, S, Entity, *m_pSpringAnim, *pL2W);      // (last: whatever moved the body, the hand stays on the edge)
            else if (m_pSpringAnim && pL2W && m_pSpringAnim->m_Fight == animation::fight::STRIKE && m_pSpringAnim->m_FightWith) HoldHands(Skel, S, Entity, *m_pSpringAnim, *pL2W);
            if (bDown) { auto& Tr = m_Tracks[Entity]; Tr.m_Reach = {}; Tr.m_Hold = {}; Tr.m_ReachOut = {}; Tr.m_HoldOut = {}; Tr.m_Mouth = {}; if (!Hangs(Entity)) { Tr.m_TailHold = {}; Tr.m_TailOut = {}; } }      // (fallen: up again, its hand does not come from where it was)
            if (pL2W && (S.m_Reach.valid() || S.m_Mouth.valid()) && !bDown) ReachOut(S, Entity, *pL2W);       // (a hand or a mouth that uses a thing: on whatever the body does)
            if (pL2W && S.m_TailHold.valid() && !bDown) TailOut(S, Entity, *pL2W);       // (after them: a mouth that bows moves the hips)
            const bool bToes = Entity && xlionrender::ToesBend(), bToesOn = bClip && m_pSpringAnim && m_pSpringAnim->m_bFootIK && !m_pSpringAnim->m_bTrav && !m_pSpringAnim->m_bAirNow && !bDown;      // (in the air and on a wall there is no floor: what they were bent goes softly)
            m_pOverlayAnim = nullptr; m_Stack.clear();
            m_pSpringAnim = nullptr;
            if (!S.m_Wrists.empty() && xlionrender::WristAmount() > 0) xanimation::ShareWristTwist(S.view(), S.m_Wrists, S.m_Rest, m_AnimPose, xlionrender::WristAmount());      // (after everything that turns a hand; the hands stay where they are)
            if (Entity && S.m_Warp.m_Level > 0 && xlionrender::LongBodies())
            {
                thread_local xanimation::details::rigid_worlds Wl; xanimation::details::Worlds(S.view(), m_AnimPose, Wl); auto& Tr = m_Tracks[Entity]; const int Hd = S.m_Mouth.valid() ? S.m_Mouth.m_Head : -1; const float Sc = pL2W ? std::max(1e-6f, pL2W->ExtractScale().m_X) : 1.0f;
                Tr.m_Size = S.m_Warp.m_Base.m_Y * Sc;      // (what was measured on people and on a horse is that long; an animal with its hips lower than 1 m has its share of it)
                Tr.m_nSolid = xanimation::LongBody(S.m_Warp, Wl.m_P, Hd, Hd >= 0 ? Wl.m_P[std::size_t(Hd)] + Wl.m_R[std::size_t(Hd)] * S.m_Mouth.m_Mouth : xmath::fvec3(0, 0, 0), 0.4f * std::min(1.0f, Tr.m_Size) / Sc, Tr.m_Solid);
            }
            if (bToes) if (auto& Tt = m_Tracks[Entity]; Tt.m_pToes) if (const auto* pToes = Tt.m_pToes;  pToes->m_Legs.size() == S.m_Warp.m_Legs.size())
            {   // (last of all, for the feet are where they will be drawn: the ball stays, what is ahead of it comes up out of the ground. A shoe made lower than its body's floor stands as low as it was made)
                thread_local xanimation::details::rigid_worlds Wt; xanimation::details::Worlds(S.view(), m_AnimPose, Wt);
                for (std::size_t l = 0; l < pToes->m_Legs.size(); ++l)
                {
                    const auto& Pd = pToes->m_Legs[l]; const int b = S.m_Warp.m_Legs[l].m_Ball; if (b < 0 || Pd.m_At.empty()) continue; const bool bHit = l < Ground.size() && Ground[l].m_bHit; const auto& At = Wt.m_P[std::size_t(b)];
                    (void)xanimation::BendToes(S.view(), b, Pd.m_At, xmath::fvec3(At.m_X, bHit ? Ground[l].m_Height : 0.0f, At.m_Z), bHit ? Ground[l].m_Normal : xmath::fvec3(0, 1, 0), Wt, m_AnimPose, { .m_Over = bToesOn ? std::min(0.0f, Pd.m_Rest) : -1e3f }, l < Tt.m_ToeBent.size() ? &Tt.m_ToeBent[l] : nullptr, Tt.m_PoseDt < 0 ? 1.0f : Tt.m_PoseDt);
                }
            }
            xanimation::ComputeBoneWorlds(S.view(), m_AnimPose, Out); m_pAnimUsed = &m_AnimPose;
        }

        // AIM POSES (motion/xanimation_aim_space.h): the package's clips marked "Aim", measured once. The set makes the upper body, held in the
        // character's frame (the hips sway under it, the aim does not); the spine closes what is left to the target. Eased by the look-at's own state
        std::unordered_map<const void*, xanimation::aim_space>& m_AimSpaces = m_Sh.m_AimSpaces;
        const xanimation::aim_space& AimSpaceOf(const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, const xanim_package::anim_package& Pkg)
        {
            if (const auto It = m_AimSpaces.find(&Pkg); It != m_AimSpaces.end()) return It->second;
            auto& Out = m_AimSpaces[&Pkg]; const auto Ro = Skel.getRoles(); std::vector<int> Hands, Clips; std::vector<xanimation::pose> Poses;
            for (int b = 0; b < int(Ro.size()); ++b) if (Ro[std::size_t(b)] == std::uint8_t(xanimation::bone_slot::HAND)) Hands.push_back(b);
            static const std::uint32_t Aim = xstrtool::CRC32("Aim");
            for (int c = 0; c < int(Pkg.getClips().size()); ++c)
                for (const auto& E : Pkg.getClipEvents(c)) if (E.m_Kind == xanim_package::event_kind::MARKER && E.m_NameHash == Aim)
                { xanimation::pose P; if (xanimation::SampleClip(S, Pkg, c, 0, false, P, m_AnimScratch)) { Clips.push_back(c); Poses.push_back(P); } break; }
            if (Poses.size() >= 2 && S.m_LookAt.valid()) Out = xanimation::MeasureAimSpace(S.view(), Clips, Poses, Hands, S.m_LookAt.m_Head, S.m_LookAt.m_Forward);
            for (const auto& A : Out.m_Poses) std::printf("[AnimAim] pose clip %d: %.0f deg to the side, %.0f up%s%c", A.m_Clip, A.m_Yaw * 57.29578f, A.m_Pitch * 57.29578f, &A - Out.m_Poses.data() == Out.m_Middle ? " (the middle: ahead)" : "", 10);
            if (Clips.size()) { std::printf("[AnimAim] %zu aim poses, bone %d aims: %s%c", Out.m_Poses.size(), Out.m_Bone, Out.m_bLook ? "the head (no hand is held out): a look, added to what the body does" : "a hand, held out: the poses replace the upper body", 10); std::fflush(stdout); }
            return Out;
        }
        bool ApplyAimPoses(const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, const xanim_package::anim_package& Pkg, std::uint64_t Entity, const animation& A, const xmath::fmat4& L2W, const xmath::fvec3& Target, float Weight)
        {
            auto& Tr = m_Tracks[Entity]; Tr.m_AimOff = -1;
            if (A.m_AimPoses <= 0 && Tr.m_AimSt.m_W <= 1e-3f) return false;
            const auto& Sp = AimSpaceOf(Skel, S, Pkg); if (!Sp.valid()) return false;
            if (Tr.m_pAimSpace != &Sp)
            {
                Tr.m_pAimSpace = &Sp; Tr.m_AimSt = {}; Tr.m_AimPoseChain = xanimation::FindAimChain(S.view(), Skel.getRoles(), S.m_LookAt, S.m_Rest, Sp.m_Bone, Sp.m_Axis);
                if (Sp.m_bLook) { const auto Aim = Tr.m_AimPoseChain.m_Aim; Tr.m_AimPoseChain = S.m_LookAt; Tr.m_AimPoseChain.m_Aim = Aim; }      // (the neck and head share what is left)
                xanimation::mask_rules M; if (Tr.m_AimPoseChain.valid()) M.m_Entries.push_back({ Tr.m_AimPoseChain.m_Bones.front(), 1.0f, true, Sp.m_bLook ? 0 : 3 });
                if (Sp.m_bLook) { const auto Ro = Skel.getRoles(); for (int b = 0; b < int(Ro.size()); ++b) if (Ro[std::size_t(b)] == std::uint8_t(xanimation::bone_slot::CLAVICLE) || (Ro[std::size_t(b)] == std::uint8_t(xanimation::bone_slot::UPPERARM))) M.m_Entries.push_back({ b, 0.0f, true, 0 }); }
                Tr.m_AimMask = xanimation::FlattenMask(S.view(), M);
            }
            if (!Tr.m_AimPoseChain.valid()) return false;
            const auto Now = std::chrono::steady_clock::now(); const float Dt = Tr.m_AimT.time_since_epoch().count() ? Elapsed(Tr.m_AimT, Now) : 1.0f / 60; Tr.m_AimT = Now;
            float W = Weight * std::clamp(A.m_AimPoses, 0.0f, 1.0f);
            if (W > 0)
            {   // (a target gone behind is let go of, from 30 to 60 deg past the set's side - held at the edge, the character walked away twisted)
                auto To = L2W.InverseSRT() * Target; const float y = A.m_bLookAngles ? A.m_LookYaw * 0.017453293f : xanimation::details::AimAngles(To, S.m_LookAt.m_Forward).first;
                W *= std::clamp(1.0f - ((y > 0 ? y - Sp.m_MaxYaw : Sp.m_MinYaw - y) - 0.52f) / 0.52f, 0.0f, 1.0f);
            }
            if (W <= 0 && Tr.m_AimSt.m_W <= 1e-3f) return Weight > 0 && A.m_AimPoses > 0;      // (behind him: let go of. The plain look-at held the head at its side meanwhile, and the poses took over from ahead: 18 degrees of the shoulders, 70 of the head in a frame)
            if (Tr.m_AimSt.m_W <= 1e-3f) { Tr.m_AimSt = {}; Tr.m_AimSt.m_bInit = true; }      // (it starts from straight ahead, at no weight)
            thread_local xanimation::layer_sample L; thread_local xanimation::pose P;
            if (Tr.m_AimSt.m_W > 1e-3f && xanimation::AimPose(Sp, Tr.m_AimSt.m_Yaw, Tr.m_AimSt.m_Pitch, [&](int c, xanimation::pose& O) { return xanimation::SampleClip(S, Pkg, c, 0, false, O, m_AnimScratch); }, P))
            {
                L.m_Pose = P; L.m_Coverage.assign(std::size_t(P.count()), xanimation::CHANNEL_ROTATION); L.m_Influence.clear();
                xanimation::layer_apply Ap; Ap.m_Weight = Tr.m_AimSt.m_W; Ap.m_Mask = Tr.m_AimMask; Ap.m_Space = xanimation::rotation_space::SKELETON_MODEL; Ap.m_Parents = S.view().m_Parent;
                thread_local xanimation::layer_sample Ref;
                if (Sp.m_bLook && xanimation::SampleClip(S, Pkg, Sp.m_Poses[std::size_t(Sp.m_Middle)].m_Clip, 0, false, Ref.m_Pose, m_AnimScratch))
                { Ref.m_Coverage = L.m_Coverage; Ap.m_Mode = xanimation::layer_mode::ADDITIVE; Ap.m_pReference = &Ref; }
                xanimation::ApplyLayer(m_AnimPose, L, Ap);
            }
            xanimation::look_at_params Pm; Pm.m_MaxYaw = std::max(-Sp.m_MinYaw, Sp.m_MaxYaw); Pm.m_MaxUp = std::clamp(Sp.m_MaxPitch, 0.0f, 1.45f); Pm.m_MaxDown = std::clamp(-Sp.m_MinPitch, 0.0f, 1.45f);      // (short of straight up: there the side has no meaning)
            Pm.m_bFollow = true; const auto Goal = L2W.InverseSRT() * Target;
            if (A.m_bLookAngles) xanimation::LookAtAngles(S.view(), Tr.m_AimPoseChain, m_AnimPose, A.m_LookYaw * 0.017453293f, A.m_LookPitch * 0.017453293f, W, Dt, Tr.m_AimSt, Pm);
            else                 xanimation::LookAt(S.view(), Tr.m_AimPoseChain, m_AnimPose, Goal, W, Dt, Tr.m_AimSt, Pm);
            thread_local xanimation::details::rigid_worlds Wo; xanimation::details::Worlds(S.view(), m_AnimPose, Wo);
            const std::size_t h = std::size_t(Sp.m_Bone); const auto Line = Wo.m_R[h] * Sp.m_Axis;
            if (!A.m_bLookAngles && W > 0) Tr.m_AimOff = std::acos(std::clamp(Line.Dot((Goal - Wo.m_P[h]).NormalizeSafeCopy()), -1.0f, 1.0f)) * 57.29578f;
            Tr.m_AimLine = L2W.ExtractRotation() * Line;
            return true;
        }

        // TRAVERSAL: the hands that lean on the edge stay where they lean (motion/xanimation_traversal.h); the retargeted clips let them creep 7-20 cm
        // A hand that uses a thing (Handle): who asks and where it is now, world (the Animation system's; gone from here, the hand goes back by itself)
        // m_Holds: the same for the hand that carries one; the place goes with the character (m_bOwn: it is in its own space) until the thing is put down. m_ThingP, Q: where the thing is (for the recording)
        // (m_bHang: a tail's, the body is to hang from it; m_Time: closed round it that long after it sets off, s; 0: as a hand)
        struct reach_ask { std::uint64_t m_For = 0; xanimation::reach_place m_At; bool m_bOwn = false; xmath::fvec3 m_ThingP{ 0, 0, 0 }; xmath::fquat m_ThingQ = xmath::fquat::fromIdentity(); bool m_bHang = false; float m_Time = 0; };
        std::unordered_map<std::uint64_t, reach_ask>& m_Reaches = m_Sh.m_Reaches; std::unordered_map<std::uint64_t, reach_ask>& m_Holds = m_Sh.m_Holds; std::unordered_map<std::uint64_t, reach_ask>& m_TailReaches = m_Sh.m_TailReaches; std::unordered_map<std::uint64_t, reach_ask>& m_TailHolds = m_Sh.m_TailHolds;      // (a tail's are its own: it holds one thing while the mouth or a hand has another)
        static xanimation::reach_place InOwn(xanimation::reach_place G, const xmath::fmat4& L2W) noexcept      // (a place in the world as one in the character's own space)
        {
            const auto In = L2W.ExtractRotation().NormalizeSafeCopy().ConjugateCopy(); const float Sc = std::max(1e-6f, L2W.ExtractScale().m_X); G.m_At = In * (G.m_At - L2W.ExtractPosition()) * (1.0f / Sc); G.m_Out = In * G.m_Out; G.m_Bar = In * G.m_Bar; G.m_Grip /= Sc; if (G.m_Hand.Dot(G.m_Hand) > 0.5f) G.m_Hand = (In * G.m_Hand).NormalizeCopy(); return G;
        }
        // (it hangs, or its tail is still on its way back from that: forgotten in the picture it let go, the end of it jumped half a metre)
        bool Hangs(std::uint64_t Entity) const noexcept { const auto It = m_TailReaches.find(Entity); if (It != m_TailReaches.end()) return It->second.m_bHang; const auto Tr = m_Tracks.find(Entity); return Tr != m_Tracks.end() && Tr->second.m_TailHold.m_bHang && Tr->second.m_TailHold.m_Phase != xanimation::reach_phase::NONE; }
        void TailOut(const xanimation::skeleton_data& S, std::uint64_t Entity, const xmath::fmat4& L2W)
        {
            auto& Tr = m_Tracks[Entity]; const auto Hi = m_TailHolds.find(Entity), Ri = m_TailReaches.find(Entity); const auto* pAsk = Hi != m_TailHolds.end() ? &Hi->second : Ri != m_TailReaches.end() ? &Ri->second : nullptr;
            if (!pAsk && Tr.m_TailHold.m_Phase == xanimation::reach_phase::NONE) { Tr.m_TailOut = {}; return; } const float Sc = std::max(1e-6f, L2W.ExtractScale().m_X); thread_local xanimation::pose Keep; if (!xlionrender::ReachShows()) Keep = m_AnimPose;
            xanimation::tail_params Pm; Pm.m_Pace *= std::sqrt(Sc); if (pAsk) { Pm.m_bHang = pAsk->m_bHang; Pm.m_Time = pAsk->m_Time; } Tr.m_TailOut = xanimation::ReachTail(S.view(), S.m_TailHold, m_AnimPose, pAsk ? pAsk->m_For : 0, pAsk ? pAsk->m_bOwn ? pAsk->m_At : InOwn(pAsk->m_At, L2W) : xanimation::reach_place{}, Tr.m_TailHold, std::max(0.0f, std::min(m_GameDt, 0.1f)), Pm);
            Tr.m_TailOut.m_Miss *= Sc; if (!xlionrender::ReachShows()) m_AnimPose = Keep;
        }
        void ReachOut(const xanimation::skeleton_data& S, std::uint64_t Entity, const xmath::fmat4& L2W)
        {
            auto& Tr = m_Tracks[Entity]; const float Sc = std::max(1e-6f, L2W.ExtractScale().m_X);
            thread_local xanimation::pose Keep; if (!xlionrender::ReachShows()) Keep = m_AnimPose;
            const auto Mine = [&](const xanimation::reach_place& G) { return InOwn(G, L2W); };
            if (!S.m_Reach.valid())
            {   // (an animal: one mouth, that goes to a place, or keeps shut round what it has while the clips move the head)
                const auto Hi = m_Holds.find(Entity), Ri = m_Reaches.find(Entity); const bool bHas = Hi != m_Holds.end(), bPut = bHas && !Hi->second.m_bOwn; const auto* pAsk = bPut ? &Hi->second : !bHas && Ri != m_Reaches.end() ? &Ri->second : nullptr;
                xanimation::mouth_params Pm; Pm.m_Pace *= std::sqrt(Sc); Pm.m_Habit = Tr.m_MouthHabit; auto Out = xanimation::ReachMouth(S.view(), S.m_Mouth, S.m_Warp, m_AnimPose, pAsk ? pAsk->m_For : 0, pAsk ? Mine(pAsk->m_At) : xanimation::reach_place{}, Tr.m_Mouth, std::max(0.0f, std::min(m_GameDt, 0.1f)), Pm, bHas ? Hi->second.m_At.m_Grip / (bPut ? Sc : 1.0f) : 0.0f);
                Out.m_Miss *= Sc; Tr.m_HoldOut = bHas ? Out : xanimation::reach_result{}; Tr.m_ReachOut = bHas ? xanimation::reach_result{} : Out; if (!xlionrender::ReachShows()) m_AnimPose = Keep; return;
            }
            const auto One = [&](const std::unordered_map<std::uint64_t, reach_ask>& Asks, xanimation::reach_state& St, xanimation::reach_result& Out, unsigned Busy)
            {
                const auto It = Asks.find(Entity); if (It == Asks.end() && St.m_Phase == xanimation::reach_phase::NONE) { Out = {}; return; }
                xanimation::reach_place G; std::uint64_t For = 0; xanimation::reach_params Pm; Pm.m_Pace *= std::sqrt(Sc);        // (the arm is measured in the model's units: a body drawn twice the size takes its own time)
                if (It != Asks.end())
                {
                    For = It->second.m_For; G = It->second.m_At; if (It->second.m_bOwn) Pm.m_Lean = 1.0f;       // (an arm that hangs with a bucket is straight: nothing to lean for)
                    else G = Mine(G);
                }
                Out = xanimation::Reach(S.view(), S.m_Reach, S.m_Warp, S.m_Rest, m_AnimPose, For, G, St, std::max(0.0f, std::min(m_GameDt, 0.1f)), Pm, Busy); Out.m_Miss *= Sc;
            };
            One(m_Holds, Tr.m_Hold, Tr.m_HoldOut, 0); One(m_Reaches, Tr.m_Reach, Tr.m_ReachOut, Tr.m_ReachBusy); if (!xlionrender::ReachShows()) m_AnimPose = Keep;
        }

        // (the ladder, 2027-01-02: a climbing clip on a ladder (Animation.RungSpacing) - each hand that comes nearly to rest on a rung stays where it
        // took hold until the clip moves it off again. Our mannequin's arms are not the Unreal one's: its right hand slid about 10 cm along the rung
        // while it held on (hands.hold_slip, rungcheck.py). Held: the pose's own hand under 0.8 m/s; let go over 1.2 m/s - its slide on the rung reaches 0.6; eased in and out in 0.08 s. A climber is posed every frame, never at the far rate: a far pose is drawn on the
        // climber as it rises between two poses, and the held hand slid 20 cm)
        void RungHands(const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, std::uint64_t Entity, const animation& A, const xmath::fmat4& L2W)
        {
            static const bool s_Off = [] { const char* e = xlionrender::Env("XLION_RUNG_HANDS"); return e && *e == '0'; }(); if (s_Off) return;
            auto& Tr = m_Tracks[Entity];
            if (Tr.m_pArmsSkel != &Skel) { Tr.m_pArmsSkel = &Skel; const auto Ro = Skel.getRoles(); Tr.m_ArmsRig = int(Ro.size()) == S.view().count() ? xanimation::FindReflexRig(S.view(), Ro) : xanimation::reflex_rig{}; xanimation::SetElbowBends(S.view(), Tr.m_ArmsRig, S.m_Rest); }
            const auto Pos = L2W.ExtractPosition(); const auto Rot = L2W.ExtractRotation().NormalizeSafeCopy(); const float Sc = std::max(1e-6f, L2W.ExtractScale().m_X);
            const auto Par = S.view().m_Parent; thread_local xanimation::details::rigid_worlds W;
            const float Dt = m_GameDt > 0 ? std::min(m_GameDt, 0.1f) : 1.0f / 60.0f;
            // (the feet too: the left foot slid 2.4 cm on its rung, some holds never came to rest - feet.hold_slip, 2027-01-02. Thigh, calf, foot by their roles)
            std::array<int, 2> Foot{ -1, -1 }; int nFeet = 0;
            { const auto Ro = Skel.getRoles(); const auto Is = [&](int q, xanimation::bone_slot sl) { return q >= 0 && q < int(Ro.size()) && Ro[std::size_t(q)] == std::uint8_t(sl); };
              for (int q = 0; q < int(Ro.size()) && nFeet < 2; ++q) if (Is(q, xanimation::bone_slot::FOOT) && Is(Par[std::size_t(q)], xanimation::bone_slot::CALF) && Is(Par[std::size_t(Par[std::size_t(q)])], xanimation::bone_slot::THIGH)) Foot[std::size_t(nFeet++)] = q; }
            const int nArms = std::min(2, Tr.m_ArmsRig.m_nArms);
            for (int h = 0; h < nArms + nFeet; ++h)
            {
                const bool bFoot = h >= nArms; xanimation::details::Worlds(S.view(), m_AnimPose, W);
                const int fc = bFoot ? Foot[std::size_t(h - nArms)] : -1;
                const std::size_t c = bFoot ? std::size_t(fc) : std::size_t(Tr.m_ArmsRig.m_Arms[std::size_t(h)].m_Hand), b = bFoot ? std::size_t(Par[c]) : std::size_t(Tr.m_ArmsRig.m_Arms[std::size_t(h)].m_Lower), a = bFoot ? std::size_t(Par[b]) : std::size_t(Tr.m_ArmsRig.m_Arms[std::size_t(h)].m_Upper);
                xmath::fvec3 Bend{ 0, 0, 0 };
                if (bFoot) { for (const auto& Lg : S.m_Warp.m_Legs) if (Lg.m_Foot == fc) Bend = Lg.m_Bend; }
                else Bend = Tr.m_ArmsRig.m_Arms[std::size_t(h)].m_Bend;
                const auto Hw = Pos + Rot * (W.m_P[c] * Sc); auto& R = Tr.m_Rung[std::size_t(h)];
                const float V = R.m_bHave ? (Hw - R.m_Prev).Length() / Dt : 1e9f; R.m_Prev = Hw; R.m_bHave = true;
                if (!R.m_bOn && V < 0.8f) { R.m_bOn = true; R.m_At = Hw; }
                else if (R.m_bOn && V > 1.2f) R.m_bOn = false;
                else if (R.m_bOn && R.m_W < 1) R.m_At = R.m_At + (Hw - R.m_At) * (1 - R.m_W);      // (while it eases in, the hold settles where the hand stops: caught at 0.45 m/s it was still 12 cm above)
                R.m_W = std::clamp(R.m_W + (R.m_bOn ? Dt : -Dt) / 0.08f, 0.0f, 1.0f);
                if (R.m_W <= 1e-3f) continue;
                const float w = R.m_W * R.m_W * (3 - 2 * R.m_W);
                const auto Goal = Rot.ConjugateCopy() * (R.m_At - Pos) * (1.0f / Sc);
                const bool bHinge = Bend.LengthSq() > 0;
                const auto Q = xanimation::SolveTwoBone(W.m_P[a], W.m_P[b], W.m_P[c], W.m_R[a], W.m_R[b], W.m_P[c] + (Goal - W.m_P[c]) * w, bHinge ? W.m_R[a] * Bend : W.m_P[b] - (W.m_P[a] + W.m_P[c]) * 0.5f, 0.985f, true, bHinge);
                const auto Wp = Par[a] >= 0 ? W.m_R[std::size_t(Par[a])] : xmath::fquat::fromIdentity();
                m_AnimPose.m_Rotation[a] = (Wp.ConjugateCopy() * Q.m_A).NormalizeSafeCopy(); m_AnimPose.m_Rotation[b] = (Q.m_A.ConjugateCopy() * Q.m_B).NormalizeSafeCopy(); m_AnimPose.m_Rotation[c] = (Q.m_B.ConjugateCopy() * W.m_R[c]).NormalizeSafeCopy();
            }
        }

        void HoldHands(const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, std::uint64_t Entity, const animation& A, const xmath::fmat4& L2W)
        {
            // (a blow: its fist goes to the one it hits - from where the pose has it, all of it at the hit, gone 0.15 s later)
            const bool bBlow = !A.m_bTrav; const auto& Bl = A.m_FightPath.m_C; const int Hands = A.m_bPair ? (A.m_PairHold[0] > 1e-3f ? 1 : 0) | (A.m_PairHold[1] > 1e-3f ? 2 : 0) : bBlow ? (Bl.m_Limb == 0 || Bl.m_Limb == 1 ? 1 << Bl.m_Limb : 0) : int(A.m_TravPath.m_C.m_Hands);
            // (the frame the vault hands over to the run is still marked as the vault: the run's time read as the vault's pulled the arm back to the edge, 66 cm for
            // one frame, whenever the run came in at a time the vault holds on - 2026-12-23)
            if (!bBlow && !A.m_bPair && A.m_Clip != A.m_TravPath.m_C.m_Clip) return;
            if (bBlow && A.m_FightGoal.LengthSq() < 1e-6f) return;
            if (bBlow && !A.m_bPair && A.m_Clip != Bl.m_Clip) return;      // (the same for a blow: the run's time read as the punch's pulled its hand to the target for one frame, 5 cm)
            const float w = A.m_bPair ? 1.0f : !bBlow ? A.m_TravPath.Hold(A.m_Time) : xanimation::strike_path::Smooth(A.m_Time < Bl.m_Hit ? 1 - (Bl.m_Hit - A.m_Time) / std::max(0.08f, Bl.m_Hit - Bl.m_Go) : 1 - (A.m_Time - Bl.m_Hit) / 0.15f);
            if ((w <= 1e-3f && !bBlow) || (!Hands && !(bBlow && Bl.m_Limb >= 2))) return;
            auto& Tr = m_Tracks[Entity];
            // (a blow's correction is a push of the limb that grows and goes at 3 m/s at most: given as soon as the limb was within 0.45 m of its
            // goal it came and went in a frame, 40 cm - the fight test, 2026-12-22)
            if (A.m_nSwitches != Tr.m_BlowSwitch) { Tr.m_BlowSwitch = A.m_nSwitches; Tr.m_BlowOff = xmath::fvec3(0, 0, 0); }
            const float BlowStep = 3.0f * (m_GameDt >= 0 ? std::min(m_GameDt, 0.1f) : 1.0f / 60.0f);
            const auto  BlowTo = [&](const xmath::fvec3& At, const xmath::fvec3& Goal)
            {
                const float g = xanimation::strike_path::Smooth((0.6f - (Goal - At).Length()) / 0.25f);
                auto D = (Goal - At) * (std::max(0.0f, w) * g) - Tr.m_BlowOff; if (const float L = D.Length(); L > BlowStep) D = D * (BlowStep / L);
                Tr.m_BlowOff = Tr.m_BlowOff + D; return At + Tr.m_BlowOff;
            };
            if (Tr.m_pArmsSkel != &Skel) { Tr.m_pArmsSkel = &Skel; const auto Ro = Skel.getRoles(); Tr.m_ArmsRig = int(Ro.size()) == S.view().count() ? xanimation::FindReflexRig(S.view(), Ro) : xanimation::reflex_rig{}; xanimation::SetElbowBends(S.view(), Tr.m_ArmsRig, S.m_Rest); }
            const auto Pos = L2W.ExtractPosition(); const auto Rot = L2W.ExtractRotation().NormalizeSafeCopy(); const float Sc = std::max(1e-6f, L2W.ExtractScale().m_X);
            const auto Par = S.view().m_Parent; thread_local xanimation::details::rigid_worlds W;
            if (bBlow && Bl.m_Limb >= 2)            // (a kick: the same for its leg - thigh, calf, foot)
            {
                const auto Ro = Skel.getRoles(); int f = -1, k = 0; const auto Is = [&](int q, xanimation::bone_slot s) { return q >= 0 && Ro[std::size_t(q)] == std::uint8_t(s); };
                for (int q = 0; q < int(Ro.size()) && f < 0; ++q) if (Is(q, xanimation::bone_slot::FOOT) && k++ == Bl.m_Limb - 2) f = q;
                const int c2 = f, b2 = f >= 0 ? Par[std::size_t(f)] : -1, a2 = b2 >= 0 ? Par[std::size_t(b2)] : -1;
                if (Is(b2, xanimation::bone_slot::CALF) && Is(a2, xanimation::bone_slot::THIGH))
                {
                    xanimation::details::Worlds(S.view(), m_AnimPose, W); const std::size_t a = std::size_t(a2), b = std::size_t(b2), c = std::size_t(c2);
                    const auto Goal = Rot.ConjugateCopy() * (A.m_FightGoal - Pos) * (1.0f / Sc);
                    xmath::fvec3 KneeBend{ 0, 0, 0 }; for (const auto& L : S.m_Warp.m_Legs) if (L.m_Foot == c2) KneeBend = L.m_Bend;
                    const bool bHinge = KneeBend.LengthSq() > 0;
                    {
                        const auto R = xanimation::SolveTwoBone(W.m_P[a], W.m_P[b], W.m_P[c], W.m_R[a], W.m_R[b], BlowTo(W.m_P[c], Goal), bHinge ? W.m_R[a] * KneeBend : W.m_P[b] - (W.m_P[a] + W.m_P[c]) * 0.5f, 0.985f, true, bHinge);
                        const auto Wp = Par[a] >= 0 ? W.m_R[std::size_t(Par[a])] : xmath::fquat::fromIdentity();
                        m_AnimPose.m_Rotation[a] = (Wp.ConjugateCopy() * R.m_A).NormalizeSafeCopy(); m_AnimPose.m_Rotation[b] = (R.m_A.ConjugateCopy() * R.m_B).NormalizeSafeCopy(); m_AnimPose.m_Rotation[c] = (R.m_B.ConjugateCopy() * W.m_R[c]).NormalizeSafeCopy();
                    }
                }
                return;
            }
            for (int h = 0; h < Tr.m_ArmsRig.m_nArms; ++h)
            {
                if (!(Hands & (1 << h))) continue;
                const auto& Arm = Tr.m_ArmsRig.m_Arms[std::size_t(h)]; xanimation::details::Worlds(S.view(), m_AnimPose, W);
                const std::size_t a = std::size_t(Arm.m_Upper), b = std::size_t(Arm.m_Lower), c = std::size_t(Arm.m_Hand);
                const auto Goal = Rot.ConjugateCopy() * ((bBlow ? A.m_FightGoal : A.m_TravHand[std::size_t(h)]) - Pos) * (1.0f / Sc);
                // (the elbow keeps to its hinge: a punch's pose straightens the arm and passes the line a little; the hand held just short of it kept 5 cm of
                // bend and threw the elbow from one side to the other in two frames - SmokeTests spam course 2026-12-23)
                static const bool s_Hinge = [] { const char* e = xlionrender::Env("XLION_ELBOW_HINGE"); return !(e && *e == '0'); }(); const bool bHinge = s_Hinge && Arm.m_Bend.LengthSq() > 0;
                static const bool s_bPulled = [] { const char* e = xlionrender::Env("XLION_ANIM_HANDGO"); return e && *e == '0'; }();      // (0: held to the place while it lets go, as before 2026-12-25)
                const float Reach = 0.97f * ((W.m_P[b] - W.m_P[a]).Length() + (W.m_P[c] - W.m_P[b]).Length());
                const auto R = xanimation::SolveTwoBone(W.m_P[a], W.m_P[b], W.m_P[c], W.m_R[a], W.m_R[b], bBlow ? BlowTo(W.m_P[c], Goal) : !A.m_bPair && !s_bPulled ? Tr.m_Held[std::size_t(h)].Update(W.m_P[c], Goal, W.m_P[a], Reach, w, A.m_TravPath.Leans(A.m_Time)) : W.m_P[c] + (Goal - W.m_P[c]) * (A.m_bPair ? A.m_PairHold[std::size_t(h)] : w), bHinge ? W.m_R[a] * Arm.m_Bend : W.m_P[b] - (W.m_P[a] + W.m_P[c]) * 0.5f, bBlow || A.m_bPair || s_bPulled ? 0.97f : 1.0f - 0.03f * std::clamp(w, 0.0f, 1.0f), true, bHinge);      // (kept short of straight as much as it is held: all at once, a straight arm bent in the first frame)
                const auto Wp = Par[a] >= 0 ? W.m_R[std::size_t(Par[a])] : xmath::fquat::fromIdentity();
                m_AnimPose.m_Rotation[a] = (Wp.ConjugateCopy() * R.m_A).NormalizeSafeCopy(); m_AnimPose.m_Rotation[b] = (R.m_A.ConjugateCopy() * R.m_B).NormalizeSafeCopy(); m_AnimPose.m_Rotation[c] = (R.m_B.ConjugateCopy() * W.m_R[c]).NormalizeSafeCopy();
            }
        }

        // N1 (superset: KINEMATION's sway, Unreal's Spring Bone / AnimDynamics): the Animation's spring chain - SpringFrom and its first-child
        // descendants lag behind the body's accelerations and swing back (motion/xanimation_springs.h). Last in the stack: it moves what was posed.
        // An animal's tail behind its hips in a turn (xanimation::Tow), under the springs that swing it
        // How a character feels (its Expression), told before its pose is made. No Expression: RELAXED, as its clips have it
        void Feel(std::uint64_t Entity, const expression* pX)      // (none: as its clips have it)
        {
            if (pX) Feel(Entity, xanimation::mood(pX->m_Mood), pX->m_Strength, pX->m_Lively);
            else if (const auto T = m_Tracks.find(Entity); T != m_Tracks.end()) { T->second.m_Mood = xanimation::mood::RELAXED; T->second.m_MoodW = 0; T->second.m_Lively = 0.5f; }
        }
        void Feel(std::uint64_t Entity, xanimation::mood Mood, float Strength, float Lively)
        {
            auto& Tr = m_Tracks[Entity]; Tr.m_Mood = Mood; Tr.m_MoodW = Mood == xanimation::mood::RELAXED ? 0.0f : std::clamp(Strength, 0.0f, 1.0f); Tr.m_Lively = std::clamp(Lively, 0.0f, 1.0f);
            if (Mood != xanimation::mood::RELAXED) Tr.m_TailAsk = xanimation::LookOf(Mood).m_Tail;      // (relaxed again: it lets go of the shape it has)
        }
        // The mood on the body: ears, neck and head, and hips and chest down over the feet while it stands on them. What uses a thing has its neck and its back for that; what looks at something keeps its eyes on it.
        // Then on the tail, after all the tail does by itself: ShapeChain keeps the part of that the mood lets it have. Behind the hips, as Tow. On level ground: a tail that hangs lies along the floor
        // under the body. ponytail: on a steep slope the floor behind is higher or lower than that; give it the ground's normal if it shows
        void ShowMood(const xanimation::skeleton_data& S, std::uint64_t Entity, bool bFeet)
        {
            auto& Tr = m_Tracks[Entity]; const auto Now = std::chrono::steady_clock::now(); const float Dt = Elapsed(Tr.m_MoodT, Now); Tr.m_MoodT = Now;      // (nothing plays: by the clock. A picture counted as a 60th of a second, a tail wagged seven times as fast in an editor at 450)
            if (S.m_MoodBody.valid() && (Tr.m_MoodW > 0 || !Tr.m_BodyShape.rests()))
            {
                auto L = xanimation::LookOf(Tr.m_Mood).m_Body; if (Tr.m_ReachOut.m_W > 1e-3f) L.m_Neck = L.m_Head = L.m_Hips = L.m_Chest = 0; L.m_Head *= 1 - std::clamp(Tr.m_Look.m_W, 0.0f, 1.0f);
                xanimation::ShapeBody(S.view(), S.m_MoodBody, S.m_Warp, S.m_LookAt, m_AnimPose, L, Tr.m_MoodW, bFeet && Tr.m_HipsUp > 0.8f, Dt, Tr.m_BodyShape);
            }
            if (S.m_Tail.empty() || (Tr.m_MoodW <= 0 && Tr.m_TailShape.m_WeightGoal <= 0)) return;
            const std::span<const int> Tail(S.m_Tail.data(), std::min<std::size_t>(S.m_Tail.size(), 32)); xmath::fvec3 To(std::sin(Tr.m_TowTurn), 0, std::cos(Tr.m_TowTurn));
            // (between the hind legs it goes with the hips as they are now, for the legs hang from them. Behind the body's own way, without their sway, its end swung 18 cm to either side and met a leg in 14 of 100 pictures)
            if (const float Down = -(Tr.m_TailShape.m_Now.m_Lift + Tr.m_TailShape.m_Now.m_Curl) * Tr.m_TailShape.m_Weight, u = std::clamp((Down - 1.6f) / 1.0f, 0.0f, 1.0f); u > 0 && S.m_Warp.m_Legs.size() >= 2)
            {
                thread_local xanimation::details::rigid_worlds W; xanimation::details::Worlds(S.view(), m_AnimPose, W); const auto H = W.m_P[std::size_t(S.m_Warp.m_Hips)]; int a = -1, b = -1; float Da = 1e9f, Db = 1e9f;
                for (const auto& G : S.m_Warp.m_Legs) { const float d = (W.m_P[std::size_t(G.m_Thigh)] - H).LengthSq(); if (d < Da) { b = a; Db = Da; a = G.m_Thigh; Da = d; } else if (d < Db) { b = G.m_Thigh; Db = d; } }
                auto Ahead = (W.m_P[std::size_t(a)] - W.m_P[std::size_t(b)]).Cross(xmath::fvec3(0, 1, 0)); Ahead.m_Y = 0; if (Ahead.Dot(To) < 0) Ahead = Ahead * -1.0f;
                To = (To * (1 - u) + Ahead.NormalizeSafeCopy() * u).NormalizeSafeCopy();
            }
            float Long = 0; for (std::size_t k = 1; k < Tail.size(); ++k) Long += (xanimation::details::BoneAt(S.view(), S.m_Rest, Tail[k]) - xanimation::details::BoneAt(S.view(), S.m_Rest, Tail[k - 1])).Length();
            xanimation::ShapeChain(S.view(), Tail, m_AnimPose, Tr.m_TailAsk, Tr.m_MoodW, To, xmath::fvec3(To.m_Z, 0, -To.m_X), Dt, xanimation::chain_shape_reach_v, Tr.m_TailShape, 0.06f * Long);
        }

        void ApplyTow(const xanimation::skeleton_data& S, std::uint64_t Entity, const xmath::fmat4& L2W)
        {
            auto& Tr = m_Tracks[Entity]; const std::size_t n = std::min<std::size_t>(S.m_Tail.size(), 32); const float Sc = L2W.ExtractScale().m_X, Dt = m_GameDt >= 0 ? std::min(m_GameDt, 0.1f) : 1.0f / 60.0f;
            thread_local xanimation::details::rigid_worlds W; xanimation::details::Worlds(S.view(), m_AnimPose, W); const auto At = [&](std::size_t k) { return W.m_P[std::size_t(S.m_Tail[k])]; };
            std::array<float, 32> Long{}, Bend{}; for (std::size_t k = 0; k < n; ++k) Long[k] = Sc * (k + 1 < n ? (At(k + 1) - At(k)).Length() : k > 0 ? (At(k) - At(k - 1)).Length() : 0.0f);
            // (how far behind the body's own place it starts, eased: the hips sway with every step, and that is the clip's)
            const xmath::fvec3 To(std::sin(Tr.m_TowTurn), 0, std::cos(Tr.m_TowTurn)); const float Far = At(0).Dot(To); if (!Tr.m_Tow.m_bInit) Tr.m_TowFar = Far; Tr.m_TowFar += (Far - Tr.m_TowFar) * (1 - std::exp(-Dt / 0.3f));
            const auto Fw = L2W.ExtractRotation().NormalizeSafeCopy() * To; xanimation::Tow(Tr.m_Tow, L2W * (To * Tr.m_TowFar), std::atan2(Fw.m_X, Fw.m_Z), std::span<const float>(Long.data(), n), Dt, std::span<float>(Bend.data(), n));
            const std::span<const int> Tail(S.m_Tail.data(), n); std::array<float, 32> Lift{};
            if (xlionrender::TailWaves())
            {   // (a longer tail is slower, as every body: by the root of its length. A fox's of 1.34 m, a quarter of a second)
                float All = 0; for (std::size_t k = 0; k < n; ++k) All += Long[k];
                const float Later = 0.216f * std::sqrt(std::max(All, 0.0f)); const auto Own = xanimation::ChainWag(S.view(), S.m_Rest, m_AnimPose, Tail); const auto& Now = Tr.m_LiveBack.m_Now; const std::span<const float> Lg(Long.data(), n);
                xanimation::WaveDown(Tr.m_Tow.m_Aside, Now.m_Side, Own.m_X, Later, Lg, Dt, std::span<float>(Bend.data(), n));
                xanimation::WaveDown(Tr.m_Tow.m_Up, Now.m_Tip, Own.m_Y, 0.5f * Later, Lg, Dt, std::span<float>(Lift.data(), n));      // (up and down goes twice a stride, and a wolf's tail is as many degrees behind there)
            }
            xanimation::BendChain(S.view(), Tail, m_AnimPose, std::span<const float>(Bend.data(), n), std::span<const float>(Lift.data(), n), xmath::fvec3(To.m_Z, 0, -To.m_X));
        }

        // ponytail: one chain per character; a list of chains when a character needs hair and a tail at once
        const animation*                            m_pSpringAnim = nullptr;
        void ApplySprings(const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, std::uint64_t Entity, const animation& A, const xmath::fmat4& L2W)
        {
            auto& Tr = m_Tracks[Entity];
            if (A.m_SpringFrom.empty())      // (nothing named: the tail the skeleton has, to its last bone)
            {
                if (Tr.m_SpringChain != S.m_Tail) { Tr.m_SpringFrom.clear(); Tr.m_SpringChain = S.m_Tail; Tr.m_SpringTip = -1; Tr.m_Spring = {}; }
            }
            else if (Tr.m_SpringFrom != A.m_SpringFrom)
            {
                Tr.m_SpringFrom = A.m_SpringFrom; Tr.m_SpringChain.clear(); Tr.m_SpringTip = -1; Tr.m_Spring = {};
                int B = BoneOrSay(Skel, A.m_SpringFrom, Entity, "Springs.From");
                const auto Par = S.view().m_Parent;
                while (B >= 0 && Tr.m_SpringChain.size() < 32)
                {
                    Tr.m_SpringChain.push_back(B);
                    int Child = -1; for (int c = B + 1; c < int(Par.size()); ++c) if (Par[std::size_t(c)] == B) { Child = c; break; }
                    B = Child;
                }
                if (Tr.m_SpringChain.size() >= 2) { Tr.m_SpringTip = Tr.m_SpringChain.back(); Tr.m_SpringChain.pop_back(); }
            }
            if (Tr.m_SpringChain.empty()) return;
            xanimation::spring_params P; P.m_Hz = A.m_SpringHz; P.m_Damping = A.m_SpringDamping; P.m_Weight = A.m_SpringWeight; P.m_MaxAngle = A.m_SpringMaxAngle * 0.017453293f;
            P.m_Gravity = xmath::fvec3(0, -A.m_SpringDroop, 0); if (A.m_SpringFrom.empty()) P.m_Ease = 0.3f;      // (a tail wags by itself in the clips; at 0.12 s a fox's swung with every bound of its gallop, 2026-12-25)
            const xanimation::rigid E{ L2W.ExtractPosition(), L2W.ExtractRotation().NormalizeSafeCopy() };
            std::vector<xmath::fquat> Before; for (int b : Tr.m_SpringChain) Before.push_back(m_AnimPose.m_Rotation[std::size_t(b)]);
            xanimation::UpdateSprings(S.view(), Tr.m_SpringChain, Tr.m_SpringTip, m_AnimPose, E, L2W.ExtractScale().m_X, m_GameDt >= 0 ? std::min(m_GameDt, 0.1f) : 1.0f / 60.0f, P, Tr.m_Spring);
            for (std::size_t k = 0; k < Before.size(); ++k)
                Tr.m_SpringMax = std::max(Tr.m_SpringMax, 2 * std::acos(std::min(1.0f, std::abs(Before[k].Dot(m_AnimPose.m_Rotation[std::size_t(Tr.m_SpringChain[k])])))) * 57.29578f);
            if (++Tr.m_SpringN % 120 == 0)
            {
                std::printf("[AnimSprings] entity %llu: chain of %zu bones from %s, largest swing over the last 120 frames %.1f deg%c", (unsigned long long)Entity, Tr.m_SpringChain.size() + (Tr.m_SpringTip >= 0), Tr.m_SpringFrom.empty() ? "its tail" : Tr.m_SpringFrom.c_str(), Tr.m_SpringMax, 10);
                std::fflush(stdout); Tr.m_SpringMax = 0;
            }
        }

        // KU3: an order by names ("Overlay, Warp, ..." - commas or spaces, any case); an unknown name and an order that breaks a rule of
        // builtin_stack_v are said ([AnimStack]); the order runs as given (a person may try it)
        static std::vector<fixup> ParseStack(const std::string& Text, std::uint64_t Entity) noexcept
        {
            std::vector<fixup> Out; std::string Word;
            auto Lower = [](std::string S) { for (auto& c : S) c = char(std::tolower(static_cast<unsigned char>(c))); return S; };
            auto Take = [&]
            {
                if (Word.empty()) return;
                int k = -1; for (int i = 0; i < int(fixup_names_v.size()); ++i) if (Lower(fixup_names_v[std::size_t(i)]) == Lower(Word)) k = i;
                if (k < 0) std::printf("[AnimStack] entity %llu: '%s' is no fix-up (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s): left out%c", (unsigned long long)Entity, Word.c_str()
                    , fixup_names_v[0], fixup_names_v[1], fixup_names_v[2], fixup_names_v[3], fixup_names_v[4], fixup_names_v[5], fixup_names_v[6], fixup_names_v[7], fixup_names_v[8], fixup_names_v[9], 10);
                else Out.push_back(fixup(k));
                Word.clear();
            };
            for (char c : Text) { if (c == ',' || c == ' ' || c == ';') Take(); else Word += c; }
            Take();
            struct rule { fixup m_A, m_B; const char* m_pWhy; };
            static constexpr rule Rules[] =
            { { fixup::WARP, fixup::FOOT_LOCK, "the warp moves the feet after they were pinned: they slide" }
            , { fixup::GROUND, fixup::FOOT_LOCK, "the ground fit moves the feet after they were pinned" }
            , { fixup::FOOT_LOCK, fixup::LEAN, "the lean is undone by the feet's reach" }
            , { fixup::LEAN, fixup::AIM, "the lean turns an aimed bone off its target" }
            , { fixup::AIM, fixup::STABILIZE, "the aim moves the head after it was steadied" }
            , { fixup::BONE_OPS, fixup::SPRINGS, "the springs swing before the copy and offset: a held bone does not follow the swing" }
            , { fixup::TRAIL, fixup::AIM, "the trail lays the body after it was aimed: the aim is lost" } };
            auto At = [&](fixup F) { for (std::size_t i = 0; i < Out.size(); ++i) if (Out[i] == F) return int(i); return -1; };
            for (const auto& R : Rules)
                if (const int a = At(R.m_A), b = At(R.m_B); a >= 0 && b >= 0 && a > b)
                    std::printf("[AnimStack] entity %llu: %s after %s - %s%c", (unsigned long long)Entity, fixup_names_v[std::size_t(R.m_A)], fixup_names_v[std::size_t(R.m_B)], R.m_pWhy, 10);
            std::printf("[AnimStack] entity %llu: %zu fix-ups%c", (unsigned long long)Entity, Out.size(), 10); std::fflush(stdout);
            return Out;
        }

        // KUX (R66): a bone named in an Animation field, or a line saying it is not one (the runtime skeleton keeps only the names' hashes:
        // the editor's skeleton lists the names). Called when the field changes, so once per change.
        static int BoneOrSay(const xskeleton::skeleton& Skel, const std::string& Name, std::uint64_t Entity, const char* pField) noexcept
        {
            const int B = Skel.findBoneIndex(xstrtool::CRC32(Name));
            if (B < 0) { std::printf("[AnimBones] entity %llu: %s '%s' is not a bone of its skeleton (names are exact, case included)%c", (unsigned long long)Entity, pField, Name.c_str(), 10); std::fflush(stdout); }
            return B;
        }

        // S3 (superset: KINEMATION's copy/modify bone, Unreal's Copy Bone / Transform Bone; motion/xanimation_bone_ops.h): the Animation's offset on
        // one bone, then its copy (To follows From, with the offset it had when the copy started); [AnimCopy] reports how well To follows
        void ApplyBoneOps(const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, std::uint64_t Entity, const animation& A)
        {
            auto& Tr = m_Tracks[Entity];
            if (Tr.m_OffsetBone != A.m_OffsetBone) { Tr.m_OffsetBone = A.m_OffsetBone; Tr.m_iOffset = A.m_OffsetBone.empty() ? -1 : BoneOrSay(Skel, A.m_OffsetBone, Entity, "Offset.Bone"); }
            if (Tr.m_iOffset >= 0)
            {
                const auto& R = A.m_OffsetRotation;
                const auto Q = xanimation::details::AxisAngle(xmath::fvec3(0, 0, 1), R.m_Z * 0.017453293f) * xanimation::details::AxisAngle(xmath::fvec3(0, 1, 0), R.m_Y * 0.017453293f) * xanimation::details::AxisAngle(xmath::fvec3(1, 0, 0), R.m_X * 0.017453293f);
                xanimation::OffsetBone(S.view(), m_AnimPose, Tr.m_iOffset, Q, A.m_OffsetPosition, A.m_OffsetWeight, A.m_bOffsetModel, A.m_OffsetSpread);
            }
            if (Tr.m_CopyFrom != A.m_CopyFrom || Tr.m_CopyTo != A.m_CopyTo)
            {
                Tr.m_CopyFrom = A.m_CopyFrom; Tr.m_CopyTo = A.m_CopyTo; Tr.m_bCopyOffset = false;
                Tr.m_iCopyFrom = A.m_CopyFrom.empty() ? -1 : Skel.findBoneIndex(xstrtool::CRC32(A.m_CopyFrom));
                Tr.m_iCopyTo = A.m_CopyTo.empty() ? -1 : Skel.findBoneIndex(xstrtool::CRC32(A.m_CopyTo));
                const auto Ro = Skel.getRoles(); Tr.m_CopyArms = int(Ro.size()) == S.view().count() ? xanimation::FindReflexRig(S.view(), Ro) : xanimation::reflex_rig{};
                if (!A.m_CopyTo.empty())
                {
                    bool bArm = false; for (int a = 0; a < Tr.m_CopyArms.m_nArms; ++a) bArm = bArm || Tr.m_CopyArms.m_Arms[std::size_t(a)].m_Hand == Tr.m_iCopyTo;
                    std::printf("[AnimCopy] entity %llu: %s follows %s%s%c", (unsigned long long)Entity, A.m_CopyTo.c_str(), A.m_CopyFrom.c_str()
                        , Tr.m_iCopyFrom < 0 || Tr.m_iCopyTo < 0 ? ": NO such bone - off" : bArm ? " (a hand: its arm reaches)" : " (moved alone)", 10);
                    std::fflush(stdout);
                }
            }
            if (Tr.m_iCopyFrom < 0 || Tr.m_iCopyTo < 0) return;
            if (!Tr.m_bCopyOffset) { Tr.m_CopyOffset = A.m_bCopyKeepOffset ? xanimation::CopyOffset(S.view(), m_AnimPose, Tr.m_iCopyFrom, Tr.m_iCopyTo) : xanimation::rigid{}; Tr.m_bCopyOffset = true; }
            const xanimation::reflex_arm* pArm = nullptr;
            for (int a = 0; a < Tr.m_CopyArms.m_nArms; ++a) if (Tr.m_CopyArms.m_Arms[std::size_t(a)].m_Hand == Tr.m_iCopyTo) pArm = &Tr.m_CopyArms.m_Arms[std::size_t(a)];
            xanimation::bone_copy_params P; P.m_bRotation = A.m_bCopyRotation; P.m_bPosition = A.m_bCopyPosition; P.m_Weight = A.m_CopyWeight;
            Tr.m_CopyMiss = std::max(Tr.m_CopyMiss, xanimation::CopyBone(S.view(), m_AnimPose, Tr.m_iCopyFrom, Tr.m_iCopyTo, Tr.m_CopyOffset, P, pArm));
            {   // the measure: where To is against where the copy puts it
                xanimation::details::rigid_worlds W; xanimation::details::Worlds(S.view(), m_AnimPose, W);
                const auto Want = W.m_P[std::size_t(Tr.m_iCopyFrom)] + W.m_R[std::size_t(Tr.m_iCopyFrom)] * Tr.m_CopyOffset.m_P;
                Tr.m_CopyOff = std::max(Tr.m_CopyOff, (W.m_P[std::size_t(Tr.m_iCopyTo)] - Want).Length());
            }
            if (++Tr.m_CopyN % 120 == 0)
            {
                std::printf("[AnimCopy] entity %llu: %s from where it is kept at most %.1f cm over 120 frames (out of reach by %.1f cm)%c", (unsigned long long)Entity, Tr.m_CopyTo.c_str(), 100 * Tr.m_CopyOff, 100 * Tr.m_CopyMiss, 10);
                std::fflush(stdout); Tr.m_CopyOff = Tr.m_CopyMiss = 0;
            }
        }

        // KU2 (superset: Unreal's Spline IK; a snake's slither, a tail following its body; ik/xanimation_spline_ik.h): the chain From..To laid along
        // the path From has travelled in the world (the trail starts as the pose's own joints: a still body stays as posed); [AnimTrail] says
        // the chain once and, every 120 frames, how far the joints are from the path
        void ApplyTrail(const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, std::uint64_t Entity, const animation& A, const xmath::fmat4& L2W)
        {
            auto& Tr = m_Tracks[Entity];
            if (Tr.m_TrailFrom != A.m_TrailFrom || Tr.m_TrailTo != A.m_TrailTo)
            {
                Tr.m_TrailFrom = A.m_TrailFrom; Tr.m_TrailTo = A.m_TrailTo; Tr.m_TrailChain.clear(); Tr.m_Trail.m_Points.clear();
                const int F = BoneOrSay(Skel, A.m_TrailFrom, Entity, "Trail.From"), T = BoneOrSay(Skel, A.m_TrailTo, Entity, "Trail.To");
                for (int b = T; b >= 0 && F >= 0; b = S.m_Parent[std::size_t(b)]) { Tr.m_TrailChain.insert(Tr.m_TrailChain.begin(), b); if (b == F) break; }
                if (Tr.m_TrailChain.empty() || Tr.m_TrailChain.front() != F) Tr.m_TrailChain.clear();
                std::printf("[AnimTrail] entity %llu: %s..%s, %zu bones%s%c", (unsigned long long)Entity, A.m_TrailFrom.c_str(), A.m_TrailTo.c_str(), Tr.m_TrailChain.size()
                    , F >= 0 && T >= 0 && Tr.m_TrailChain.size() < 2 ? ": NO chain (From must be an ancestor of To) - off" : "", 10);
                std::fflush(stdout);
            }
            if (Tr.m_TrailChain.size() < 2) return;
            xanimation::details::rigid_worlds W; xanimation::details::Worlds(S.view(), m_AnimPose, W);
            float Len = 0;
            for (std::size_t i = 1; i < Tr.m_TrailChain.size(); ++i) Len += (W.m_P[std::size_t(Tr.m_TrailChain[i])] - W.m_P[std::size_t(Tr.m_TrailChain[i - 1])]).Length();
            const float Spacing = Len / float(Tr.m_TrailChain.size() - 1) * 0.5f;
            const auto Head = L2W * W.m_P[std::size_t(Tr.m_TrailChain.front())];
            if (!Tr.m_Trail.m_Points.empty() && (Head - Tr.m_Trail.m_Points.front()).Length() > Len) Tr.m_Trail.m_Points.clear();     // (a teleport: the body as posed where it lands, not stretched back to where it was)
            if (Tr.m_Trail.m_Points.empty()) for (const int b : Tr.m_TrailChain) Tr.m_Trail.m_Points.push_back(L2W * W.m_P[std::size_t(b)]);
            xanimation::UpdateTrail(Tr.m_Trail, Head, Spacing, Len * 1.25f);
            const auto Inv = L2W.InverseSRT();
            std::vector<xmath::fvec3> Ctrl; xanimation::TrailControl(Tr.m_Trail, Head, Ctrl);
            for (auto& C : Ctrl) C = Inv * C;
            xanimation::SolveSplineIK(S.view(), Tr.m_TrailChain, m_AnimPose, Ctrl);
            if (++Tr.m_TrailN % 120 == 0)       // the measure: the joints against the trail's polyline, in the model
            {
                xanimation::details::Worlds(S.view(), m_AnimPose, W);
                float Worst = 0;
                for (const int b : Tr.m_TrailChain)
                {
                    float Best = 1e9f;
                    for (std::size_t k = 0; k + 1 < Ctrl.size(); ++k)
                    {
                        const auto D = Ctrl[k + 1] - Ctrl[k]; const float t = std::clamp((W.m_P[std::size_t(b)] - Ctrl[k]).Dot(D) / std::max(D.LengthSq(), 1e-12f), 0.0f, 1.0f);
                        Best = std::min(Best, (Ctrl[k] + D * t - W.m_P[std::size_t(b)]).Length());
                    }
                    Worst = std::max(Worst, Best);
                }
                std::printf("[AnimTrail] entity %llu: joints off the path at most %.1f cm of a %.2f body (%zu trail points)%c", (unsigned long long)Entity, 100 * Worst, Len, Tr.m_Trail.m_Points.size(), 10);
                std::fflush(stdout);
            }
        }

        // KN4 (superset: KINEMATION's stabilize bone): the head kept steady in the world (motion/xanimation_stabilize.h); [AnimStabilize] compares the
        // head's turn rate in the world before and after, every 120 frames
        void ApplyStabilize(const xanimation::skeleton_data& S, std::uint64_t Entity, const animation& A, const xmath::fmat4& L2W)
        {
            auto& Tr = m_Tracks[Entity];
            const float Dt = m_GameDt >= 0 ? std::min(m_GameDt, 0.1f) : 1.0f / 60.0f;
            const auto E = L2W.ExtractRotation().NormalizeSafeCopy();
            const auto HeadWorld = [&]() { xanimation::details::rigid_worlds W; xanimation::details::Worlds(S.view(), m_AnimPose, W); return (E * W.m_R[std::size_t(S.m_LookAt.m_Head)]).NormalizeCopy(); };
            const auto In = HeadWorld();
            xanimation::stabilize_params P; P.m_Weight = A.m_StabilizeWeight; P.m_Smooth = A.m_StabilizeSmooth;
            xanimation::StabilizeHead(S.view(), S.m_LookAt, m_AnimPose, E, Dt, Tr.m_Stab, P);
            const auto Out = HeadWorld();
            const auto Turn = [](const xmath::fquat& a, const xmath::fquat& b) { return 2 * std::acos(std::min(1.0f, std::fabs(a.Dot(b)))); };
            if (Tr.m_bStabPrev && Dt > 0) { const double a = Turn(Tr.m_StabPrevIn, In) / Dt, b = Turn(Tr.m_StabPrevOut, Out) / Dt; Tr.m_StabIn += a * a; Tr.m_StabOut += b * b; ++Tr.m_StabN; }
            Tr.m_StabPrevIn = In; Tr.m_StabPrevOut = Out; Tr.m_bStabPrev = true;
            if (Tr.m_StabN >= 120)
            {
                std::printf("[AnimStabilize] entity %llu: the head's turn rate in the world rms %.1f deg/s from the animation, %.1f deg/s stabilized%c", (unsigned long long)Entity
                    , std::sqrt(Tr.m_StabIn / Tr.m_StabN) * 57.29578, std::sqrt(Tr.m_StabOut / Tr.m_StabN) * 57.29578, 10);
                std::fflush(stdout); Tr.m_StabIn = Tr.m_StabOut = 0; Tr.m_StabN = 0;
            }
        }

        // KN3 (superset: KINEMATION's procedural recoil): a small jolt tilts the spine with the push - fast in, a hold, a slower return (the reflex
        // envelope), on the lean's chain; no physics
        void ApplyFlinch(const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, std::uint64_t Entity, const animation& A, const xmath::fmat4& L2W)
        {
            auto& Tr = m_Tracks[Entity];
            if (Tr.m_pLeanSkel != &Skel) { Tr.m_pLeanSkel = &Skel; const auto Ro = Skel.getRoles(); Tr.m_LeanChain = int(Ro.size()) == S.view().count() ? xanimation::FindLeanChain(S.view(), Ro) : std::vector<int>{}; Tr.m_Lean = {}; Tr.m_bLeanPos = false; }
            if (Tr.m_LeanChain.empty()) return;
            if (Tr.m_FlinchSerial != A.m_FlinchSerial) { Tr.m_FlinchSerial = A.m_FlinchSerial; Tr.m_FlinchAge = 0; }
            xanimation::reflex_pose_params P; P.m_In = 0.06f; P.m_Hold = 0.05f; P.m_Out = 0.35f;
            const float W = xanimation::ReflexEnvelope(P, Tr.m_FlinchAge);
            Tr.m_FlinchAge += m_GameDt >= 0 ? std::min(m_GameDt, 0.1f) : 1.0f / 60.0f;
            if (W <= 0) return;
            const auto Q = L2W.ExtractRotation().NormalizeSafeCopy();
            const auto Dir = Q.ConjugateCopy() * A.m_FlinchDir;          // (model space)
            const auto Axis = xmath::fvec3(0, 1, 0).Cross(Dir).NormalizeSafeCopy();
            xanimation::ApplyLean(S.view(), Tr.m_LeanChain, m_AnimPose, Axis, A.m_FlinchAngle * W);
        }

        // Push recovery v2 stage 2 (motion/xanimation_balance_arms.h): the arms open by how hard balancing is - the game's Balance.Arms or a
        // recovery's target, whichever is larger - eased and rate-capped; the clip's own open arms are left alone
        void ApplyArms(const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, std::uint64_t Entity, const animation& A, const xmath::fmat4& L2W)
        {
            const float Target = std::clamp(std::max(A.m_BalanceArms, A.m_RecoverArms), 0.0f, 1.0f);
            auto It = m_Tracks.find(Entity);
            if (Target <= 0 && (It == m_Tracks.end() || It->second.m_Arms.m_W <= 0)) return;
            auto& Tr = m_Tracks[Entity];
            if (Tr.m_pArmsSkel != &Skel) { Tr.m_pArmsSkel = &Skel; const auto Ro = Skel.getRoles(); Tr.m_ArmsRig = int(Ro.size()) == S.view().count() ? xanimation::FindReflexRig(S.view(), Ro) : xanimation::reflex_rig{}; xanimation::SetElbowBends(S.view(), Tr.m_ArmsRig, S.m_Rest);
                if (Tr.m_ArmsRig.m_nArms == 0) { std::printf("[AnimArms] entity %llu: no arms in its skeleton's roles - balance arms off%c", (unsigned long long)Entity, 10); std::fflush(stdout); } }
            const float Dt = m_GameDt >= 0 ? std::min(m_GameDt, 0.1f) : 1.0f / 60.0f;
            const float Rate = A.m_RecoverArms > A.m_BalanceArms ? A.m_RecoverArmRate : 1.5f;
            const float W = xanimation::UpdateBalanceArms(Tr.m_Arms, Target, Dt, Rate);
            if (W > Tr.m_ArmsPeakW) Tr.m_ArmsPeakW = W;
            float Out[2] = { 0, 0 }, Add[2] = { 0, 0 };
            const auto Q = L2W.ExtractRotation().NormalizeSafeCopy();
            const auto Fall = A.m_RecoverArms > 0 ? Q.ConjugateCopy() * A.m_RecoverFall : xmath::fvec3(0, 0, 0);       // (model space)
            xanimation::balance_arms_params Pm;
            if (A.m_RecoverArms <= A.m_BalanceArms) Pm.m_ElbowPerW = 0;     // (the elbows bend in a recovery; a rope walker's arms stay long)
            if (Tr.m_ArmsRig.m_nArms > 0 && xanimation::ApplyBalanceArms(S.view(), Tr.m_ArmsRig, m_AnimPose, W, Fall, Tr.m_Arms.m_Time, Pm, Out, Add) > 0)
                { Tr.m_ArmsPeakDeg = std::max(Tr.m_ArmsPeakDeg, std::max(Out[0], Out[1]) * 57.29578f); Tr.m_ArmsPeakAdd = std::max(Tr.m_ArmsPeakAdd, std::max(Add[0], Add[1]) * 57.29578f); }
            if (Target <= 0 && W < 0.005f && Tr.m_ArmsPeakW > 0)      // (one opening over: its peak, for the trace and the gates)
            {
                std::printf("[AnimArms] entity %llu: arms opened to %.1f deg at most, %.1f deg over the clip (weight %.2f), and came back%c", (unsigned long long)Entity, Tr.m_ArmsPeakDeg, Tr.m_ArmsPeakAdd, Tr.m_ArmsPeakW, 10); std::fflush(stdout);
                Tr.m_ArmsPeakW = 0; Tr.m_ArmsPeakDeg = 0; Tr.m_ArmsPeakAdd = 0; Tr.m_Arms = {};
            }
        }

        // N2 (superset: KINEMATION's pivot/lean, Unreal's lean): the spine leans into the body's acceleration (motion/xanimation_lean.h), the body's
        // velocity from its frame's position update to update, in its own frame
        void ApplyLeanTo(const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, std::uint64_t Entity, const animation& A, const xmath::fmat4& L2W)
        {
            auto& Tr = m_Tracks[Entity];
            if (Tr.m_pLeanSkel != &Skel) { Tr.m_pLeanSkel = &Skel; const auto Ro = Skel.getRoles(); Tr.m_LeanChain = int(Ro.size()) == S.view().count() ? xanimation::FindLeanChain(S.view(), Ro) : std::vector<int>{}; Tr.m_Lean = {}; Tr.m_bLeanPos = false; }
            if (Tr.m_LeanChain.empty()) return;
            const float Dt = m_GameDt >= 0 ? std::min(m_GameDt, 0.1f) : 1.0f / 60.0f;
            const auto Pos = L2W.ExtractPosition(); const auto Q = L2W.ExtractRotation().NormalizeSafeCopy();
            const float Sc = std::max(L2W.ExtractScale().m_X, 1e-6f);
            const float Took = Tr.m_LeanClock.Take(!Tr.m_bLeanPos || (Pos - Tr.m_LeanPrevPos).LengthSq() > 1e-12f, Dt, m_GameSteps, m_GameStepDt);      // (0: the body has not made a step yet, and leans as it did)
            auto V = Tr.m_bLeanPos && Took > 0 ? (Pos - Tr.m_LeanPrevPos) * (1.0f / Took) : xmath::fvec3(0, 0, 0);
            if (V.Length() > 20.0f * Sc) V = Tr.m_Lean.m_PrevVel * Sc;      // (a teleport: no acceleration)
            Tr.m_LeanPrevPos = Pos; Tr.m_bLeanPos = true;
            xanimation::lean_params P; P.m_Amount = A.m_LeanAmount; P.m_MaxAngle = A.m_LeanMaxAngle * 0.017453293f; P.m_Smooth = A.m_LeanSmooth;
            auto& Axis = Tr.m_LeanAxis;
            const float Angle = Took > 0 || !Tr.m_Lean.m_bInit ? xanimation::UpdateLean(Tr.m_Lean, Q.ConjugateCopy() * V * (1.0f / Sc), Tr.m_LeanClock.m_Took, P, Axis) : Tr.m_Lean.m_Angle;      // (model space: the character's own units, g in them)
            xanimation::ApplyLean(S.view(), Tr.m_LeanChain, m_AnimPose, Axis, Angle);
            Tr.m_LeanMax = std::max(Tr.m_LeanMax, Angle * 57.29578f); Tr.m_LeanSeen.push_back(Angle * 57.29578f);
            if (++Tr.m_LeanN % 120 == 0)
            {
                std::printf("[AnimLean] entity %llu: %zu spine bones, largest lean over the last 120 frames %.1f deg (median %.1f)%c", (unsigned long long)Entity, Tr.m_LeanChain.size(), Tr.m_LeanMax, (std::nth_element(Tr.m_LeanSeen.begin(), Tr.m_LeanSeen.begin() + std::ptrdiff_t(Tr.m_LeanSeen.size() / 2), Tr.m_LeanSeen.end()), Tr.m_LeanSeen[Tr.m_LeanSeen.size() / 2]), 10);
                std::fflush(stdout); Tr.m_LeanMax = 0; Tr.m_LeanSeen.clear();
            }
        }

        // S1 (KINEMATION superset): the Animation's overlay slot on m_AnimPose - a new Play starts it, Clip -1 eases it out; its mask is FromBone and
        // everything under it, faded in over the first two bones (blend/xanimation_overlay.h, the authoring layers' own mix)
        const animation*                            m_pOverlayAnim = nullptr;
        xanimation::pose                            m_OvPose, m_OvRef;
        void ApplyOverlaySlot(const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, const xanim_package::anim_package& Pkg, std::uint64_t Entity, const animation& A)
        {   // (the layers from the lowest to the highest)
            for (const int k : A.m_LayerSlots->Order()) ApplyOverlayLayer(Skel, S, Pkg, Entity, A, const_cast<animation&>(A).Layer(k), k);
        }
        void ApplyOverlayLayer(const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, const xanim_package::anim_package& Pkg, std::uint64_t Entity, const animation& A, const animation::layer_ref& Y, int k)
        {
            auto& Trk = m_Tracks[Entity]; auto& Tr = k ? Trk.m_MoreOv[std::size_t(k - 1)] : static_cast<over_slot&>(Trk);
            if (Y.m_Play != Tr.m_OvPlay)
            {
                Tr.m_OvPlay = Y.m_Play;
                if (Y.m_Clip >= 0)
                {
                    // (a new layer while one plays: the old one fades out under it on its own clock - restarted in place, its weight went to 0 in one
                    // frame and the hands jumped 11-16 cm, SmokeTests rig UL1 2026-12-21: a shove asked over a strike's last quarter)
                    if (Tr.m_Ov.m_bActive && Tr.m_Ov.m_Weight > 0 && Tr.m_OvClip >= 0 && Tr.m_OvMask.size() == std::size_t(S.view().count()))
                    { Tr.m_OvOut = Tr.m_Ov; Tr.m_OvOut.Stop(); Tr.m_OvOutClip = Tr.m_OvClip; Tr.m_OvOutMask = Tr.m_OvMask; Tr.m_bOvOutAdd = Tr.m_bOvAdd; }
                    Tr.m_Ov.Start(); Tr.m_OvClip = Y.m_Clip; Tr.m_bOvAdd = Y.m_bAdditive;
                    std::printf("[AnimOverlay] entity %llu: clip %d over the pose from %s (%s%s)%c", (unsigned long long)Entity, Y.m_Clip, Y.m_From.empty() ? "the root" : Y.m_From.c_str(), Y.m_bAdditive ? "additive" : "override", Y.m_bLoop ? ", loop" : "", 10);
                    std::fflush(stdout);
                }
            }
            if (Tr.m_OvOut.m_bActive && Tr.m_OvOutClip >= 0 && Tr.m_OvOutClip < int(Pkg.getClips().size()) && Tr.m_OvOutMask.size() == std::size_t(S.view().count()))
            {   // (the outgoing layer, under the new one)
                const auto& Co = Pkg.getClips()[std::size_t(Tr.m_OvOutClip)];
                xanimation::overlay_params Po; Po.m_BlendIn = A.m_OverlayBlendIn; Po.m_BlendOut = A.m_OverlayBlendOut; Po.m_Speed = A.m_OverlaySpeed; Po.m_bLoop = true;
                const float Wo = xanimation::AdvanceOverlay(Tr.m_OvOut, Po, Co.m_FPS > 0 ? float(Co.m_nFrames) / float(Co.m_FPS) : 0.0f, m_GameDt >= 0 ? std::min(m_GameDt, 0.1f) : 1.0f / 60.0f);
                if (Wo > 0 && xanimation::SampleClip(S, Pkg, Tr.m_OvOutClip, std::min(Tr.m_OvOut.m_Time, Co.m_FPS > 0 ? float(Co.m_nFrames - 1) / float(Co.m_FPS) : 0.0f), false, m_OvPose, m_AnimScratch)
                    && (!Tr.m_bOvOutAdd || xanimation::SampleClip(S, Pkg, Tr.m_OvOutClip, 0.0f, false, m_OvRef, m_AnimScratch)))
                    xanimation::ApplyOverlay(m_AnimPose, m_OvPose, Tr.m_OvOutMask, Wo, Tr.m_bOvOutAdd, &m_OvRef);
            }
            const bool bWasActive = Tr.m_Ov.m_bActive;
            if (Y.m_Clip < 0 || Y.m_Clip != Tr.m_OvClip) Tr.m_Ov.Stop();
            if (!Tr.m_Ov.m_bActive || Tr.m_OvClip < 0 || Tr.m_OvClip >= int(Pkg.getClips().size())) return;
            const auto& C = Pkg.getClips()[std::size_t(Tr.m_OvClip)];
            const float Len = C.m_FPS > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 0.0f;
            xanimation::overlay_params P; P.m_BlendIn = A.m_OverlayBlendIn; P.m_BlendOut = A.m_OverlayBlendOut; P.m_Speed = A.m_OverlaySpeed; P.m_bLoop = Y.m_bLoop;
            const float W = xanimation::AdvanceOverlay(Tr.m_Ov, P, Len, m_GameDt >= 0 ? std::min(m_GameDt, 0.1f) : 1.0f / 60.0f);
            Tr.m_OvPeak = Tr.m_Ov.m_Age <= 0.05f ? W : std::max(Tr.m_OvPeak, W);
            if (bWasActive && !Tr.m_Ov.m_bActive) { std::printf("[AnimOverlay] entity %llu: clip %d done after %.2f s (peak weight %.2f)%c", (unsigned long long)Entity, Tr.m_OvClip, Tr.m_Ov.m_Age, Tr.m_OvPeak, 10); std::fflush(stdout); }
            if (W <= 0) return;
            if (Tr.m_OvMask.size() != std::size_t(S.view().count()) || Tr.m_OvFrom != Y.m_From)
            {
                Tr.m_OvFrom = Y.m_From;
                xanimation::mask_rules M;
                int B = 0;
                if (!Y.m_From.empty() && Y.m_From.front() == '<')
                {   // (a role, "<spine>": the first bone with it - the game's layer works on any skeleton whose roles were found)
                    constexpr const char* N[] = { "none", "root", "hips", "spine", "neck", "head", "clavicle", "upperarm", "lowerarm", "hand", "thigh", "calf", "foot", "toe" };
                    auto Want = Y.m_From.substr(1, Y.m_From.find('>') - 1); const auto Ro = Skel.getRoles(); B = -1;
                    int Nth = 0; if (const auto c = Want.find(':'); c != std::string::npos) { Nth = std::atoi(Want.c_str() + c + 1); Want.resize(c); }      // ("<upperarm:1>": the second one)
                    for (int r = 0; r < int(std::size(N)) && B < 0; ++r) if (Want == N[r]) for (int b = 0; b < int(Ro.size()); ++b) if (Ro[std::size_t(b)] == r && Nth-- == 0) { B = b; break; }
                    if (B < 0) std::printf("[AnimBones] entity %llu: Overlay.FromBone role '%s' has no bone in its skeleton%c", (unsigned long long)Entity, Y.m_From.c_str(), 10);
                    // (a role-based layer leaves the HEAD to the look - LookAhead, a look-at: a strike over a strafe turned the head with the clip, and
                    // the head no longer led the turns, SmokeTests rig UL1 turn.head_lead -0.88 s. The neck and under it keep the pose below)
                    for (int b = 0; b < int(Ro.size()) && B >= 0 && Ro[std::size_t(B)] != 4 && Ro[std::size_t(B)] != 5; ++b) if (Ro[std::size_t(b)] == 4) { M.m_Entries.push_back({ b, 0.0f, true, 0 }); break; }
                }
                else if (!Y.m_From.empty()) B = BoneOrSay(Skel, Y.m_From, Entity, "Overlay.FromBone");
                if (B >= 0) M.m_Entries.push_back({ B, 1.0f, true, Y.m_From.empty() ? 0 : 2 });
                Tr.m_OvMask = xanimation::FlattenMask(S.view(), M);
            }
            if (!xanimation::SampleClip(S, Pkg, Tr.m_OvClip, Tr.m_Ov.m_Time, false, m_OvPose, m_AnimScratch)) return;
            if (Y.m_bAdditive && !xanimation::SampleClip(S, Pkg, Tr.m_OvClip, 0.0f, false, m_OvRef, m_AnimScratch)) return;
            // (LOCAL: the layer follows the hips. Kept in the character's frame (rotation_space::SKELETON_MODEL) was worse - these clips' bodies drift
            // up to 32 deg in their own frame and the chest went with it: shove twist p90 18 -> 67 deg, the strafe's chest off its facing 47 -> 56,
            // SmokeTests rig UL3 vs UL2 2026-12-21)
            xanimation::ApplyOverlay(m_AnimPose, m_OvPose, Tr.m_OvMask, W, Y.m_bAdditive, &m_OvRef);
            // WEIGHT (Tomas 2026-12-21: the layer "lacks weight / momentum ... a local solution to a global problem"): a role-based layer (the
            // game's Locomotion.Layer) carries the clip's whole-body response onto the legs - the pelvis over the feet, the hips' turn - with the
            // feet kept where the legs had them (motion/xanimation_action_weight.h)
            if (A.m_OverlayBody > 0 && !Y.m_bAdditive && !Y.m_From.empty() && (Y.m_From.starts_with("<spine") || Y.m_From.starts_with("<hips")) && S.m_Warp.valid()
                && xanimation::SampleClip(S, Pkg, Tr.m_OvClip, 0.0f, false, m_OvRef, m_AnimScratch))
            {
                xanimation::action_weight_params Aw; Aw.m_Weight = W * std::min(1.0f, A.m_OverlayBody);
                const auto Ro = Skel.getRoles(); for (int b = 0; b < int(Ro.size()); ++b) if (Ro[std::size_t(b)] == 4) { Aw.m_Neck = b; break; }
                Trk.m_OvWeight = xanimation::ApplyActionWeight(S.view(), S.m_Warp, m_AnimPose, m_OvPose, m_OvRef, Aw);
            }
        }

        // the poses an entity showed on its last two frames, what posed it, and its transition (K1)
        struct over_slot
        {
            xanimation::overlay_state               m_Ov;           // S1: the overlay slot (its time and weight), what started it, its mask
            std::uint32_t                           m_OvPlay = 0;
            int                                     m_OvClip = -1;
            xanimation::overlay_state               m_OvOut; int m_OvOutClip = -1; std::vector<float> m_OvOutMask; bool m_bOvOutAdd = false;      // (a layer fading out under a new one)
            std::string                             m_OvFrom;
            std::array<arm_keep, 4>                 m_Keep{}; std::array<std::array<xmath::fvec3, 3>, 4> m_LimbWas{}; bool m_bLimbWas = false, m_bKeep = false;      // (KeepLimbsOut: two arms, two legs, held out of a wall now)
            std::vector<float>                      m_OvMask;
            float                                   m_OvPeak = 0;
            bool                                    m_bOvAdd = false;
        };
        // What of a mesh's soles hangs on the joints its feet stand on, a list for each leg in that joint's own frame, and how high the lowest of it is in the body as it was made
        struct toe_pads { struct pad { std::vector<xmath::fvec3> m_At; float m_Rest = 0; }; std::vector<pad> m_Legs; };
        struct anim_track : over_slot
        {
            std::uint64_t                           m_Source = 0;
            const void*                             m_pSkel  = nullptr;
            xanimation::reach_state                 m_Reach, m_Hold; xanimation::reach_result m_ReachOut, m_HoldOut; unsigned m_ReachBusy = 0; xanimation::mouth_state m_Mouth; xanimation::tail_state m_TailHold; xanimation::reach_result m_TailOut; xanimation::mouth_habit m_MouthHabit;        // (a hand that uses a thing; busy: a bit per hand not to use)
            xanimation::pose                        m_Cur, m_Prev;
            std::chrono::steady_clock::time_point   m_T;
            xanimation::inertializer                m_In;
            const void*                             m_pStancePkg = nullptr; int m_StanceClip = -1; std::array<std::array<xmath::fvec3, 8>, 2> m_Stance{};     // (THE STANCE: the package's idle and where its feet are, plain and mirrored)
            xanimation::foot_lock_state             m_Lock;         // (FootLock: the feet's pins)
            const toe_pads*                         m_pToes = nullptr; std::array<xanimation::toe_state, 4> m_ToeBent{};      // (its shoes' soles, from its mesh: the Animation system's)
            xanimation::ground_hips                 m_GroundHips;   // (GROUND: how far the hips went after the ground)
            float                                   m_GroundAt = 1e30f; // (GROUND: the height in the world the ground under the feet was measured from; 1e30: not known)
            xanimation::rise_carry                  m_GroundTilt;   // (GROUND: the same for the tilt of a back that lies level)
            xanimation::rise_carry                  m_GroundCarry;  // (GROUND: the body's own rise, and what of it the hips keep where it changes)
            xanimation::ground_hips                 m_GroundLack;   // (GROUND, on all fours: how far they came down for a standing leg that is too short)
            std::vector<std::array<float, 2>>       m_GroundUnder;          // (GROUND, for a recording: a foot's bone and how high the ground is under it, model units; empty on level ground)
            float                                   m_GroundPitch = 0;      // (GROUND, on all fours: how far the hill tilted the back; rad, the front up)
            std::array<float, 3>                    m_GroundDid{};  // (GROUND, for a recording: the hips' way, what the short leg asked, what it got; model units)
            xanimation::landing_give                m_Give; xanimation::righting m_Right; std::chrono::steady_clock::time_point m_RightT{}; xanimation::landing_blow m_Fell; float m_GiveT = 0, m_Gather = 0;      // (a landing's blow in the legs; how the hips came down, model units; Gather: how far it is down on its legs before a leap, of their length: who sends it says it, each frame)
            std::vector<xmath::fquat>               m_LegWas, m_LegOff, m_LegClip, m_LegClipWas; float m_LegFade = 0, m_HipsUp = 1; bool m_bOffFeet = false; xmath::fvec3 m_HipClip{ 0, 0, 0 }, m_HipClipWas{ 0, 0, 0 }, m_HipWas{ 0, 0, 0 }, m_HipOff{ 0, 0, 0 };     // (the legs as last drawn, and what is left of the change of hands between the lock and the floor)
            struct fade_layer { int m_Clip = -1; float m_Time = 0, m_Rate = 1, m_Age = 1e9f, m_T = 0.3f, m_Out = 0, m_From = 0; bool m_bMirror = false; int m_SpaceB = -1; float m_SpaceW = 0, m_SpaceOff = 0; bool m_bAir = false; };      // (Out: seconds since its clip ran out under the fade, 0 while it plays; From: where the clip over it was then. bAir: a clip of the air; the others stay on the floor they ran on while a jump leaves it)
            std::array<float, 8>                    m_FadeHeld{}, m_FadeHeldOld{}; std::size_t m_nFadeHeld = 0;      // (per leg: how much higher the cross-fade has the sole than the new clip has it, and than the one before it)
            float                                   m_YawWas = 0, m_TurnWas = 0;      // (which way it faced a frame ago, and how fast it turned: TurnOn)
            xanimation::live_back_state             m_LiveBack;     // (an animal's back that goes with its steps: LiveBack)
            xanimation::mood                        m_Mood = xanimation::mood::RELAXED; float m_MoodW = 0, m_Lively = 0.5f;     // (its Expression, as asked: Feel)
            xanimation::mood_body_state             m_BodyShape;      // (ears, neck, head and how low it goes, as the mood shows now)
            xanimation::chain_shape                 m_TailAsk; xanimation::chain_shape_state m_TailShape;     // (the tail's shape in the mood asked last, and as it is shown)
            std::vector<fade_layer>                 m_Fade; fade_layer m_FadeNow; const void* m_pFadePkg = nullptr; xanimation::warp_params m_WarpNow, m_WarpFrom; float m_WarpAge = 1e9f, m_WarpGap = 0, m_Whole = 0, m_PoseDt = -1;     // (CrossFade: the clips still playing under the one that plays, oldest first)
            xanimation::pose                        m_InPre, m_InPost; bool m_bInPair = false;     // (the pose just before and after the blend's offset: the settle plans against where the blend is going)
            std::chrono::steady_clock::time_point   m_LockT{};
            xanimation::look_at_state               m_Look;         // (LookAt: the aim's eased angles and weight)
            std::chrono::steady_clock::time_point   m_LookT{}, m_MoodT{};
            float                                   m_AheadBody = 0, m_LookCalm = 0; bool m_bAheadBody = false;    // (LookAhead: the body's yaw at the last pose, rad)
            float                                   m_ForceBlend = 0, m_StartDt = 0, m_LastDt = 0;    // (m_LastDt: how far apart the last two poses were shown; HandOver: the next transition's blend and its poses' spacing)
            float                                   m_MinBlend = 0;     // (LongerBlend: the next transition's blend at least this - an action far from the pose it leaves)
            std::array<over_slot, xanimation::layer_slots_v - 1> m_MoreOv;      // (the other layers)
            xanimation::action_weight_result        m_OvWeight;         // (the layer's weight on the body this frame: the pelvis' shift, the hips' turn)
            xanimation::spring_state                m_Spring;       // N1: the secondary-motion chain (its bones by name, its points)
            xanimation::wall_stand                  m_WallStand; float m_OutV = 0, m_DrawnV = 0, m_HeldGone = 0, m_HeldInto = 0, m_HeldYaw2 = 0; bool m_bCorner = false;      // (the update's: a wall holds it back from all it was asked; how fast the drawn body goes, level; how far it has come toward the wall that holds it, since it holds; an animal's: what of its ask went into that wall; in a corner, the wall it met before)
            float                                   m_WarpAngleV = 0, m_HeldT = 0, m_HeldYaw = 0;       // (the update's: how fast an animal's bend toward a new way changes; how long the world has held the body back, s, and which way, world. The component is full)
            xanimation::turn_steps_state            m_TurnSteps;    // an animal's steps in a turn
            std::vector<std::array<float, 11>> m_Near;      // (for a recording alone: what is solid round it, as seen from above: entity, kind, x, z, half x, half z, yaw, low, high, tilt; the kind: 0 stands, 1 loose, 2 its own capsule, 3 its own long parts, 4 the mount it rides, whose shapes are wider than its skin)
            std::array<xanimation::body_part, int(xanimation::long_part::COUNT)> m_Solid{}; int m_nSolid = 0; float m_SolidHead = 0; double m_BrakedAt = -1; xmath::fvec3 m_StrikeGo{ 0, 0, 0 }; float m_StrikeAsked = 0, m_WayRound = 0, m_WayAsk = 0, m_TurnHeld = 0, m_TurnSlow = 1, m_WithRate = 0, m_Size = 0;      // (m_TurnSlow: how much of its turning a wall leaves it; m_WithRate: rad/s, how fast the way asked turns, evened out; m_Size: how high its hips stand, m; the way round it turns because the other has no room, +-1, and what was asked as it chose; how long a wall has held its turn)
                 // (what of it is solid besides its capsule, as last drawn, model space; how much of its neck and head: none while its mouth uses a thing)
            // (an animal comes about, ComeAbout: how fast its hips go to the side because it turns round a point ahead of them, world, and that point, eased; how fast its feet have to go, asked and now, world. 0: as fast as it goes)
            xmath::fvec3                            m_Swing{ 0, 0, 0 }; xmath::fvec3 m_BodyV{ 0, 0, 0 }; float m_BodyT = -1;      // (how fast the drawn body went by its clip, m/s, world, and when)
            float m_Pivot = 0, m_FeetAsk = 0, m_FeetGo = 0, m_LineWas = 0;
            xanimation::tow_state                   m_Tow;          // an animal's tail towed by its hips
            std::vector<float>                      m_Parted;                     // (how far each knee is turned aside for the leg beside it, rad)
            float                                   m_TowTurn = 0, m_TowFar = 0;    // (how far warping turned the hips, and where along the body the tail starts)
            std::string                             m_SpringFrom;
            std::vector<int>                        m_SpringChain;
            int                                     m_SpringTip = -1;
            float                                   m_SpringMax = 0; int m_SpringN = 0;
            xanimation::lean_state                  m_Lean;         // N2: the eased acceleration, the body's last position, the spine chain (for its skeleton)
            xmath::fvec3                            m_LeanPrevPos{ 0, 0, 0 }, m_LeanAxis{ 1, 0, 0 }; bool m_bLeanPos = false; xanimation::step_clock m_LeanClock;
            const xskeleton::skeleton*              m_pLeanSkel = nullptr;
            std::vector<int>                        m_LeanChain;
            float                                   m_LeanMax = 0; int m_LeanN = 0; std::vector<float> m_LeanSeen;
            std::uint32_t                           m_FlinchSerial = 0; float m_FlinchAge = 1e9f;      // KN3
            struct rung_hold { xmath::fvec3 m_Prev{ 0, 0, 0 }, m_At{ 0, 0, 0 }; float m_W = 0; bool m_bOn = false, m_bHave = false; };
            std::array<rung_hold, 4>                m_Rung{};       // (RungHands: each hand's and foot's hold on a ladder's rung)
            std::array<xanimation::held_hand, 2>    m_Held{};       // (a traversal's hands: how far each was off its clip's as it let go)
            xmath::fvec3                            m_BlowOff{ 0, 0, 0 }; std::uint32_t m_BlowSwitch = 0;      // (a blow's limb: how far it is pushed to its goal now)
            xanimation::balance_arms_state          m_Arms; xanimation::reflex_rig m_ArmsRig; const xskeleton::skeleton* m_pArmsSkel = nullptr; float m_ArmsPeakW = 0, m_ArmsPeakDeg = 0, m_ArmsPeakAdd = 0;      // v2 stage 2
            const xanimation::aim_space*            m_pAimSpace = nullptr; xanimation::look_at_chain m_AimPoseChain; xanimation::look_at_state m_AimSt; std::vector<float> m_AimMask; std::chrono::steady_clock::time_point m_AimT;     // aim poses
            float                                   m_AimOff = -1; xmath::fvec3 m_AimLine{ 0, 0, 0 };      // (how far the aim is off its target now, deg; -1: not aiming)
            std::string                             m_AimBone; xmath::fvec3 m_AimAxis{ 0, 0, 0 };     // S2: the aim chain for this bone and axis (rebuilt when they change)
            xanimation::look_at_chain               m_AimChain;
            int                                     m_AimN = 0; float m_AimErr = 0;
            std::string                             m_CopyFrom, m_CopyTo; int m_iCopyFrom = -1, m_iCopyTo = -1; bool m_bCopyOffset = false;     // S3
            xanimation::rigid                       m_CopyOffset; xanimation::reflex_rig m_CopyArms;
            int                                     m_CopyN = 0; float m_CopyMiss = 0, m_CopyOff = 0;
            std::string                             m_OffsetBone; int m_iOffset = -1;
            std::string                             m_TrailFrom, m_TrailTo; std::vector<int> m_TrailChain; xanimation::spline_trail m_Trail; int m_TrailN = 0;      // KU2
            std::string                             m_StackText; std::vector<fixup> m_Stack;       // KU3: its own order, as parsed
            xanimation::stabilize_state             m_Stab;         // KN4: the eased head; the measure (the head's turn rate before and after, squared, summed)
            xmath::fquat                            m_StabPrevIn, m_StabPrevOut; bool m_bStabPrev = false; double m_StabIn = 0, m_StabOut = 0; int m_StabN = 0;
        };
        std::unordered_map<std::uint64_t, anim_track>&  m_Tracks = m_Sh.m_Tracks;
        struct shared
        {
            std::unordered_map<const void*, xanimation::skeleton_data> m_AnimSkeleton; std::unordered_map<const void*, xanimation::aim_space> m_AimSpaces;
            std::unordered_map<const xanim_package::anim_package*, std::pair<const void*, int>> m_StandClip;
            std::unordered_map<std::uint64_t, posed> m_Posed; std::unordered_map<std::uint64_t, yielding> m_Yield; std::unordered_map<std::uint64_t, anim_track> m_Tracks;
            std::unordered_map<std::uint64_t, reach_ask> m_Reaches, m_Holds, m_TailReaches, m_TailHolds; std::uint32_t m_Update = 0;
            struct load { xanimation::hips_give m_G; float m_Height = 0, m_Most = 0; bool m_bHeld = false; }; std::unordered_map<std::uint64_t, load> m_Loads;      // (whose back carries somebody, and how it gives under them)
            std::unordered_map<std::uint64_t, sitting> m_Sits;      // (who sits on another's back: animation_system::SeatRiders, between the poses of those who carry and those who ride)
        };
        // What posing this character would add to the shared part, added now (one thread)
        void Prepare(const xskeleton::skeleton& Skel, const xanim_package::anim_package* pPkg, bool bClip, const animation& A, std::uint64_t Entity)
        {
            (void)m_Tracks[Entity]; (void)m_Posed[Entity]; auto& S = SkeletonOf(Skel); if (!pPkg || !bClip) return;
            (void)ShownClip(Skel, *pPkg, A); (void)AimSpaceOf(Skel, S, *pPkg);
        }

        // CROSS-FADE (2026-12-24): between movement clips the old one goes on playing underneath while the new one comes in, so both sides of the change
        // move as clips do. Easing out a frozen difference in 0.15 s (inertialization) is right for a near pose; the matcher's clips are 15-40 cm of
        // leg apart, and that took 10-20 cm of it in a single frame. A change during a fade is another layer on top. An action is entered in 0.2 s (it must read
        // at once) and left in 0.3; two bodies in one clip, a fall and a get-up keep the inertializer
        // (0.3 s: with both of our clip sets 0.3, 0.4 and 0.5 leave as few jumps, 0.3 the least foot sliding)
        static float FadeTime(void) noexcept { static const float s = [] { const char* e = xlionrender::Env("XLION_ANIM_XFADE"); return e && *e ? float(std::atof(e)) : 0.3f; }(); return s; }
        static float FadeWeight(float Age, bool bLeg, float T = -1) noexcept
        {
            static const float s_Legs = [] { const char* e = xlionrender::Env("XLION_ANIM_XFADE_LEGS"); return e && *e ? float(std::atof(e)) : 1.0f; }();      // (the legs' fade is this many times quicker)
            const float x = std::clamp(Age * (bLeg ? s_Legs : 1.0f) / std::max(1e-3f, T > 0 ? T : FadeTime()), 0.0f, 1.0f); return x * x * (3 - 2 * x);
        }
        void CrossFade(const xanimation::skeleton_data& S, const xskeleton::skeleton& Skel, std::uint64_t Entity, const xanim_package::anim_package* pPkg, int iClip, float Time, bool bMirror, std::uint64_t Source, xanimation::pose& P) noexcept
        {
            auto& Tr = m_Tracks[Entity]; const auto* pA = m_pSpringAnim; auto& N = Tr.m_FadeNow; Tr.m_nFadeHeld = 0;
            const bool bHad = Tr.m_pSkel == &Skel && Tr.m_Cur.count() == P.count(), bAct = pA && ((pA->m_bOneShot && !pA->m_bTip) || pA->m_bTrav || pA->m_Fight != animation::fight::NONE);
            static const int   s_Act  = [] { const char* e = xlionrender::Env("XLION_ANIM_XFADE_ACT"); return e && *e ? std::atoi(e) : 7; }();                // (1 an action asked for, 2 a climb or a vault, 4 a blow; 0: movement only)
            static const float s_ActT = [] { const char* e = xlionrender::Env("XLION_ANIM_XFADE_ACT_T"); return e && *e ? float(std::atof(e)) : 0.2f; }();
            const bool bMay = !bAct || (pA->m_Fight != animation::fight::NONE ? (s_Act & 4) != 0 : pA->m_bTrav ? (s_Act & 2) != 0 : (s_Act & 1) != 0);
            const bool bMoves = pPkg && pA && pA->m_bMatching && bMay && !pA->m_bPair && !pA->m_bDown && Tr.m_ForceBlend <= 0;
            const float Dt = bHad ? Elapsed(Tr.m_T, std::chrono::steady_clock::now()) : 0.0f;
            Tr.m_PoseDt = bHad ? Dt : -1.0f;
            if (!bHad) Tr.m_WarpAge = 1e9f; else if (Tr.m_Source != Source) { Tr.m_WarpFrom = Tr.m_WarpNow; Tr.m_WarpAge = 0; } else Tr.m_WarpAge += Dt;
            if (!bHad || !bMoves || FadeTime() <= 0) { Tr.m_Fade.clear(); N = {}; Tr.m_pFadePkg = nullptr; return; }
            const auto Len = [&](int c) { const auto& C = pPkg->getClips()[std::size_t(c)]; return C.m_FPS > 0 ? float(C.m_nFrames) / float(C.m_FPS) : 0.0f; };
            const bool bNew = Tr.m_Source != Source;
            if (bNew && N.m_Clip >= 0 && Tr.m_pFadePkg == pPkg)
            {
                Tr.m_Fade.push_back(N); if (Tr.m_Fade.size() > 4) Tr.m_Fade.erase(Tr.m_Fade.begin());
                Tr.m_Source = Source; Tr.m_MinBlend = 0; N = {}; N.m_Age = 0; N.m_T = bAct ? s_ActT : FadeTime();       // (the change is the fade's: nothing for the inertializer to start)
                // (into a crouch and out of it: as long as a body takes to let itself down. In 0.3 s the hips went down 47 cm at 2.4 m/s, a fall's speed; at the height
                // of a gait's bob nothing changes)
                if (!bAct && S.m_Warp.valid() && S.m_Rest.count() == P.count())
                {
                    thread_local xanimation::details::rigid_worlds Wh; const std::size_t h = std::size_t(S.m_Warp.m_Hips); const auto View = S.view(); const auto Up = [&](const xanimation::pose& X) { xanimation::details::Worlds(View, X, Wh); return Wh.m_P[h].m_Y; };
                    const float Was = Up(Tr.m_Cur), To = Up(P), H = std::max(1e-3f, Up(S.m_Rest)); N.m_T = std::max(N.m_T, std::min(0.8f, 1.5f * std::fabs(To - Was) / (0.45f * std::sqrt(9.81f * H))));
                }
            }
            else if (bNew || Tr.m_pFadePkg != pPkg) { Tr.m_Fade.clear(); N = {}; }      // (from an action: the inertializer's)
            else { if (Dt > 0) if (const float R = (Time - N.m_Time) / Dt; R > 0.2f && R < 2.1f) N.m_Rate = R; N.m_Age += Dt; }
            N.m_Clip = iClip; N.m_Time = Time; N.m_bMirror = bMirror; N.m_SpaceB = pA->m_SpaceB < int(pPkg->getClips().size()) ? pA->m_SpaceB : -1; N.m_SpaceW = pA->m_SpaceW; N.m_SpaceOff = pA->m_SpaceOff; N.m_bAir = pA->m_AirPart != animation::air_part::NONE || pA->m_bAirNow; Tr.m_pFadePkg = pPkg;      // (off the floor it went with the body, also one that is no jump's: a set without a jump's clips that changed its clip half way up was drawn on the floor, 1.4 m under itself, for one picture)
            // (A CLIP THAT RUNS OUT while it still shows goes on as the one that takes over does, from where it ended. Standing still in its last frame it carried the foot
            // on the ground along at the hips' speed: 0 to 5 cm in one frame, after every running start - one change of clip in four ran out so, 2026-12-25)
            static const bool s_Carry = [] { const char* e = xlionrender::Env("XLION_ANIM_CARRY"); return !(e && *e == '0'); }();
            for (std::size_t k = 0; k < Tr.m_Fade.size(); ++k)
            {
                auto& L = Tr.m_Fade[k]; L.m_Age += Dt; L.m_Time += Dt * L.m_Rate; const float T = Len(L.m_Clip);
                if (pPkg->getClips()[std::size_t(L.m_Clip)].m_bLoop) { if (T > 0) L.m_Time = std::fmod(L.m_Time, T); }
                else
                {
                    const float End = T - 1.0f / std::max(1.0f, float(pPkg->getClips()[std::size_t(L.m_Clip)].m_FPS)), Past = L.m_Time - End;      // (its last key)
                    if (L.m_Out > 0) L.m_Out += Dt; else if (s_Carry && Past > 0 && Past < Dt * L.m_Rate)
                    {   // (kept as a time, not counted back by the rate: that is measured, and changes)
                        const auto& U = k + 1 < Tr.m_Fade.size() ? Tr.m_Fade[k + 1] : N; const float Tu = Len(U.m_Clip);
                        L.m_Out = Past / std::max(0.2f, L.m_Rate); L.m_From = U.m_Time - std::min(L.m_Out, U.m_Age) * U.m_Rate;
                        if (L.m_From < 0) L.m_From = pPkg->getClips()[std::size_t(U.m_Clip)].m_bLoop ? std::max(0.0f, L.m_From + Tu) : 0.0f;
                    }
                    L.m_Time = std::min(L.m_Time, T);
                }
            }
            if (N.m_Age >= N.m_T) Tr.m_Fade.clear();
            for (std::size_t k = Tr.m_Fade.size(); k-- > 1; ) if (Tr.m_Fade[k].m_Age >= Tr.m_Fade[k].m_T) { Tr.m_Fade.erase(Tr.m_Fade.begin(), Tr.m_Fade.begin() + std::ptrdiff_t(k)); break; }     // (nothing under a layer that is all there shows)
            if (Tr.m_Fade.empty()) return;
            thread_local std::vector<char> Leg; thread_local std::vector<float> W; Leg.assign(std::size_t(P.count()), 0); W.resize(std::size_t(P.count()));
            { const auto Ro = Skel.getRoles(); const auto Bn = Skel.getBones(); if (Ro.size() == Bn.size() && Bn.size() == Leg.size()) for (int i = 0; i < int(Leg.size()); ++i) for (int j = i; j >= 0; j = Bn[std::size_t(j)].m_iParent) { const int q = int(Ro[std::size_t(j)]); if (q >= 10) { Leg[std::size_t(i)] = 1; break; } if (q >= 1) break; } }
            const auto Sample = [&](const anim_track::fade_layer& L, xanimation::pose& Q)
            {
                if (!xanimation::SampleClip(S, *pPkg, L.m_Clip, L.m_Time, L.m_bMirror, Q, m_AnimScratch) || Q.count() != P.count()) return false;
                const auto Floor = [&] { if (!L.m_bAir) Q.m_Position[0].m_Y -= pA->m_AirRise; return true; };
                if (const float La = Len(L.m_Clip), Lb = L.m_SpaceB >= 0 ? Len(L.m_SpaceB) : 0.0f; La > 0 && Lb > 0)
                { thread_local xanimation::pose Qb, Mx; if (xanimation::SampleClip(S, *pPkg, L.m_SpaceB, std::fmod(L.m_Time / La * Lb + L.m_SpaceOff + 2 * Lb, Lb), L.m_bMirror, Qb, m_AnimScratch)) { xanimation::Blend(Q, Qb, L.m_SpaceW, Mx); Q = Mx; } }
                return Floor();
            };
            const auto Over = [&](xanimation::pose& Under, const xanimation::pose& Top, float Age, float T)
            { for (std::size_t i = 0; i < W.size(); ++i) W[i] = FadeWeight(Age, Leg[i] != 0, T); thread_local xanimation::pose Mx; xanimation::BlendMasked(Under, Top, 1.0f, W, Mx); Under = Mx; };
            // FEET: turning each joint half way between two poses does not put the foot half way: a bent and a straight leg mix into one that reaches 5-7 cm under
            // the floor. Each foot is held as high over the floor as the clips have it, mixed by the same weights
            const std::size_t nLeg = S.m_Warp.m_Legs.size(); const bool bFeet = S.m_Warp.valid() && S.m_FootHeights.size() >= nLeg && nLeg <= 8; const auto View = S.view(); thread_local xanimation::details::rigid_worlds Wf;
            const auto Clear = [&](const xanimation::pose& X)
            {
                std::array<float, 8> C{}; xanimation::details::Worlds(View, X, Wf);
                for (std::size_t l = 0; l < nLeg; ++l)
                {
                    const int f = S.m_Warp.m_Legs[l].m_Foot; C[l] = Wf.m_P[std::size_t(f)].m_Y - S.m_FootHeights[l];
                    if (S.m_FootHeights.size() >= 2 * nLeg && S.m_FootHeights[nLeg + l] >= 0) if (const int b = xanimation::BallOf(View, S.m_Warp.m_Legs[l]); b >= 0) { const float Cb = Wf.m_P[std::size_t(b)].m_Y - S.m_FootHeights[nLeg + l]; C[l] = S.m_Warp.m_Legs[l].m_bToes ? Cb : std::min(C[l], Cb); }      // (an animal's heel rocks over its toes: only the toes are on the floor)
                }
                return C;
            };
            // (one carried on goes no lower than where it ended, or the floor: a roll's low last pose with the run's step put a foot 5 cm into it. Only that one: under a jump the clip
            // of the ground lies below him on purpose)
            std::array<float, 8> Least; Least.fill(-1e9f);
            const auto Shown = [&](std::size_t k, xanimation::pose& X)
            {
                Least.fill(-1e9f); const auto& L = Tr.m_Fade[k]; if (!Sample(L, X)) return false;
                if (L.m_Out <= 0) return true;
                const auto& U = k + 1 < Tr.m_Fade.size() ? Tr.m_Fade[k + 1] : N; auto Was = U; Was.m_Time = L.m_From;      // ponytail: one that has run out itself is taken as standing
                thread_local xanimation::pose A, B, D, Y; if (!Sample(Was, A) || !Sample(U, B)) return true;
                if (bFeet) { Least = Clear(X); for (auto& c : Least) c = std::min(c, 0.0f); }
                xanimation::MakeAdditive(A, B, D); xanimation::ApplyAdditive(X, D, 1.0f, Y); X = Y; return true;
            };
            thread_local xanimation::pose R, Q; if (!Shown(0, R)) return;
            std::array<float, 8> Want{}, Own{}, Old{}; if (bFeet) { Own = Clear(R); for (std::size_t l = 0; l < nLeg; ++l) Own[l] = std::max(Own[l], Least[l]); Want = Own; }
            const auto Mix = [&](const xanimation::pose& Top, float Age, float T) { if (bFeet) { auto C = Clear(Top); for (std::size_t l = 0; l < nLeg; ++l) C[l] = std::max(C[l], Least[l]); Old = Own; Own = C; const float w = FadeWeight(Age, true, T); for (std::size_t l = 0; l < nLeg; ++l) Want[l] += (C[l] - Want[l]) * w; } Over(R, Top, Age, T); };
            for (std::size_t k = 1; k < Tr.m_Fade.size(); ++k) if (Shown(k, Q)) Mix(Q, Tr.m_Fade[k].m_Age, Tr.m_Fade[k].m_T);
            Least.fill(-1e9f); Mix(P, N.m_Age, N.m_T); P = R;
            static const bool s_Feet = [] { const char* e = xlionrender::Env("XLION_ANIM_XFADE_FEET"); return !(e && *e == '0'); }();
            if (bFeet && s_Feet)
            {
                const auto Is = Clear(P); std::array<xmath::fvec3, 8> To; bool bAny = false;
                // (by how high the mixed foot is: by the lower of the two, a foot swinging 40 cm up was pulled 10 cm down to a clip that had it on the floor, and let go in one frame)
                for (std::size_t l = 0; l < nLeg; ++l) { const float d = (Want[l] - Is[l]) * std::clamp(1.5f - Is[l] / 0.2f, 0.0f, 1.0f); Want[l] = Is[l] + d; To[l] = Wf.m_P[std::size_t(S.m_Warp.m_Legs[l].m_Foot)] + xmath::fvec3(0, d, 0); bAny |= std::fabs(d) > 1e-4f; Tr.m_FadeHeld[l] = Want[l] - Own[l]; Tr.m_FadeHeldOld[l] = Want[l] - Old[l]; }
                Tr.m_nFadeHeld = nLeg;
                if (bAny)
                {   // (eased in over the first centimetre: solving a nearly straight leg onto its own foot moves its knee)
                    Q = P; xanimation::ReachLegs(View, S.m_Warp, P, std::span<const xmath::fvec3>(To.data(), nLeg), 0.0f, Wf);
                    for (std::size_t l = 0; l < nLeg; ++l) if (const float w = std::min(1.0f, std::fabs(Want[l] - Is[l]) / 0.01f); w < 1) for (const int j : { S.m_Warp.m_Legs[l].m_Thigh, S.m_Warp.m_Legs[l].m_Calf, S.m_Warp.m_Legs[l].m_Foot }) P.m_Rotation[std::size_t(j)] = xmath::fquat(Q.m_Rotation[std::size_t(j)]).SlerpAccurate(P.m_Rotation[std::size_t(j)], w).NormalizeCopy();
                }
            }
        }

        void Transition(std::uint64_t Entity, std::uint64_t Source, const void* pSkel, float BlendTime, xanimation::pose& P, const std::function<bool(float, xanimation::pose&)>& NewPrevOf = {})
        {
            if (m_Tracks.size() > 4096) m_Tracks.clear();       // ponytail: entities that went away are forgotten in bulk; a per-frame sweep if levels spawn that many
            auto& Tr = m_Tracks[Entity];
            const auto Now = std::chrono::steady_clock::now();
            const bool bHad = Tr.m_pSkel == pSkel && Tr.m_Cur.count() == P.count();
            const float Dt = bHad ? Elapsed(Tr.m_T, Now) : 0.0f;
            if (Tr.m_ForceBlend > 0.0f) BlendTime = Tr.m_ForceBlend;          // (a hand-over's own blend: HandOver)
            if (Tr.m_Source != Source) { BlendTime = std::max(BlendTime, Tr.m_MinBlend); Tr.m_MinBlend = 0.0f; }
            if (bHad && Tr.m_Source != Source && BlendTime > 0.0f)
            {
                {   // (the arms - clavicle to the fingers - settle 3x slower than the legs and spine, whose contacts need the short half-life: a jump
                    // swung the whole arm within 0.05 s, read as a pop - mm_accept stick_taps 7.2 -> 2.4 pops/min, MM-9)
                    const auto& Sk = *static_cast<const xskeleton::skeleton*>(pSkel); const auto Ro = Sk.getRoles(); const auto Bn = Sk.getBones();
                    auto& Hs = Tr.m_In.m_HalfScale; Hs.assign(std::size_t(P.count()), 1.0f);
                    if (Ro.size() == Bn.size() && Bn.size() == Hs.size())
                        for (int i = 0; i < int(Hs.size()); ++i) for (int j = i; j >= 0; j = Bn[std::size_t(j)].m_iParent) { const int r = int(Ro[std::size_t(j)]); if (r >= 6 && r <= 9) { Hs[std::size_t(i)] = 3.0f; break; } if (r >= 1 && r <= 5) break; }
                    Tr.m_In.m_HalfBase = Hs; Tr.m_In.m_KeepShort.assign(Hs.size(), 0);      // (MM-22: a bone that must turn far settles slower; the legs keep theirs)
                    if (Ro.size() == Bn.size() && Bn.size() == Hs.size())
                        for (int i = 0; i < int(Hs.size()); ++i) for (int j = i; j >= 0; j = Bn[std::size_t(j)].m_iParent) { const int r = int(Ro[std::size_t(j)]); if (r >= 10) { Tr.m_In.m_KeepShort[std::size_t(i)] = 1; break; } if (r >= 1) break; }
                }
                {
                    const float Sd = Tr.m_StartDt > 0.0f ? Tr.m_StartDt : Tr.m_LastDt > 0.0f ? Tr.m_LastDt : Dt;      // (how far apart Prev and Cur were shown: last frame's time, not this one's)
                    thread_local xanimation::pose Np;
                    const bool bNp = NewPrevOf && NewPrevOf(Sd, Np) && Np.count() == P.count();
                    static const float s_Hl = [] { const char* e = xlionrender::Env("XLION_ANIM_INERT_HL"); return e && *e ? float(std::atof(e)) : 0.0f; }();     // (the half-life sweep, 2026-12-21: removed with its verdict)
                    Tr.m_In.Start(Tr.m_Cur, Tr.m_Prev, P, bNp ? Np : P, Sd, s_Hl > 0 ? s_Hl : BlendTime * 0.25f);
                    static const bool s_Dbg = xlionrender::Env("XLION_ANIM_BLEND_DEBUG") != nullptr;      // (each switch: the bone with the largest speed to absorb, and the hips)
                    if (s_Dbg)
                    {
                        int iV = 0; for (int k = 0; k < P.count(); ++k) if (Tr.m_In.m_RotV[std::size_t(k)].Length() > Tr.m_In.m_RotV[std::size_t(iV)].Length()) iV = k;
                        const auto Say = [&](const char* pN, const xmath::fquat& Q) { std::printf(" %s (%.3f %.3f %.3f %.3f)", pN, Q.m_X, Q.m_Y, Q.m_Z, Q.m_W); };
                        std::printf("[AnimBlendDbg] entity %llu Sd %.4f start %.4f last %.4f np %d", (unsigned long long)Entity, Sd, Tr.m_StartDt, Tr.m_LastDt, int(bNp));
                        for (const int k : { 0, iV }) { const auto x = Tr.m_In.m_RotX[std::size_t(k)], v = Tr.m_In.m_RotV[std::size_t(k)]; std::printf(" | bone %d off (%.2f %.2f %.2f) speed (%.1f %.1f %.1f)", k, x.m_X, x.m_Y, x.m_Z, v.m_X, v.m_Y, v.m_Z); Say("cur", Tr.m_Cur.m_Rotation[std::size_t(k)]); Say("prev", Tr.m_Prev.m_Rotation[std::size_t(k)]); Say("new", P.m_Rotation[std::size_t(k)]); if (bNp) Say("newprev", Np.m_Rotation[std::size_t(k)]); }
                        std::printf("\n");
                    }
                }     // (a half-life of a quarter of the blend time: ~94 % gone by its end)
                static const bool bLog = [] { const char* e = xlionrender::Env("XLION_ANIM_EVENTS"); return e && *e == '1'; }();
                if (bLog) { float W = 0; int iW = -1; for (int k = 0; k < int(Tr.m_In.m_RotX.size()); ++k) if (const float w = std::sqrt(Tr.m_In.m_RotX[std::size_t(k)].Dot(Tr.m_In.m_RotX[std::size_t(k)])); w > W) { W = w; iW = k; }
                            const auto Ro = static_cast<const xskeleton::skeleton*>(pSkel)->getRoles(); const int Role = iW >= 0 && iW < int(Ro.size()) ? int(Ro[std::size_t(iW)]) : -1;
                            std::printf("[AnimBlend] entity %llu: a new source eases in over %.2f s (largest turn to absorb %.1f deg, bone %d role %d)\n", (unsigned long long)Entity, BlendTime, W * 57.29578f, iW, Role); }
            }
            const bool bHandOver = Tr.m_ForceBlend > 0.0f && bHad;
            float RawJump = 0;
            if (bHandOver) for (int i = 0; i < P.count(); ++i) RawJump = std::max(RawJump, 2 * std::acos(std::min(1.0f, std::abs(P.m_Rotation[i].Dot(Tr.m_Cur.m_Rotation[i])))));
            Tr.m_bInPair = bHad && Tr.m_In.m_bActive;
            if (Tr.m_bInPair) Tr.m_InPre = P;
            if (bHad) Tr.m_In.Apply(P, Dt); else Tr.m_In.m_bActive = false;
            if (Tr.m_bInPair) Tr.m_InPost = P;
            if (bHandOver)      // (R3b' AN10: how far the first animated pose is from the last ragdoll pose, with the blend and without it)
            {
                float Jump = 0; int iJ = -1;
                for (int i = 0; i < P.count(); ++i) { const float j = 2 * std::acos(std::min(1.0f, std::abs(P.m_Rotation[i].Dot(Tr.m_Cur.m_Rotation[i])))); if (j > Jump) { Jump = j; iJ = i; } }
                // C91: which bone, its offset at the switch and the ragdoll's carried turn rate (the inertializer's X and V)
                const float Xj = iJ >= 0 ? std::sqrt(Tr.m_In.m_RotX[iJ].Dot(Tr.m_In.m_RotX[iJ])) : 0.0f, Vj = iJ >= 0 ? std::sqrt(Tr.m_In.m_RotV[iJ].Dot(Tr.m_In.m_RotV[iJ])) : 0.0f;
                std::printf("[AnimBlend] entity %llu: hand-over from a ragdoll, largest bone turn at the switch %.1f deg (without the blend %.1f deg; this frame %.3f s, the blend's half-life %.3f s) [bone %d: offset %.1f deg, carried %.0f deg/s, start dt %.4f]\n", (unsigned long long)Entity, Jump * 57.29578f, RawJump * 57.29578f, Dt, BlendTime * 0.25f, iJ, Xj * 57.29578f, Vj * 57.29578f, Tr.m_StartDt);
                std::fflush(stdout);
            }
            if (bHad) Tr.m_Prev = Tr.m_Cur; else Tr.m_Prev = P;
            Tr.m_LastDt = Dt;
            Tr.m_Cur = P; Tr.m_Source = Source; Tr.m_pSkel = pSkel; Tr.m_T = Now; Tr.m_ForceBlend = 0.0f; Tr.m_StartDt = 0.0f;
        }

        // R3b' return to cheap: the poses another source showed last (a ragdoll's two last captures: Cur, Prev, StepDt apart, local) become
        // the entity's track, so its next animated pose starts from them with their velocity and eases in over Blend (inertialization)
        void LongerBlend(std::uint64_t Entity, float Blend) { auto& Tr = m_Tracks[Entity]; Tr.m_MinBlend = std::max(Tr.m_MinBlend, Blend); }
        // It falls the wrong way up, and is upright in Time: turned over by Over now, Rate how fast that changes, Middle where its weight is (the model's axes and units)
        void RightItself(std::uint64_t Entity, const xmath::fquat& Over, const xmath::fvec3& Rate, const xmath::fvec3& Middle, float Time) { auto& Tr = m_Tracks[Entity]; Tr.m_Right.Start(Over, Rate, Middle, Time); Tr.m_RightT = std::chrono::steady_clock::now(); }
        void HandOver(std::uint64_t Entity, const void* pSkel, const xanimation::pose& Cur, const xanimation::pose& Prev, float StepDt, float Blend)
        {
            auto& Tr = m_Tracks[Entity];
            Tr.m_Cur = Cur; Tr.m_Prev = Prev; Tr.m_pSkel = pSkel; Tr.m_Source = 0;     // (0: no clip's source: the next pose is a new source)
            Tr.m_T = std::chrono::steady_clock::now(); Tr.m_ForceBlend = Blend; Tr.m_StartDt = StepDt;
        }
    };
}
#endif

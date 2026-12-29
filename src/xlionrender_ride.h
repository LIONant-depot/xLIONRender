#ifndef XLIONRENDER_RIDE_H
#define XLIONRENDER_RIDE_H
#pragma once

// Riding, what the game (animation_system) and the editor's view (scene_renderer::SeeSeat) share: a back and a rider measured from their skins, once each, and where the rider is for the seat as the mount's pose has it now. So
// what the editor shows is what the game does
#include "dependencies/xAnimation/source/xanimation.h"
#include "dependencies/xAnimation/source/adapters/xanimation_resources.h"
#include "dependencies/xLIONRender/src/xlionrender_seat_component.h"
#include "plugins/xskeleton.plugin/source/xskeleton.h"
#include "dependencies/xstrtool/source/xstrtool.h"
#include <cstdio>
#include <unordered_map>

namespace xlionrender
{
    // Who sits on another's back: the seat, in the rider's own model space, for this picture (xanimation::SitOn)
    struct sitting { xmath::fvec3 m_Seat{ 0, 0, 0 }; xmath::fquat m_Tilt = xmath::fquat::fromIdentity(); const xanimation::back_shape* m_pBack = nullptr; const xanimation::rider_rig* m_pRig = nullptr; float m_Scale = 1; float m_Rise = 0, m_Lean = 0, m_Stand = 0, m_StandOff = 0, m_Hold = 0, m_HoldOut = 0; xmath::fvec3 m_HoldAt{ 0, 0, 0 }, m_HoldLeft{ 1, 0, 0 }; const xanimation::mount_way* m_pWay = nullptr; const xanimation::pose* m_pStood = nullptr; float m_Left = 0; float m_WayT = 0; bool m_bCalm = false; xmath::fquat m_Calm = xmath::fquat::fromIdentity(); };      // (m_Rise: how far off the seat, of the leg; m_Lean: into the corner, rad to its left: xanimation::ride_params)

    // The seat in the world: on the skin over its joint, as the mount is posed (Worlds: its bones, model space; L2W: where it is drawn)
    struct seat_place { xmath::fvec3 m_At{ 0, 0, 0 }; xmath::fquat m_Tilt = xmath::fquat::fromIdentity(); float m_Scale = 1; };
    inline seat_place SeatPlace(const xanimation::back_shape& B, const xmath::fvec3& Offset, float Turn, std::span<const xmath::fmat4> Worlds, const xmath::fmat4& L2W) noexcept
    {
        const auto& M = Worlds[std::size_t(B.m_Bone)]; const auto Rb = M.ExtractRotation().NormalizeSafeCopy(); const auto Q = (L2W.ExtractRotation().NormalizeSafeCopy() * Rb * B.m_Turn).NormalizeCopy(); const float h = 0.00872664626f * Turn;
        return { L2W * (M.ExtractPosition() + Rb * B.m_At) + Q * Offset, (Q * xmath::fquat(0, std::sin(h), 0, std::cos(h))).NormalizeCopy(), std::max(1e-6f, L2W.ExtractScale().m_X) };
    }
    // Where the rider's own place is then (it stays upright and faces where the seat does), and the seat from there
    struct rider_place { xmath::fvec3 m_Root{ 0, 0, 0 }; xmath::fquat m_Q = xmath::fquat::fromIdentity(); sitting m_Sits; };
    inline rider_place RiderPlace(const seat_place& P, const xanimation::back_shape& B, const xanimation::rider_rig& R, float Scale) noexcept
    {
        rider_place O; const auto F = P.m_Tilt * xmath::fvec3(0, 0, 1); const float h = 0.5f * (std::atan2(F.m_X, F.m_Z) - std::atan2(R.m_Forward.m_X, R.m_Forward.m_Z)); O.m_Q = xmath::fquat(0, std::sin(h), 0, std::cos(h));
        O.m_Root = P.m_At - xmath::fvec3(0, (R.m_High - R.m_Under) * Scale, 0); const auto Qi = O.m_Q.ConjugateCopy(); O.m_Sits = { Qi * (P.m_At - O.m_Root) * (1 / Scale), (Qi * P.m_Tilt).NormalizeCopy(), &B, &R, P.m_Scale / Scale }; return O;
    }

    // The same for one on its way up or down: at the moment t of Way. (Off: how far its root stood off that place as it began, world. Hips and feet do not see it; its capsule and the camera do)
    inline rider_place RiderPlace(const seat_place& P, const xanimation::back_shape& B, const xanimation::rider_rig& R, float Scale, const xanimation::mount_way& Way, float t, const xmath::fvec3& Off = { 0, 0, 0 }) noexcept
    {
        rider_place O; const auto F = P.m_Tilt * xmath::fvec3(0, 0, 1); const float Y = std::atan2(F.m_X, F.m_Z); const auto N = Way.At(t); const auto About = [](float a) { return xmath::fquat(0, std::sin(0.5f * a), 0, std::cos(0.5f * a)); }; O.m_Q = About(Y + N.m_Turn - std::atan2(R.m_Forward.m_X, R.m_Forward.m_Z));
        O.m_Root = P.m_At + About(Y) * N.m_Hips * Scale - xmath::fvec3(0, R.m_High * Scale, 0) + Off * (1 - xanimation::mount_way::Ease(t / Way.m_TEnd)); const auto Qi = O.m_Q.ConjugateCopy(); O.m_Sits = { Qi * (P.m_At - O.m_Root) * (1 / Scale), (Qi * P.m_Tilt).NormalizeCopy(), &B, &R, P.m_Scale / Scale }; O.m_Sits.m_pWay = &Way; O.m_Sits.m_WayT = t; return O;
    }

    // Where one stands to get on by that side (1 its left, -1 its right), on the ground the mount stands on, from the seat (or the mount's own place). pOut: which way is out from there
    inline xmath::fvec3 BesideSeat(const xanimation::back_shape& B, xmath::fvec3 Seat, const xmath::fvec3& MountAt, const xmath::fquat& MountQ, float MountScale, float Side, float Scale, xmath::fvec3* pOut = nullptr) noexcept
    {
        auto Left = MountQ * B.m_Forward; Left = xmath::fvec3(Left.m_Z, 0, -Left.m_X).NormalizeSafeCopy() * Side; if (pOut) *pOut = Left; Seat = Seat + Left * (B.WidestTo(1e3f) * MountScale + 0.45f * Scale); Seat.m_Y = MountAt.m_Y; return Seat;
    }

    // A skin's vertices as the skeleton stands at rest, model space: each goes with the bone that has the most of it
    template <class T_GEOM> std::vector<xmath::fvec3> SkinAtRest(const T_GEOM& G, const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S, std::span<const xmath::fmat4> At = {})
    {
        std::vector<xmath::fmat4> W(std::size_t(S.m_Rest.count())); xanimation::ComputeBoneWorlds(S.view(), S.m_Rest, W); if (At.size() == W.size()) W.assign(At.begin(), At.end()); const auto Bones = Skel.getBones(); for (std::size_t b = 0; b < W.size(); ++b) W[b] = W[b] * Bones[b].m_InvBindPose;
        std::vector<xmath::fvec3> Out; const auto V = G.getVertices(); const auto D = G.getClusterData(); const auto C = G.getClusters(); Out.reserve(V.size());
        for (std::size_t c = 0; c < C.size(); ++c) for (std::size_t v = C[c].m_iVertex, e = std::min<std::size_t>(V.size(), v + C[c].m_nVertices); v < e; ++v)
        {
            const auto Q = [](std::int16_t q) { return (float(q) + 32768.0f) / 32767.5f - 1.0f; }; const auto &Sc = D[c].m_PosScaleAndBaseBoneIndex; const auto& Tr = D[c].m_PosTrasnlationAndWPADDING; const auto b = std::size_t(G.getVertexBone(c, V[v], 0));
            if (b < W.size()) Out.push_back(W[b] * xmath::fvec3(Q(V[v].m_XPos) * Sc.m_X + Tr.m_X, Q(V[v].m_YPos) * Sc.m_Y + Tr.m_Y, Q(V[v].m_ZPos) * Sc.m_Z + Tr.m_Z));
        }
        return Out;
    }

    // Measured once, and again when the skin is another
    struct ride_measures
    {
        struct back_of { const void* m_pSkin = nullptr; const xskeleton::skeleton* m_pSkel = nullptr; float m_Along = -1; std::string m_Joint; xanimation::back_shape m_Back; };
        struct rider_of { const void* m_pSkin = nullptr; xanimation::rider_rig m_Rig; };
        std::unordered_map<std::uint64_t, back_of> m_Backs; std::unordered_map<const xskeleton::skeleton*, rider_of> m_Riders;       // (by seat; by skeleton)

        // nullptr: no level back to sit on
        static bool Lacks(const seat& X, const xskeleton::skeleton& Skel) noexcept { return !X.m_Joint.empty() && Skel.findBoneIndex(xstrtool::CRC32(X.m_Joint)) < 0; }      // (a name the skeleton does not have)
        template <class T_GEOM> const xanimation::back_shape* Back(std::uint64_t Seat, const seat& X, const T_GEOM& G, const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S)
        {
            auto& B = m_Backs[Seat]; const void* pSkin = G.getVertices().data();
            if (B.m_pSkin != pSkin || B.m_pSkel != &Skel || B.m_Along != X.m_Along || B.m_Joint != X.m_Joint)
            {
                B.m_pSkin = pSkin; B.m_pSkel = &Skel; B.m_Along = X.m_Along; B.m_Joint = X.m_Joint; B.m_Back = xanimation::MeasureBack(S.view(), S.m_Warp, S.m_Rest, SkinAtRest(G, Skel, S), std::clamp(X.m_Along, 0.0f, 1.0f), X.m_Joint.empty() ? -1 : Skel.findBoneIndex(xstrtool::CRC32(X.m_Joint)));
                std::printf("[AnimRide] seat 0x%llX: %s, joint %d, %.1f cm wide 10 cm down and %.1f at most\n", (unsigned long long)Seat, B.m_Back.valid() ? "on its back" : "there is no level back", B.m_Back.m_Bone, 200 * B.m_Back.HalfAt(0.1f), 200 * B.m_Back.WidestTo(1e3f)); if (Lacks(X, Skel)) std::printf("[AnimRide] seat 0x%llX: there is no joint \"%s\" (upper and lower case count), it goes with the one it is over\n", (unsigned long long)Seat, X.m_Joint.c_str()); std::fflush(stdout);
            }
            return B.m_Back.valid() ? &B.m_Back : nullptr;
        }
        // nullptr: it cannot ride (it has not two legs, or does not stand upright)
        template <class T_GEOM> const xanimation::rider_rig* Rider(const T_GEOM& G, const xskeleton::skeleton& Skel, const xanimation::skeleton_data& S)
        {
            auto& R = m_Riders[&Skel]; const void* pSkin = G.getVertices().data();
            if (R.m_pSkin != pSkin)
            {
                R.m_pSkin = pSkin; const auto Ro = Skel.getRoles(); const auto Arms = int(Ro.size()) == S.view().count() ? xanimation::FindReflexRig(S.view(), Ro) : xanimation::reflex_rig{}; R.m_Rig = xanimation::FindRiderRig(S.view(), S.m_Warp, Arms, S.m_Rest, SkinAtRest(G, Skel, S));
                std::printf("[AnimRide] a rider of %d joints: %s, sits %.1f cm under its hips, thigh %.1f and shin %.1f cm thick\n", S.view().count(), R.m_Rig.valid() ? "two legs" : "cannot", 100 * R.m_Rig.m_Under, 200 * R.m_Rig.m_Thigh, 200 * R.m_Rig.m_Shin); std::fflush(stdout);
            }
            return R.m_Rig.valid() ? &R.m_Rig : nullptr;
        }
    };
}

#endif

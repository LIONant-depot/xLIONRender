#ifndef XLIONRENDER_WAY_H
#define XLIONRENDER_WAY_H
#pragma once

#include "dependencies/xAnimation/source/adapters/xanimation_resources.h"
#include "dependencies/xAnimation/source/motion/xanimation_warping.h"
#include "dependencies/xAnimation/source/motion/xanimation_way_round.h"
#include "dependencies/xLIONCore/src/physics/xlioncore_physics_api.h"

namespace xlionrender
{
    // The way of a body to a place, round what stands between: the library's WayRound over the solid shapes there. One rule for the game (Use) and for the picture of a Handle in the editor
    struct walker
    {
        const xanimation::skeleton_data*    m_pBody = nullptr;
        std::uint64_t                       m_Me = 0, m_Own = 0, m_Its = 0, m_Has = 0;      // its entity, the one its capsule is on, what it goes to, what it carries: none of them is in its way
        xmath::fvec3                        m_At{ 0, 0, 0 };                                // where it stands: the ground there
        float                               m_Yaw = 0, m_Scale = 1, m_Walk = 1.2f;

        bool  Beast(void) const noexcept { return m_pBody->m_Warp.carries() > 0 && m_pBody->m_Mouth.valid(); }
        float Hip(void)   const noexcept { return (Beast() ? m_pBody->m_Mouth.m_Body.m_Hip : 0.95f) * m_Scale; }
        float Top(void)   const noexcept { return m_At.m_Y + (Beast() ? 1.3f * Hip() : 1.8f * m_Scale); }
        float Front(void) const noexcept { return Beast() ? m_pBody->m_Mouth.m_Base.Dot(m_pBody->m_Mouth.m_Forward) * m_Scale : 0.0f; }
        void  Around(const xmath::fvec3& To, xmath::fvec3& Min, xmath::fvec3& Max) const noexcept       // (what it looks at: as far as a way round may go)
        {
            const float Far = 2.0f * m_Scale + Front(); Min = xmath::fvec3(std::min(m_At.m_X, To.m_X) - Far, m_At.m_Y, std::min(m_At.m_Z, To.m_Z) - Far); Max = xmath::fvec3(std::max(m_At.m_X, To.m_X) + Far, Top(), std::max(m_At.m_Z, To.m_Z) + Far);
        }
    };

    // Not in its way: what it steps over or walks up (what is fixed and lower than a quarter of its hips' height, a ramp), and what starts over its back. A loose thing is, from 2 cm on, since its feet would kick it. A mesh one stands
    // in is a place, not a thing. With no way that has room for all of it, one it just fits through; with none round the loose ones, the way round the fixed ones: it pushes a door open, as it did before.
    // HeightAt(P, Up, Down): how high the ground is there, at most Up over P and Down under it; P's own height when there is none. A way round goes only where there is ground (not off the edge of a floor), a man's height up or down
    template <class T_HEIGHT> inline xanimation::way WayThrough(const walker& M, const xmath::fvec3& To, std::span<const xlioncore::physics::seen_shape> Shapes, const xanimation::flat* pBefore, T_HEIGHT&& HeightAt) noexcept
    {
        using namespace xanimation; const bool bBeast = M.Beast(); const float Sc = M.m_Scale, Hip = M.Hip(), Top = M.Top(), Carries = M.m_pBody->m_Warp.carries() * Sc, Kick = M.m_At.m_Y + 0.02f * Sc, Step = M.m_At.m_Y + 0.25f * Hip;
        way_body W; W.m_Half = bBeast ? 0.17f * Hip : 0.38f * Sc; W.m_Gap = 0.05f * Sc; W.m_Front = M.Front(); W.m_Back = bBeast ? 0.2f * Hip : 0.0f; W.m_Speed = M.m_Walk; W.m_Turn = bBeast ? TurnsAt(Carries, M.m_Walk, M.m_Walk) : 4.7f; float Least = bBeast ? W.m_Half : 0.2f * Sc;      // (a person's elbows stand out 33 to 35 cm as it walks, a swinging hand 40. With no other way: its capsule)
        const flat From{ M.m_At.m_X, M.m_At.m_Z }, Goal{ To.m_X, To.m_Z }; std::vector<footprint> All, Fixed;
        for (const auto& T : Shapes)
        {
            if (T.m_Entity && (T.m_Entity == M.m_Me || T.m_Entity == M.m_Own)) { if (T.m_bPart) continue; Least = std::max(Least, std::min(T.m_HalfX, T.m_HalfZ)); W.m_Half = std::max(W.m_Half, Least); continue; }        // (as wide as its capsule at least: that is what comes against a wall)
            if ((T.m_Entity && (T.m_Entity == M.m_Its || T.m_Entity == M.m_Has)) || T.m_Low > Top || T.m_High < (T.m_bLoose ? Kick : Step) || (!T.m_bLoose && T.m_Tilt > 0.05f && T.m_Tilt < 0.8f)) continue;
            const footprint F{ { T.m_At.m_X, T.m_At.m_Z }, T.m_HalfX, T.m_HalfZ, T.m_Yaw }; if (T.m_bMesh && (xanimation::details::PointToBox(F, xanimation::details::InBox(F, From)) <= 0 || xanimation::details::PointToBox(F, xanimation::details::InBox(F, Goal)) <= 0)) continue;
            All.push_back(F); if (!T.m_bLoose) Fixed.push_back(F);
        }
        const auto Ground = [&](flat A, flat B)
        {
            const float L = std::max(0.01f, xanimation::details::FlatDist(From, Goal)); const int n = std::clamp(int(std::ceil(xanimation::details::FlatDist(A, B) / (0.5f * Sc))), 1, 24);
            for (int i = 0; i <= n; ++i)
            {   // (looked for from an odd height, that no floor has: when it is what comes back there was none)
                const flat P{ A.m_X + (B.m_X - A.m_X) * float(i) / float(n), A.m_Z + (B.m_Z - A.m_Z) * float(i) / float(n) }; const float u = std::clamp(((P.m_X - From.m_X) * (Goal.m_X - From.m_X) + (P.m_Z - From.m_Z) * (Goal.m_Z - From.m_Z)) / (L * L), 0.0f, 1.0f);
                const float y = M.m_At.m_Y + (To.m_Y - M.m_At.m_Y) * u + 0.98713f * Sc; if (HeightAt(xmath::fvec3(P.m_X, y, P.m_Z), 0.8f * Sc, 2.8f * Sc) == y) return false;
            }
            return true;
        };
        way_body Thin = W; Thin.m_Half = Least; Thin.m_Gap = 0.01f * Sc; way Way;
        for (const auto* pThings : { &All, &Fixed }) for (const auto& B : { W, Thin }) if (Way = WayRound(From, M.m_Yaw, Goal, B, *pThings, pBefore, Ground); !Way.m_Points.empty()) return Way;
        return Way;
    }
}

#endif

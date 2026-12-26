#ifndef XLIONRENDER_HANDLE_COMPONENT_H
#define XLIONRENDER_HANDLE_COMPONENT_H
#pragma once

// A place a character takes hold of, in a header of its own: the Level view's tool that shows who can use it (xlevel_tool_handle.h) includes this and not xlionrender_scene_components.h, as xlionrender_animation_component.h
// says. Registered with the others, in xlionrender_scene_components.h
#include "dependencies/xLIONRender/src/xlionrender_animation_component.h"
#include <algorithm>
#include <format>

namespace xlionrender
{
    enum class handle_kind : std::uint8_t { PRESS, HOLD, TAKE, PLACE, HANG };
    static constexpr auto handle_kind_v = std::array
    { xproperty::settings::enum_item("PRESS", handle_kind::PRESS)
    , xproperty::settings::enum_item("HOLD",  handle_kind::HOLD)
    , xproperty::settings::enum_item("TAKE",  handle_kind::TAKE)
    , xproperty::settings::enum_item("PLACE", handle_kind::PLACE)
    , xproperty::settings::enum_item("HANG",  handle_kind::HANG)
    };

    // A place a hand goes to: put this on an entity on (or as a child of) a button, a door, a lever. Where the entity is, the hand goes; its blue arrow (+Z) points out of the thing, toward the one who uses it;
    // its green arrow (+Y) runs along the bar that is held. Any character that has a hand can use it (Locomotion.Action "Use", or the player's Action button near it): it walks up, chooses the hand, reaches, and lets go.
    // An animal uses it with its mouth; one with a tail that is long enough also with that ("UseTail"). On a door or a drawer (a body with a PhysicsJoint, REVOLUTE or PRISMATIC, this entity or the root it is a child of)
    // HOLD opens it, or closes it when it is open. HANG is a branch: one with a tail that is long enough leaps up to it and hangs
    struct handle
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "Handle" };

        handle_kind                     m_Kind      = handle_kind::PRESS;
        std::string                     m_Name;                         // asked by it: Action "Use Lever". Empty: the nearest one is used
        bool                            m_bOn       = false;            // (a hand is on it now; not saved)
        int                             m_Count     = 0;                // (how many times a hand has come onto it since Play; not saved)
        std::uint64_t                   m_By        = 0;                // (whose; not saved)
        float                           m_Thick     = 0.03f;            // m: how thick what the fingers close round is there. 0: the hand stays flat

        // (the editor: which characters of the level can use it, and how. Asked by the Level view while it is selected (m_bSee, each frame), found by the renderer with what the game itself uses (xanimation::LookAtReach).
        // Not saved. On the heap: see animation::m_pSeen)
        struct user
        {
            enum class with : std::uint8_t { HAND, MOUTH, TAIL };
            std::uint64_t               m_Who = 0;                      // the character
            std::string                 m_Name;                         // as the level calls it
            with                        m_With = with::HAND; int m_iHand = 0;
            bool                        m_bHolds = false, m_bRoom = true;       // that limb can take hold of such a thing at all; there is room for a tail under it
            float                       m_Miss = 0, m_Over = 0, m_Walk = 0, m_Scale = 1;       // m: by how much it comes short; how far the place is over its shoulder (under: less than 0); how far it walks to it
            xmath::fvec3                m_At{ 0, 0, 0 }, m_End{ 0, 0, 0 };      // where it stands, and how far its limb gets, the world
            float                       m_Yaw = 0, m_Wide = 0.3f;       // the way it faces; how much ground it stands on (radius)
            std::vector<xmath::fmat4>   m_Worlds;                       // its bones there, reaching (its own space)
            std::string                 m_Why;                          // (HANG) why it cannot, in words
            bool                        m_bHangs = false; xmath::fvec3 m_Body{ 0, 0, 0 }; xmath::fquat m_Turn = xmath::fquat::fromIdentity(); std::vector<xmath::fvec3> m_Leap; bool m_bWay = true; std::vector<xmath::fvec3> m_Way;      // (HANG) its body is not where it stands but under the branch, turned; the way it leaps there. Then: there is a way to where it stands, round what is between; that way, on the ground
            xmath::fvec3 Place(const xmath::fvec3& P) const noexcept { return m_bHangs ? m_Body + m_Turn * P * m_Scale : m_At + xmath::fquat(0, std::sin(0.5f * m_Yaw), 0, std::cos(0.5f * m_Yaw)) * P * m_Scale; }       // (a point of its body, in the world)
            bool Reaches(void) const noexcept { return m_bHolds && m_bWay && m_Miss < 0.02f * m_Scale; }       // (as the game has it)
            std::string Limb(void) const
            {
                std::string T = m_With == with::HAND ? m_iHand ? "right hand" : "left hand" : m_With == with::MOUTH ? "mouth" : "tail"; if (!m_Why.empty()) return T + " (" + m_Why + ")";
                if (!m_bHolds) return T + (m_bRoom ? " (cannot hold it)" : " (no room under it)"); if (Reaches()) return T; if (m_Miss < 0.02f * m_Scale) return T + " (no way to it)"; if (m_Miss > 1e3f) return T + " (does not get there)";
                return T + std::format(" ({} cm short, {})", int(std::lround(100 * m_Miss)), m_Over > 0.2f * m_Miss ? "too high" : m_Over < -0.2f * m_Miss ? "too low" : "too far");
            }
            std::string Text(void) const { return m_Name + ": " + Limb(); }
        };
        struct seen { xmath::fvec3 m_P{ 0, 0, 0 }; xmath::fquat m_Q = xmath::fquat::fromIdentity(); std::vector<user> m_Users; std::vector<float> m_Key; int m_iShown = -1, m_iWanted = -1; int m_nBodies = 0; };      // (m_iWanted: which one the view wants to see doing it; -1, the best. m_iShown: which one is seen)
        mutable bool                    m_bSee = false;
        mutable std::shared_ptr<seen>   m_pSeen;
        std::string UsedByText(void) const
        {
            m_bSee = true; if (!m_pSeen) return "(seen when it has been drawn)"; if (!m_pSeen->m_nBodies) return "nobody: no character in this level";
            // (each character once, who can first)
            std::string T; const auto& All = m_pSeen->m_Users; const auto Can = [&](std::uint64_t Who) { return std::ranges::any_of(All, [&](const user& U) { return U.m_Who == Who && U.Reaches(); }); };
            for (const bool b : { true, false }) for (std::size_t i = 0; i < All.size(); ++i) if (Can(All[i].m_Who) == b) T += i && All[i - 1].m_Who == All[i].m_Who ? ", " + All[i].Limb() : (T.empty() ? "" : "; ") + All[i].Text(); return !T.empty() ? T : m_Kind == handle_kind::HANG ? "nobody: no character with a tail to hang by" : "nobody: no character with a hand, a mouth or a tail for it";
        }

        XPROPERTY_DEF
        ( "Handle", handle
        , obj_member<"Kind",  &handle::m_Kind, member_enum_span<handle_kind_v>, member_help<"PRESS: the index finger pushes it and leaves. HOLD: the hand closes round it and stays while it is asked to; a door or a drawer (a body on a PhysicsJoint) is opened, or closed when it is open. TAKE: it is picked up and carried off (Action \"Put\" puts it down, \"Drop\" lets it fall). PLACE: where a thing that is carried is put down. HANG: a branch or a bar, level, its green arrow along it: one with a tail that is long enough leaps up and hangs from it (Action \"UseTail\"; \"DropTail\", or anything else asked, lets go). An animal uses its mouth for all of it, or its tail when that is asked for (\"UseTail\", \"PutTail\", \"DropTail\")">>
        , obj_member<"Name",  &handle::m_Name, member_help<"Optional. A character asked for it by name (Locomotion.Action \"Use Lever\", or with its tail \"UseTail Lever\") comes from anywhere; without a name the nearest handle is used">>
        , obj_member<"Thick", &handle::m_Thick, member_help<"HOLD and TAKE: how thick it is where the hand closes round it, in metres (a broom's stick 0.03, a cup 0.08). 0: the hand stays flat on it">>
        , obj_member<"On",    &handle::m_bOn, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"A hand is on it now">>
        , obj_member<"Count", &handle::m_Count, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"How many times a hand has come onto it since the game started">>
        , obj_member<"UsedBy", +[](handle& O, bool bRead, std::string& V) { if (bRead) V = O.UsedByText(); }, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"Which characters of this level can use it as it is now, and with what; for the others, why not. The Level view shows the same while it is selected: one of them doing it, green when it gets there, red when it does not. The ground is taken to be where the character stands now">>
        )
    };
}

#endif

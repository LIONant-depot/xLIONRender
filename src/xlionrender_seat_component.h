#ifndef XLIONRENDER_SEAT_COMPONENT_H
#define XLIONRENDER_SEAT_COMPONENT_H
#pragma once

// A place on a character's back where another one sits, in a header of its own, as xlionrender_handle_component.h. Registered with the others, in xlionrender_scene_components.h
#include "dependencies/xLIONRender/src/xlionrender_animation_component.h"
#include <memory>
#include <string>
#include <vector>

namespace xlionrender
{
    // Put this on a character whose back lies level (or on a child of it): another character can sit there (Locomotion.Action "Ride", or "Ride Name"; "GetOff"). Nothing has to be filled in: the place is found on its skin,
    // halfway between hips and chest, and goes with its back
    struct seat
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "Seat" };

        std::string         m_Name;                         // asked by it: Action "Ride Horse". Empty: the nearest one is used
        float               m_Along     = 0.5f;             // where on the back, 0 the hips, 1 the chest
        xmath::fvec3        m_Offset    {0, 0, 0};          // m, from the skin there: X to its left, Y out of the back (a saddle's height), Z to its head
        float               m_Turn      = 0;                // degrees: which way the rider faces, 0 to its head
        std::string         m_Joint;                        // the joint it goes with; empty: the one under it
        std::uint64_t       m_By        = 0;                // (who sits there; not saved)

        // (the editor: which characters of the level can ride it, and one of them on it. Asked by the Level view while it is selected (m_bSee, each frame), found by the renderer. Not saved. On the heap, as handle::m_pSeen)
        struct rider { std::uint64_t m_Who = 0; std::string m_Name; };
        struct side { xmath::fvec3 m_At{ 0, 0, 0 }; bool m_bRoom = false; std::vector<xmath::fvec3> m_Way; };      // (where one stands to get on, 0 its left, 1 its right; whether there is room; the way of the hips from there to the seat)
        struct seen { xmath::fvec3 m_P{ 0, 0, 0 }; xmath::fquat m_Q = xmath::fquat::fromIdentity(); float m_Scale = 1; bool m_bBack = false, m_bNoJoint = false; std::vector<rider> m_Riders; int m_iShown = 0; std::vector<xmath::fvec3> m_Joints; bool m_bSides = false; side m_Sides[2]; float m_Wide = 0.2f; };      // (the seat in the world; m_bNoJoint: its Joint is a name the skeleton does not have; who can; which one is drawn, and where its joints are)
        mutable bool                    m_bSee = false;
        mutable std::shared_ptr<seen>   m_pSeen;
        std::string RidersText(void) const
        {
            m_bSee = true; if (!m_pSeen) return "(seen when it has been drawn)"; if (!m_pSeen->m_bBack) return "nobody: it needs a character whose back lies level, here or as its parent";
            std::string T; for (const auto& R : m_pSeen->m_Riders) T += (T.empty() ? "" : ", ") + R.m_Name; return T.empty() ? "nobody: no character of this level has two legs" : T;
        }

        std::string GoesWithText(void) const
        {
            m_bSee = true; if (!m_pSeen) return "(seen when it has been drawn)"; if (m_Joint.empty()) return "the joint of the back it is over";
            return m_pSeen->m_bNoJoint ? "there is no joint \"" + m_Joint + "\" (upper and lower case count). It goes with the one it is over" : m_Joint;
        }

        std::string SidesText(void) const
        {
            m_bSee = true; if (!m_pSeen || !m_pSeen->m_bSides) return "(seen when somebody can ride it)"; const auto T = [&](int i) { return m_pSeen->m_Sides[i].m_bRoom ? "room to stand" : "something is in the way"; }; return std::string("left: ") + T(0) + ", right: " + T(1);
        }

        XPROPERTY_DEF
        ( "Seat", seat
        , obj_member<"Name",   &seat::m_Name, member_help<"Optional. A character asked for it by name (Locomotion.Action \"Ride Horse\") rides this one; without a name the nearest seat is used">>
        , obj_member<"Along",  &seat::m_Along, member_help<"Where on the back it is: 0 over the hips, 1 over the chest. The height comes from the skin">>
        , obj_member<"Offset", &seat::m_Offset, member_help<"Metres from the skin there: X to the animal's left, Y out of its back (how thick a saddle is), Z toward its head">>
        , obj_member<"Turn",   &seat::m_Turn, member_help<"Degrees the rider is turned on it. 0: it faces where the animal's head is">>
        , obj_member<"Joint",  &seat::m_Joint, member_help<"The joint it goes with. Empty: the one of the back it is over">>
        , obj_member<"Goes with", +[](seat& O, bool bRead, std::string& V) { if (bRead) V = O.GoesWithText(); }, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"Which joint it really goes with: the one named in Joint when the animal has it, else the one of the back it is over">>
        , obj_member<"Rider",  &seat::m_By, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"Who sits there now (0: nobody)">>
        , obj_member<"Riders", +[](seat& O, bool bRead, std::string& V) { if (bRead) V = O.RidersText(); }, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"Which characters of this level can ride it. The Level view shows one of them on it; a click on the seat there shows the next">>
        , obj_member<"Sides",  +[](seat& O, bool bRead, std::string& V) { if (bRead) V = O.SidesText(); }, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"Where they get on and off: whether there is room to stand on its left and on its right. The Level view shows both places, and the way up">>
        )
    };
}

#endif

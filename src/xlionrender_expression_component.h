#ifndef XLIONRENDER_EXPRESSION_COMPONENT_H
#define XLIONRENDER_EXPRESSION_COMPONENT_H
#pragma once

// How a character feels, in a header of its own: the Level view's tool that draws the parts it shows on (xlevel_tool_expression.h) includes this and not xlionrender_scene_components.h, as xlionrender_animation_component.h says.
// Registered with the others, in xlionrender_scene_components.h
#include "dependencies/xLIONRender/src/xlionrender_animation_component.h"
#include <algorithm>

namespace xlionrender
{
    enum class mood_kind : std::uint8_t { RELAXED, HAPPY, ALERT, SCARED, ANGRY, SAD };          // (as xanimation::mood)
    static constexpr auto mood_kind_v = std::array
    { xproperty::settings::enum_item("RELAXED", mood_kind::RELAXED)
    , xproperty::settings::enum_item("HAPPY",   mood_kind::HAPPY)
    , xproperty::settings::enum_item("ALERT",   mood_kind::ALERT)
    , xproperty::settings::enum_item("SCARED",  mood_kind::SCARED)
    , xproperty::settings::enum_item("ANGRY",   mood_kind::ANGRY)
    , xproperty::settings::enum_item("SAD",     mood_kind::SAD)
    };

    // How a character feels, for its Animation to show: put it on the entity that has the Animation. The game (a script, its AI) sets the Mood and the Strength, the body shows it on whatever it is doing, and
    // goes softly from one to the next. Without it, or RELAXED, the body is as its clips have it.
    struct expression
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "Expression" };

        mood_kind                       m_Mood      = mood_kind::RELAXED;
        float                           m_Strength  = 1.0f;
        float                           m_Lively    = 0.5f;

        // (the editor: what of the body it shows on, in the world. Asked by the Level view while the character is selected (m_bSee, each frame), filled by the renderer from the pose it drew. Not saved.
        // On the heap: see animation::m_pSeen)
        enum class part : std::uint8_t { BACK, NECK, TAIL, LEFT_EAR, RIGHT_EAR, COUNT };
        static const char* PartName(part P) noexcept { constexpr const char* N[] = { "Back", "Neck", "Tail", "Left ear", "Right ear", "" }; return N[int(P)]; }
        struct seen_part { xmath::fvec3 m_A, m_B; std::int16_t m_Bone, m_From; part m_Part; };
        mutable bool                                    m_bSee = false;
        mutable std::uint64_t                           m_SkeletonSeen = 0;
        mutable std::shared_ptr<std::vector<seen_part>> m_pSeen;
        std::string PartsText(void) const
        {
            m_bSee = true; if (!m_pSeen) return "(seen when it has been drawn)"; std::string T;
            const auto Has = [&](int p) { return std::ranges::any_of(*m_pSeen, [&](const auto& S) { return int(S.m_Part) == p; }); }; const bool bEars = Has(int(part::LEFT_EAR)) && Has(int(part::RIGHT_EAR));      // (both in one word: the Inspector's field is narrow)
            for (int p = 0; p < int(part::COUNT); ++p) if (Has(p) && !(bEars && p == int(part::RIGHT_EAR))) { std::string N = bEars && p == int(part::LEFT_EAR) ? "Ears" : PartName(part(p)); if (!T.empty()) N[0] = char(N[0] + ('a' - 'A')); T += (T.empty() ? "" : ", ") + N; }
            return T.empty() ? "nothing: it has no tail, ears or neck that were found" : T;
        }

        XPROPERTY_DEF
        ( "Expression", expression
        , obj_member<"Mood",     &expression::m_Mood, member_enum_span<mood_kind_v>, member_help<"How it feels, seen on its tail, ears, head and back, whatever it does. RELAXED: as its clips have it. HAPPY: tail up, a wide quick wag. ALERT: tail and head up, still, ears ahead. SCARED: low, tail between the hind legs, ears flat. ANGRY: head low, tail high and stiff, ears back. SAD: all of it hangs. A change takes about half a second">>
        , obj_member<"Strength", &expression::m_Strength, member_ui<float>::scroll_bar<0.0f, 1.0f>, member_help<"How much of the mood shows: 0 nothing, 1 all of it">>
        , obj_member<"Lively",   &expression::m_Lively, member_ui<float>::scroll_bar<0.0f, 1.0f>, member_help<"Calm (0) to lively (1): how far an animal's hips and tail sway as it walks. 0.5: as its kind has it">>
        , obj_member<"ShowsOn",  +[](expression& O, bool bRead, std::string& V) { if (bRead) V = O.PartsText(); }, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"The parts of this body that were found, drawn on it in the Level view while it is selected. A wrong one: double-click it there, and say in the Skeleton editor which bones it is">>
        )
    };
}

#endif

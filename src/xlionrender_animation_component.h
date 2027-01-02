#ifndef XLIONRENDER_ANIMATION_COMPONENT_H
#define XLIONRENDER_ANIMATION_COMPONENT_H
#pragma once

// The Animation component and what it carries (the events fired this frame, the ground under the feet), in a header of its own: a tool that only
// reads it (the Level editor's bones tool, xlevel_tool_animation_bones.h) includes this, not xlionrender_scene_components.h - whose Mesh and
// Skinned Mesh reflection reads the loaded resources of the core it is compiled against: in the editor that is an import of LIONCore.dll, which
// it must not have (one copy of the core per Level: documentation of the ECS link gate). Registered with the others, in xlionrender_scene_components.h.
#include "plugins/xlocomotion.plugin/source/xlocomotion_ref.h"
#include "dependencies/xAnimation/source/motion/xanimation_action_control.h"
#include "dependencies/xAnimation/source/motion/xanimation_air.h"
#include "dependencies/xAnimation/source/motion/xanimation_traversal.h"
#include "dependencies/xAnimation/source/motion/xanimation_combat.h"
#include "dependencies/xAnimation/source/motion/xanimation_pair.h"
#include "dependencies/xAnimation/source/blend/xanimation_layer_slots.h"
#include "dependencies/xECSV2/src/xecs.h"
#include "dependencies/xmath/source/xmath.h"
#include "dependencies/xLIONCore/src/physics/xlioncore_physics_api.h"     // pushed_body (PushOnContact's drill)
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xlionrender
{
    inline constexpr auto anim_package_type_guid_v = xresource::type_guid(xresource::guid_generator::Instance64FromString("xAnimPackage"));
    using anim_package_ref = xresource::def_guid<anim_package_type_guid_v>;

    // Plays one clip of an animation package on the entity's Skinned Mesh (its skeleton's bones): the Animation system moves Time on while the game
    // runs (Play); the renderer poses the skeleton at Time. The shape of a single-clip player (Unity's legacy Animation, Godot's AnimationPlayer,
    // Unreal's single-node mode): which clip, where in it, how fast, looping or not, playing or not - a state machine or blending would sit above
    // it later. Outside Play the pose stays at Time (edit Time to look through the clip)
    // One of the clip's events that fired this frame (T5): what a game system reads from the Animation (a footstep sound at the foot, the ball
    // leaving at the kick). Name: CRC32 of the event's name (xstrtool::CRC32, as the compiler hashes it); Bone: the skeleton bone (mirrored:
    // the mirror bone), -1 none.
    struct animation_fired
    {
        std::uint32_t   m_NameHash  = 0;
        std::uint8_t    m_Kind      = 0;        // xanim_package::event_kind: 0 marker, 1 footstep, 2 contact, 3 sync
        std::int16_t    m_Bone      = -1;
        float           m_Time      = 0;        // seconds into the clip
        float           m_Duration  = 0;        // a contact's length
    };

    // The ground under one foot this frame (K3: the Animation system's cast; model space: the clip's floor is 0)
    struct animation_ground
    {
        bool            m_bHit      = false;
        float           m_Height    = 0;
        xmath::fvec3    m_Normal    {0, 1, 0};
    };

    // A component's rarely read state on the heap, so that the component stays under its size limit (one page, xecs::settings::virtual_page_size_v).
    // Copied by value: two characters never share it
    template<typename T> struct boxed
    {
        boxed() = default;
        boxed(boxed&&) noexcept = default;
        boxed& operator=(boxed&&) noexcept = default;
        boxed(const boxed& O) : m_p(O.m_p ? std::make_unique<T>(*O.m_p) : nullptr) {}
        boxed& operator=(const boxed& O) { if (this != &O) m_p = O.m_p ? std::make_unique<T>(*O.m_p) : nullptr; return *this; }
        T*       operator->()       { if (!m_p) m_p = std::make_unique<T>(); return m_p.get(); }
        const T* operator->() const { static const T s_Empty{}; return m_p ? m_p.get() : &s_Empty; }
        std::unique_ptr<T> m_p;
    };

    struct animation
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "Animation" };

        anim_package_ref    m_Package;              // empty: the Skinned Mesh's geometry's own animations (GeomSkin's AnimationRef)
        int                 m_Clip      = 0;        // ponytail: by index (the compiled clips keep only their names' hashes); by name when a tool lists them
        float               m_Time      = 0;        // seconds into the clip
        float               m_Speed     = 1;
        float               m_SyncRate  = 1;        // (runtime, R135: the Ragdoll system's phase sync - the clock runs at Speed x this; 1 without it)
        bool                m_bLoop     = true;
        bool                m_bPlaying  = true;
        bool                m_bMirror   = false;    // played left/right mirrored (the skeleton's mirror table: no second clip)
        float               m_BlendTime = 0.15f;    // seconds a change of clip eases in (inertialization); 0: a cut
        float               m_RungSpacing = 0;      // (2027-01-02, the ladder) metres between a ladder's rungs: a climbing clip's rise is stretched to two rungs a pass; 0: as authored
        int                 m_LadderLoop = -1;      // (the ladder) the climbing loop's clip: Clip is the way on, played once, then this loop until the top
        int                 m_LadderEnd  = -1;      // (the ladder) the clip that steps off at the top (-1: none, the loop goes on)
        float               m_LadderTop  = 0;       // (the ladder) the height (world) of the floor at the ladder's top: the step off lands on it
        float               m_LadderEndRise = 0;    // (runtime, not saved: the step off's rise stretched so it lands on Ladder Top; 0: the loop's stretch)
        bool                m_bRootMotion = false;  // the entity moves by the clip's root motion (clips compiled with RootMotion); off by default: existing levels (the Walking package is XYZ) keep walking in place
        xmath::fvec3        m_Move      {0, 0, 0};  // K2: the velocity the game asks (the entity's frame, world units per second; horizontal); zero: the clip's own walk
        float               m_WarpStride = 1;       // (this frame's warping, set by the Animation system for the renderer; not saved)
        float               m_WarpAngle  = 0;       //   radians about +Y from the clip's travel to Move
        xmath::fvec3        m_WarpDir   {0, 0, 1};  //   the travel the stride is along (model space)
        xmath::fvec3        m_WarpClipDir{0, 0, 0}; //   (runtime: the clip's own travel line, eased as the angle is; not saved)
        float               m_WarpAngleEased = 0, m_WarpStrideEased = 1, m_WarpBody = 0; bool m_bWarpEased = false;     // (the warp eased toward what is asked: no snap at a jump)
        float               m_WarpBack = 0, m_WarpLead = 0, m_WarpCurve = 0, m_WarpFront = 0;    // (runtime: how far the front of a level back is turned past its hips, the part of it that lasts, how tight it turns, and the way the body goes in the world; radians)
        float               m_WarpAside = 0;        // (runtime: 1, pushed: a level back's legs step to that side, the body faces as it did)
        bool                m_bMatching = false;    // K4: motion matching picks the clip and time from the package's clips by Move (a database built once per package)
        bool                m_bFaceMove = false;    // with MotionMatching: the character turns to face where it moves (the turn clips are chosen); off: it keeps its facing, the legs warp toward the move
        bool                m_bMoveInWorld = false; // Move is a world direction (not the entity's frame): "go there" stays there while the character turns
        xmath::fvec3        m_Face      {0, 0, 0};  // a world direction to face (zero: none) - "go there, face the goal": wins over FaceMove; the turn clips are asked, the rest turns in place
        bool                m_bCollide  = false;    // root motion moves a capsule through the physics world (walls, kerbs above the step) and around other colliding characters
        float               m_CapsuleRadius = 0.3f, m_CapsuleHeight = 1.8f;     // world units
        std::uint32_t       m_MatchJumps = 0;       // (jumps so far: the renderer eases each in; not saved)
        float               m_MatchSince = 1e9f;    // (seconds since the last search)
        bool                m_bPushOnContact = false;   // a Contact event's bone pushes the dynamic bodies it touches with its own speed (a kick, a shove)
        bool                m_bResetPushed = false;     // a drill: what it pushed goes back where it was each time its looping clip starts again
        std::array<xlioncore::physics::pushed_body, 4> m_Pushed{}; // (not saved)
        std::uint8_t        m_nPushed = 0;
        float               m_MatchSinceJump = 1e9f;    // (matching: seconds since the last jump)
        std::array<std::array<float, 4>, 4> m_MatchPlayed{ { { -1, 0, 0, 1e9f }, { -1, 0, 0, 1e9f }, { -1, 0, 0, 1e9f }, { -1, 0, 0, 1e9f } } };  // (matching: the segments played before the last jumps - clip, from, to, age: its reselect history; not saved)
        float               m_MatchSegFrom = 0;     // (matching: where the segment playing now began; not saved)
        int                 m_SpaceB = -1;          // (phase 2 motion space, runtime: Clip is blended with this clip at SpaceW, B's time = Time / Clip's length x B's length + SpaceOff; -1: none; not saved)
        float               m_SpaceW = 0, m_SpaceOff = 0;
        int                 m_RetSpaceB = -1;       // (a one-shot that left a motion space: the space its way back returns to - back to the space's first loop
        float               m_RetSpaceW = 0, m_RetSpaceOff = 0;     //  alone, a leap handed a 4.5 m/s run to the walk: 1-2 pops per leap, 2026-12-21; not saved)
        bool                m_bStartStand = false;  // (XLION_LEAD_STARTSTAND: started standing by a clip tracker's activation - the request builds up from rest; not saved)
        xmath::fvec3        m_StartVel {0, 0, 0};   // (X: the speed asked so far while it builds up; not saved)
        bool                m_bFootLock = false;    // a foot that is down and nearly still stays where it landed until it lifts (no slide from warps, blends, matching jumps)
        bool                m_bFootSteps = false;   // KS5: with FootLock, a planted foot pulled or twisted too far steps (turning on the spot) instead of sliding
        bool                m_bFootIK   = false;
        xmath::fvec3        m_LookAt    {0, 0, 0};  // K3: a world point the head turns toward (spine, neck, head share it; limits 70 deg either side, 35 up, 45 down)
        float               m_LookAtWeight = 0;     //   0: off (eases out), 1: full
        bool                m_bLookAhead = false;   // look first, then move (Tomas 2026-12-19): on a change of direction the head (then the chest: the look-at chain)
                                                    // turns toward where it is asked to go before the body turns; the body's turn eases in after it
        float               m_AheadYaw = 0;         // (LookAhead: the head's yaw asked this update, radians off the body's facing; not saved)
        float               m_AheadT = 0, m_TurnRamp = 0;   // (LookAhead: how long the facing has had a gap to close, s; the body's turn rate 0..1; not saved)
        float               m_RootLag = 0.3f, m_RootLagCap = 0.3f, m_RootLagCatchUp = 0.5f;  // R228 root offset (FollowParent): half-life s (0 off), cap m, catch-up x the capsule's speed
        xmath::fvec3        m_RootOff {0, 0, 0}, m_RootOffCap {0, 0, 0}; bool m_bRootOff = false;
        float               m_ClipLead = 0.0f;         // FollowParent: how far (m) the travel may fall behind the ask while a start or stop CLIP leads it; 0: off (the capsule leads)
        float               m_LeadAccel = 4.5f;        // (ClipLead: the most the travel speeds up or brakes, m/s2)
        float               m_Carries   = 0;           // the most it carries, as a part of its own weight: there its top speed is half. 0: by its kind (two legs 1.2, four 0.6)
        // SHOVE (balance step 1, plans/active_ragdoll_integration_2026-12-22.md): a push on the body, m/s in the world, taken once. A little: the hips sway over the planted
        // feet and come back. More than the feet can hold: it is his real travel speed, braked as a person brakes, facing the way he did - so the ordinary search finds the steps
        xmath::fvec3        m_Shove {0, 0, 0}; float m_ShoveT = 0, m_ShoveAge = 0; bool m_bShoveStep = false; xmath::fvec3 m_ShoveFace {0, 0, 1};
        float               m_CatchSpeed = 3.0f;                                     // m/s: a push faster than this (forward; 0.8 of it to a side, 0.7 back) is not caught by stepping
        bool                m_bCanFall = false, m_bDown = false; xmath::fvec3 m_FallV {0, 0, 0}, m_DownAt {0, 0, 0}; float m_HipsUp = 1; xmath::fvec3 m_Stagger {0, 0, 0}; double m_StaggerAt = 0, m_BumpAt = -1; bool m_bUpTurn = false; xmath::fquat m_UpTurn {0, 0, 0, 1};     // (runtime: its Ragdoll can take it down; it has it now - falling or lying, nothing asked of it is done; the push that did it; where its hips are)
        xmath::fvec3        m_LeadVel {0, 0, 0}; float m_LeadDebt = 0, m_LeadIdle = 0, m_LeadStop = -1; bool m_bLeading = false;
        xmath::fvec3 m_VelCarry{0,0,0}; int m_VelClip = -1; std::uint32_t m_VelJumps = 0;      // (runtime: the body's speed carried over a change of clip, ClipLead)     // (runtime: the led velocity, world; how far behind the ask it is; how long it waited for a start)
        xmath::fvec3        m_RootCatchV {0, 0, 0};     // (runtime) the root offset's catch-up velocity, world: it changes at a person's acceleration (weight sensors 2026-12-21)
        xmath::fvec3        m_Ask{ 0, 0, 0 };      // (the game's asked move this frame - its Locomotion.Move, world; the trace's "ask": a human-feel sensor times the body's answer to it; not saved)
        float               m_LeadT = -1;           // (Locomotion.LookLead: the drawn body's wait left, s; -1 none; not saved)
        bool                m_bLeadStand = true, m_bLeadHold = false;   // (it stood last frame; the body waits this frame - no clip move, no catch-up, no turn)
        int                 m_CourseItem = -1;      // (FollowParent: the item of its parent's Locomotion.Course playing now, -1 none - the trace says it; not saved)
        xmath::fvec3        m_ClipVel {0, 0, 0};    // (the clip's own velocity as warped and eased, the character's frame, units/s: where its feet carry it; not saved)   // (the body's offset from the capsule, world; the capsule last update; not saved)
        bool                m_bPlayer   = false;    // K4: the player drives it (the game's input: Move in the world, FaceMove) - ponytail: game logic in the animation component, until a controller component exists
        bool                m_bFollowParent = false; // G0: the character is the look of a parent that something else moves (a physics body): Move is the parent's own velocity, it turns toward where it goes, no root motion
        bool                m_bMarkIssue = false;   // while the game runs: the last 20 s of motion matching's decisions go to a file, then it clears (not saved)
        std::string         m_IssueFile;            // (the file MarkIssue last wrote; not saved)
        bool                m_bRootToVelocity = false; // G0 (b): root motion is not applied to the entity but given as RootVelocity (world units/s) for a game's mover - a physics body driven by the animation
        xmath::fvec3        m_RootVelocity {0, 0, 0}; // (RootToVelocity: this update's root motion as a world velocity; not saved)
        std::string         m_LocoAction;           // (Locomotion: the action last asked, so it plays once; not saved)
        // TRAVERSAL (motion/xanimation_traversal.h; runtime): Locomotion.Action "Traverse" looks for a ledge ahead and goes over or onto it
        float               m_TravArm = 0;          // s left to find one
        bool                m_bTrav = false;
        xanimation::traversal_path m_TravPath;
        std::array<xmath::fvec3, 2> m_TravHand{};   // where its planted hands belong, world (the poser holds them there)
        xmath::fvec3        m_TravFrom {0, 0, 0};   // where the drawn body was as it began, world
        // COMBAT (motion/xanimation_combat.h): Locomotion.Action "Strike" hits the nearest other character with Combat on; the one hit answers the push
        bool                m_bCombat = false, m_bKnockDown = false;
        enum class fight : std::uint8_t { NONE, STRIKE, REACT, DOWN };
        fight               m_Fight = fight::NONE;  // (runtime, all below)
        bool                m_bStrikeAsk = false, m_bStruck = false;
        int                 m_LastStrike = -1;
        float               m_FightAim = 0;         // the way it strikes when nobody is near, world: kept through a row of blows (each clip leaves the body turned, and a row walked in circles)
        std::uint64_t       m_FightWith = 0;        // whom it strikes, or who struck it
        xanimation::strike_path m_FightPath;
        xmath::fvec3        m_FightGoal {0, 0, 0};  // where its fist belongs at the hit, world (the poser closes what the pose is short of)
        float               m_FightYaw = 0;         // the drawn body's facing as it began, world, and
        xmath::fvec3        m_FightFrom {0, 0, 0}, m_FightVel {0, 0, 0};      // where it was; its speed on the path now
        // PAIRS (motion/xanimation_pair.h): Locomotion.Action "Pair:PullUp" plays PullUp_A and PullUp_B with the nearest free character. Runs as a
        // traversal (m_bTrav too: the capsule guided, the body on its path) on m_PairPath
        bool                m_bPairs = false, m_bPair = false;      // (it takes part; it is in one now, and all below: runtime)
        std::string         m_PairAsk;              // (armed while it stays asked)
        float               m_PairNear = 1e9f; bool m_bPairSaid = false;      // how far off its place it was the last frame; why it does not begin has been said
        std::uint64_t       m_PairWith = 0;
        double              m_PairSince = 0;
        xanimation::pair_path m_PairPath;
        std::array<float, 2> m_PairHold{};          // how much each hand is held, at m_TravHand
        // ACTION CONTROL (motion/xanimation_action_control.h): an action commits, then opens to the next action and to the stick
        bool                m_bActionControl = false;
        float               m_ActionBuffer = 0.35f; // s an action asked during a commitment is remembered
        xanimation::action_buffer m_ActWait;        // (runtime: the action waiting, and for how long)
        std::string         m_ActWaitName;          // (runtime)
        std::uint32_t       m_ActSwitch = 0;        // (runtime: the clip change the travel below belongs to)
        xmath::fvec3        m_ActTravel {0, 0, 0}, m_ActVel {0, 0, 0}, m_ActWant {0, 0, 0};     // (runtime, world m/s: where the action goes, and the speed on the way to it)
        float               m_AirHold = 0;          // (runtime: s an ended action has held its last pose in the air)
        bool                m_bActTravel = false;   // (runtime: the action holds the capsule)
        bool                m_bLow = false, m_bLowClip = false;     // (runtime: the character goes low, crouched; the clip playing is one that does: its feet carry it although the hips are down)
        bool                m_bTipBend = false;     // (runtime: the turn at a run is a bend, not a turn-around; TipAsk: the move it was picked for, BendOff: s the stick has asked for something else)
        xmath::fvec3        m_TipAsk{ 0, 0, 0 };
        float               m_BendOff = 0;
        // STANDING FOR A WHILE: the package's own idle variations (clips that stand at both ends and are not marked for anything), one now and then, never the same
        // twice running; anything asked ends it
        float               m_IdleVary = 8.0f;
        float               m_StillT = 0;           // (runtime: s it has stood)
        int                 m_BreakLast = -1, m_nBreaks = 0;    // (runtime: the last one played, how many)
        bool                m_bIdleBreak = false;   // (runtime: the clip on the spot is one)
        xanimation::curve_rate m_Curve;             // (runtime: how fast the way asked goes round)
        float               m_CurveAccel = 0;       // (runtime: how hard the set's own tightest curve pulls to the side, units/s2; 0: it has none)
        bool                m_bTipFlip = false;     // (runtime: the turning clip is a reversal, made facing one way: motion/xanimation_reversal.h)
        float               m_FlipFrom = 0, m_FlipGoes = 0, m_FlipOff[2] = { 0, 0 };     // (runtime: the clip's second it was entered at and goes the new way from; how far the ways he goes are off the clip's, rad)
        // IN THE AIR (motion/xanimation_air.h): the physics throws the body up, carries it and brings it down; the package's take-offs, falls and landings
        // follow it. Which clip is which is read from the height of its root (root motion XYZ): nothing to name or mark
        bool                m_bAirClips = true;
        enum class air_part : std::uint8_t { NONE, LEAVE, FALL, LAND };
        air_part            m_AirPart = air_part::NONE; // (runtime, like the rest)
        bool                m_bAirNow = false;          // nothing under the feet
        xanimation::air_clip m_AirClip;
        float               m_AirT = 0, m_AirUp = 0, m_AirTop = 0, m_AirWait = 0, m_AirHit = 0, m_AirFloor = 0, m_AirRise = 0;      // s off the floor, how fast up as it left it, the highest it was, s a landing waits for the floor, how fast down it met it
        xmath::fvec3        m_AirFace{ 0, 0, 0 };       // the way it faced as it left
        std::string         m_LocoLayer;            // (Locomotion: the upper-body layer last asked, so it plays once; not saved)
        // S1 (KINEMATION superset): an overlay slot - a second clip of the package played over the pose on a part of the body
        int                 m_OverlayClip   = -1;     // -1: none (a playing overlay eases out)
        std::string         m_OverlayFrom;            // the bone the overlay starts at (it and everything under it; empty: the whole body)
        bool                m_bOverlayAdditive = false;
        bool                m_bOverlayLoop  = false;
        float               m_OverlayBlendIn = 0.2f, m_OverlayBlendOut = 0.2f, m_OverlaySpeed = 1.0f;
        float               m_OverlayBody = 1.0f;     // a game layer (Locomotion.Layer): how much of the clip's whole-body response the legs carry (0..1)
        float               m_OverlayCommit = 0.5f;   //   and how much of its own speed the travel takes (0: the player's speed, 1: the clip's momentum)
        std::uint32_t       m_OverlayPlay   = 0;      // a new value (re)starts it from its beginning
        std::uint32_t       m_OvEventPlay = 0; float m_OvEventTime = 0; int m_OvEventClip = -1; bool m_bOvEventOn = false;     // (the overlay's events' clock; not saved)
        // (more layers at a time, asked by Locomotion.Layer; not saved. The slot above is the first; they share its blend times and speed)
        struct more_layer { int m_Clip = -1; std::string m_From; bool m_bAdditive = false, m_bLoop = false; std::uint32_t m_Play = 0, m_EvPlay = 0; float m_EvTime = 0; int m_EvClip = -1; bool m_bEvOn = false; };
        std::array<more_layer, xanimation::layer_slots_v - 1> m_MoreLayers;
        boxed<xanimation::layer_slots> m_LayerSlots;         // (which layer plays in which slot, and their order)
        struct layer_ref { int& m_Clip; std::string& m_From; bool& m_bAdditive; bool& m_bLoop; std::uint32_t& m_Play; std::uint32_t& m_EvPlay; float& m_EvTime; int& m_EvClip; bool& m_bEvOn; };
        layer_ref Layer(int k) noexcept
        {
            if (k <= 0) return { m_OverlayClip, m_OverlayFrom, m_bOverlayAdditive, m_bOverlayLoop, m_OverlayPlay, m_OvEventPlay, m_OvEventTime, m_OvEventClip, m_bOvEventOn };
            auto& M = m_MoreLayers[std::size_t(k - 1)]; return { M.m_Clip, M.m_From, M.m_bAdditive, M.m_bLoop, M.m_Play, M.m_EvPlay, M.m_EvTime, M.m_EvClip, M.m_bEvOn };
        }
        // S6 (KINEMATION superset): a warp window - root motion bent so the clip lands the character on a target at a time of the clip
        bool                m_bWarp       = false;
        xmath::fvec3        m_WarpTarget  {0, 0, 0};  // world
        float               m_WarpYaw     = 0;        // deg, the facing to land with (Turn on)
        bool                m_bWarpTurn   = false;
        bool                m_bWarpHeight = false;    // off: the height stays the clip's (the ground's)
        float               m_WarpFrom    = 0, m_WarpTo = 0;    // clip seconds
        std::string         m_Stack;                  // KU3: the order its pose fix-ups run in, by name ("Overlay, Warp, ..."); empty: the built-in order
        mutable std::uint64_t m_SkeletonSeen = 0;
        // KUX1 (the editor): the bones its fields name, as world segments the Level viewport draws over the selected character - asked by the
        // editor (m_bSeeBones, each frame it is selected), filled by the renderer from the pose it drew. Not saved, not shown
        struct seen_segment { xmath::fvec3 m_A, m_B; std::uint8_t m_Kind; };       // kind: 0 trail, 1 springs, 2 overlay, 3 aim, 4 copy, 5 offset
        mutable bool m_bSeeBones = false;
        // (on the heap behind a shared_ptr, not a std::vector in the component: components are moved as raw memory, which leaves a Debug
        // vector's iterator proxy behind - the Level tool's range-for over one crashed - and a fixed array overflowed the component size cap)
        mutable std::shared_ptr<std::vector<seen_segment>> m_pSeen;
        // KN3 (superset: KINEMATION's procedural recoil): a jolt too small for the ragdoll flinches the spine with the push (set by the Ragdoll system)
        std::uint32_t       m_FlinchSerial = 0;       // (runtime: a new value starts a flinch)
        xmath::fvec3        m_FlinchDir{ 0, 0, 0 };   //  the push, world, unit
        float               m_FlinchAngle = 0;        //  radians at its peak             // (runtime: the skeleton its skin was last posed with - the editor's bone pickers list its bones)
        // push recovery v2 stage 2: balance arms - the arms open by how hard balancing is, under any clip (motion/xanimation_balance_arms.h)
        float               m_BalanceArms   = 0;      // 0..1 from the game (a rope, a beam, ice): 1 = arms horizontal; the larger of it and a recovery's wins
        float               m_RecoverArms   = 0;      // (runtime: a recovery's target, set by the Ragdoll system from the imbalance; 0 when it is over)
        float               m_RecoverArmRate = 2;     // (runtime: rad/s, how fast they may open)
        xmath::fvec3        m_RecoverFall{ 0, 0, 0 }; // (runtime: the push, world, unit)
        // U1 (superset: Unreal's distance matching): the clip's time from the distance to a point, not from the clock (starts and stops whose
        // feet never slide while the game moves the body)
        bool                m_bDist       = false;
        bool                m_bDistStop   = true;     // on: a stop at Target (time from the distance left); off: a start from Target (from the distance gone)
        xmath::fvec3        m_DistTarget  {0, 0, 0};  // world
        float               m_DistLogAt   = -1;       // (runtime: the clip time of the last [AnimDistance] line)
        // N1 (superset): a spring chain - secondary motion (a ponytail, a tail, the upper body's sway)
        std::string         m_SpringFrom;             // the chain's first bone (it and its first-child descendants); empty: the tail an animal's skeleton has (skeleton_data::m_Tail)
        float               m_SpringHz = 2.0f, m_SpringDamping = 0.5f, m_SpringWeight = 1.0f, m_SpringMaxAngle = 35.0f, m_SpringDroop = 0.0f;
        // N2 (superset: KINEMATION's lean, Unreal's lean from acceleration): the upper body leans into the body's acceleration, atan(a/g) x Amount
        float               m_LeanAmount = 0.0f, m_LeanMaxAngle = 20.0f, m_LeanSmooth = 0.2f;
        float               m_StabilizeWeight = 0.0f, m_StabilizeSmooth = 0.2f;     // KN4: the head kept steady in the world (0: off)
        // S2 (superset: KINEMATION's aim-at and look modifier): the look-at from angles (a stick, a mouse) and/or onto another bone (a hand's gun)
        bool                m_bLookAngles = false;
        float               m_LookYaw = 0, m_LookPitch = 0;       // deg, from the body's facing (+ toward its right... +X), + up
        float               m_AimPoses = 0;                       // 0..1: the aim is made with the package's aim poses (clips marked "Aim")
        std::string         m_AimBone;                            // empty: the head
        xmath::fvec3        m_AimAxis{ 0, 0, 1 };                 // the aimed axis in the aim bone's own frame
        // S3 (superset: KINEMATION's copy/modify bone, Unreal's Copy Bone / Transform Bone): a bone that follows another, and an offset a game drives
        std::string         m_CopyFrom, m_CopyTo;                 // empty: off
        bool                m_bCopyRotation = true, m_bCopyPosition = true, m_bCopyKeepOffset = true;
        float               m_CopyWeight = 1.0f;
        std::string         m_OffsetBone;                         // empty: off
        xmath::fvec3        m_OffsetRotation{ 0, 0, 0 };          // deg, about X then Y then Z
        xmath::fvec3        m_OffsetPosition{ 0, 0, 0 };
        float               m_OffsetWeight = 1.0f;
        bool                m_bOffsetModel = false;
        std::int32_t        m_OffsetSpread = 1;                   // the turn shared by the bone and this many - 1 parents (recoil through the spine)
        // KU2 (superset: Unreal's Spline IK): the chain From..To follows the path From has travelled (a snake, a tail, a train of segments)
        std::string         m_TrailFrom, m_TrailTo;               // empty: off
        xmath::fvec3        m_RootVelOffset {0, 0, 0}; xmath::fvec3 m_RootVelLast {0, 0, 0}; std::uint32_t m_RootVelJumps = 0;     // (RootToVelocity: a jump's velocity change eased as the pose's blend; not saved)
        xmath::fvec3        m_LastWorld {0, 0, 0};  // (FollowParent: the parent's world position at the last update; not saved)
        bool                m_bHasLastWorld = false;
        xmath::fvec3        m_LastVel   {0, 0, 0}, m_Accel {0, 0, 0};    // (FollowParent: the parent's velocity last update and its eased acceleration, world; not saved)
        xmath::fvec3        m_MoveAhead {0, 0, 0};  // (FollowParent: where its velocity is heading - now + acceleration x 0.5 s, world - for matching's wish; not saved)
        float               m_PlayerSpeed = 1.4f, m_PlayerRunSpeed = 2.0f;     // units/s: the stick's full walk, and with Run held    // K3: the feet stand on the physics ground under them (a ray down at each foot); off by default: existing levels keep the clip's flat floor
        std::array<animation_ground, 4> m_Ground{}; // (this frame's casts, per leg, smoothed; not saved)
        std::uint8_t        m_nGround   = 0;
        std::uint32_t       m_nEvents   = 0;        // the clip's events fired so far while the game runs (T5; not saved)
        std::uint32_t       m_LastEvent = 0;        // the name hash of the last one
        std::string         m_ClipName;             // a request by name (K1 play): set it and the clip of that name plays (Clip follows); empty: Clip by index
        xrsc::locomotion_controller m_States = {};  // Locomotion States: a Locomotion whose decision table picks the clip (its inputs from the Locomotion component)
        std::string         m_StatesNow;            // (runtime: the active state, its time and exit, the last switch and why; not saved)
        std::array<std::int16_t, 8> m_MixClip{};    // (runtime, States' blend space: more clips blended with Clip at the same phase; Clip's weight is 1 - theirs; not saved)
        std::array<float, 8> m_MixW{};
        std::uint8_t        m_nMix      = 0;
        float               m_MixLength = 0;        // (the blend's cycle length: Clip's clock runs at Clip's length / this)
        bool                m_bOneShot  = false;    // the requested clip plays once, then the one before it comes back (where it was), both eased in
        bool                m_bFinished = false;    // a one-shot ended THIS frame (the request's result: a game system reads it after the Animation system)
        std::uint32_t       m_RequestHash = 0;      // (the request resolved last; not saved)
        float               m_ReturnEase = 0;       // (the least ease back from the one-shot that plays, s: used once, then 0; not saved. A get-up ends stooped, 25 cm from the idle)
        float               m_RequestStart = 0;     // (a request's start in its clip, s: used once by the next request, then 0; not saved)
        int                 m_ReturnClip = -1;      // (a one-shot's way back; not saved)
        float               m_ReturnTime = 0;
        bool                m_bTip = false, m_bTipMirrorWas = false;    // (turn in place playing: its one-shot, the mirror to give back; not saved)
        float               m_TipScale = 1;         // (turn in place: the clip's root turn scaled to land on the facing asked; not saved)
        float               m_TipRate = 1;          // (turn in place: its clip's playback rate - a turn into a start goes quicker; not saved)
        bool                m_bTipTravel = false;   // (a turn-around at a run: its clip brakes, plants, turns and pushes off, and the capsule goes as the clip does; not saved)
        float               m_FaceTo = 0; int m_FaceToT = 0;     // (the way asked to face at the last update, world, and whether there was one; not saved)
        bool                m_bTipLeft = false;     // (it ended the update before: the clip has no speed to read yet, the drawn body still goes as the capsule was sent; not saved)
        float               m_TipCap = 0;           // (after a turn into a start: the root offset's cap, coming down as the body closes the gap - no snap; not saved)
        bool                m_bTipStart = false;    // (turn in place into a start: a move asked behind the body; the move does not end it; not saved)
        // Facing arbiter (2026-12-21): ONE owner of which way the drawn body faces. Before, six writers
        // and four switches each decided it for one bug, and two of them fought (a lock-on's Face overwritten by the travel). PlanFacing decides
        // once a frame from the intent; the writers (the code turn, the matcher's ask, turn in place, the head) only read the plan. Not saved.
        enum class facing_mode : std::uint8_t { STAND, STAND_FACE, FREE_MOVE, LOCK_ON, TURN_IN_PLACE, ACTION };
        struct facing_plan
        {
            facing_mode     m_Mode          = facing_mode::STAND;
            xmath::fvec3    m_Travel        = xmath::fvec3(0, 0, 0);    // the capsule's velocity, world
            xmath::fvec3    m_FollowFace    = xmath::fvec3(0, 0, 0);    // free move: the travel, which the code turns the body toward; zero: none
            xmath::fvec3    m_Head          = xmath::fvec3(0, 0, 0);    // where the head looks first (the intent: the Face asked, else the Move), world
            xmath::fvec3    m_Intent        = xmath::fvec3(0, 0, 0);    // the Move the game asks now (Locomotion.Move), world
            bool            m_bAskIntent    = false;    // the matcher is asked the intent, not where the velocity is heading (a lock-on: the legs go where the stick says at once)
            bool            m_bMayTipStart  = false;    // a Move asked behind may start a turn into a start (not under a Face: a lock-on backs up)
            bool            m_bFaceIsTravel = false;    // the matcher is asked straight ahead (the facing is only where it goes)
            float           m_TurnCost      = 0;        // the matcher's cost of the warp's turn (a lock-on: the body may not turn, the legs would)
            float           m_MaxTurn       = 0;        // the matcher's most warp turn, rad (0: any) - a lock-on: past it the legs twist under the chest
        };
        facing_plan         m_FacePlan;
        // Transition system (2026-12-21): every clip change goes through SwitchClip; why it changed last
        enum class switch_reason : std::uint8_t { NONE, REQUEST, INTERACT, TURN, RETURN, MATCH, GET_UP, AIR };
        switch_reason       m_LastSwitch = switch_reason::NONE;     // (not saved)
        std::uint32_t       m_nSwitches  = 0;                       // (not saved)
        float               m_ClipTurnDt = 0;       // (the clip's own root turn over this frame's time step, rad, mirrored as played - the trace's "ctd": a
                                                    //  sensor checks the body made the turn its feet step through; not saved)
        // Smart Primitive step 5: "use that interaction" - the package's interaction by name, placed at a pivot in the world (a level instance's
        // Transform: At, Yaw). Locomotion walks to an accepted entry, then its take and the interaction clip play as one committed sequence; never a snap
        std::string         m_Interact;             // empty: none (clearing it ends the request; a new name is a new request)
        xmath::fvec3        m_InteractAt {0, 0, 0}; // the pivot (world)
        float               m_InteractYaw = 0;      // the pivot's heading, degrees about up (0: +Z)
        std::uint8_t        m_InteractPhase = 0;    // (0 none, 1 approach, 2 take, 3 interaction, 4 done, 5 declined; not saved)
        std::uint8_t        m_InteractReason = 0;   // (declined: 1 no accepted entry, 2 outside entry tolerance, 3 approach blocked; not saved)
        std::int16_t        m_iInteractEntry = -1;  // (the entry chosen; not saved)
        int                 m_iInteractLoco = -1;   // (the clip locomotion played before the sequence: it comes back after)
        float               m_InteractClock = 0, m_InteractBudget = 0, m_InteractIn = 0;     // (seconds approaching, the most it may take, inside the tolerance)
        std::uint32_t       m_InteractHash = 0;     // (the request being served)
        std::array<animation_fired, 8> m_Fired{};   // the events that fired THIS frame (the Animation system refills it each update; a game system reads it after)
        std::uint8_t        m_nFired    = 0;        // ponytail: 8 a frame; more in one frame (a long step over a dense clip) are counted in m_nEvents, not listed

        XPROPERTY_DEF
        ( "Animation", animation
        , obj_member<"Package", &animation::m_Package, member_help<"The animation package whose clip plays (empty: the Skinned Mesh's geometry's own animations). Its skeleton must be the geometry's">>
        , obj_member<"Clip",    &animation::m_Clip,    member_help<"Which clip of the package plays (its index)">>
        , obj_member<"Time",    &animation::m_Time,    member_help<"Seconds into the clip: the pose drawn. The Animation system moves it on while the game runs">>
        , obj_member<"Speed",   &animation::m_Speed,   member_help<"How fast time moves in the clip: 1 as authored, 0 frozen, negative backwards">>
        , obj_member<"Loop",    &animation::m_bLoop,   member_help<"At the end the clip starts again; off: it stops at its last frame (Playing turns off)">>
        , obj_member<"RungSpacing", &animation::m_RungSpacing, member_help<"A ladder's rung spacing in metres: a climbing clip (one whose root motion rises) rises two rungs each time it plays through, whatever it was made for. 0: as the clip was made">>
        , obj_member<"LadderLoop", &animation::m_LadderLoop, member_help<"On a ladder (Rung Spacing set): the climbing loop's clip. Clip is the way onto the ladder, played once; then this loop climbs until the top. -1: Clip alone">>
        , obj_member<"LadderEnd", &animation::m_LadderEnd, member_help<"On a ladder: the clip that steps off at the top, played once when the next pass of the loop would climb past Ladder Top. -1: the loop goes on">>
        , obj_member<"LadderTop", &animation::m_LadderTop, member_help<"On a ladder: the height (world, metres) of the floor at the ladder's top, where the step off lands">>
        , obj_member<"States",  &animation::m_States,  member_help<"A Locomotion whose states pick what plays: its decision table runs every frame on the inputs the game (or a visual script) writes into the Locomotion component (Inputs, by name), the same decisions as in the Locomotion editor's preview. Empty: Clip / ClipName as before">>
        , obj_member<"StatesNow", &animation::m_StatesNow, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"While the game runs: the state its States are in, for how long, whether its exit is open, and the last switch and why">>
        , obj_member<"Playing", &animation::m_bPlaying, member_help<"Whether time moves while the game runs">>
        , obj_member<"Mirror",  &animation::m_bMirror, member_help<"Plays the clip mirrored left/right (a left-foot kick becomes a right-foot one) from the skeleton's mirror table: no second clip, no extra memory. A skeleton with no left/right pairs plays it as authored">>
        , obj_member<"ClipName",  &animation::m_ClipName, member_help<"Plays a clip by its name in the package (a game's request: Run, Kick...): Clip follows it; empty: Clip by index. Resolved while the game runs">>
        , obj_member<"OneShot",   &animation::m_bOneShot, member_help<"With ClipName: that clip plays once, then the clip before it comes back where it was (both eased in by BlendTime); Finished says when">>
        , obj_member<"Interact",  &animation::m_Interact, member_help<"Smart Primitive: an interaction of the package by name (Sit): locomotion (MotionMatching) walks to an accepted entry, then its take and the interaction play once; never a snap. Empty: none">>
        , obj_member<"InteractAt", &animation::m_InteractAt, member_help<"The interaction's pivot in the world (a placed prop's pivot)">>
        , obj_member<"InteractYaw", &animation::m_InteractYaw, member_help<"The pivot's heading, degrees about up (0: +Z)">>
        , obj_member<"InteractPhase", &animation::m_InteractPhase, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"0 none, 1 approach, 2 take, 3 interaction, 4 done, 5 declined">>
        , obj_member<"InteractReason", &animation::m_InteractReason, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"Declined: 1 no accepted entry, 2 outside entry tolerance, 3 approach blocked">>
        , obj_member<"Finished",  &animation::m_bFinished, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"A one-shot ended this frame">>
        , obj_member<"BlendTime", &animation::m_BlendTime, member_help<"Seconds a change of Clip (or Mirror) eases from the pose shown into the new one, without sampling the old clip (inertialization); 0: a cut">>
        , obj_member<"RootMotion", &animation::m_bRootMotion, member_help<"While the game runs the entity moves where the clip walks (a clip compiled with RootMotion keeps its root in place and stores the walk apart); off: it walks in place">>
        , obj_member<"Move",      &animation::m_Move, member_help<"With RootMotion: the velocity the game asks (the entity's frame, units per second). The walk clip is warped to it without the feet sliding: its steps get longer or shorter, it plays faster or slower, and its legs turn toward the travel (up to 90 deg) while the chest keeps facing. Zero: the clip's own walk">>
        , obj_member<"Stride",    &animation::m_WarpStride, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"This frame's step length against the clip's (1: as authored), from Move">>
        , obj_member<"MotionMatching", &animation::m_bMatching, member_help<"While the game runs the clip and its time are chosen by motion matching from every clip of the package: the frame whose feet, hips and next second best fit Move (the velocity asked), searched every 0.1 s, each jump eased in. Clip and Time follow it. Use with RootMotion">>
        , obj_member<"FaceMove",  &animation::m_bFaceMove, member_help<"With MotionMatching: the character turns to face where it moves (motion matching picks the turning clips; the clips' root turn turns it). Off: it keeps facing ahead and its legs turn toward the move (orientation warping, up to 90 deg)">>
        , obj_member<"MoveInWorld", &animation::m_bMoveInWorld, member_help<"Move is a world direction instead of the entity's frame: the character keeps going where it was asked while it turns (with Face)">>
        , obj_member<"Face",      &animation::m_Face, member_help<"A world direction to face while the game runs (zero: none): wins over FaceMove. Motion matching asks the turn clips for it; what they leave the character turns in place (up to 180 deg/s). Go one way and face another: Face + Move (+ MoveInWorld)">>
        , obj_member<"Collide",   &animation::m_bCollide, member_help<"With RootMotion: the character is a capsule (CapsuleRadius, CapsuleHeight) that slides along walls and does not walk into other colliding characters (Box3D's character mover). Steps lower than 0.35 units pass under it (FootIK puts the feet on them); dynamic bodies (a ball) do not stop it">>
        , obj_member<"CapsuleRadius", &animation::m_CapsuleRadius, member_help<"Collide: the capsule's radius (world units)">>
        , obj_member<"CapsuleHeight", &animation::m_CapsuleHeight, member_help<"Collide: the capsule's height from the feet (world units)">>
        , obj_member<"Jumps",     &animation::m_MatchJumps, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"How many times motion matching jumped to another clip or time">>
        , obj_member<"PushOnContact", &animation::m_bPushOnContact, member_help<"While the game runs, when a Contact event of the clip fires, the event's bone pushes the dynamic physics bodies it touches with its own speed (x1.1, an instep kick's transfer): a kick moves the ball, a shove a crate">>
        , obj_member<"ResetPushed", &animation::m_bResetPushed, member_help<"With PushOnContact and a looping clip: what it pushed goes back where it was each time the clip starts again (a kick drill, a demo)">>
        , obj_member<"FootLock",  &animation::m_bFootLock, member_help<"While the game runs a foot that is down and nearly still stays exactly where it landed until it lifts (what is left of a clip's skate, a warp or a matching jump does not slide it)">>
        , obj_member<"FootSteps", &animation::m_bFootSteps, member_help<"With FootLock: a planted foot the body pulls 12 cm away or turns 35 deg from steps - it lifts and re-plants under the body, one foot at a time (turning or shuffling on the spot without a clip for it)">>
        , obj_member<"LookAt",    &animation::m_LookAt, member_help<"A world point the head turns toward while LookAtWeight is above 0: the spine, neck and head share the turn, held within 70 deg either side of the body (35 up, 45 down), eased in and out">>
        , obj_member<"FollowParent", &animation::m_bFollowParent, member_help<"The character is the look of its parent entity, which something else moves (a physics body, a script): its Move is the parent's own velocity, the clip is fitted to it (motion matching, stride and orientation warping, foot lock) and it turns toward where it goes. Root motion is not applied">>
        , obj_member<"MarkIssue", &animation::m_bMarkIssue, member_flags<flags::DONT_SAVE>, member_help<"While the game runs: writes the last 20 s of motion matching's decisions (what it saw, what it picked and why, the mover's look-ahead, where the character was) to Cache/Temp/AnimIssues as one JSON line per search, then turns itself off. Tick it when the motion looks wrong; the explain tools read the file">>
        , obj_member<"IssueFile", &animation::m_IssueFile, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"The file MarkIssue last wrote">>
        , obj_member<"RootToVelocity", &animation::m_bRootToVelocity, member_help<"With RootMotion: the clip's travel (warped, matched) is not applied to this entity but given as RootVelocity for the game to move something with (a physics body: the body goes where the feet go). Its turn still turns this entity">>
        , obj_member<"RootVelocity", &animation::m_RootVelocity, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"RootToVelocity: this update's root motion as a world velocity (units per second)">>
        , obj_member<"Player",    &animation::m_bPlayer, member_help<"While the game runs the player drives this character: the left stick / WASD (camera-relative, from the Play view) is the Move in the world, Shift or a full stick runs; it faces where it goes. Use with RootMotion + MotionMatching (+ FootLock, Collide)">>
        , obj_member<"PlayerSpeed", &animation::m_PlayerSpeed, member_help<"Player: the walking speed at full stick (units per second)">>
        , obj_member<"PlayerRunSpeed", &animation::m_PlayerRunSpeed, member_help<"Player: the speed with Run held (Shift, or the pad's stick pushed fully)">>
        , obj_member<"RootLag", &animation::m_RootLag, member_help<"FollowParent: the drawn body follows its clip's own motion and lags the capsule it follows, the gap closing with this half-life in seconds (R228: the capsule stays game-fast, the body absorbs the gap - a turn or a stop eases in the body while the capsule snaps). 0: the body sits on the capsule">>
        , obj_member<"RootLagCap", &animation::m_RootLagCap, member_help<"FollowParent with RootLag: the farthest the body may be from its capsule, metres">>
        , obj_member<"ClipLead", &animation::m_ClipLead, member_help<"FollowParent with a Locomotion: the clip leads the travel. A start, stop or turn clip sets the character's speed as it was performed - it leans, then it moves - and the capsule follows it; a loop is led by the ask as before, at LeadAccel. The number is the budget: how far, in metres, the travel may fall behind what the player asked before the ask takes over. 0: off">>
        , obj_member<"IdleVary", &animation::m_IdleVary, member_help<"Standing with nothing asked, it plays one of the package's idle variations about every so many seconds (0: never). They are the clips that stand still at both ends, do not loop and have no marker; without any, nothing happens. Whatever is asked ends it at once">>
        , obj_member<"AirClips", &animation::m_bAirClips, member_help<"In the air the package's take-off, fall and landing clips play, with the physics deciding the flight: it jumps as high as they do, and lands on the clip that goes on the way it is asked to. Found by themselves, from the height of each clip's root (RootMotion XYZ)">>
        , obj_member<"ActionControl", &animation::m_bActionControl, member_help<"A Locomotion's Action (a roll, a jump, a strike) commits: it keeps its travel, and an action asked meanwhile waits. Then it opens: the next action may start, and the stick takes over when it asks for something else and the pose is near a walking one. Markers named Cancel and Exit in the clip say when (none: 60 % and 45 % of it). An action asked as +Name starts at once (a hit, the next piece of a chain). Off: an action plays to its end and a new one cuts in on any frame">>
        , obj_member<"Combat", &animation::m_bCombat, member_help<"It can strike and be struck. The Locomotion's Action Strike takes the package's strike clip (marker Strike) that reaches the nearest other character with Combat on, and bends its way so that the fist or the foot lands on it; at that moment the other one plays the reaction (marker React) that goes the way it was pushed. Which limb hits, when and how hard, and which way a reaction goes, are measured from the clips">>
        , obj_member<"KnockDown", &animation::m_bKnockDown, member_help<"Combat: the next blow it takes puts it on the ground (the game says when: its health is the game's). It stays down until another action is asked">>
        , obj_member<"Pairs", &animation::m_bPairs, member_help<"It takes part in scenes for two. The Locomotion's Action Pair:PullUp plays the package's clips PullUp_A and PullUp_B on this character and the nearest free one with Pairs on, each in the part that suits where it stands. Where the two stand to each other is measured from the clips' hands; both are led onto their places by the first touch, and hands that hold stay together">>
        , obj_member<"ActionBuffer", &animation::m_ActionBuffer, member_help<"ActionControl: how long, in seconds, an action asked too early is remembered">>
        , obj_member<"CatchSpeed", &animation::m_CatchSpeed, member_help<"m/s: with a Ragdoll that yields (Ragdoll/Yield), a Shove faster than this makes it fall instead of step. To a side it is 0.8 of it, backward 0.7">>
        , obj_member<"Shove", &animation::m_Shove, member_flags<flags::DONT_SAVE>, member_help<"FollowParent with ClipLead: a push on the body now, m/s, world (a blow's impulse over the body's mass). A light one sways it over its feet; a stronger one makes it step to catch its balance. Taken once and set back to 0">>
        , obj_member<"Carries", &animation::m_Carries, member_help<"The most it carries, as a part of its own weight (1: its own weight again). There it goes at half its top speed; less, it slows softly. It starts, stops and turns slower by its own weight over all it carries. 0: by its kind (two legs 1.2, four legs 0.6)">>
        , obj_member<"LeadAccel", &animation::m_LeadAccel, member_help<"ClipLead: the most the travel speeds up or brakes, m/s^2 (a person: 3 to 5)">>
        , obj_member<"RootLagCatchUp", &animation::m_RootLagCatchUp, member_help<"FollowParent with RootLag: the gap closes at most this many times as fast as the capsule moves (no feet dragged to a capsule that stopped); 0: no limit">>
        , obj_member<"LookAhead", &animation::m_bLookAhead, member_help<"Look first, then move: when it is asked to go another way (a turn, a start toward a side) the head turns there first, the chest with it, then the hips and the feet - the body's turn eases in behind the head (the look-at chain, 70 deg either side). Off: the body turns as one piece. LookAtWeight above 0 wins">>
        , obj_member<"LookAtWeight", &animation::m_LookAtWeight, member_help<"How much the head turns toward LookAt: 0 off (eases back to the clip's own head), 1 full">>
        , obj_member<"FootIK",    &animation::m_bFootIK, member_help<"While the game runs the feet stand on the physics ground under them (stairs, slopes, kerbs): a ray down at each foot, each foot up or down by its ground, the hips follow the lowest, planted feet tilt to the slope. Off: the clip's flat floor">>
        , obj_scope<"Springs"
            , obj_member<"From", &animation::m_SpringFrom, member_help<"The first bone of a chain that lags behind the body's motion and swings back (it and its first-child descendants: a ponytail, a tail). Empty: an animal's own tail, found from its skeleton; nothing on a person. Weight 0: off">>
            , obj_member<"Hz", &animation::m_SpringHz, member_help<"How stiff: the spring's frequency">>
            , obj_member<"Damping", &animation::m_SpringDamping, member_help<"1: no overshoot; lower: it swings">>
            , obj_member<"Weight", &animation::m_SpringWeight>
            , obj_member<"MaxAngle", &animation::m_SpringMaxAngle, member_help<"Degrees: the most each bone swings away from the animation">>
            , obj_member<"Droop", &animation::m_SpringDroop, member_help<"Extra downward pull (units/s^2): a heavy tail hangs">>
            >
        , obj_scope<"Aim"
            , obj_member<"Angles", &animation::m_bLookAngles, member_help<"The look-at aims by Yaw and Pitch (from the body's facing, as a stick or a mouse gives them) instead of the LookAt point; LookAtWeight still sets how much">>
            , obj_member<"Yaw", &animation::m_LookYaw, member_help<"Degrees about up from the body's facing (toward its +X side positive)">>
            , obj_member<"Pitch", &animation::m_LookPitch, member_help<"Degrees, up positive">>
            , obj_member<"Poses", &animation::m_AimPoses, member_help<"0 to 1: aim with the package's aim poses, the clips with an Aim marker (left, centre and right by up, centre and down), over whatever the legs do. What each one aims at is measured, not typed in. The target and its weight are LookAt's">>
            , obj_member<"Bone", &animation::m_AimBone, member_help<"The bone that points at the target (a hand holding a gun, a torch): the spine turns it there. Empty: the head (the head, neck and spine turn)">>
            , obj_member<"Axis", &animation::m_AimAxis, member_help<"The direction that points, in the Bone's own frame (a gun's barrel)">>
            >
        , obj_member<"Stack", &animation::m_Stack, member_help<"The order the pose fix-ups run in, by name: Overlay, Warp, Ground, FootLock, Lean, Aim, Stabilize, BoneOps, Springs (a stage left out does not run). Empty: that built-in order. An order known to break something is said in the log ([AnimStack]) but runs">>
        , obj_member<"SkeletonSeen", +[](animation& O, bool bRead, std::uint64_t& V) { if (bRead) V = O.m_SkeletonSeen; }, member_flags<flags::DONT_SHOW, flags::DONT_SAVE>
            , member_help<"(the editor: the skeleton the bone fields' pickers list)">>
        , obj_scope<"Copy"
            , obj_member<"From", &animation::m_CopyFrom, member_help<"The bone followed (a gun held in one hand)">>
            , obj_member<"To", &animation::m_CopyTo, member_help<"The bone that follows it (the other hand): a hand reaches with its arm, any other bone is moved alone. Empty: off">>
            , obj_member<"Rotation", &animation::m_bCopyRotation>
            , obj_member<"Position", &animation::m_bCopyPosition>
            , obj_member<"KeepOffset", &animation::m_bCopyKeepOffset, member_help<"On: To keeps the place it had on From when the copy started (a hand stays where it holds the gun). Off: To goes onto From">>
            , obj_member<"Weight", &animation::m_CopyWeight>
            >
        , obj_scope<"Offset"
            , obj_member<"Bone", &animation::m_OffsetBone, member_help<"A bone turned and moved on top of the animation (procedural recoil, breathing, a flinch): set Rotation/Position from the game each frame. Empty: off">>
            , obj_member<"Rotation", &animation::m_OffsetRotation, member_help<"Degrees about X, then Y, then Z (the bone's own axes, or the model's with Model on)">>
            , obj_member<"Position", &animation::m_OffsetPosition>
            , obj_member<"Weight", &animation::m_OffsetWeight>
            , obj_member<"Spread", &animation::m_OffsetSpread, member_help<"How many bones share the turn: the bone and its parents up the chain, each a part (a recoil through the arm and spine). 1: the bone alone">>
            , obj_member<"Model", &animation::m_bOffsetModel, member_help<"On: in the character's frame (turned about the bone's own position). Off: in the bone's own frame">>
            >
        , obj_scope<"Trail"
            , obj_member<"From", &animation::m_TrailFrom, member_help<"The chain's first bone (a snake's neck, a tail's root): the rest follows the path it has travelled. Empty: off">>
            , obj_member<"To", &animation::m_TrailTo, member_help<"The chain's last bone (the tail's tip); From must be one of its parents">>
            >
        , obj_scope<"Stabilize"
            , obj_member<"Weight", &animation::m_StabilizeWeight, member_help<"The head keeps its gaze steady while the body bobs and sways (walking, running): its turn in the world follows an eased copy of itself. 1: fully, 0: off">>
            , obj_member<"Smooth", &animation::m_StabilizeSmooth, member_help<"Seconds: how much the head's motion is eased (turns come through this much later)">>
            >
        , obj_scope<"Balance"
            , obj_member<"Arms", &animation::m_BalanceArms, member_help<"0..1: how hard balancing is here - the arms open outward under any clip (1: horizontal, a rope walker). A push recovery opens them by itself by how far off balance she is; the larger of the two wins. An arm the clip already holds out is left alone">>
            >
        , obj_scope<"Lean"
            , obj_member<"Amount", &animation::m_LeanAmount, member_help<"The spine leans into the body's acceleration as a balancing body does: forward speeding up, back braking, into turns. 1: the physical angle atan(a/g); 0: off">>
            , obj_member<"MaxAngle", &animation::m_LeanMaxAngle, member_help<"Degrees: the most it leans">>
            , obj_member<"Smooth", &animation::m_LeanSmooth, member_help<"Seconds: how quickly the lean follows a change of acceleration">>
            >
        , obj_scope<"Warp"
            , obj_member<"Active", &animation::m_bWarp, member_help<"Root motion: between From and To (clip seconds) the clip's root motion is bent so the character stands on Target when the clip reaches To (a vault lands on the box, a dive meets the ball). The target may move meanwhile">>
            , obj_member<"Target", &animation::m_WarpTarget>
            , obj_member<"Turn", &animation::m_bWarpTurn, member_help<"Also land facing Yaw">>
            , obj_member<"Yaw", &animation::m_WarpYaw, member_help<"Degrees about up (0: +Z)">>
            , obj_member<"Height", &animation::m_bWarpHeight, member_help<"Also reach the target's height (a climb). Off: the clip's own height">>
            , obj_member<"From", &animation::m_WarpFrom>
            , obj_member<"To", &animation::m_WarpTo>
            >
        , obj_scope<"Distance"
            , obj_member<"Active", &animation::m_bDist, member_help<"Distance matching: the clip plays by where the body is, not by the clock - the game moves the body (Root Motion off) and the clip's feet stay planted. For starts and stops">>
            , obj_member<"Stop", &animation::m_bDistStop, member_help<"On: a stop at Target - the clip's time is where its root still has as far to go as the body has to Target (never backward). Off: a start from Target - where its root has gone as far as the body has">>
            , obj_member<"Target", &animation::m_DistTarget, member_help<"The stop point (Stop on) or the start point (off), world">>
            >
        , obj_scope<"Overlay"
            , obj_member<"Clip", &animation::m_OverlayClip, member_help<"A clip of the package played over the pose on a part of the body (a reload over a run, a wave while walking). -1: none (a playing overlay eases out)">>
            , obj_member<"FromBone", &animation::m_OverlayFrom, member_help<"The bone the overlay starts at: it and everything under it (a spine bone: the upper body). Empty: the whole body">>
            , obj_member<"Additive", &animation::m_bOverlayAdditive, member_help<"On: the clip's motion is added to the pose below (measured from its first frame). Off: it replaces the pose below">>
            , obj_member<"Loop", &animation::m_bOverlayLoop, member_help<"Off: a one-shot that eases out by itself before its end">>
            , obj_member<"BlendIn", &animation::m_OverlayBlendIn>
            , obj_member<"BlendOut", &animation::m_OverlayBlendOut>
            , obj_member<"Speed", &animation::m_OverlaySpeed>
            , obj_member<"Body", &animation::m_OverlayBody, member_help<"A game layer (Locomotion.Layer): how much of the clip's whole-body response the legs carry - the pelvis over the feet, the hips' turn (0: the arms and chest only; 1: all of it, clamped to what the legs can take)">>
            , obj_member<"Commit", &animation::m_OverlayCommit, member_help<"A game layer: how much of the clip's own speed the travel takes - 0 keeps the player's speed, 1 the action's momentum (a strike from a run slows the body, a shove carries it)">>
            , obj_member<"Play", &animation::m_OverlayPlay, member_help<"Change it (any new number) to start the overlay from its beginning">>
            >
        , obj_member<"EventsFired", &animation::m_nEvents, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"How many of the clip's events (markers, footsteps, contacts) fired while the game ran">>
        )
    };
    static_assert(sizeof(animation) <= xecs::settings::virtual_page_size_v, "the Animation component is over one page (Debug's strings and vectors are 8 bytes larger each): put some of its runtime state in a boxed<>");
}

#endif

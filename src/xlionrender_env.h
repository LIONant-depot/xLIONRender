#pragma once
// The environment's switches (XLION_...): one place reads them. std::getenv is the standard's and safe here (read-only, at startup or once into a static);
// MSVC deprecates it (C4996, getenv_s instead), so its warning is answered once, here, instead of at every switch
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
struct _SECURITY_ATTRIBUTES;
namespace xlionrender::details_env      // (kernel32's calls for the note's shared block, declared here so the switches need not include windows.h)
{
    extern "C" __declspec(dllimport) void*         __stdcall CreateFileMappingA( void* hFile, _SECURITY_ATTRIBUTES* pAttributes, unsigned long Protect, unsigned long SizeHigh, unsigned long SizeLow, const char* pName );
    extern "C" __declspec(dllimport) void*         __stdcall MapViewOfFile( void* hMapping, unsigned long Access, unsigned long OffsetHigh, unsigned long OffsetLow, unsigned __int64 Bytes );
    extern "C" __declspec(dllimport) unsigned long __stdcall GetCurrentProcessId();
}
#endif

namespace xlionrender
{
    // A note for the person using the editor (a second Fog in a level: instance::setAir): kept here, shown by the editor as a toast once
    // (LevelEditor_AppFrame.h polls it through xlionrender::LatestNotice); a game has no editor and only the log line
    // The note is kept in a small block of memory named after the process, which every copy maps - the engine's way for one value of the
    // process (xLIONCore's test clock, xlioncore_editor.cpp): the renderer's code is in more than one module (xLION.exe compiles it for the
    // previews, LIONRender.dll for the levels), and a static here was written at one address and read at another (2026-12-31)
    struct notice_block { volatile std::uint32_t m_Seq; char m_Text[508]; };
    inline notice_block* NoticeBlock() noexcept
    {
#ifdef _WIN32
        static notice_block* s_p = []() -> notice_block*
        {
            char Name[64]; std::snprintf(Name, sizeof(Name), "Local\\xlion_render_notice_%lu", details_env::GetCurrentProcessId());
            if( void* h = details_env::CreateFileMappingA(reinterpret_cast<void*>(~std::uintptr_t(0)), nullptr, 0x04 /*PAGE_READWRITE*/, 0, sizeof(notice_block), Name) )      // (zeroed; kept open for the process's life)
                if( void* v = details_env::MapViewOfFile(h, 0x000F001F /*FILE_MAP_ALL_ACCESS*/, 0, 0, sizeof(notice_block)) ) return static_cast<notice_block*>(v);
            return nullptr;
        }();
        if( s_p ) return s_p;
#endif
        static notice_block s_Local = {};      // (no shared block: this module's own)
        return &s_Local;
    }
    inline std::uint32_t ReadNotice( char* pText, std::size_t Size ) noexcept
    {
        auto& B = *NoticeBlock();
        if( pText && Size ) std::snprintf(pText, Size, "%.*s", int(sizeof(B.m_Text)), B.m_Text);
        return B.m_Seq;
    }
    inline void UserNotice( const char* pText ) noexcept
    {
        auto& B = *NoticeBlock();
        std::snprintf(B.m_Text, sizeof(B.m_Text), "%s", pText);
        B.m_Seq = B.m_Seq + 1;      // (after the text: the editor polls the count; one writer, the render thread)
    }

    // The feel switch's bits this frame (xlioncore::game::m_FeelOff, copied by the animation system at the start of its update; the poser reads it)
    inline std::uint32_t& FeelOff() noexcept { static std::uint32_t s = 0; return s; }

    inline const char* Env( const char* pName ) noexcept
    {
#if defined(_MSC_VER)
    #pragma warning(push)
    #pragma warning(disable: 4996)
#endif
        const char* p = std::getenv(pName);
        // The soft light's repairs of December 2026, all twelve, are on (XLION_GI_REPAIRS=0: as it was until 2026-12-29, for comparison). They belong together: without XLION_VOX_GLOW_PIECES a room lit by
        // glowing lamps gets darker, XLION_AO_SPREAD needs XLION_AO_EVEN. One set by itself wins, =0 is off for each of them
        static const bool s_bRepairs = [] { const char* r = std::getenv("XLION_GI_REPAIRS"); return !(r && *r == '0'); }();
        for( const char* pOne : { "XLION_VOX_GLOW_ONCE", "XLION_VOX_CUT_BACK", "XLION_VOX_MARK_SHARE", "XLION_VOX_LANES", "XLION_VOX_KEEP_TIME", "XLION_MOVER_PULL", "XLION_VOX_GLOW_PIECES", "XLION_MOVER_NO_CONTACT", "XLION_VOX_START_UP", "XLION_AO_EVEN", "XLION_AO_SPREAD", "XLION_GI_GLASS" } )
            if( std::strcmp(pName, pOne) == 0 ) return p ? (std::strcmp(p, "0") == 0 ? nullptr : p) : !s_bRepairs ? nullptr : std::strcmp(pOne, "XLION_VOX_LANES") == 0 ? "16" : "1";
        return p;
#if defined(_MSC_VER)
    #pragma warning(pop)
#endif
    }

    // The feet of a character under a capsule are fitted to the ground it stands on (XLION_ANIM_GROUND=0: as it was until 2026-12-25, not at all, for comparison)
    inline bool GroundsChildren() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_GROUND"); return !(e && *e == '0'); }(); return s_On; }
    // An animal turns as fast as its length and its feet allow, and goes where it faces (XLION_ANIM_TURNRATE=0: as it was until 2026-12-25, 270 degrees a second and its travel at once, for comparison)
    inline bool TurnsByLength() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_TURNRATE"); return !(e && *e == '0'); }(); return s_On; }
    // An animal's tail swings by itself (XLION_ANIM_TAIL=0: only what Springs/From names, for comparison)
    inline bool TailSwings() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_TAIL"); return !(e && *e == '0'); }(); return s_On; }
    // The forearm takes the twist of the hand (XLION_ANIM_WRIST=0: the wrist alone has it, as it was until 2026-12-25, for comparison)
    inline float WristAmount() noexcept { static const float s_Amount = [] { const char* e = Env("XLION_ANIM_WRIST"); return e ? std::clamp(float(std::atof(e)), 0.0f, 1.0f) : 1.0f; }(); return s_Amount; }
    // A hand reaches for the thing its character uses (XLION_ANIM_REACH=0: all the rest runs, the hand is not drawn there, for comparison)
    inline bool ReachShows() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_REACH"); return !(e && *e == '0'); }(); return s_On; }
    // A level back moves with the steps, as a dog's does (XLION_ANIM_LIVEBACK=0: the clip's own back, as it was until 2026-12-25, for comparison; 1.5: half as much again, to try)
    inline float LiveBackAmount() noexcept { static const float s_Amount = [] { const char* e = Env("XLION_ANIM_LIVEBACK"); return e ? std::clamp(float(std::atof(e)), 0.0f, 3.0f) : 1.0f; }(); return s_Amount; }
    // How far an animal's hips sway to the side and roll as it walks, in a real dog's (knob, XLION_ANIM_SWAY=1..4; what the build has without it is a pawed animal's 3, a hoofed one's 1)
    inline float Sway() noexcept { static const float s_Sway = [] { const char* e = Env("XLION_ANIM_SWAY"); return e ? std::clamp(float(std::atof(e)), 0.0f, 5.0f) : 0.0f; }(); return s_Sway; }
    // That sway runs down the tail as a wave (diag, XLION_ANIM_TAILWAVE=0: the tail turns with the hips like a stick, for comparison)
    inline bool TailWaves() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_TAILWAVE"); return !(e && *e == '0'); }(); return s_On; }
    // An animal's tail is towed by its hips in a turn, bone after bone (diag, XLION_ANIM_TAILTOW=0: it turns with them like a stick, for comparison)
    inline bool TailTows() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_TAILTOW"); return !(e && *e == '0'); }(); return s_On; }
    // In a turn each foot of a body on all fours steps the way its own place under the body goes (diag, XLION_ANIM_TURNSTEP=0: all the one way the body goes, as before 2026-12-26)
    inline bool TurnSteps() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_TURNSTEP"); return !(e && *e == '0'); }(); return s_On; }
    // Asked to go another way an animal brakes and turns about where it is, round its middle (diag, XLION_ANIM_COMEABOUT=0: round its hips at its walk's pace, in an arc, as before 2026-12-26)
    inline bool ComesAbout() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_COMEABOUT"); return !(e && *e == '0'); }(); return s_On; }
    // An animal is solid as long as it looks (diag, XLION_ANIM_LONGBODY=0: only its upright capsule at the hips, as before 2026-12-26)
    inline bool SoftLack() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_SOFTLACK"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = the hips come down for a short leg at once, as before 2026-12-27)
    inline bool RiderRises() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RISE"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = who rides sits through the trot instead of rising to it)
    // Who sits behind another holds their waist (diag, XLION_ANIM_RIDEHOLD=0: the hands are where reins would be, inside the one ahead)
    inline bool RideHold() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDEHOLD"); return !(e && *e == '0'); }(); return s_On; }
    // Two on one mount: the foremost steers, and nobody while one gets on or off (diag, XLION_ANIM_RIDETWO=0: whoever holds a stick)
    inline bool RideTwo() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDETWO"); return !(e && *e == '0'); }(); return s_On; }
    inline bool RoundPush() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_ROUNDPUSH"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = what a limb is kept out of is looked for with a ray, as before 2026-12-27)
    inline bool PushPaced() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_PUSHPACE"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = a limb is pushed out of a thing at up to 3 m/s, also when it stands, as before 2026-12-27)
    inline bool MountGives() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDELOAD"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = a mount does not feel who climbs on it)
    inline bool FallsFromPose() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_FALLFROM"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0: the picture a fall begins from is put back on the capsule)
    inline bool RiderThrown() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_THROWN"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0: a rider falls off caught on its mount, and stays on one that falls)
    inline bool RiderClimbs() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDECLIMB"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = up and down at once, as before there was a way)
    inline bool RiderStands() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDESTAND"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = who rides sits through the gallop instead of standing in the stirrups)
    inline bool RiderCalm() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDECALM"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = the trunk of who rides rocks with the mount's back)
    inline bool RiderLeans() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDELEAN"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = who rides does not lean into the corner)
    // The drawn body slows down before a wall its capsule runs into (diag, XLION_ANIM_WALLBRAKE=0: it stops in one picture, as before 2026-12-28)
    inline bool WallBrake() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_WALLBRAKE"); return !(e && *e == '0'); }(); return s_On; }
    // Who sits on a mount does not step out of the way of who else sits there, nor the mount of who it carries (diag, XLION_ANIM_RIDEBUMP=0: at a full turn from a gallop the second rider met the first at 0.8 m/s, gave way, and fell off)
    inline bool RideBump() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDEBUMP"); return !(e && *e == '0'); }(); return s_On; }
    // A body that gives to a blow is driven every step to its last pose: small in the picture, it is posed every picture as long as it gives, and drawn as far back as before (diag, XLION_ANIM_GIVEFRESH=0: posed as seldom as anybody that size,
    // its back swung to and fro by 4 degrees from step to step, and that was seen where it came near enough to be posed every picture)
    inline bool GiveFresh() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_GIVEFRESH"); return !(e && *e == '0'); }(); return s_On; }
    // Drawn between two poses (small in the picture), a body that falls or gets up keeps its place as its frame goes over to the body that fell, and turns to how it lies (diag, XLION_ANIM_FARFALL=0: it jumped by both, as before 2026-12-28)
    inline bool StartSoft() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_STARTSOFT"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = the drawn body has its clip's speed at once as it sets off)
    inline bool StopSoft() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_STOPSOFT"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = the drawn body has its clip's speed at once as it slows down to a speed it goes on with; a stop is left to the clip, whose feet stand)
    inline bool FollowOn() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_FOLLOWON"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = a fighter who goes after a target that steps away stops with the hit, in one picture)
    inline bool RideLook() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDELOOK"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = a rider who does not steer looks where their own stick points, not ahead)
    inline bool RideRound() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDEROUND"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = who goes to a mount's far side does not see the mount itself in the way)
    inline bool RideStick() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDESTICK"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = a push on the stick does not end the walk to a mount)
    inline bool RideHalt() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDEHALT"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = a mount that goes its own way does not stop for who gets on, nor obey who rides)
    inline bool RideKey() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDEKEY"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = the player's one Action button does not get on a mount, nor off)
    inline bool CarriesRise() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_CREST"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = where a hill begins or ends the hips change their speed at once, with the body)
    inline bool DrawnGround() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_DRAWNGROUND"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = the ground under the feet is taken from where the game has the body, some way beside where it is drawn)
    inline bool MountNear() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_MOUNTNEAR"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = far from the camera who carries somebody is posed seldom, as anybody is, while its rider is posed every picture)
    inline bool RideHill() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_RIDEHILL"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = a rider's trunk tips with the mount's back on a slope)
    inline bool HeadPace() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_HEADPACE"); return !(e && *e == '0'); }(); return s_On; }      // (diag: 0 = a head that looks where it will go turns as fast as its easing has it, 1800 deg/s from one shoulder to the other)
    inline bool FarFall() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_FARFALL"); return !(e && *e == '0'); }(); return s_On; }
    inline bool LongBodies() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_LONGBODY"); return !(e && *e == '0'); }(); return s_On; }
    // ... at a leg's own pace, not at once (diag, XLION_ANIM_PARTPACE=0: at once, as before)
    inline bool PartPaced() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_PARTPACE"); return !(e && *e == '0'); }(); return s_On; }
    // The two legs of an animal's pair give way to each other (diag, XLION_ANIM_PARTLEGS=0: they go through each other where the steps cross)
    inline bool LegsPart() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_PARTLEGS"); return !(e && *e == '0'); }(); return s_On; }
    // An animal steered at a wall aslant turns alongside it (diag, XLION_ANIM_WALLALONG=0: it goes along it sideways, its nose on the wall, as before 2026-12-29)
    inline bool WallAlong() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_WALLALONG"); return !(e && *e == '0'); }(); return s_On; }
    // Whoever a wall stops, stands (diag, XLION_ANIM_WALLSTAND=0: held against it, it goes on stepping on the spot, as before 2026-12-29)
    inline bool WallStands() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_WALLSTAND"); return !(e && *e == '0'); }(); return s_On; }
    // What a wall takes from a body's speed is not asked again (diag, XLION_ANIM_WALLHOLD=0: along a wall the speed into it goes up to 0.8 m/s and back to nothing, five times a second, as before 2026-12-26)
    inline bool WallHolds() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_WALLHOLD"); return !(e && *e == '0'); }(); return s_On; }
    // How softly a long body ends its turn, seconds, for one as long as a horse (knob, XLION_ANIM_TURNEASE): at a person's 0.05 its front swung at full rate until it was there and stopped in a tenth of a second, a push of 0.9 g
    inline float TurnEaseOf(float Long) noexcept { static const float s_T = [] { const char* e = Env("XLION_ANIM_TURNEASE"); return e ? std::max(0.01f, float(std::atof(e))) : 0.2f; }(); return s_T * std::sqrt(std::clamp(Long / 1.1f, 0.1f, 2.0f)); }
    // How fast its feet go as it turns about at a walk: this share of the way from its walk to its trot (knob, XLION_ANIM_TURNPACE; asked to trot it is the trot)
    inline float TurnFeet(float Walk, float Trot) noexcept { static const float s_P = [] { const char* e = Env("XLION_ANIM_TURNPACE"); return e ? std::clamp(float(std::atof(e)), 0.0f, 1.0f) : 1.0f; }(); return Walk + (std::max(Walk, Trot) - Walk) * s_P; }
    // An animal that goes faster than its clip takes longer steps only as far as its legs reach in that clip, and quicker ones for the rest (diag, XLION_ANIM_LONGSTEP=0: longer up to a third, as before 2026-12-29)
    inline bool StepsAsLong() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_LONGSTEP"); return !(e && *e == '0'); }(); return s_On; }
    // The last steps of an animal that stops keep the way they went (diag, XLION_ANIM_LASTSTEPS=0: straight ahead at once, as before 2026-12-29)
    inline bool LastSteps() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_LASTSTEPS"); return !(e && *e == '0'); }(); return s_On; }
    // Who swings a door stands so far off it that its head and knees have room too (diag, XLION_ANIM_DOORROOM=0: room for an upright pillar of 32 cm, as before 2026-12-30)
    inline bool DoorRoom() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_DOORROOM"); return !(e && *e == '0'); }(); return s_On; }
    // A door in a frame is used as people do (2026-12-30): pushed as far as the arm goes from where the feet are and let swing on; shut from this side with the feet ahead of the leaf; no going round while a hand holds a door (diag, XLION_ANIM_DOORDANCE=0: as before)
    inline bool DoorDance() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_DOORDANCE"); return !(e && *e == '0'); }(); return s_On; }
    // The toes bend where the tip of the shoe would be under the ground (diag, XLION_ANIM_TOES=0: through it, as before 2026-12-30)
    inline bool ToesBend() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_TOES"); return !(e && *e == '0'); }(); return s_On; }
    // A long body is moved out of a wall softly (diag, XLION_ANIM_SOFTOUT=0: at 2 m/s from one picture to the next, as before 2026-12-29)
    inline bool SoftOut() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_SOFTOUT"); return !(e && *e == '0'); }(); return s_On; }
    // An animal that slows down takes shorter steps, down to none (diag, XLION_ANIM_SHORTSTEP=0: never shorter than three quarters, as a person. It has no clip that stops: its last step went 30 cm past where it stands, and it stepped back)
    inline bool ShortSteps() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_SHORTSTEP"); return !(e && *e == '0'); }(); return s_On; }
    // The front of an animal starts and stops turning at its own speed (diag, XLION_ANIM_SOFTFRONT=0: at its fastest in the first frame, as before 2026-12-26)
    inline bool SoftFront() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_SOFTFRONT"); return !(e && *e == '0'); }(); return s_On; }
    // How far a level back bends in a turn, degrees, stopping softly there (diag, XLION_ANIM_BACKMOST=0: 30, a hard stop, as before 2026-12-26)
    inline float BackMost() noexcept { static const float s_Most = [] { const char* e = Env("XLION_ANIM_BACKMOST"); return e ? float(std::atof(e)) : 45.0f; }(); return s_Most * 0.017453293f; }
    // A level back's hips follow its front into a turn (XLION_ANIM_BACKFOLLOW=0: the spine turned back, as an upright one's, for comparison)
    inline bool BackFollows() noexcept { static const bool s_On = [] { const char* e = Env("XLION_ANIM_BACKFOLLOW"); return !(e && *e == '0'); }(); return s_On; }

    // The ambient occlusion spreads the soft light inside a cell instead of taking it twice (XLION_AO_SPREAD=1: xlionrender_gi_gather_frag.glsl GatherAOMean)
    inline bool AOSpreads() noexcept { static const bool s_On = [] { const char* e = Env("XLION_AO_SPREAD"); return e && *e == '1'; }(); return s_On; }

    // (the switches' values read: std::sscanf, which MSVC deprecates the same way - its _s form is MSVC's own; numbers only here, no %s)
    template< typename... T_ARGS >
    int Scan( const char* pText, const char* pFormat, T_ARGS... Args ) noexcept
    {
#if defined(_MSC_VER)
    #pragma warning(push)
    #pragma warning(disable: 4996)
#endif
        return std::sscanf(pText, pFormat, Args...);
#if defined(_MSC_VER)
    #pragma warning(pop)
#endif
    }

    // (a measurement's file: std::fopen, the same)
    inline std::FILE* Open( const char* pPath, const char* pMode ) noexcept
    {
#if defined(_MSC_VER)
    #pragma warning(push)
    #pragma warning(disable: 4996)
#endif
        return std::fopen(pPath, pMode);
#if defined(_MSC_VER)
    #pragma warning(pop)
#endif
    }
}

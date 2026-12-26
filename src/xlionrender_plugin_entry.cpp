// Self-registration entry points - same ABI Game.dll and xLIONCore already use
// (dependencies/xECSV2/src/xecs_plugin_api.h), plus XScript_GetComponentDisplayInfo for inspector
// category/priority (Primitive -> Rendering).
#include "xlionrender_system.h"
#include "dependencies/xECSV2/src/xecs_plugin_api.h"
#include "plugins/xscript_module.plugin/source/Runtime/xscript_registration.h"

extern "C" __declspec(dllexport)
void XecsPlugin_RegisterComponents(xecs::game_mgr::instance& GameMgr, xecs::plugin::token Token) noexcept
{
    for (auto* p = xscript::self_registration<xscript::component_entry>::s_pHead; p; p = p->m_pNext)
        p->m_Value.m_pRegisterFn(GameMgr, Token);
}

// Every component of another library that this one asks about BY NAME (hasComponents, a query, a lambda's parameter). One that is missing has no bit here (0xFFFF): hasComponents then reads 8 KB behind the
// archetype's bits, which answers anything or ends the editor (physics_body_properties, 2026-12-26: about one start in sixty). xLION_Docs tools/foreign_bits_check.py reads the sources against this list
static void SyncBits(void) noexcept
{
    xecs::component::mgr::SyncLocalBitIDs<xlioncore::transform, xlioncore::render_transform, xlioncore::locomotion, xlioncore::no_render_tag, xecs::editor::no_render_tag, xlioncore::physics::character_controller, xlioncore::physics::physics_dynamics, xlioncore::physics::physics_body, xlioncore::physics::physics_body_properties, xlioncore::static_tag, xlioncore::camera_follow>();
}

extern "C" __declspec(dllexport)
void XecsPlugin_RegisterSystems(xecs::game_mgr::instance& GameMgr) noexcept
{
    // transform is registered by LIONCore.dll, so only ITS info_v copy got a bit at Lock - resolve
    // this DLL's own copy (and its built-ins) by GUID before the system below is created and queries it.
    GameMgr.m_ComponentMgr.LockComponentTypes();
    SyncBits();
    GameMgr.RegisterSystems<xlionrender::animation_system, xlionrender::ragdoll_system, xlionrender::system>();
}

// E61: the systems that need no GPU - animation and ragdoll - for a windowless editor (xLION_Headless) or a server: the same order
// as above without the render system, so a headless run animates and simulates what a windowed one does
extern "C" __declspec(dllexport)
void XLionRender_RegisterCpuSystems(xecs::game_mgr::instance& GameMgr) noexcept
{
    GameMgr.m_ComponentMgr.LockComponentTypes();
    SyncBits();
    GameMgr.RegisterSystems<xlionrender::animation_system, xlionrender::ragdoll_system>();
    xlionrender::animation_system::s_bNoDevice = true;     // (it opens the core's resources itself: no render system will)
}

extern "C" __declspec(dllexport)
void XScript_GetComponentDisplayInfo(xscript::pfn_component_display_visitor pVisitor, void* pUserData) noexcept
{
    for (auto* p = xscript::self_registration<xscript::component_entry>::s_pHead; p; p = p->m_pNext)
        pVisitor(pUserData, p->m_Value.m_Guid, p->m_Value.m_pName, p->m_Value.m_pCategory, p->m_Value.m_Priority);
}

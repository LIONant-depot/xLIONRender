#ifndef XLIONRENDER_SCENE_COMPONENTS_H
#define XLIONRENDER_SCENE_COMPONENTS_H
#pragma once
#include "plugins/xlocomotion.plugin/source/xlocomotion_ref.h"

// The components a Level draws with through xlionrender::instance (the forward renderer: shadows, probes, GI): a Mesh and its
// MeshMaterial, the lights, the Environment. Registered and consumed entirely inside LIONRender.dll, like the Primitive and the Text (xlionrender_plugin_entry.cpp).
//
// What belongs where:
//   the resources      the geometry, its default materials, the textures (GeomStatic, MaterialInstance, Material, Texture)
//   these components   which resource is drawn and how a light shines; the Transform says where (and for the sun and the spots, where to)
//   the renderer       the snapshot of the frame (xlionrender::scene) and everything derived from it (xlionrender_scene_renderer.h)
//
// A light points along its entity's -Y: with no rotation the sun shines straight down and a spot looks at the floor; rotate the entity to aim it.
#include "dependencies/xECSV2/src/xecs.h"
#include "dependencies/xmath/source/xmath.h"
#include "scene/xlionrender_scene.h"         // gi_debug
#include "plugins/xscript_module.plugin/source/Runtime/xscript_registration.h"
#include "dependencies/xLIONCore/src/resources/xlioncore_resources_api.h"
#include "dependencies/xLIONCore/src/physics/xlioncore_physics_api.h"     // pushed_body (PushOnContact's drill)     // the Mesh's slots and their parameters, as loaded (the inspector's rows)
#include "plugins/xmaterial.plugin/source/xmaterial_xgpu_rsc_loader.h"
#include "plugins/xmaterial_instance.plugin/source/xmaterial_instance_xgpu_rsc_loader.h"
#include "plugins/xmaterial.plugin/source/xmaterial_runtime.h"
#include "plugins/xmaterial.plugin/source/xmaterial_params.h"
#include "plugins/xmaterial.plugin/source/xmaterial_render_settings.h"
#include "plugins/xmaterial_instance.plugin/source/xmaterial_instance_runtime.h"
#include "plugins/xgeom_static.plugin/source/xgeom_static_xgpu_rsc_loader.h"
#include "plugins/xgeom_static.plugin/source/xgeom_static_xgpu_runtime.h"
#include "plugins/xgeom_skin.plugin/source/xgeom_skin_xgpu_rsc_loader.h"
#include "plugins/xgeom_skin.plugin/source/xgeom_skin_xgpu_runtime.h"

namespace xlioncore::physics { struct ragdoll; }     // (xlioncore_ragdoll_api.h: the handle the Ragdoll component holds)
#include <vector>
#include <string>
#include <algorithm>
#include <format>

namespace xlionrender
{
    // The resources, by the type guids of their plugins (derived the same way every plugin derives its own: no plugin header here)
    inline constexpr auto geom_static_type_guid_v       = xresource::type_guid(xresource::guid_generator::Instance64FromString("GeomStatic"));
    inline constexpr auto material_instance_type_guid_v = xresource::type_guid(xresource::guid_generator::Instance64FromString("MaterialInstance"));
    inline constexpr auto material_type_guid_v          = xresource::type_guid(xresource::guid_generator::Instance64FromString("Material"));
    inline constexpr auto texture_type_guid_v           = xresource::type_guid(xresource::guid_generator::Instance64FromString("texture"));
    inline constexpr auto geom_skin_type_guid_v         = xresource::type_guid(xresource::guid_generator::Instance64FromString("GeomSkin"));
    inline constexpr auto skeleton_type_guid_v          = xresource::type_guid(xresource::guid_generator::Instance64FromString("xSkeleton"));
    inline constexpr auto anim_package_type_guid_v      = xresource::type_guid(xresource::guid_generator::Instance64FromString("xAnimPackage"));
    inline constexpr auto render_graph_type_guid_v      = xresource::type_guid(xresource::guid_generator::Instance64FromString("RenderGraph"));
    inline constexpr auto ragdoll_type_guid_v           = xresource::type_guid(xresource::guid_generator::Instance64FromString("xRagdoll"));
    using geom_static_ref       = xresource::def_guid<geom_static_type_guid_v>;
    using geom_skin_ref         = xresource::def_guid<geom_skin_type_guid_v>;
    using anim_package_ref      = xresource::def_guid<anim_package_type_guid_v>;
    using material_instance_ref = xresource::def_guid<material_instance_type_guid_v>;
    using texture_ref           = xresource::def_guid<texture_type_guid_v>;
    using render_graph_ref      = xresource::def_guid<render_graph_type_guid_v>;
    using ragdoll_ref           = xresource::def_guid<ragdoll_type_guid_v>;

    // One parameter a Mesh slot overrides (sparse): a parameter of the slot's material instance, by its id - or only by its name when game code
    // set it that way (mesh::SetColor ...): the renderer finds it in the material's parameters. Values are linear; a texture by its resource
    // The key a parameter's override and row are addressed by (xproperty::keyed_vector: "Overrides[G:key]", "Parameters[G:key]"): its id - stable
    // across renames and reorders -, or a hash of its name when only the name is known (game code that set it by name)
    inline std::uint64_t ParamKey( std::uint64_t ID, std::string_view Name ) noexcept
    {
        if (ID) return ID;
        std::uint64_t H = 14695981039346656037ull;
        for (const char c : Name) { H ^= std::uint8_t(c); H *= 1099511628211ull; }
        return H;
    }

    struct mesh_param
    {
        std::uint64_t   m_Key       = 0;            // ParamKey: its address in the slot's Overrides (the path's, not saved as a property)
        std::uint64_t   m_ID        = 0;
        std::string     m_Name;
        float           m_X = 0, m_Y = 0, m_Z = 0, m_W = 0;
        texture_ref     m_Texture;

        XPROPERTY_DEF
        ( "MeshParam", mesh_param
        , obj_member<"ID",      &mesh_param::m_ID>
        , obj_member<"Name",    &mesh_param::m_Name>
        , obj_member<"X",       &mesh_param::m_X>
        , obj_member<"Y",       &mesh_param::m_Y>
        , obj_member<"Z",       &mesh_param::m_Z>
        , obj_member<"W",       &mesh_param::m_W>
        , obj_member<"Texture", &mesh_param::m_Texture>
        )
    };
    XPROPERTY_REG(mesh_param)

    struct mesh_slot;
    struct mesh;

    // The marker and the revert of a slot's rows (member_override_state): a parameter row is overridden when the slot sets it, the Material row when
    // the slot swaps the instance; the revert sets the row's Override text to empty / the Material to the geometry's own (defined after mesh)
    inline void MeshSlotOverrideState( const xproperty::type::object& Type, void* pMesh, void* pBase, std::string_view Path, bool& bOverridden
                                     , std::vector<xproperty::settings::member_override_state_t::revert>* pChoices ) noexcept;

    // The inspector's row of one parameter of a slot's material instance (never saved): its name and the value the entity draws with - its
    // override's, else the instance's - through a view of its type (the Material Instance editor's widgets: drag bars, color groups, a texture).
    // An edit sets the slot's override; the marker (>) reverts it. Override: the whole override as text ("" inherits; numbers "x, y, z, w"; a
    // texture "#guid") - one property for undo, prefabs and the AI; Source: where the value comes from. An orphan row: an override of a parameter
    // the material does not have (a swapped instance) - kept, not applied, read only until reverted
    struct mesh_param_row
    {
        mesh_slot*      m_pSlot     = nullptr;
        std::uint64_t   m_Key       = 0;            // ParamKey: its address ("Parameters[G:key]")
        std::uint64_t   m_ID        = 0;
        std::string     m_Name;
        std::uint8_t    m_Type      = 0;            // xmaterial::param_type
        bool            m_bOrphan   = false;
        float           m_Default[4]= { 0, 0, 0, 0 };
        texture_ref     m_DefaultTexture;

        inline const mesh_param* Entry       ( void ) const noexcept;
        inline float        Get         ( int i ) const noexcept;
        inline void         Set         ( int i, float V ) noexcept;
        inline texture_ref  getTexture  ( void ) const noexcept;
        inline void         setTexture  ( const texture_ref& T ) noexcept;
        inline std::string  getOverride ( void ) const noexcept;
        inline static std::string FormatOverride( std::uint8_t Type, const mesh_param* P ) noexcept;        // an override as the Override text ("" for none)
        inline void         setOverride ( const std::string& Text ) noexcept;
        inline std::string  Source      ( void ) const noexcept;
        static std::pair<const xproperty::type::object*, void*> ValueView( mesh_param_row& O ) noexcept;

        XPROPERTY_DEF
        ( "MeshParamRow", mesh_param_row, xproperty::settings::sprop_union_group
        , obj_member<"Name",     &mesh_param_row::m_Name, member_flags<flags::SHOW_READONLY>>
        , obj_member<"Value",    +[](mesh_param_row& O) -> std::pair<const xproperty::type::object*, void*> { return ValueView(O); }
            , member_dynamic_flags<+[](const mesh_param_row& O) { xproperty::flags::type F{}; F.m_bShowReadOnly = O.m_bOrphan; return F; }>>
        , obj_member<"Override", +[](mesh_param_row& O, bool bRead, std::string& V) { if (bRead) V = O.getOverride(); else O.setOverride(V); }, member_flags<flags::DONT_SHOW>
            , member_help<"The entity's own value as text: empty inherits the material instance's; \"x, y, z, w\" (as many numbers as the type has); \"#guid\" a texture">>
        , obj_member<"Source",   +[](mesh_param_row& O, bool bRead, std::string& V) { if (bRead) V = O.Source(); }, member_flags<flags::DONT_SHOW, flags::SHOW_READONLY>
            , member_help<"Where the value comes from: material instance, entity, or not applied (the material has no such parameter)">>
        )
    };
    XPROPERTY_REG(mesh_param_row)

    struct mesh_param_float_view  : mesh_param_row { XPROPERTY_DEF("mesh param: float",  mesh_param_float_view,  obj_member<"Value", +[](mesh_param_float_view& O, bool bRead, float& V) { if (bRead) V = O.Get(0); else O.Set(0, V); }, member_ui<float>::drag_bar<0.005f>>) };
    struct mesh_param_float2_view : mesh_param_row { XPROPERTY_DEF("mesh param: float2", mesh_param_float2_view, xproperty::settings::vector2_group
        , obj_member<"X", +[](mesh_param_float2_view& O, bool bRead, float& V) { if (bRead) V = O.Get(0); else O.Set(0, V); }, member_ui<float>::drag_bar<0.005f>>
        , obj_member<"Y", +[](mesh_param_float2_view& O, bool bRead, float& V) { if (bRead) V = O.Get(1); else O.Set(1, V); }, member_ui<float>::drag_bar<0.005f>>) };
    struct mesh_param_float3_view : mesh_param_row { XPROPERTY_DEF("mesh param: float3", mesh_param_float3_view, xproperty::settings::vector3_group
        , obj_member<"X", +[](mesh_param_float3_view& O, bool bRead, float& V) { if (bRead) V = O.Get(0); else O.Set(0, V); }, member_ui<float>::drag_bar<0.005f>>
        , obj_member<"Y", +[](mesh_param_float3_view& O, bool bRead, float& V) { if (bRead) V = O.Get(1); else O.Set(1, V); }, member_ui<float>::drag_bar<0.005f>>
        , obj_member<"Z", +[](mesh_param_float3_view& O, bool bRead, float& V) { if (bRead) V = O.Get(2); else O.Set(2, V); }, member_ui<float>::drag_bar<0.005f>>) };
    struct mesh_param_float4_view : mesh_param_row { XPROPERTY_DEF("mesh param: float4", mesh_param_float4_view, xproperty::settings::vector4_group
        , obj_member<"X", +[](mesh_param_float4_view& O, bool bRead, float& V) { if (bRead) V = O.Get(0); else O.Set(0, V); }, member_ui<float>::drag_bar<0.005f>>
        , obj_member<"Y", +[](mesh_param_float4_view& O, bool bRead, float& V) { if (bRead) V = O.Get(1); else O.Set(1, V); }, member_ui<float>::drag_bar<0.005f>>
        , obj_member<"Z", +[](mesh_param_float4_view& O, bool bRead, float& V) { if (bRead) V = O.Get(2); else O.Set(2, V); }, member_ui<float>::drag_bar<0.005f>>
        , obj_member<"W", +[](mesh_param_float4_view& O, bool bRead, float& V) { if (bRead) V = O.Get(3); else O.Set(3, V); }, member_ui<float>::drag_bar<0.005f>>) };
    struct mesh_param_color_view  : mesh_param_row { XPROPERTY_DEF("mesh param: color",  mesh_param_color_view,  xproperty::settings::color4_group
        , obj_member<"R", +[](mesh_param_color_view& O, bool bRead, float& V) { if (bRead) V = O.Get(0); else O.Set(0, V); }, member_ui<float>::drag_bar<0.005f>>
        , obj_member<"G", +[](mesh_param_color_view& O, bool bRead, float& V) { if (bRead) V = O.Get(1); else O.Set(1, V); }, member_ui<float>::drag_bar<0.005f>>
        , obj_member<"B", +[](mesh_param_color_view& O, bool bRead, float& V) { if (bRead) V = O.Get(2); else O.Set(2, V); }, member_ui<float>::drag_bar<0.005f>>
        , obj_member<"A", +[](mesh_param_color_view& O, bool bRead, float& V) { if (bRead) V = O.Get(3); else O.Set(3, V); }, member_ui<float>::drag_bar<0.005f>>) };
    struct mesh_param_texture_view : mesh_param_row { XPROPERTY_DEF("mesh param: texture", mesh_param_texture_view
        , obj_member<"Value", +[](mesh_param_texture_view& O, bool bRead, xresource::full_guid& V)                      // (a full guid: a lambda's value is one, with its type)
            { if (bRead) V = { .m_Instance = O.getTexture().m_Instance, .m_Type = texture_ref::m_Type }; else O.setTexture(texture_ref{ .m_Instance = V.m_Instance }); }>) };
    XPROPERTY_REG(mesh_param_float_view)
    XPROPERTY_REG(mesh_param_float2_view)
    XPROPERTY_REG(mesh_param_float3_view)
    XPROPERTY_REG(mesh_param_float4_view)
    XPROPERTY_REG(mesh_param_color_view)
    XPROPERTY_REG(mesh_param_texture_view)

    inline std::pair<const xproperty::type::object*, void*> mesh_param_row::ValueView( mesh_param_row& O ) noexcept
    {
        using T = xmaterial::param_type;
        switch (T(O.m_Type))
        {
        case T::FLOAT:   return { xproperty::getObjectByType<mesh_param_float_view>(),   &O };
        case T::FLOAT2:  return { xproperty::getObjectByType<mesh_param_float2_view>(),  &O };
        case T::FLOAT3:  return { xproperty::getObjectByType<mesh_param_float3_view>(),  &O };
        case T::FLOAT4:  return { xproperty::getObjectByType<mesh_param_float4_view>(),  &O };
        case T::COLOR:   return { xproperty::getObjectByType<mesh_param_color_view>(),   &O };
        case T::TEXTURE: return { xproperty::getObjectByType<mesh_param_texture_view>(), &O };
        }
        return { nullptr, nullptr };
    }

    // One material slot of a Mesh: the instance it draws with - the geometry's own unless the entity swaps it (m_Material) - and the entity's own
    // values for its parameters (sparse: only what it overrides; kept across a swap, applied where the new material has the parameter)
    struct mesh_slot
    {
        material_instance_ref       m_Material;                     // the swap (empty: the geometry's own)
        xproperty::keyed_vector<mesh_param, &mesh_param::m_Key> m_Params;      // by ParamKey: a path names a parameter, not a place

        // The inspector's (never saved): the slot's name, the geometry's own instance (mesh::Slots), the rows of the resolved instance's parameters
        std::string                 m_Name;
        material_instance_ref       m_Default;
        xproperty::keyed_vector<mesh_param_row, &mesh_param_row::m_Key> m_Rows;
        const void*                 m_pRowsOf   = nullptr;          // the loaded instance the rows were made from
        std::size_t                 m_nRowsOf   = 0;                // ... and how many overrides there were (orphans come and go with them)

        // The instance it draws with: its own, else the geometry's
        std::uint64_t Instance( void ) const noexcept { return m_Material.m_Instance.m_Value ? m_Material.m_Instance.m_Value : m_Default.m_Instance.m_Value; }

        // An override by the parameter's id, else by its name (an override set by name, or a parameter the material renamed keeps its value by id)
        mesh_param*       Find( std::uint64_t ID, std::string_view Name = {} ) noexcept
        {
            if (ID) for (auto& P : m_Params) if (P.m_ID == ID) return &P;
            if (!Name.empty()) for (auto& P : m_Params) if (P.m_Name == Name) return &P;
            return nullptr;
        }
        const mesh_param* Find( std::uint64_t ID, std::string_view Name = {} ) const noexcept { return const_cast<mesh_slot*>(this)->Find(ID, Name); }
        mesh_param& Set( std::uint64_t ID, std::string_view Name ) noexcept
        {
            if (auto* P = Find(ID, Name)) { if (ID) P->m_ID = ID; if (!Name.empty()) P->m_Name = std::string(Name); return *P; }
            m_Params.emplace_back(mesh_param{ .m_Key = ParamKey(ID, Name), .m_ID = ID, .m_Name = std::string(Name) });
            return m_Params.back();
        }
        bool Revert( std::uint64_t ID, std::string_view Name = {} ) noexcept
        {
            if (auto* P = Find(ID, Name)) { m_Params.erase(m_Params.begin() + (P - m_Params.data())); return true; }
            return false;
        }

        // The rows of the instance it draws with (its material's parameters in the order the Material Instance editor lists them - the compiled
        // list is in it, xmaterial::InspectorOrder - but the render settings, then the orphans), made again only when
        // that instance (as loaded) or the number of overrides changed: the inspector asks for them many times a frame, and holds on to them
        xproperty::keyed_vector<mesh_param_row, &mesh_param_row::m_Key>& Rows( void ) noexcept
        {
            using namespace xlioncore::resources;
            // A row a path adds (an override applied before the instance is loaded: a prefab instance's, at a load) is this slot's, the
            // parameter its key names (ParamKey: the id); the rows made when the instance is loaded replace it
            m_Rows.m_pOnAdd     = +[](mesh_param_row& R, void* pSlot) { R.m_pSlot = static_cast<mesh_slot*>(pSlot); R.m_ID = R.m_Key; R.m_Type = std::uint8_t(xmaterial::param_type::FLOAT4); };
            m_Rows.m_pOnAddUser = this;
            const std::uint64_t MI = Instance();
            auto* pMI  = MI ? static_cast<xmaterial_instance::rt*>(GetResource(material_instance_type_guid_v.m_Value, MI)) : nullptr;
            auto* pMat = pMI ? static_cast<xmaterial::rt*>(GetResource(material_type_guid_v.m_Value, pMI->m_MaterialRef.m_Instance.m_Value)) : nullptr;
            if (pMat == nullptr || (pMI == m_pRowsOf && m_Params.size() == m_nRowsOf))
            {
                for (auto& R : m_Rows) R.m_pSlot = this;            // (the component may have moved)
                if (pMat == nullptr && m_pRowsOf) { m_Rows.clear(); m_pRowsOf = nullptr; }
                return m_Rows;
            }
            m_pRowsOf = pMI;
            m_nRowsOf = m_Params.size();
            m_Rows.clear();
            for (const auto& Info : pMat->getParams())
            {
                if (xmaterial::isRenderSettingParam(Info.m_ID)) continue;          // (the instance's Render Settings, not a parameter row)
                auto& Row  = m_Rows.emplace_back();
                Row.m_pSlot = this;
                Row.m_Key   = ParamKey(Info.m_ID, Info.m_Name);
                Row.m_ID    = Info.m_ID;
                if (auto* P = m_Params.find(Row.m_Key); P && P->m_Name.empty()) P->m_Name = Info.m_Name;      // (an override applied by its key alone: its name too)
                Row.m_Name  = Info.m_Name;
                Row.m_Type  = Info.m_Type;
                if (xmaterial::param_type(Info.m_Type) == xmaterial::param_type::TEXTURE)
                {
                    // the instance's texture of that slot (its list has the textures from slot 1 when the material keeps slot 0 for the shadow atlas),
                    // by its guid (a loaded instance holds it as a pointer)
                    const std::size_t i = Info.m_Slot + (pMat->m_Flags.m_bSamplersFrom1 ? 0u : 1u);
                    if (i < pMI->getTextures().size()) Row.m_DefaultTexture.m_Instance.m_Value = GuidOf(texture_type_guid_v.m_Value, pMI->getTextures()[i].m_TexureRef.m_Instance.m_Value);
                }
                else for (int c = 0; c < 4 && Info.m_ByteOffset / 4u + c < pMI->m_BlockBytes / 4u; ++c) Row.m_Default[c] = pMI->m_pParams[Info.m_ByteOffset / 4u + c];
            }
            const std::size_t nParams = m_Rows.size();
            for (const auto& P : m_Params)
            {
                const auto Rows = std::span(m_Rows.data(), nParams);
                if (std::ranges::any_of(Rows, [&](const mesh_param_row& R) { return (P.m_ID && R.m_ID == P.m_ID) || (!P.m_Name.empty() && R.m_Name == P.m_Name); })) continue;
                auto& Row    = m_Rows.emplace_back();
                Row.m_pSlot  = this;
                Row.m_Key    = P.m_Key;
                Row.m_ID     = P.m_ID;
                Row.m_Name   = P.m_Name.empty() ? std::format("{:016X}", P.m_ID) : P.m_Name;
                Row.m_Type   = std::uint8_t(P.m_Texture.empty() ? xmaterial::param_type::FLOAT4 : xmaterial::param_type::TEXTURE);
                Row.m_bOrphan = true;
            }
            return m_Rows;
        }

        XPROPERTY_DEF
        ( "MeshSlot", mesh_slot
        , obj_member<"Name",        &mesh_slot::m_Name,     member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>>
        , obj_member<"Material",    +[](mesh_slot& O, bool bRead, xresource::full_guid& V)
                                    {
                                        if (bRead) V = { .m_Instance = (O.m_Material.m_Instance.m_Value ? O.m_Material : O.m_Default).m_Instance, .m_Type = material_instance_ref::m_Type };
                                        else       O.m_Material.m_Instance = V.m_Instance.m_Value == O.m_Default.m_Instance.m_Value ? xresource::instance_guid{} : V.m_Instance;
                                    }
            , member_flags<flags::DONT_SAVE>, member_override_state<&MeshSlotOverrideState>
            , member_help<"The material instance this slot draws with: the geometry's own unless this entity picks another (then > goes back to the geometry's)">>
        , obj_member<"Parameters",  +[](mesh_slot& O) -> xproperty::keyed_vector<mesh_param_row, &mesh_param_row::m_Key>& { return O.Rows(); }, member_flags<flags::DONT_SAVE>, member_array_size_readonly<>, member_ui_open<true>
            , member_override_state<&MeshSlotOverrideState>
            , member_help<"The parameters of the instance this slot draws with, at the values this entity draws with: an edit overrides the instance's value, > reverts it">>
        , obj_member<"MaterialOverride", &mesh_slot::m_Material, member_flags<flags::DONT_SHOW>, member_help<"Saved: the instance this entity swaps in (empty: the geometry's own)">>
        , obj_member<"Overrides",   &mesh_slot::m_Params,   member_flags<flags::DONT_SHOW>, member_help<"Saved: the parameters this entity overrides, by id and name">>
        )
    };
    XPROPERTY_REG(mesh_slot)

    const mesh_param* mesh_param_row::Entry( void ) const noexcept { return m_pSlot ? std::as_const(*m_pSlot).Find(m_ID, m_Name) : nullptr; }
    float mesh_param_row::Get( int i ) const noexcept
    {
        if (const auto* P = Entry()) return i == 0 ? P->m_X : i == 1 ? P->m_Y : i == 2 ? P->m_Z : P->m_W;
        return m_Default[i];
    }
    void mesh_param_row::Set( int i, float V ) noexcept
    {
        if (!m_pSlot || m_bOrphan) return;
        const bool bNew = Entry() == nullptr;
        auto& P = m_pSlot->Set(m_ID, m_Name);
        if (bNew) { P.m_X = m_Default[0]; P.m_Y = m_Default[1]; P.m_Z = m_Default[2]; P.m_W = m_Default[3]; }        // starts at the instance's value
        (i == 0 ? P.m_X : i == 1 ? P.m_Y : i == 2 ? P.m_Z : P.m_W) = V;
    }
    texture_ref mesh_param_row::getTexture( void ) const noexcept
    {
        if (const auto* P = Entry()) return P->m_Texture;
        return m_DefaultTexture;
    }
    void mesh_param_row::setTexture( const texture_ref& T ) noexcept
    {
        if (!m_pSlot || m_bOrphan) return;
        if (T.m_Instance.m_Value == m_DefaultTexture.m_Instance.m_Value || T.empty()) { m_pSlot->Revert(m_ID, m_Name); return; }        // the instance's own (or none picked): inherits
        m_pSlot->Set(m_ID, m_Name).m_Texture = T;
    }
    std::string mesh_param_row::getOverride( void ) const noexcept { return FormatOverride(m_Type, Entry()); }
    std::string mesh_param_row::FormatOverride( std::uint8_t Type, const mesh_param* P ) noexcept
    {
        if (P == nullptr) return {};
        if (!P->m_Texture.empty()) return std::format("#{:016X}", P->m_Texture.m_Instance.m_Value);
        using T = xmaterial::param_type;
        const int n = T(Type) == T::FLOAT ? 1 : T(Type) == T::FLOAT2 ? 2 : T(Type) == T::FLOAT3 ? 3 : 4;
        const float V[] = { P->m_X, P->m_Y, P->m_Z, P->m_W };
        std::string S;
        for (int c = 0; c < n; ++c) S += std::format("{}{}", c ? ", " : "", V[c]);
        return S;
    }
    void mesh_param_row::setOverride( const std::string& Text ) noexcept
    {
        if (!m_pSlot) return;
        if (Text.empty()) { m_pSlot->Revert(m_ID, m_Name); return; }
        auto& P = m_pSlot->Set(m_ID, m_Name);
        if (Text[0] == '#') { P.m_Texture.m_Instance.m_Value = std::strtoull(Text.c_str() + 1, nullptr, 16); return; }
        P.m_Texture = {};
        float V[4] = { m_Default[0], m_Default[1], m_Default[2], m_Default[3] };
        const char* p = Text.c_str();
        for (int c = 0; c < 4 && *p; ++c)
        {
            char* pEnd = nullptr;
            V[c] = std::strtof(p, &pEnd);
            if (pEnd == p) break;
            p = pEnd;
            while (*p == ',' || *p == ' ') ++p;
        }
        P.m_X = V[0]; P.m_Y = V[1]; P.m_Z = V[2]; P.m_W = V[3];
    }
    std::string mesh_param_row::Source( void ) const noexcept
    {
        if (m_bOrphan) return "not applied (the material has no such parameter)";
        return Entry() ? "entity" : "material instance";
    }

    static constexpr auto gi_role_v = std::array
    { xproperty::settings::enum_item("ASSET",    gi_role::ASSET)
    , xproperty::settings::enum_item("RECEIVER", gi_role::RECEIVER)
    , xproperty::settings::enum_item("FULL",     gi_role::FULL)
    };

    // A static geometry drawn with its materials: per material slot the geometry's own instance, or one the entity swaps in, with the entity's own
    // values for the parameters it overrides (mesh_slot). Old files: the MeshMaterial / Materials list, moved in by UpgradeOldMaterials
    struct mesh
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "Mesh" };

        geom_static_ref                     m_Geom;
        std::vector<material_instance_ref>  m_Materials;    // DEPRECATED (old files): slot swaps, moved into m_Slots by UpgradeOldMaterials
        gi_role                             m_GIRole = gi_role::ASSET;
        bool                                m_bOverrideMaterials = false;   // off (most Meshes): the geometry's materials, no slots shown, saved or drawn
        std::vector<mesh_slot>              m_Slots;        // with m_bOverrideMaterials: per material slot of the geometry (fewer: the rest are the geometry's own)

        // The slots, one per material slot of the geometry (as loaded: until then as they are), each knowing the geometry's own instance
        std::vector<mesh_slot>& Slots( void ) noexcept
        {
            auto* pGeom = m_Geom.empty() ? nullptr : static_cast<xgeom_static::xgpu::geom*>(xlioncore::resources::GetResource(geom_static_type_guid_v.m_Value, m_Geom.m_Instance.m_Value));
            if (pGeom == nullptr) return m_Slots;
            const auto Defaults = pGeom->getDefaultMaterialInstances();
            if (m_Slots.size() != Defaults.size()) m_Slots.resize(Defaults.size());
            for (std::size_t i = 0; i < Defaults.size(); ++i)
            {
                m_Slots[i].m_Default.m_Instance.m_Value = xlioncore::resources::GuidOf(material_instance_type_guid_v.m_Value, Defaults[i].m_Instance.m_Value);   // (a loaded geometry holds it as a pointer: the editor shows guids)
                if (m_Slots[i].m_Name.empty()) m_Slots[i].m_Name = std::format("Slot {}", i);
            }
            return m_Slots;
        }

        // Game code: the entity's own value of a parameter of slot iSlot's material instance, by the parameter's name (as the material names it)
        // or its id; Override Materials turns on. Values are linear; a color's alpha in A. Revert: back to the instance's value. SetMaterial: another
        // instance for the slot (an empty reference: the geometry's own); the overrides stay, applied where the new material has the parameter
        mesh_param& Param( int iSlot, std::uint64_t ID, std::string_view Name ) noexcept
        {
            m_bOverrideMaterials = true;
            if (m_Slots.size() <= std::size_t(iSlot)) m_Slots.resize(std::size_t(iSlot) + 1);
            return m_Slots[iSlot].Set(ID, Name);
        }
        void SetFloat  ( int iSlot, std::string_view Name, float V ) noexcept                       { Param(iSlot, 0, Name).m_X = V; }
        void SetColor  ( int iSlot, std::string_view Name, const xmath::fvec4& C ) noexcept         { auto& P = Param(iSlot, 0, Name); P.m_X = C.m_X; P.m_Y = C.m_Y; P.m_Z = C.m_Z; P.m_W = C.m_W; }
        void SetVector ( int iSlot, std::string_view Name, const xmath::fvec4& V ) noexcept         { SetColor(iSlot, Name, V); }
        void SetTexture( int iSlot, std::string_view Name, const texture_ref& T ) noexcept          { Param(iSlot, 0, Name).m_Texture = T; }
        void SetFloat  ( int iSlot, std::uint64_t ID, float V ) noexcept                            { Param(iSlot, ID, {}).m_X = V; }
        void SetColor  ( int iSlot, std::uint64_t ID, const xmath::fvec4& C ) noexcept              { auto& P = Param(iSlot, ID, {}); P.m_X = C.m_X; P.m_Y = C.m_Y; P.m_Z = C.m_Z; P.m_W = C.m_W; }
        void SetTexture( int iSlot, std::uint64_t ID, const texture_ref& T ) noexcept               { Param(iSlot, ID, {}).m_Texture = T; }
        bool Revert    ( int iSlot, std::string_view Name ) noexcept                                { return std::size_t(iSlot) < m_Slots.size() && m_Slots[iSlot].Revert(0, Name); }
        bool Revert    ( int iSlot, std::uint64_t ID ) noexcept                                     { return std::size_t(iSlot) < m_Slots.size() && m_Slots[iSlot].Revert(ID, {}); }
        void SetMaterial( int iSlot, const material_instance_ref& MI ) noexcept                     { m_bOverrideMaterials = true; if (m_Slots.size() <= std::size_t(iSlot)) m_Slots.resize(std::size_t(iSlot) + 1); m_Slots[iSlot].m_Material = MI; }

        XPROPERTY_DEF
        ( "Mesh", mesh
        , obj_member<"Geom",      &mesh::m_Geom,      member_help<"The GeomStatic resource to draw">>
        , obj_member<"Materials", &mesh::m_Materials, member_dynamic_flags<+[](const mesh& M) { xproperty::flags::type F{}; F.m_bDontShow = F.m_bDontSave = M.m_Materials.empty(); return F; }>, member_help<"Deprecated (old levels): the editor moves these into the Slots">>
        , obj_member<"GIRole",    &mesh::m_GIRole,    member_enum_span<gi_role_v>, member_help<"What it does in the GI: ASSET as its geometry says; RECEIVER lit by it but neither blocking nor bouncing light (a prop, a character: moving it costs the GI nothing elsewhere); FULL blocks, bounces and emits">>
        , obj_member<"Override Materials", &mesh::m_bOverrideMaterials, member_help<"This entity's own materials: per material slot of the geometry, another material instance and its own values for the parameters it chooses. Off: the geometry's materials (the slots are not saved)">>
        , obj_member<"Slots", +[](mesh& O) -> std::vector<mesh_slot>& { return O.Slots(); }, member_array_size_readonly<>, member_ui_open<true>
            , member_dynamic_flags<+[](const mesh& M) { xproperty::flags::type F{}; F.m_bDontShow = !M.m_bOverrideMaterials; F.m_bDontSave = !M.m_bOverrideMaterials; return F; }>
            , member_help<"The geometry's material slots: the material instance each draws with and the values this entity draws its parameters with. An edit overrides; > reverts">>
        )
    };

    // A skinned geometry drawn with its materials, deformed by its skeleton's pose (an Animation on the same entity plays one of its clips; without
    // one: the rest pose). The materials as the Mesh's: per material slot of the geometry its own instance, or one the entity swaps in, with the
    // entity's own parameter values (mesh_slot). Not in the GI's geometry (it moves every frame): lit by it like a RECEIVER (the probes)
    struct skinned_mesh
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "SkinnedMesh" };

        geom_skin_ref                       m_Geom;
        bool                                m_bOverrideMaterials = false;
        std::vector<mesh_slot>              m_Slots;

        // The slots, one per material slot of the geometry (as loaded), each knowing the geometry's own instance (as mesh::Slots)
        std::vector<mesh_slot>& Slots( void ) noexcept
        {
            auto* pGeom = m_Geom.empty() ? nullptr : static_cast<xgeom_skin::xgpu::geom*>(xlioncore::resources::GetResource(geom_skin_type_guid_v.m_Value, m_Geom.m_Instance.m_Value));
            if (pGeom == nullptr) return m_Slots;
            const auto Defaults = pGeom->getDefaultMaterialInstances();
            if (m_Slots.size() != Defaults.size()) m_Slots.resize(Defaults.size());
            for (std::size_t i = 0; i < Defaults.size(); ++i)
            {
                m_Slots[i].m_Default.m_Instance.m_Value = xlioncore::resources::GuidOf(material_instance_type_guid_v.m_Value, Defaults[i].m_Instance.m_Value);
                if (m_Slots[i].m_Name.empty()) m_Slots[i].m_Name = std::format("Slot {}", i);
            }
            return m_Slots;
        }

        XPROPERTY_DEF
        ( "SkinnedMesh", skinned_mesh
        , obj_member<"Geom", &skinned_mesh::m_Geom, member_help<"The GeomSkin resource to draw: its skeleton is the one its pose comes from (an Animation on this entity plays it; without one, the rest pose)">>
        , obj_member<"Override Materials", &skinned_mesh::m_bOverrideMaterials, member_help<"This entity's own materials: per material slot of the geometry, another material instance and its own values for the parameters it chooses. Off: the geometry's materials">>
        , obj_member<"Slots", +[](skinned_mesh& O) -> std::vector<mesh_slot>& { return O.Slots(); }, member_array_size_readonly<>, member_ui_open<true>
            , member_dynamic_flags<+[](const skinned_mesh& M) { xproperty::flags::type F{}; F.m_bDontShow = !M.m_bOverrideMaterials; F.m_bDontSave = !M.m_bOverrideMaterials; return F; }>
            , member_help<"The geometry's material slots: the material instance each draws with and the values this entity draws its parameters with. An edit overrides; > reverts">>
        )
    };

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
        bool            m_bPlan     = false;        // (R213: a planned landing for this leg's swing - where its foot is pinned when it lands, world)
        bool            m_bPlanMoved = false;       // (R213: the landing was moved off an edge)
        xmath::fvec3    m_Pin       {0, 0, 0};
    };

    // R213: a character's planned landings, one per leg (the system's PlanFootSteps; runtime, never saved)
    struct step_planner
    {
        std::array<bool, 4>         m_bValid{}, m_bPlanned{}, m_bMoved{};
        std::array<xmath::fvec3, 4> m_Pin{};
        std::array<float, 4>        m_GroundLift{}, m_GroundLand{}, m_GroundPath{}, m_Elapsed{}, m_Duration{};    // (model heights; swing seconds)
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
        bool                m_bRootMotion = false;  // the entity moves by the clip's root motion (clips compiled with RootMotion); off by default: existing levels (the Walking package is XYZ) keep walking in place
        xmath::fvec3        m_Move      {0, 0, 0};  // K2: the velocity the game asks (the entity's frame, world units per second; horizontal); zero: the clip's own walk
        float               m_WarpStride = 1;       // (this frame's warping, set by the Animation system for the renderer; not saved)
        float               m_WarpAngle  = 0;       //   radians about +Y from the clip's travel to Move
        xmath::fvec3        m_WarpDir   {0, 0, 1};  //   the travel the stride is along (model space)
        float               m_WarpAngleEased = 0, m_WarpStrideEased = 1; bool m_bWarpEased = false;     // (the warp eased toward what is asked: no snap at a jump)
        bool                m_bMatching = false;    // K4: motion matching picks the clip and time from the package's clips by Move (a database built once per package)
        bool                m_bFaceMove = false;    // with MotionMatching: the character turns to face where it moves (the turn clips are chosen); off: it keeps its facing, the legs warp toward the move
        bool                m_bMoveInWorld = false; // Move is a world direction (not the entity's frame): "go there" stays there while the character turns
        xmath::fvec3        m_Face      {0, 0, 0};  // a world direction to face (zero: none) - "go there, face the goal": wins over FaceMove; the turn clips are asked, the rest turns in place
        bool                m_bCollide  = false;    // root motion moves a capsule through the physics world (walls, kerbs above the step) and around other colliding characters
        float               m_CapsuleRadius = 0.3f, m_CapsuleHeight = 1.8f;     // world units
        float               m_LoopDistance = 0;     // (2026-12-03, the Walking Gym: m walked from where Play started, then carried back there; 0: off)
        xmath::fvec3        m_LoopStart{ 0, 0, 0 }; bool m_bLoopStart = false; std::uint32_t m_LoopCount = 0;     // (runtime)
        std::uint32_t       m_MatchJumps = 0;       // (jumps so far: the renderer eases each in; not saved)
        float               m_MatchSince = 1e9f;    // (seconds since the last search)
        bool                m_bPushOnContact = false;   // a Contact event's bone pushes the dynamic bodies it touches with its own speed (a kick, a shove)
        bool                m_bResetPushed = false;     // a drill: what it pushed goes back where it was each time its looping clip starts again
        std::array<xlioncore::physics::pushed_body, 4> m_Pushed{}; // (not saved)
        std::uint8_t        m_nPushed = 0;
        mutable float       m_PlantAge = 1e9f;          // (runtime, queue item 2: seconds since a foot planted - the foot planner sets it; the matcher's step commit reads it)
        float               m_MatchSinceJump = 1e9f;    // (matching: seconds since the last jump)
        std::array<std::array<float, 4>, 4> m_MatchPlayed{ { { -1, 0, 0, 1e9f }, { -1, 0, 0, 1e9f }, { -1, 0, 0, 1e9f }, { -1, 0, 0, 1e9f } } };  // (matching: the segments played before the last jumps - clip, from, to, age: its reselect history; not saved)
        float               m_MatchSegFrom = 0;     // (matching: where the segment playing now began; not saved)
        int                 m_SpaceB = -1;          // (phase 2 motion space, runtime: Clip is blended with this clip at SpaceW, B's time = Time / Clip's length x B's length + SpaceOff; -1: none; not saved)
        float               m_SpaceW = 0, m_SpaceOff = 0;
        bool                m_bStartStand = false;  // (XLION_LEAD_STARTSTAND: started standing by a clip tracker's activation - the request builds up from rest; not saved)
        xmath::fvec3        m_StartVel {0, 0, 0};   // (X: the speed asked so far while it builds up; not saved)
        bool                m_bFootLock = false;    // a foot that is down and nearly still stays where it landed until it lifts (no slide from warps, blends, matching jumps)
        bool                m_bFootSteps = false;   // KS5: with FootLock, a planted foot pulled or twisted too far steps (turning on the spot) instead of sliding
        bool                m_bFootIK   = false;
        bool                m_bFullBodyIK = false;  // R206-R209: the frame loop - one full-body IK solve on the real ground (pins, swing clearance, muscle speed) instead of FootIK + FootLock
        xmath::fvec3        m_LookAt    {0, 0, 0};  // K3: a world point the head turns toward (spine, neck, head share it; limits 70 deg either side, 35 up, 45 down)
        float               m_LookAtWeight = 0;     //   0: off (eases out), 1: full
        bool                m_bPlayer   = false;    // K4: the player drives it (the game's input: Move in the world, FaceMove) - ponytail: game logic in the animation component, until a controller component exists
        bool                m_bFollowParent = false; // G0: the character is the look of a parent that something else moves (a physics body): Move is the parent's own velocity, it turns toward where it goes, no root motion
        bool                m_bRootToVelocity = false; // G0 (b): root motion is not applied to the entity but given as RootVelocity (world units/s) for a game's mover - a physics body driven by the animation
        xmath::fvec3        m_RootVelocity {0, 0, 0}; // (RootToVelocity: this update's root motion as a world velocity; not saved)
        std::string         m_LocoAction;           // (Locomotion: the action last asked, so it plays once; not saved)
        // S1 (KINEMATION superset): an overlay slot - a second clip of the package played over the pose on a part of the body
        int                 m_OverlayClip   = -1;     // -1: none (a playing overlay eases out)
        std::string         m_OverlayFrom;            // the bone the overlay starts at (it and everything under it; empty: the whole body)
        bool                m_bOverlayAdditive = false;
        bool                m_bOverlayLoop  = false;
        float               m_OverlayBlendIn = 0.2f, m_OverlayBlendOut = 0.2f, m_OverlaySpeed = 1.0f;
        std::uint32_t       m_OverlayPlay   = 0;      // a new value (re)starts it from its beginning
        std::uint32_t       m_OvEventPlay = 0; float m_OvEventTime = 0; int m_OvEventClip = -1; bool m_bOvEventOn = false;     // (the overlay's events' clock; not saved)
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
        std::string         m_SpringFrom;             // the chain's first bone (it and its first-child descendants); empty: off
        float               m_SpringHz = 2.0f, m_SpringDamping = 0.5f, m_SpringWeight = 1.0f, m_SpringMaxAngle = 35.0f, m_SpringDroop = 0.0f;
        // N2 (superset: KINEMATION's lean, Unreal's lean from acceleration): the upper body leans into the body's acceleration, atan(a/g) x Amount
        float               m_LeanAmount = 0.0f, m_LeanMaxAngle = 20.0f, m_LeanSmooth = 0.2f;
        float               m_StabilizeWeight = 0.0f, m_StabilizeSmooth = 0.2f;     // KN4: the head kept steady in the world (0: off)
        // S2 (superset: KINEMATION's aim-at and look modifier): the look-at from angles (a stick, a mouse) and/or onto another bone (a hand's gun)
        bool                m_bLookAngles = false;
        float               m_LookYaw = 0, m_LookPitch = 0;       // deg, from the body's facing (+ toward its right... +X), + up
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
        bool                m_bCarried = false;     // (runtime) a force-driven CharacterController on this entity or its parent moves the body: no MoveCapsule, Collide only keeps the feet/ragdoll paths (player gym 2026-12-03)
        bool                m_bCarriedGrounded = true;     // (runtime) the carrier was on the ground last frame (its takeoff plays the jump action)
        bool                m_bCarriedJump = false;     // (runtime) in a phased jump (takeoff seen, no touchdown yet)
        bool                m_bCarriedCrouched = false;
        xmath::fvec3        m_CarrierPredict[4]{};          // (runtime, item 169) the carrier's look-ahead: where it will be in 0.2 / 0.4 / 0.6 / 1.0 s (CharacterController.Predict*)
        bool                m_bCarrierPredict = false;
        xmath::fvec3        m_GroundV{}, m_GroundW{}, m_GroundC{};
        xmath::fvec3        m_GroundAccel{};     // (runtime, item 201: the ground's horizontal jolt - the shock dip)     // (runtime, item 178: the carrier's ground - its centre's velocity, its spin, its centre: a held foot rides it)
        float               m_StillFor = 0;     // (runtime, item 202: seconds stood still with no move request)
        bool                m_bAskWas = false;  // (runtime, item 219: a move request last frame - the stop trigger fires on its release)
        float               m_RTTime = -1; int m_RTClip = -1; bool m_RTMirror = false;     // (runtime, item 201: the clip time the clip's own turn was last taken at)
        xmath::fvec3        m_CarrierPos{};     // (runtime, roadmap item 1: the capsule's world position - the plan's origin)
        float               m_TurnAsk = 0, m_TurnAskAge = 0;     // (runtime, item 179: the asked heading and how long it has been asked - a brief tap does not turn the body)
        xmath::fvec3        m_CarrierVelocity{};            // (runtime, item 170) the carrier's own (physics) velocity - the step poses' root motion on the physics clock    // (runtime) the carrier is crouched: the pelvis goes down by XLION_ANIM_CROUCH_PELVIS (item 140, interim)
        bool                m_bCarriedSliding = false;     // (runtime) the carrier slides on ground too steep to walk: the feet may stand on it
        xmath::fvec3        m_LastVel   {0, 0, 0}, m_Accel {0, 0, 0};    // (FollowParent: the parent's velocity last update and its eased acceleration, world; not saved)
        xmath::fvec3        m_MoveAhead {0, 0, 0};  // (FollowParent: where its velocity is heading - now + acceleration x 0.5 s, world - for matching's wish; not saved)
        float               m_PlayerSpeed = 1.4f, m_PlayerRunSpeed = 2.0f;     // units/s: the stick's full walk, and with Run held    // K3: the feet stand on the physics ground under them (a ray down at each foot); off by default: existing levels keep the clip's flat floor
        std::array<animation_ground, 4> m_Ground{}; // (this frame's casts, per leg, smoothed; not saved)
        step_planner        m_Steps;                // (R213: the IK-only character's planned landings; not saved)
        std::array<bool, 4> m_FlDown{};             // (R213: the frame loop's feet down last frame, written by the pose stack; not saved)
        std::uint32_t       m_FlStamp = 0, m_FlSeen = 0;
        float               m_FallSpeed = 0;
        xmath::fvec3        m_RootFix{0, 0, 0};     // (R214: world, how far the root must move so the planted feet stay under the clip's - written by the pose stack, spent by the system's next move; not saved)        // (R211: the capsule's fall, m/s down; 0 on the ground; not saved)    // (R213: bumped by the pose stack each loop; the system plans only while it moves - a ragdoll'd character's pose stack does not run)
        std::uint8_t        m_nGround   = 0;
        std::uint32_t       m_nEvents   = 0;        // the clip's events fired so far while the game runs (T5; not saved)
        std::uint32_t       m_LastEvent = 0;        // the name hash of the last one
        std::string         m_ClipName;             // a request by name (K1 play): set it and the clip of that name plays (Clip follows); empty: Clip by index
        bool                m_bOneShot  = false;    // the requested clip plays once, then the one before it comes back (where it was), both eased in
        bool                m_bFinished = false;    // a one-shot ended THIS frame (the request's result: a game system reads it after the Animation system)
        std::uint32_t       m_RequestHash = 0;      // (the request resolved last; not saved)
        float               m_RequestStart = 0;     // (a request's start in its clip, s: used once by the next request, then 0; not saved)
        int                 m_ReturnClip = -1;      // (a one-shot's way back; not saved)
        float               m_ReturnTime = 0;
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
        , obj_member<"LoopDistance", &animation::m_LoopDistance, member_help<"In Play: once the character has walked this far (m, along the ground) from where Play started, it is carried back there and walks the same way again - a test lane that loops. A ragdoll starts afresh there. 0: off">>
        , obj_member<"Jumps",     &animation::m_MatchJumps, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"How many times motion matching jumped to another clip or time">>
        , obj_member<"PushOnContact", &animation::m_bPushOnContact, member_help<"While the game runs, when a Contact event of the clip fires, the event's bone pushes the dynamic physics bodies it touches with its own speed (x1.1, an instep kick's transfer): a kick moves the ball, a shove a crate">>
        , obj_member<"ResetPushed", &animation::m_bResetPushed, member_help<"With PushOnContact and a looping clip: what it pushed goes back where it was each time the clip starts again (a kick drill, a demo)">>
        , obj_member<"FootLock",  &animation::m_bFootLock, member_help<"While the game runs a foot that is down and nearly still stays exactly where it landed until it lifts (what is left of a clip's skate, a warp or a matching jump does not slide it)">>
        , obj_member<"FootSteps", &animation::m_bFootSteps, member_help<"With FootLock: a planted foot the body pulls 12 cm away or turns 35 deg from steps - it lifts and re-plants under the body, one foot at a time (turning or shuffling on the spot without a clip for it)">>
        , obj_member<"LookAt",    &animation::m_LookAt, member_help<"A world point the head turns toward while LookAtWeight is above 0: the spine, neck and head share the turn, held within 70 deg either side of the body (35 up, 45 down), eased in and out">>
        , obj_member<"FollowParent", &animation::m_bFollowParent, member_help<"The character is the look of its parent entity, which something else moves (a physics body, a script): its Move is the parent's own velocity, the clip is fitted to it (motion matching, stride and orientation warping, foot lock) and it turns toward where it goes. Root motion is not applied">>
        , obj_member<"RootToVelocity", &animation::m_bRootToVelocity, member_help<"With RootMotion: the clip's travel (warped, matched) is not applied to this entity but given as RootVelocity for the game to move something with (a physics body: the body goes where the feet go). Its turn still turns this entity">>
        , obj_member<"RootVelocity", &animation::m_RootVelocity, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"RootToVelocity: this update's root motion as a world velocity (units per second)">>
        , obj_member<"Player",    &animation::m_bPlayer, member_help<"While the game runs the player drives this character: the left stick / WASD (camera-relative, from the Play view) is the Move in the world, Shift or a full stick runs; it faces where it goes. Use with RootMotion + MotionMatching (+ FootLock, Collide)">>
        , obj_member<"PlayerSpeed", &animation::m_PlayerSpeed, member_help<"Player: the walking speed at full stick (units per second)">>
        , obj_member<"PlayerRunSpeed", &animation::m_PlayerRunSpeed, member_help<"Player: the speed with Run held (Shift, or the pad's stick pushed fully)">>
        , obj_member<"LookAtWeight", &animation::m_LookAtWeight, member_help<"How much the head turns toward LookAt: 0 off (eases back to the clip's own head), 1 full">>
        , obj_member<"FullBodyIK", &animation::m_bFullBodyIK, member_help<"While the game runs, one full-body IK solve per frame replaces FootIK and FootLock: a foot that lands is pinned on the physics ground under it until it lifts (let go when the leg can no longer reach), a swinging foot is kept above the ground, only the legs and hips change, and no joint turns faster than its muscles allow from the last frame (R206-R209)">>
        , obj_member<"FootIK",    &animation::m_bFootIK, member_help<"While the game runs the feet stand on the physics ground under them (stairs, slopes, kerbs): a ray down at each foot, each foot up or down by its ground, the hips follow the lowest, planted feet tilt to the slope. Off: the clip's flat floor">>
        , obj_scope<"Springs"
            , obj_member<"From", &animation::m_SpringFrom, member_help<"The first bone of a chain that lags behind the body's motion and swings back (it and its first-child descendants: a ponytail, a tail). Empty: off">>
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
            , obj_member<"Play", &animation::m_OverlayPlay, member_help<"Change it (any new number) to start the overlay from its beginning">>
            >
        , obj_member<"EventsFired", &animation::m_nEvents, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"How many of the clip's events (markers, footsteps, contacts) fired while the game ran">>
        )
    };

    // The character as a ragdoll (ragdoll design v2 section 8): while the game runs and Active is on, its Skinned Mesh's bones are posed by the
    // bodies of its Ragdoll resource (Box3D, in the game's physics world) instead of its Animation; turned on, the bodies start at the animated
    // pose with the animation's motion; turned off, the Animation poses it again. The entity follows the root body (the hips) across the
    // ground. Outside Play nothing changes (the editor's Drop is the Ragdoll editor's)
    struct ragdoll
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "Ragdoll" };

        ragdoll_ref                     m_Ragdoll;
        bool                            m_bActive   = false;
        xlioncore::physics::ragdoll*    m_pRuntime  = nullptr;      // (while active: the physics world's; never saved, never shown)
        xlioncore::physics::ragdoll*    m_pHitShapes = nullptr;     // (while animated with Recover and ReactSpeed: its shapes as kinematic hit shapes; never saved)
        bool                            m_bHitShapesFailed = false;
        float                           m_Tracking    = 0.0f;       // R1: > 0, the joints pull toward the Animation (the gain); 0, a limp ragdoll
        bool                            m_bSupported  = true;       // R1: tracking, the root body follows the Animation (held up)
        float                           m_FeedForward = 0.3f;
        float                           m_Balance     = 0.0f;       // R2: unsupported tracking - the joints hold the body up from its feet (gravity feed-forward), times this
        bool                            m_bPhaseSync  = false;      // R135: the Animation's clock follows the body (speeds up / slows down to where the limbs are, back to normal speed)
        float                           m_RootAssist  = 0.0f;       // a capped push of the root toward the Animation's root (x body weight; 0: off) - not physical: a measured dial
        bool                            m_bWalk       = false;      // gait mode (2026-11-21): unsupported tracking - the body WALKS by its own steps where the Animation's Move asks (xanimation::gait)
        xrsc::locomotion_controller     m_Controller  = {};         // slice 1 (R132): a learned Locomotion Controller - unsupported tracking: it steers the body toward the Animation's pose
        std::uint64_t                   m_HitEventId  = 0;          // R3b': a new id = a hit (Impulse at Point) on this character: a tracking one is promoted to physics,
        xmath::fvec3                    m_HitPoint    = {};         //  takes it once (the same id again is the same event) and returns to its Animation when settled
        xmath::fvec3                    m_HitImpulse  = {};
        // push recovery stage 1 (areas/animation/plans/push_recovery_animation_led_2026-11-18.md): a shove a person can give from the
        // inspector or the console - Direction (deg about up, from the character's facing: 0 = shoved forward from behind, 90 = to its left),
        // Speed (the speed change it gives the whole body, m/s), Height (above the character's feet, m); a new Push value shoves once
        float                           m_PushDir     = 0, m_PushSpeed = 0.5f, m_PushHeight = 1.3f;
        float                           m_PushReaction = 0;     // s (recipe v1 demo): the step clip waits this long after the shove, the flinch at once; 0: steps at once
        std::uint32_t                   m_Push        = 0, m_PushSeen = 0;
        std::uint32_t                   m_LoopSeen    = 0;     // (runtime: the Animation's loop count it last restarted for - the Walking Gym)
        // R68 (animation-led recovery, stage 1): Recover on - a shove is planned (xanimation_recovery.h: sway / one step / stagger / fall) and
        // a step plays the Animation package's recovery clip for its direction (RecoverClips "F=<clip>,B=<clip>,L=<clip>,R=<clip>") instead of a
        // physical fight; a fall, or no clip for that direction, is the physical hit as before
        bool                            m_bRecover    = false;
        std::string                     m_RecoverClips;
        float                           m_ReturnBelow = 15.0f;      // deg: settled when its joints are this close to the Animation (for 0.3 s)
        bool                            m_bReflexes   = true;       // D2: a hit also plays the reflex pose (hands up toward the threat, head away) on what the body tracks
        std::string                     m_GetUpFaceDown, m_GetUpFaceUp;     // KD5: the Animation package's get-up clips by name (empty: it stays down)
        float                           m_ReactSpeed  = 0.0f;       // m/s: a solid hit on this entity or its carrier (ContactEvents on) that changes its speed this much becomes a Hit (0: off)
        float                           m_ImpactGain  = 1.0f;       // x the momentum the collision gives the carrier (from both masses), handed to the ragdoll
        std::uint64_t                   m_LastHitId   = 0;          // (runtime)
        bool                            m_bReaction   = false;      // (runtime: active because of a hit; it returns)
        bool                            m_bGettingUp  = false;      // (runtime: its get-up clip is playing)
        // KUX3 (R66): the nervous system's state, copied by the Ragdoll system each frame (plain numbers and static names: formatted only when read)
        float                           m_NvSurprise = 0, m_NvPain = 0, m_NvFall = 0, m_NvDrop = 0;
        const char*                     m_pNvBody  = "none";        // the whole-body reflex running (nervous reflex_names_v)
        const char*                     m_pNvLimbs = "none";        // the limbs' reflex running

        XPROPERTY_DEF
        ( "Ragdoll", ragdoll
        , obj_member<"Ragdoll", &ragdoll::m_Ragdoll, member_help<"The Ragdoll resource of this character's skin and skeleton: its bodies, joints and masses">>
        , obj_member<"Active",  &ragdoll::m_bActive, member_help<"While the game runs: on, the bodies pose the character (they start at the animated pose, moving as it moved); off, the Animation does">>
        , obj_member<"Tracking", &ragdoll::m_Tracking, member_help<"While Active: 0, a limp ragdoll; above 0, every joint pulls toward the Animation as it plays on (the stiffness in units of the joint's own gravity load: 30 follows closely)">>
        , obj_member<"Supported", &ragdoll::m_bSupported, member_help<"While tracking: the hips follow the Animation (held up). Off: the body must hold itself up, and falls">>
        , obj_member<"FeedForward", &ragdoll::m_FeedForward, member_help<"While tracking: how hard the joints also follow the Animation's own speed (0: the spring alone, which lags)">>
        , obj_member<"Balance", &ragdoll::m_Balance, member_help<"While tracking unsupported: the joints carry the body's weight down to its feet (each holds what is above it, as muscles do), so it stands by itself. 1: the whole weight, 0: off">>
        , obj_member<"PhaseSync", &ragdoll::m_bPhaseSync, member_help<"While tracking: the Animation follows the body in time - it slows down when the limbs lag and speeds up when they lead (0.5 to 1.5 times), always pulled back to its normal speed">>
        , obj_member<"RootAssist", &ragdoll::m_RootAssist, member_help<"While tracking unsupported: an invisible hand pushes the hips toward the Animation's, at most this many times her weight (0: off; 0.1 = 10 %). The limbs then follow the Animation more closely; the feet may slide. Not physical: keep it small">>
        , obj_member<"Walk", &ragdoll::m_bWalk, member_help<"While tracking unsupported: the body walks by its own physical steps where the Animation's Move and Face ask (it places its feet to keep its balance and holds its trunk up), instead of balancing in place. Speed, backward speed, acceleration and turning are held to what the body can do">>
        , obj_member<"Controller", &ragdoll::m_Controller, member_help<"While tracking unsupported: a LEARNED Locomotion Controller moves the body toward the Animation's pose, renewed every 0.3 s - its Ragdoll must be this one (else it says why and stays off)">>
        , obj_scope<"Hit"
            , obj_member<"EventId", &ragdoll::m_HitEventId, member_help<"A new id is a hit: Impulse (N s) at Point (world). A character with Tracking above 0 becomes physical for it, takes it once (the same id again is the same event: ignored) and returns to its Animation when settled">>
            , obj_member<"Point",   &ragdoll::m_HitPoint>
            , obj_member<"Impulse", &ragdoll::m_HitImpulse>
            , obj_member<"Reflexes", &ragdoll::m_bReflexes, member_help<"Reflexes on the body (tracking only): a hit brings the hands up toward where it came from and turns the head away; a fall (not Supported) reaches the hands for where it will land">>
            , obj_member<"ReturnBelow", &ragdoll::m_ReturnBelow, member_help<"Degrees: back to the Animation once every joint is this close to it on average for 0.3 s (2 s at most)">>
            , obj_member<"ReactSpeed", &ragdoll::m_ReactSpeed, member_help<"m/s: a solid hit on this entity or its carrier (a player's capsule; its collider needs ContactEvents) that changes its speed at least this much (from both masses) becomes a Hit by itself: a tackle, not a ball. 0: off">>
            , obj_member<"GetUpFaceDown", &ragdoll::m_GetUpFaceDown, member_help<"The clip (by name, in the Animation's package) that gets it up when it has fallen face down and come to rest: the character is laid along the body, the ragdoll hands over to the clip (blended) and it plays once. Empty: it stays down">>
            , obj_member<"GetUpFaceUp", &ragdoll::m_GetUpFaceUp, member_help<"The same, fallen on its back">>
            , obj_member<"ImpactGain", &ragdoll::m_ImpactGain, member_help<"How much of the collision's momentum reaches the body: 1 = the speed change the hit gives this side (from both masses: reduced mass x approach speed / own mass), applied to the whole ragdoll's mass">>
            >
        , obj_scope<"Push"
            , obj_member<"Direction", &ragdoll::m_PushDir, member_help<"Degrees about up, from the character's facing: 0 = shoved forward (from behind), 90 = to its left, 180 = backward">>
            , obj_member<"Speed", &ragdoll::m_PushSpeed, member_help<"m/s: the speed change the shove gives the whole body (0.3 a nudge, 0.5 a firm push, 0.9 a hard shove)">>
            , obj_member<"Reaction", &ragdoll::m_PushReaction, member_help<"s: with Recover, how long the recovery step waits after the shove (the trunk gives at once). Real people step 0.04-0.16 s after a sudden push (push mocap, I 0.45-0.3); 0: at once">>
            , obj_member<"Height", &ragdoll::m_PushHeight, member_help<"m above the character's feet where the hand lands (1.3: the chest)">>
            , obj_member<"Push", &ragdoll::m_Push, member_help<"Change it (any new number) to shove once, in Play">>
            , obj_member<"Recover", &ragdoll::m_bRecover, member_help<"On: the shove is answered by animation - a calm recovery step from the Animation package (RecoverClips), not the ragdoll fighting to stand; a shove too hard to step out of is still a fall">>
            , obj_member<"RecoverClips", &ragdoll::m_RecoverClips, member_help<"The recovery takes by the direction she is pushed toward (F, B, L, R): F1=<clip>,F2=<clip>,B=<clip>,L2=<clip>,... (a digit after the letter is only a label). A push picks the take whose own travel best fits how far off balance she is - every take also plays mirrored (an L take serves R, an F take is a second F) - at random among the near-best, never one of the last two; a big imbalance plays it a little faster. No take for that direction: the physical hit">>
            >
        , obj_member<"Reacting", +[](ragdoll& O, bool bRead, bool& V) { if (bRead) V = O.m_bReaction; }, member_flags<flags::SHOW_READONLY>>
        , obj_member<"State", +[](ragdoll& O, bool bRead, std::string& V)
            {
                if (!bRead) return;
                // (falling and down from the nervous system's percepts: a tracking ragdoll's - a limp one says Physical)
                V = !O.m_bActive ? (O.m_bGettingUp ? "Getting up" : "Animated")
                  : O.m_Tracking > 0 && O.m_NvDrop > 0.5f && O.m_NvFall < 0.15f ? "Down"
                  : O.m_Tracking > 0 && O.m_NvFall >= 0.3f ? "Falling"
                  : O.m_bReaction ? "Reacting" : "Physical";
            }, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>
            , member_help<"While the game runs, what the body is doing, for gameplay: Animated, Reacting (a hit, it will return), Falling, Down (fallen and still), Getting up (its get-up clip), Physical (active otherwise: limp or tracking)">>
        , obj_member<"Nerves", +[](ragdoll& O, bool bRead, std::string& V) { if (bRead) V = std::format("surprise {:.2f} pain {:.2f} | body: {} | limbs: {} (falling {:.1f} m/s, hips {:.0f} % down)", O.m_NvSurprise, O.m_NvPain, O.m_pNvBody, O.m_pNvLimbs, O.m_NvFall, 100 * O.m_NvDrop); }
            , member_flags<flags::SHOW_READONLY>, member_help<"While the game runs: the nervous system now - its drives, the reflex the whole body runs (the hit reaction) and the one the limbs run (catch fall), with what the limbs perceive">>
        )
    };

    // K3 runtime sockets: an entity that is a child of a character (its Parent) rides one of that character's bones - a ball in the hands,
    // a sword in a fist. Every update, after the character is posed (K0c), its Transform (relative to the parent) becomes the bone's place
    // and turn in the character's frame, then the Offset and Turn in the bone's frame; its own Scale stays. The hierarchy then draws it there
    // and gameplay reads it there the same frame. ponytail: a kinematic ride - a dynamic body on it keeps simulating (hold one with physics off)
    struct socket
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "Socket" };

        std::string                     m_Bone;                         // the bone's name in the parent's skeleton
        xmath::fvec3                    m_Offset    {0, 0, 0};          // in the bone's frame (units)
        xmath::fvec3                    m_Turn      {0, 0, 0};          // degrees about the bone's X, Y, Z
        int                             m_iBone     = -1;               // (the bone found; -1 none yet; not saved)
        const void*                     m_pSkel     = nullptr;          // (the skeleton it was found in)

        XPROPERTY_DEF
        ( "Socket", socket
        , obj_member<"Bone",   &socket::m_Bone, member_help<"The name of the parent character's bone this entity rides (a hand, the head, a socket bone). The entity must be a child of the character">>
        , obj_member<"Offset", &socket::m_Offset, member_help<"Where on the bone it sits, in the bone's own frame (units)">>
        , obj_member<"Turn",   &socket::m_Turn, member_help<"Its turn on the bone, degrees about the bone's X, Y and Z">>
        , obj_member<"BoneFound", +[](socket& S, bool bRead, int& V) { if (bRead) V = S.m_iBone; }, member_flags<flags::SHOW_READONLY, flags::DONT_SAVE>, member_help<"The bone's index in the parent's skeleton (-1: not found yet: no parent character, its skin not loaded, or no bone of that name)">>
        )
    };

    // The rows' marker and revert (member_override_state): Path names the slot and the row ("...Slots[G:s]/Parameters[G:r]..." or ".../Material").
    // The levels a row inherits through: the material (and its instances), the geometry's instance or the slot's swap, a prefab (pBase: the
    // prefab's Mesh, when this one is a prefab instance's), the entity. Overridden: the entity differs from what it inherits (from the prefab
    // when there is one). The revert goes one level up; when the prefab overrides the row too, a second choice goes past it
    inline void MeshSlotOverrideState( const xproperty::type::object& Type, void* pMesh, void* pBase, std::string_view Path, bool& bOverridden
                                     , std::vector<xproperty::settings::member_override_state_t::revert>* pChoices ) noexcept
    {
        bOverridden = false;
        const auto IndexAfter = [&](std::string_view Key, std::size_t& End) -> int
        {
            const auto At = Path.find(Key);
            if (At == std::string_view::npos) return -1;
            End = Path.find(']', At);
            return End == std::string_view::npos ? -1 : std::atoi(std::string(Path.substr(At + Key.size(), End - At - Key.size())).c_str());
        };
        std::size_t SlotEnd = 0, RowEnd = 0;
        const int iSlot = IndexAfter("Slots[G:", SlotEnd);
        // (the slots' owner: a Mesh or a Skinned Mesh)
        const bool bSkinned = &Type == xproperty::getObjectByType<skinned_mesh>();
        auto& Slots = bSkinned ? static_cast<skinned_mesh*>(pMesh)->m_Slots : static_cast<mesh*>(pMesh)->m_Slots;
        if (iSlot < 0 || std::size_t(iSlot) >= Slots.size()) return;
        auto& Slot = Slots[iSlot];
        static const mesh_slot s_None{};
        const auto* pBSlots   = pBase == nullptr ? nullptr : bSkinned ? &static_cast<const skinned_mesh*>(pBase)->m_Slots : &static_cast<const mesh*>(pBase)->m_Slots;
        const auto* pB        = pBSlots;
        const auto& BaseSlot  = pB && std::size_t(iSlot) < pB->size() ? (*pB)[iSlot] : s_None;     // (a prefab without the slot: nothing set there)
        using revert          = xproperty::settings::member_override_state_t::revert;

        if (Path.substr(SlotEnd + 1).starts_with("/Material"))
        {
            const std::string Row = std::string(Path.substr(0, SlotEnd + 1)) + "/Material";
            const auto Choice = [&](const char* pLabel, const material_instance_ref& To)
            {
                revert R{ .m_Label = pLabel, .m_Path = Row };
                R.m_Before.set<xresource::full_guid>({ .m_Instance = (Slot.m_Material.m_Instance.m_Value ? Slot.m_Material : Slot.m_Default).m_Instance, .m_Type = material_instance_ref::m_Type });
                R.m_After.set<xresource::full_guid>({ .m_Instance = To.m_Instance, .m_Type = material_instance_ref::m_Type });
                pChoices->push_back(std::move(R));
            };
            if (pB)
            {
                bOverridden = Slot.m_Material.m_Instance.m_Value != BaseSlot.m_Material.m_Instance.m_Value;
                if (!pChoices || !bOverridden) return;
                Choice("Revert to the prefab", BaseSlot.m_Material.m_Instance.m_Value ? BaseSlot.m_Material : Slot.m_Default);
                if (BaseSlot.m_Material.m_Instance.m_Value && Slot.m_Material.m_Instance.m_Value) Choice("Revert to the geometry's material instance", Slot.m_Default);
                return;
            }
            bOverridden = Slot.m_Material.m_Instance.m_Value != 0;
            if (pChoices && bOverridden) Choice("Revert to the geometry's material instance", Slot.m_Default);
            return;
        }

        const auto RowAt = Path.find("Parameters[G:");
        RowEnd = RowAt == std::string_view::npos ? std::string_view::npos : Path.find(']', RowAt);
        if (RowEnd == std::string_view::npos) return;
        const std::uint64_t RowKey = std::strtoull(std::string(Path.substr(RowAt + 13, RowEnd - RowAt - 13)).c_str(), nullptr, 10);     // (by key: "Parameters[G:key]")
        const auto* pRow = Slot.Rows().find(RowKey);
        if (pRow == nullptr) return;
        const auto& Row  = *pRow;
        const auto* pOwn = Row.Entry();
        const std::string Text = Row.getOverride();
        const auto Choice = [&](const char* pLabel, std::string To)
        {
            revert R{ .m_Label = pLabel, .m_Path = std::string(Path.substr(0, RowEnd + 1)) + "/Override" };
            R.m_Before.set<std::string>(Text);
            R.m_After.set<std::string>(std::move(To));
            pChoices->push_back(std::move(R));
        };
        const char* pToInstance = Row.m_bOrphan ? "Clear (not applied: the material has no such parameter)" : "Revert to the material instance";
        if (pB)
        {
            const std::string BaseText = mesh_param_row::FormatOverride(Row.m_Type, BaseSlot.Find(Row.m_ID, Row.m_Name));
            bOverridden = Text != BaseText;
            if (!pChoices || !bOverridden) return;
            Choice("Revert to the prefab", BaseText);
            if (!BaseText.empty() && !Text.empty()) Choice(pToInstance, {});           // (past the prefab: unless it is there already)
            return;
        }
        bOverridden = pOwn != nullptr;
        if (pChoices && bOverridden) Choice(pToInstance, {});
    }

    // One entity value of a MeshMaterial (linear; a color's alpha in W): with Override on, it replaces the material's value for this
    // entity wherever the material lets that field override a parameter (plugins/xmaterial.plugin/documentation/material_contract.md section 4)
    struct entity_value
    {
        bool    m_bOverride = false;
        float   m_X = 0, m_Y = 0, m_Z = 0, m_W = 0;

        XPROPERTY_DEF
        ( "EntityValue", entity_value
        , obj_member<"Override", &entity_value::m_bOverride, member_help<"On: this value replaces the material instance's for this entity; off: the material instance's value">>
        , obj_member<"X",        &entity_value::m_X>
        , obj_member<"Y",        &entity_value::m_Y>
        , obj_member<"Z",        &entity_value::m_Z>
        , obj_member<"W",        &entity_value::m_W>
        )
    };
    XPROPERTY_REG(entity_value)

    // What a Mesh entity draws with: per material slot a material instance replacing the geometry's own, and the entity's own values for
    // the parameters its materials open to entities (v1 schema: a Tint, two generic params). Without one: the geometry's materials with their
    // own values. The values reach the shaders through the draw's instance slot (draw::m_EntityParams)
    struct mesh_material
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "MeshMaterial" };

        std::vector<material_instance_ref>  m_Slots;        // per material slot of the geometry; an empty entry (or a missing slot): the geometry's own
        entity_value                        m_Tint      { .m_X = 1, .m_Y = 1, .m_Z = 1, .m_W = 1 };
        entity_value                        m_Param0, m_Param1;

        XPROPERTY_DEF
        ( "MeshMaterial", mesh_material
        , obj_member<"Slots",  &mesh_material::m_Slots,  member_help<"Material instances per material slot of the Mesh's geometry, replacing the geometry's own (leave an entry empty to keep it)">>
        , obj_member<"Tint",   &mesh_material::m_Tint,   member_help<"The entity's tint (linear rgba): replaces the parameter its materials expose as the entity Tint">>
        , obj_member<"Param0", &mesh_material::m_Param0, member_help<"The entity's first generic value: replaces the parameter its materials expose as entity Param0">>
        , obj_member<"Param1", &mesh_material::m_Param1, member_help<"The entity's second generic value: replaces the parameter its materials expose as entity Param1">>
        )

        entity_params Params() const noexcept
        {
            entity_params P;
            const auto Field = [&](const entity_value& V, std::uint32_t Bit, xmath::fvec4& Out) { if (V.m_bOverride) { P.m_Mask |= Bit; Out = { V.m_X, V.m_Y, V.m_Z, V.m_W }; } };
            Field(m_Tint,   entity_params::TINT,   P.m_Tint);
            Field(m_Param0, entity_params::PARAM0, P.m_Param0);
            Field(m_Param1, entity_params::PARAM1, P.m_Param1);
            return P;
        }
    };

    // Old files' material data into the Mesh's own slots (Override Materials on): the swaps of its deprecated Materials list and of the
    // MeshMaterial (which won per slot), and the MeshMaterial's entity values (Tint, Param0, Param1) as overrides of the parameter each slot's
    // material lets that field replace (its manifest's entity field; none: the value never reached that material, nothing to keep). The old data
    // is emptied, so the MeshMaterial draws nothing twice until the editor removes it. Whether it has old data at all: HasOldMaterials.
    // False (nothing changed) while the geometry or a material the values need is not loaded.
    inline bool HasOldMaterials( const mesh& Mesh, const mesh_material* pOld ) noexcept
    {
        return pOld || !Mesh.m_Materials.empty();
    }
    inline bool UpgradeOldMaterials( mesh& Mesh, mesh_material* pOld ) noexcept
    {
        using namespace xlioncore::resources;
        if (!HasOldMaterials(Mesh, pOld)) return false;
        auto* pGeom = Mesh.m_Geom.empty() ? nullptr : static_cast<xgeom_static::xgpu::geom*>(GetResource(geom_static_type_guid_v.m_Value, Mesh.m_Geom.m_Instance.m_Value));
        if (pGeom == nullptr) return false;
        const auto Defaults = pGeom->getDefaultMaterialInstances();
        const auto SwapOf = [&](std::size_t i) -> const material_instance_ref*
        {
            if (pOld && i < pOld->m_Slots.size() && pOld->m_Slots[i].m_Instance.m_Value) return &pOld->m_Slots[i];
            if (i < Mesh.m_Materials.size() && Mesh.m_Materials[i].m_Instance.m_Value) return &Mesh.m_Materials[i];
            return nullptr;
        };
        const entity_value* Values[] = { pOld ? &pOld->m_Tint : nullptr, pOld ? &pOld->m_Param0 : nullptr, pOld ? &pOld->m_Param1 : nullptr };     // entity_field TINT, PARAM0, PARAM1
        const bool bValues = std::ranges::any_of(Values, [](const entity_value* p) { return p && p->m_bOverride; });

        // The materials the values go to, all loaded first (a half-done conversion would be saved half done)
        std::vector<const xmaterial::rt*> Mats(Defaults.size(), nullptr);
        if (bValues)
            for (std::size_t i = 0; i < Defaults.size(); ++i)
            {
                const auto* pSwap = SwapOf(i);
                const std::uint64_t MI = pSwap ? pSwap->m_Instance.m_Value : Defaults[i].m_Instance.m_Value;
                auto* pMI = MI ? static_cast<xmaterial_instance::rt*>(GetResource(material_instance_type_guid_v.m_Value, MI)) : nullptr;
                Mats[i]   = pMI ? static_cast<const xmaterial::rt*>(GetResource(material_type_guid_v.m_Value, pMI->m_MaterialRef.m_Instance.m_Value)) : nullptr;
                if (Mats[i] == nullptr) return false;
            }

        auto& Slots = Mesh.Slots();
        for (std::size_t i = 0; i < Slots.size() && i < Defaults.size(); ++i)
        {
            if (const auto* pSwap = SwapOf(i)) Slots[i].m_Material = *pSwap;
            if (!bValues) continue;
            for (int f = 0; f < 3; ++f)
            {
                if (Values[f] == nullptr || !Values[f]->m_bOverride) continue;
                for (const auto& Info : Mats[i]->getParams())
                {
                    if (Info.m_EntityField != f + 1 || xmaterial::param_type(Info.m_Type) == xmaterial::param_type::TEXTURE) continue;
                    auto& P = Slots[i].Set(Info.m_ID, Info.m_Name);
                    P.m_X = Values[f]->m_X; P.m_Y = Values[f]->m_Y; P.m_Z = Values[f]->m_Z; P.m_W = Values[f]->m_W;
                }
            }
        }
        Mesh.m_bOverrideMaterials = true;
        Mesh.m_Materials.clear();
        if (pOld) *pOld = mesh_material{ .m_Tint = {} };
        return true;
    }

    // The directional light: it shines along the entity's -Y; one per level (the first one found)
    struct light_sun
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "LightSun" };

        xmath::fvec3    m_Color         = xmath::fvec3::fromOne();
        float           m_Intensity     = 3.0f;
        bool            m_bCastShadows  = true;
        float           m_ShadowTileSize = 4.0f;           // world size of a level-0 shadow tile; the clipmap levels double it
        bool            m_bGI           = true;             // in the GI's lights (its bounce); off: direct light only
        float           m_SourceAngle   = 0.4f;             // the sun's disc, degrees across (scene's sun_light::m_SourceAngle; Tomas' choice 0.4, the real sun 0.53): contact-hardening
        float           m_ShadowDetailDistance = 2.0f;      // how many times farther each shadow level keeps its detail (Tomas' choice: 2) (scene's sun_light::m_ShadowDetailDistance)
        float           m_ShadowLevelBlend = 0.95f;         // the share of a shadow level that cross-fades into the next (Tomas' choice: the longest, 0.95) (scene's sun_light::m_ShadowLevelBlend)

        XPROPERTY_DEF
        ( "LightSun", light_sun
        , obj_member<"Color",          &light_sun::m_Color>
        , obj_member<"Intensity",      &light_sun::m_Intensity>
        , obj_member<"CastShadows",    &light_sun::m_bCastShadows>
        , obj_member<"ShadowTileSize", &light_sun::m_ShadowTileSize, member_help<"World size of the finest shadow tile: smaller is sharper near the camera">>
        , obj_member<"GI",             &light_sun::m_bGI, member_help<"Bounce light (global illumination). Off: direct light only, no bounce and no GI cost - for short-lived or fast lights such as bullets">>
        , obj_member<"ShadowLevelBlend", &light_sun::m_ShadowLevelBlend, member_help<"How long the blend between two shadow levels is: the share of a level over which it fades smoothly into the next (longer: no visible switch while moving; the shadow softens over more of the distance)">>
        , obj_member<"ShadowDetailDistance", &light_sun::m_ShadowDetailDistance, member_help<"How far the sharp shadow levels reach: each level switches to the next coarser one this many times farther away (more shadow pages to render and keep). 1: the minimum detail">>
        , obj_member<"SourceAngle",    &light_sun::m_SourceAngle, member_ui<float>::scroll_bar<0.0f, 10.0f>, member_help<"The sun's disc, degrees across (the real sun: about 0.53). Shadows are sharp where the caster touches the ground and soften with the distance to it; 0: hard shadows">>
        )
    };

    // A point light at the entity's position
    struct light_point
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "LightPoint" };

        xmath::fvec3    m_Color         = xmath::fvec3::fromOne();
        float           m_Intensity     = 4.0f;
        float           m_Radius        = 8.0f;
        bool            m_bCastShadows  = true;
        bool            m_bGI           = true;             // in the GI's lights (its bounce); off: direct light only
        float           m_SourceRadius  = 0.0f;             // the emitter's size (world units): contact-hardening shadows; 0: hard

        XPROPERTY_DEF
        ( "LightPoint", light_point
        , obj_member<"Color",       &light_point::m_Color>
        , obj_member<"Intensity",   &light_point::m_Intensity>
        , obj_member<"Radius",      &light_point::m_Radius, member_help<"No light at and beyond this distance">>
        , obj_member<"CastShadows", &light_point::m_bCastShadows>
        , obj_member<"GI",          &light_point::m_bGI, member_help<"Bounce light (global illumination). Off: direct light only, no bounce and no GI cost - for short-lived or fast lights such as bullets">>
        , obj_member<"SourceRadius", &light_point::m_SourceRadius, member_ui<float>::scroll_bar<0.0f, 1.0f>, member_help<"The size of the emitter (a bulb, a flame), in world units. Shadows are sharp where the caster touches the surface and soften with the distance to it; 0: hard shadows">>
        )
    };

    // A reflection probe at the entity's position (scene::reflection_probe): the renderer captures the scene around it - static and
    // moving objects alike - and surfaces in its box reflect it, box-projected, by roughness (the rough reflections; the traced ones
    // serve the sharp: Environment's ReflectionMaxRoughness). Captured nearest to the camera first, a few faces a frame, again when
    // a light reaching it, an object in its box or the sky changes (Unreal's runtime captures: research/reflection_probes_competitors.md)
    struct reflection_probe_component
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "ReflectionProbe" };

        xmath::fvec3    m_Extents       = { 5, 5, 5 };      // half the box (world units, around the entity): its influence and its parallax
        float           m_Blend         = 0.1f;             // the box's faces fade it over this distance (1 m left a room's spheres' lower metre to the flat ambient: black; Unreal's box transition is ~1 cm) (1 m left the lower metre of a room's spheres to the flat ambient: black; Unreal's box transition is ~1 cm)

        XPROPERTY_DEF
        ( "ReflectionProbe", reflection_probe_component
        , obj_member<"Extents", &reflection_probe_component::m_Extents, member_help<"Half the size of its box, around the entity: the surfaces inside reflect this probe, projected onto the box (a room's walls: the box fitted to them)">>
        , obj_member<"Blend",   &reflection_probe_component::m_Blend, member_help<"The box's faces fade the probe out over this distance (world units): no seam where two probes meet">>
        )
    };

    // A spot light at the entity's position, looking along its -Y
    struct light_spot
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "LightSpot" };

        xmath::fvec3    m_Color         = xmath::fvec3::fromOne();
        float           m_Intensity     = 4.0f;
        float           m_Radius        = 10.0f;
        float           m_InnerAngle    = 0.4f;            // radians from the axis: full light inside
        float           m_OuterAngle    = 0.6f;            // radians: no light outside (shadowed up to about 1.45)
        bool            m_bCastShadows  = true;
        bool            m_bGI           = true;             // in the GI's lights (its bounce); off: direct light only
        float           m_SourceRadius  = 0.0f;             // the emitter's size (world units): contact-hardening shadows; 0: hard

        XPROPERTY_DEF
        ( "LightSpot", light_spot
        , obj_member<"Color",       &light_spot::m_Color>
        , obj_member<"Intensity",   &light_spot::m_Intensity>
        , obj_member<"Radius",      &light_spot::m_Radius>
        , obj_member<"InnerAngle",  &light_spot::m_InnerAngle, member_help<"Radians from the axis inside which the light is full">>
        , obj_member<"OuterAngle",  &light_spot::m_OuterAngle, member_help<"Radians from the axis beyond which there is no light (its shadow reaches up to about 1.45)">>
        , obj_member<"CastShadows", &light_spot::m_bCastShadows>
        , obj_member<"GI",          &light_spot::m_bGI, member_help<"Bounce light (global illumination). Off: direct light only, no bounce and no GI cost - for short-lived or fast lights such as bullets">>
        , obj_member<"SourceRadius", &light_spot::m_SourceRadius, member_ui<float>::scroll_bar<0.0f, 1.0f>, member_help<"The size of the emitter (a bulb, a lens), in world units. Shadows are sharp where the caster touches the surface and soften with the distance to it; 0: hard shadows">>
        )
    };

    static constexpr auto gi_debug_v = std::array
    { xproperty::settings::enum_item("NONE",    gi_debug::NONE)
    , xproperty::settings::enum_item("SURFELS", gi_debug::SURFELS)
    , xproperty::settings::enum_item("LIGHT",   gi_debug::LIGHT)
    , xproperty::settings::enum_item("SURFACE_COLOR", gi_debug::SURFACE_COLOR)
    , xproperty::settings::enum_item("COVERAGE", gi_debug::COVERAGE)
    };

    // The level's sky, ambient and diffuse GI (one per level: the first one found; without one: a dim flat ambient)
    struct environment
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "Environment" };

        xmath::fvec3    m_SkyZenith     { 0.20f, 0.40f, 0.85f };
        xmath::fvec3    m_SkyHorizon    { 0.70f, 0.78f, 0.90f };
        xmath::fvec3    m_SkyGround     { 0.22f, 0.20f, 0.18f };
        float           m_SkyIntensity  = 0.3f;            // 0: no sky (the flat ambient lights instead)
        texture_ref     m_SkyCubemap;                       // (Tomas 2026-11-14) a cube texture as the sky in place of the gradient (scene::sky::m_pCubemap); none: the gradient
        xmath::fvec3    m_Ambient       { 0.03f, 0.03f, 0.04f };
        bool            m_bGI           = false;           // surfel GI: the meshes with surfels (baked by their GeomStatic compiler) are lit by it
        int             m_GIRayBudget   = 16384;
        bool            m_bGIPerPixel   = true;            // near, every pixel reads the surfels (no extra vertices needed); off: the vertices only
        bool            m_bGIHalfRes    = true;            // that read at half resolution, upsampled (a quarter of the reads; its pass draws in indirect runs)
        gi_debug        m_GIDebug       = gi_debug::NONE;
        float           m_GIEmissiveScale = 100.0f;         // self-illumination as lights: their emission x this, for the GI
        bool            m_bGIEmitterLights = false;         // the emissive surfaces as lights: their direct light by lighting (contact, highlights), the GI keeps their bounces
        int             m_GIRaysPerSurfel = 8;              // rays per surfel update
        int             m_GIFilterPasses  = 4;              // the GI light's spatial filter passes (smoother with more)
        bool            m_bGIMoments      = true;           // the reads' depth-moment visibility test
        float           m_ReflectionMaxRoughness = 0.3f;    // (2026-11-06: on by default - D2, everything on as a shipped game) traced reflections (they need the GI): the receivers up to this roughness; 0: off (the probes)
        bool            m_bReflectionScreen  = false;       // the screen trace (SSR) over the probes: what is on screen reflected where it is
        bool            m_bReflectionFloor   = false;       // a floor is a planar receiver: the scene mirrored in it (exact reflections)
        bool            m_bReflectionFloorAuto = true;      // that floor: the one under the camera (else at m_ReflectionFloorY)
        float           m_ReflectionFloorY   = 0.0f;
        bool            m_bReflectionDebug   = false;       // every lit pixel shows only its environment / reflection specular
        float           m_ReflectionTextureMaxRoughness = 0.3f;     // the receivers up to this roughness see the hits' own material (textures)
        float           m_ReflectionTextureMinReflectance = 0.6f;   // ... when their reflection shows at least this much (visible reflectance x sharpness)
        // The post chain's settings (scene::post_settings; render graph P6: they were constants in SetEnvironment - now the Level's own,
        // the defaults those constants). The chain reads them by name (scene.post.*, xlionrender_post_graph.h) and clamps to its ranges
        float           m_Bloom          = 0.2f;
        float           m_BloomThreshold = 0.99f;
        float           m_BloomKnee      = 0.5f;
        float           m_BloomSpread    = 0.7f;
        bool            m_bAutoExposure  = true;
        float           m_ExposureKey    = 0.115f;
        float           m_ExposureRate   = 1.5f;
        float           m_ExposureMin    = 0.03f;
        float           m_ExposureMax    = 30.0f;
        bool            m_bTAA           = true;
        float           m_TAABlend       = 0.1f;
        render_graph_ref m_RenderGraph;                     // the post chain (xrender_graph.plugin's RenderGraph resource); none: the built-in chain

        XPROPERTY_DEF
        ( "Environment", environment
        , obj_member<"SkyZenith",    &environment::m_SkyZenith>
        , obj_member<"SkyHorizon",   &environment::m_SkyHorizon>
        , obj_member<"SkyGround",    &environment::m_SkyGround>
        , obj_member<"SkyIntensity", &environment::m_SkyIntensity, member_help<"0 turns the sky off: the flat ambient lights the scene instead">>
        , obj_member<"SkyCubemap",   &environment::m_SkyCubemap,   member_help<"A cube texture as the sky (the background, its light, the GI and the reflections), scaled by SkyIntensity. None: the Zenith / Horizon / Ground gradient">>
        , obj_member<"Ambient",      &environment::m_Ambient>
        , obj_member<"GI",           &environment::m_bGI,         member_help<"Diffuse global illumination (surfels): bounce light from every mesh that has surfels">>
        , obj_member<"GIRayBudget",  &environment::m_GIRayBudget, member_help<"Rays traced per frame for the GI: more converges faster, costs more CPU">>
        , obj_member<"GIRaysPerSurfel", &environment::m_GIRaysPerSurfel, member_help<"Rays each surfel casts per update, spread evenly over its hemisphere: more is less noise (blotches on fine geometry), but the ray budget then updates fewer surfels per frame (raise GIRayBudget with it)">>
        , obj_member<"GIMoments", &environment::m_bGIMoments, member_help<"The GI reads' visibility test (each surfel's depth moments: a surfel hidden from the point is faded). Off: only the plane test - more light leaks, but no blotches from it (a diagnostic)">>
        , obj_member<"GIFilterPasses", &environment::m_GIFilterPasses, member_help<"How many times the GI light is blended with the neighboring surfels' before it is shown: more is smoother (blotches fade, contrast too); 0: none. The solve itself is not filtered">>
        , obj_member<"GIEmissiveScale", &environment::m_GIEmissiveScale, member_help<"Self-illuminated materials light the scene through the GI with their emission times this (0: they light nothing; their own look does not change)">>
        , obj_member<"GIEmitterLights", &environment::m_bGIEmitterLights, member_help<"Self-illuminated surfaces as lights: their direct light shaded per pixel by the lighting (sharp contact, highlights, shadowed by the screen trace and the GI's geometry), the GI keeps only their bounces. Off: the GI alone lights with them (soft, its surfels' resolution)">>
        , obj_member<"GIDebug",      &environment::m_GIDebug, member_enum_span<gi_debug_v>, member_help<"SURFELS: every pixel in the color of the surfel it reads most (black: no surfel reaches it); LIGHT: the GI light alone; SURFACE_COLOR: the surface color of the surfel each pixel reads most (the material capture: what the GI bounces); COVERAGE: which read lights each pixel - green its own surfels (per pixel), blue the vertices' (per pixel unsupported there), magenta none (no GI there: the ambient as without GI)">>
        , obj_member<"GIPerPixel",   &environment::m_bGIPerPixel, member_help<"Near meshes read the GI per pixel (a mesh needs no extra vertices for it); off: per vertex only (cheaper, needs dense meshes)">>
        , obj_member<"GIHalfRes",    &environment::m_bGIHalfRes, member_help<"The per-pixel GI read at half resolution, upsampled by depth and normal: a quarter of the reads (opaque surfaces; not in the GI debug views)">>
        , obj_member<"ReflectionMaxRoughness", &environment::m_ReflectionMaxRoughness, member_help<"Traced reflections (they need the GI): surfaces up to this roughness reflect the scene - a ray a pixel through the GI's geometry, its hit lit by the GI's model - instead of the reflection probes (from half of it they fade back to the probes). 0: off">>
        , obj_member<"ReflectionScreen", &environment::m_bReflectionScreen, member_help<"Screen-space reflections over the reflection probes: what is on screen (characters, moving things, nearby objects) is reflected where it really is, at every roughness; what is off screen or hidden keeps the probes' reflection. Needs no GI">>
        , obj_member<"ReflectionFloor",  &environment::m_bReflectionFloor, member_help<"The floor at ReflectionFloorY is a mirror plane: the scene is drawn mirrored in it (everything on screen, characters included) and the floor reflects that image (with ReflectionMaxRoughness above 0)">>
        , obj_member<"ReflectionFloorAuto", &environment::m_bReflectionFloorAuto, member_help<"The reflecting floor is the one under the camera (found every frame); off: the floor at ReflectionFloorY">>
        , obj_member<"ReflectionFloorY", &environment::m_ReflectionFloorY, member_help<"The height of the reflecting floor (world Y), when ReflectionFloorAuto is off">>
        , obj_member<"ReflectionTextureMaxRoughness", &environment::m_ReflectionTextureMaxRoughness, member_help<"Traced reflections on surfaces up to this roughness show what they hit with its material's own textures (each hit shaded by its material: costs more with more materials hit); rougher ones show its captured color (blended over the last quarter). 0: none">>
        , obj_member<"ReflectionTextureMinReflectance", &environment::m_ReflectionTextureMinReflectance, member_help<"Hits are shaded by their material only where the reflection shows: the surface's visible reflectance (its F0 through the view angle) times its sharpness at least this (1: mirrors and polished metals only; lower: more surfaces, more cost). A white dielectric reflects about 4%: its reflection keeps the captured color">>
        , obj_member<"ReflectionDebug",  &environment::m_bReflectionDebug, member_help<"Every lit pixel shows only its environment / reflection specular (what the probes or the traced reflections give it)">>
        , obj_member<"Bloom",          &environment::m_Bloom,          member_help<"How much of what is too bright for the eye is added, blurred (0: off; the post chain takes 0 .. 1)">>
        , obj_member<"BloomThreshold", &environment::m_BloomThreshold, member_help<"Only exposed light above this blooms: 1 is white, 0.18 middle grey. What is under it stays sharp (0 .. 16)">>
        , obj_member<"BloomKnee",      &environment::m_BloomKnee,      member_help<"How softly the bloom starts around its threshold (0 .. 4)">>
        , obj_member<"BloomSpread",    &environment::m_BloomSpread,    member_help<"0 tight around the light .. 1 wide (the weight of each wider level)">>
        , obj_member<"AutoExposure",   &environment::m_bAutoExposure,  member_help<"The exposure follows the light, as an eye adapts; off: Exposure alone">>
        , obj_member<"ExposureKey",    &environment::m_ExposureKey,    member_help<"What the metered light is brought to: higher is brighter (0.001 .. 10)">>
        , obj_member<"ExposureRate",   &environment::m_ExposureRate,   member_help<"How fast the eye adapts (per second; 0 .. 20)">>
        , obj_member<"ExposureMin",    &environment::m_ExposureMin,    member_help<"The least the auto exposure multiplies the light by">>
        , obj_member<"ExposureMax",    &environment::m_ExposureMax,    member_help<"The most the auto exposure multiplies the light by">>
        , obj_member<"TAA",            &environment::m_bTAA,           member_help<"Temporal antialiasing: the view jitters a sub-pixel a frame and the frames are blended (off while path tracing)">>
        , obj_member<"RenderGraph",    &environment::m_RenderGraph,    member_help<"The post chain: a RenderGraph resource (its nodes in order, each on or bypassed, and their parameters). None: the built-in chain (TAA, bloom, exposure, tone map)">>
        , obj_member<"TAABlend",       &environment::m_TAABlend,       member_help<"This frame's share over the history: lower is smoother, higher reacts faster (0.01 .. 1)">>
        )
    };

    // The sky drawn as the background (Tomas 2026-11-14: the dome an entity of its own; the global cube map - Environment's SkyCubemap - lights
    // the scene). Its cube map empty: the global one; else its own, seen only (the lighting stays the global's). One per level: the first found
    struct sky_dome
    {
        constexpr static auto typedef_v = xecs::component::type::data{ .m_pName = "SkyDome" };

        texture_ref     m_Cubemap;                          // none: the Environment's SkyCubemap
        float           m_Intensity     = 1.0f;             // times the Environment's SkyIntensity

        XPROPERTY_DEF
        ( "SkyDome", sky_dome
        , obj_member<"Cubemap",   &sky_dome::m_Cubemap,   member_help<"The cube texture drawn as the sky behind everything. None (recommended): the Environment's SkyCubemap, the one that lights the scene. Set it only on purpose: this map is seen only - the lighting, the GI and the reflections keep the Environment's, so mirrors and puddles will show a different sky than the one behind them">>
        , obj_member<"Intensity", &sky_dome::m_Intensity, member_help<"Its brightness, times the Environment's SkyIntensity">>
        )
    };

    // After the Primitive (50) and the Text
    XSCRIPT_REGISTER_COMPONENT(sky_dome,    "Rendering", 61)
    XSCRIPT_REGISTER_COMPONENT(mesh,        "Rendering", 52)
    XSCRIPT_REGISTER_COMPONENT(light_sun,   "Rendering", 53)
    XSCRIPT_REGISTER_COMPONENT(light_point, "Rendering", 54)
    XSCRIPT_REGISTER_COMPONENT(light_spot,  "Rendering", 55)
    XSCRIPT_REGISTER_COMPONENT(environment, "Rendering", 56)
    XSCRIPT_REGISTER_COMPONENT(skinned_mesh, "Rendering", 58)
    XSCRIPT_REGISTER_COMPONENT(animation,   "Rendering", 59)
    XSCRIPT_REGISTER_COMPONENT(ragdoll,     "Rendering", 62)
    XSCRIPT_REGISTER_COMPONENT(socket,      "Rendering", 63)
    XSCRIPT_REGISTER_COMPONENT(reflection_probe_component, "Rendering", 60)
    XSCRIPT_REGISTER_COMPONENT(mesh_material, "Deprecated", 57)     // (old files: the editor moves it into the Mesh, UpgradeOldMaterials; not offered to add)
}

#endif

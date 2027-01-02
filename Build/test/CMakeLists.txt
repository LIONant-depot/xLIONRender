cmake_minimum_required(VERSION 3.20)
project(xLIONRender_tests LANGUAGES CXX)

# Tests for the new renderer (src/ minus the old editor renderer and ecs/). Builds against the working trees next
# to this depot (<root>/dependencies/xGPU, xmath, xprim_geom) so unpushed xGPU changes are tested too.
#   cmake -S Build/test -B Build/test/vs2022 -G "Visual Studio 17 2022" -A x64
#   cmake --build Build/test/vs2022 --config Debug && ctest --test-dir Build/test/vs2022 -C Debug
get_filename_component(XLIONRENDER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
get_filename_component(XLION_ROOT_DEFAULT "${XLIONRENDER_DIR}/../.." ABSOLUTE)
set(XLION_ROOT "${XLION_ROOT_DEFAULT}" CACHE PATH "Folder whose dependencies/ holds xGPU, xmath, xprim_geom")

if(NOT DEFINED ENV{VULKAN_SDK})
  message(FATAL_ERROR "VULKAN_SDK is not set")
endif()
set(VULKAN_SDK "$ENV{VULKAN_SDK}")
set(GLSLC "${VULKAN_SDK}/Bin/glslc.exe")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(SHADER_DIR "${XLIONRENDER_DIR}/src/shaders")
set(SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/sprv_shaders_h")
set(SHADER_HEADERS)
foreach(PAIR xlionrender_test_storage_comp:compute xlionrender_test_storage3d_comp:compute xlionrender_test_storage3d_read_comp:compute xlionrender_test_chase_comp:compute xlionrender_test_storage_read_comp:compute xlionrender_gi_cast_comp:compute xlionrender_ao_comp:compute xlionrender_refl_trace_comp:compute xlionrender_refl_denoise_comp:compute xlionrender_refl_ssr_comp:compute xlionrender_refl_hits_comp:compute xlionrender_refl_planar_mips_comp:compute xlionrender_gi_links_comp:compute xlionrender_gi_solve_comp:compute xlionrender_gi_ghosts_comp:compute xlionrender_gi_probes_comp:compute xlionrender_gi_clip_comp:compute xlionrender_gi_ref_comp:compute xlionrender_gi_ref_chars_comp:compute xlionrender_gi_vox16_comp:compute xlionrender_gi_vox_chars_comp:compute xlionrender_gi_body_bench_comp:compute xlionrender_gi_vox_comp:compute xlionrender_gi_brick_comp:compute xlionrender_gi_brick_check_comp:compute xlionrender_gi_surfel_pass_comp:compute xlionrender_gi_scatter_comp:compute xlionrender_gi_commit_comp:compute xlionrender_gi_ops_comp:compute xlionrender_gi_filter_comp:compute xlionrender_gi_expand_comp:compute xlionrender_gi_means_comp:compute xlionrender_gi_cube_comp:compute xlionrender_gi_migrate_comp:compute xlionrender_gi_readback_comp:compute xlionrender_cull_comp:compute xlionrender_hiz_comp:compute xlionrender_vsm_request_comp:compute xlionrender_vsm_bounds_comp:compute xlionrender_shadow_pairs_comp:compute xlionrender_local_request_comp:compute xlionrender_light_cells_comp:compute xlionrender_tail_screen_frag:fragment xlionrender_sun_mask_frag:fragment xlionrender_air_frag:fragment xlionrender_air_sum_comp:compute xlionrender_air_far_comp:compute xlionrender_tail_from_sharp_frag:fragment xlionrender_tail_denoise_comp:compute xlionrender_shadow_pairs_vert:vertex xlionrender_shadow_skin_pages_vert:vertex xlionrender_shadow_pairs_cut_vert:vertex xlionrender_forward_vert:vertex xlionrender_forward_standard_frag:fragment xlionrender_fullscreen_vert:vertex
             xlionrender_tonemap_frag:fragment xlionrender_post_comp:compute xlionrender_world_sdf_comp:compute xlionrender_contact_comp:compute xlionrender_skin_comp:compute xlionrender_noise_lags_comp:compute xlionrender_gi_denoise_comp:compute xlionrender_gi_publish_comp:compute xlionrender_heat_comp:compute xlionrender_light_tiles_comp:compute xlionrender_taa_comp:compute xlionrender_blit_frag:fragment xlionrender_debug_view_frag:fragment xlionrender_default_material_frag:fragment xlionrender_depth_frag:fragment xlionrender_gprepass_frag:fragment xlionrender_gprepass_tile_frag:fragment xlionrender_gi_gather_vert:vertex xlionrender_gi_classify_frag:fragment xlionrender_tile_classify_frag:fragment xlionrender_tile_vert:vertex xlionrender_gi_gather_frag:fragment xlionrender_clear_depth_vert:vertex xlionrender_geom_standard_frag:fragment xlionrender_standin_frag:fragment xlionrender_standin_tile_frag:fragment xlionrender_env_sky_frag:fragment xlionrender_env_prefilter_frag:fragment xlionrender_env_dfg_frag:fragment xlionrender_env_downsample_frag:fragment xlionrender_env_cube_to_oct_frag:fragment xlionrender_env_cubemap_frag:fragment xlionrender_sky_background_frag:fragment xlionrender_outline_mask_frag:fragment xlionrender_outline_composite_frag:fragment xlionrender_static_geom_vert:vertex xlionrender_static_geom_gi_vert:vertex xlionrender_static_geom_gi_records_vert:vertex xlionrender_skin_geom_vert:vertex xlionrender_gi_capture_vert:vertex)
  string(REPLACE ":" ";" PAIR ${PAIR})
  list(GET PAIR 0 NAME)
  list(GET PAIR 1 STAGE)
  set(OUT "${SHADER_OUT_DIR}/${NAME}.h")
  file(GLOB SHADER_LIBRARY "${SHADER_DIR}/*")    # includes: any change rebuilds every shader (there are few)
  add_custom_command(OUTPUT ${OUT}
    COMMAND ${GLSLC} -fshader-stage=${STAGE} --target-env=vulkan1.2 -I "${SHADER_DIR}" "${SHADER_DIR}/${NAME}.glsl" -mfmt=num -o ${OUT}
    DEPENDS ${SHADER_LIBRARY}
    COMMENT "glslc ${NAME}")
  list(APPEND SHADER_HEADERS ${OUT})
endforeach()
# The built-in lit fragment shaders' G-buffer variants (XLION_GBUFFER_OUTPUT): <name>_gbuffer.h
foreach(NAME xlionrender_forward_standard_frag xlionrender_geom_standard_frag xlionrender_default_material_frag)
  set(OUT "${SHADER_OUT_DIR}/${NAME}_gbuffer.h")
  file(GLOB SHADER_LIBRARY "${SHADER_DIR}/*")
  add_custom_command(OUTPUT ${OUT}
    COMMAND ${GLSLC} -fshader-stage=fragment --target-env=vulkan1.2 -DXLION_GBUFFER_OUTPUT -I "${SHADER_DIR}" "${SHADER_DIR}/${NAME}.glsl" -mfmt=num -o ${OUT}
    DEPENDS ${SHADER_LIBRARY}
    COMMENT "glslc ${NAME} (G-buffer variant)")
  list(APPEND SHADER_HEADERS ${OUT})
endforeach()
# Non-clustered GI surfel pass: runtime-selected when the device lacks VK_SUBGROUP_FEATURE_CLUSTERED_BIT
set(OUT "${SHADER_OUT_DIR}/xlionrender_gi_surfel_pass_comp_noclustered.h")
file(GLOB SHADER_LIBRARY "${SHADER_DIR}/*")
add_custom_command(OUTPUT ${OUT}
  COMMAND ${GLSLC} -fshader-stage=compute --target-env=vulkan1.2 -DGI_NO_CLUSTERED -I "${SHADER_DIR}" "${SHADER_DIR}/xlionrender_gi_surfel_pass_comp.glsl" -mfmt=num -o ${OUT}
  DEPENDS ${SHADER_LIBRARY}
  COMMENT "glslc xlionrender_gi_surfel_pass_comp (no clustered subgroups)")
list(APPEND SHADER_HEADERS ${OUT})
# The GI gather reading the GI bricks (XLION_GI_BRICKS, B1): runtime-selected
set(OUT "${SHADER_OUT_DIR}/xlionrender_gi_gather_frag_bricks.h")
add_custom_command(OUTPUT ${OUT}
  COMMAND ${GLSLC} -fshader-stage=fragment --target-env=vulkan1.2 -DXLION_GI_BRICKS -I "${SHADER_DIR}" "${SHADER_DIR}/xlionrender_gi_gather_frag.glsl" -mfmt=num -o ${OUT}
  DEPENDS ${SHADER_LIBRARY}
  COMMENT "glslc xlionrender_gi_gather_frag (the GI bricks: XLION_GI_BRICKS)")
list(APPEND SHADER_HEADERS ${OUT})
# The GI gather timed (XLION_HEAT): runtime-selected, needs VK_KHR_shader_clock
set(OUT "${SHADER_OUT_DIR}/xlionrender_gi_gather_frag_heat.h")
add_custom_command(OUTPUT ${OUT}
  COMMAND ${GLSLC} -fshader-stage=fragment --target-env=vulkan1.2 -DXLION_HEAT -I "${SHADER_DIR}" "${SHADER_DIR}/xlionrender_gi_gather_frag.glsl" -mfmt=num -o ${OUT}
  DEPENDS ${SHADER_LIBRARY}
  COMMENT "glslc xlionrender_gi_gather_frag (timed: XLION_HEAT)")
list(APPEND SHADER_HEADERS ${OUT})

# Test-only shaders (src/tests/shaders), compiled against the same shader library
set(TEST_SHADER_DIR "${XLIONRENDER_DIR}/src/tests/shaders")
foreach(PAIR xlionrender_test_material_frag:fragment xlionrender_test_albedo_frag:fragment xlionrender_test_normal_frag:fragment xlionrender_test_cutout_frag:fragment xlionrender_test_stripes_frag:fragment xlionrender_test_params_frag:fragment xlionrender_test_entity_frag:fragment xlionrender_test_vertcolor_frag:fragment xlionrender_test_uv1_frag:fragment xlionrender_test_table_frag:fragment xlionrender_test_table_bindless_frag:fragment)
  string(REPLACE ":" ";" PAIR ${PAIR})
  list(GET PAIR 0 NAME)
  list(GET PAIR 1 STAGE)
  set(OUT "${SHADER_OUT_DIR}/${NAME}.h")
  add_custom_command(OUTPUT ${OUT}
    COMMAND ${GLSLC} -fshader-stage=${STAGE} -I "${SHADER_DIR}" "${TEST_SHADER_DIR}/${NAME}.glsl" -mfmt=num -o ${OUT}
    DEPENDS "${TEST_SHADER_DIR}/${NAME}.glsl" "${TEST_SHADER_DIR}/xlionrender_test_table_body.glsl" ${SHADER_LIBRARY}
    COMMENT "glslc ${NAME}")
  list(APPEND TEST_SHADER_HEADERS ${OUT})
endforeach()

# The renderer itself, shared by every test
add_library(xlionrender_new STATIC
  "${XLIONRENDER_DIR}/src/xlionrender_instance.cpp"
  "${XLIONRENDER_DIR}/src/plans/forward/xlionrender_plan_forward.cpp"
  "${XLION_ROOT}/dependencies/xGPU/source/xGPU.cpp"
  ${SHADER_HEADERS})
target_include_directories(xlionrender_new PUBLIC
  "${XLIONRENDER_DIR}/src" "${XLION_ROOT}" "${XLION_ROOT}/dependencies/xscheduler" "${XLION_ROOT}/dependencies/xGPU/source" "${VULKAN_SDK}/Include" "${SHADER_OUT_DIR}")
target_link_directories(xlionrender_new PUBLIC "${VULKAN_SDK}")   # xGPU links "/Lib/vulkan-1.lib" via #pragma
target_compile_definitions(xlionrender_new PUBLIC UNICODE _UNICODE NOMINMAX)
target_compile_options(xlionrender_new PUBLIC /MP /bigobj)   # (xlionrender_plan_forward.cpp is past the default section limit, as in the editor build)

enable_testing()
foreach(TEST xlionrender_test_mem_lab xlionrender_test_forward xlionrender_test_static_geom xlionrender_test_skin_geom xlionrender_test_shadows xlionrender_test_local_shadows xlionrender_test_preview_pools xlionrender_test_sun_mask xlionrender_test_light_lab xlionrender_test_screen_tail xlionrender_test_light_reference xlionrender_test_vsm xlionrender_test_shadow_pairs xlionrender_test_culling xlionrender_test_environment xlionrender_test_probes xlionrender_test_surfel_gi xlionrender_test_gi_render xlionrender_test_gi_gpu xlionrender_test_gi_surfel_pass xlionrender_test_gi_trace xlionrender_test_gi_flicker xlionrender_test_uploads xlionrender_test_overrides xlionrender_test_reflections xlionrender_test_instance_churn xlionrender_test_render_graph xlionrender_test_post_graph xlionrender_test_post_equivalence xlionrender_test_post_lifecycle xlionrender_test_post_custom xlionrender_test_frame_graph_layout xlionrender_test_stage_graph xlionrender_test_sh_l1 xlionrender_test_timestamps_windows)
  add_executable(${TEST} "${XLIONRENDER_DIR}/src/tests/${TEST}.cpp" ${TEST_SHADER_HEADERS})
  target_link_libraries(${TEST} PRIVATE xlionrender_new)
  add_test(NAME ${TEST} COMMAND ${TEST})
endforeach()
# The post chain and stage descriptions as text (xlionrender_post_graph_text.h, xlionrender_stage_graph_text.h) need xtextfile: the tests that read them build it in
foreach(TEST xlionrender_test_post_graph xlionrender_test_post_equivalence xlionrender_test_stage_graph)
  target_sources(${TEST} PRIVATE "${XLION_ROOT}/dependencies/xtextfile/source/xtextfile.cpp")
  target_include_directories(${TEST} PRIVATE "${XLION_ROOT}/dependencies/xerr" "${XLION_ROOT}/dependencies/xtextfile")
endforeach()

# The stress scene (src/tools/stress): a windowed, scripted benchmark - not a test (ctest does not run it)
#   Build/test/vs2022/Release/xlionrender_stress.exe [--scenario flyover|street|moving_lights|all] [--lights N] [--mode exact|cells|sampled]
add_executable(xlionrender_stress "${XLIONRENDER_DIR}/src/tools/stress/xlionrender_stress.cpp")
target_link_libraries(xlionrender_stress PRIVATE xlionrender_new)

# Material overrides micro-benchmark (documentation/material_overrides_vs_competition.md) - not a test
#   Build/test/vs2022/Release/xlionrender_bench_overrides.exe [--entities N] [--frames F]
add_executable(xlionrender_bench_overrides "${XLIONRENDER_DIR}/src/tools/bench_overrides/xlionrender_bench_overrides.cpp" ${TEST_SHADER_HEADERS})
target_link_libraries(xlionrender_bench_overrides PRIVATE xlionrender_new)

# The dense many-light rig (documentation/lighting_p3_design.md) - not a test
#   Build/test/vs2022/Release/xlionrender_bench_many_lights.exe [--densities 64,256,1024,2048,4096] [--frames N] [--big 0|1]
add_executable(xlionrender_bench_many_lights "${XLIONRENDER_DIR}/src/tools/bench_many_lights/xlionrender_bench_many_lights.cpp" ${TEST_SHADER_HEADERS})
target_link_libraries(xlionrender_bench_many_lights PRIVATE xlionrender_new)

# GI lab, experiment 1 (CPU only: vertex surfels vs a path-traced reference; research doc "chosen direction")
#   Build/test/vs2022/Release/xlionrender_gi_lab.exe [--quick]
add_executable(xlionrender_gi_lab "${XLIONRENDER_DIR}/src/tools/gi_lab/xlionrender_gi_lab.cpp")

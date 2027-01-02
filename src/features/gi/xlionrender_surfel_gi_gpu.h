#ifndef XLIONRENDER_SURFEL_GI_GPU_H
#define XLIONRENDER_SURFEL_GI_GPU_H

// Part II, G3 and G4 (documentation/gi_dynamic_master_plan.md): the GI on the GPU, over time as the CPU's trace was. The scene and the
// light live on the GPU (world::m_Setup.m_bGPUOwned): the scene is packed again (world::PackGPU, PackGPUSurfels) only when the world's
// structure changes (world::GPUGen) or the number of point lights does, the light moved from the last layout into the new one on the GPU
// (shaders/xlionrender_gi_migrate_comp.glsl: a level switch re-levels it there). A batch is the world's pick as instance ranges
// (world::GPURanges, a few frames of rays: BatchRays); every frame the next slice of them that fits the frame's GPU budget is expanded
// into surfels (xlionrender_gi_expand_comp.glsl: the tiers, the adaptive rays), traced (xlionrender_gi_surfel_pass_comp.glsl) and
// committed (xlionrender_gi_commit_comp.glsl); the ambient cubes are expanded (_cube_comp), the instances' means summed (_means_comp),
// and the frame after the slice's ranges and the means go back to the world (world::DeliverGPURanges, SetGPUMeans): nothing per
// surfel on the CPU. Before each slice the world's changes go up: its estimator changes as ops (world::TakeGPUOps, _ops_comp), the
// links' emitted light that changed, the means, the setup and the lights (_scatter_comp). The shown light is made on the GPU (Show,
// _filter_comp), straight into the renderer's ring. ReadBack fills the world's arrays from the GPU's light (its tests, its dump)
#include <deque>
#include <bit>
#include <cmath>
#include "../../xlionrender_env.h"
#include "xlionrender_surfel_gi.h"
#include "xlionrender_gi_characters.h"
#include <chrono>
#include <span>
#include <unordered_set>

namespace xlionrender::gi
{
    class gpu_trace
    {
    public:

        // The SPIR-V of the shaders (shaders/xlionrender_gi_*_comp.glsl)
        struct shaders { std::span<const std::uint32_t> m_Pass, m_Scatter, m_Commit, m_Ops, m_Filter, m_Expand, m_Means, m_Cube, m_Migrate, m_ReadBack, m_Links, m_Solve, m_Ghosts, m_Probes, m_Clip, m_Ref, m_Vox, m_Vox16; };     // (m_Links, m_Solve: optional, experiment D)

        int m_CharactersIn = 0;      // (gi::CharactersInLight: whose rays start where the characters' pieces are too - 1 the path traced view's, 2 the voxels' as well. Their shaders are the ones made for it)
        bool Init(xgpu::device& Device, const shaders& S) noexcept
        {
            m_pDevice = &Device;
            const auto Make = [&](const char* pName, xgpu::shader& Sh, xgpu::compute& C, std::span<const std::uint32_t> W, int nBuffers, int Push, int nTextures = 0)
            {
                const auto Raw = xgpu::shader::setup::raw_data{ std::span{ reinterpret_cast<const std::int32_t*>(W.data()), W.size() } };
                return !Device.Create(Sh, { .m_Type = xgpu::shader::type::bit::COMPUTE, .m_Sharer = Raw }) && !Device.Create(C, { .m_pShader = &Sh, .m_nBuffers = nBuffers, .m_nTextures = nTextures, .m_PushConstantsSize = std::size_t(Push), .m_bBackground = true, .m_pName = pName });
            };
            // (the links' sun shadow map until the renderer gives one: a texel, never read - SunInfo.x 0)
            const std::uint8_t Texel[4] = { 255, 255, 255, 255 };
            const auto Mips = std::array{ xgpu::texture::setup::mip_size{ 4 } };      // (without its mip sizes nothing is uploaded: the image stays undefined - a validation error each use)
            if (Device.Create(m_SunMapDummy, { .m_Format = xgpu::texture::format::R8G8B8A8_UNORM, .m_Width = 1, .m_Height = 1, .m_MipSizes = Mips, .m_AllFacesData = { reinterpret_cast<const std::byte*>(Texel), 4 }, .m_isGamma = false, .m_pName = "GI: sun map dummy" })) return false;
            return Make("gi: pass", m_Shader[0], m_Pass, S.m_Pass, 8, 16) && Make("gi: scatter", m_Shader[1], m_Scatter, S.m_Scatter, 2, 16) && Make("gi: commit", m_Shader[2], m_Commit, S.m_Commit, 5, 16)
                && Make("gi: ops", m_Shader[3], m_OpsC, S.m_Ops, 2, 16) && Make("gi: filter", m_Shader[4], m_Filter, S.m_Filter, 10, 32) && Make("gi: expand", m_Shader[5], m_Expand, S.m_Expand, 4, 32)
                && Make("gi: means", m_Shader[6], m_Means, S.m_Means, 2, 16) && Make("gi: cube", m_Shader[7], m_Cube, S.m_Cube, 2, 16) && Make("gi: migrate", m_Shader[8], m_Migrate, S.m_Migrate, 3, 16)
                && Make("gi: readback", m_Shader[9], m_ReadBackC, S.m_ReadBack, 2, 16) && !Device.Create(m_Times, { .m_Count = 2 })
                && ((m_bRelightTS = Device.Create(m_RelightTS, { .m_Count = 2 }) == nullptr) || true)
                && (S.m_Links.empty() || (m_bLinks = Make("gi: links", m_Shader[10], m_LinksC, S.m_Links, 16, 32, 1)) || true)
                && (S.m_Solve.empty() || (m_bSolve = Make("gi: solve", m_Shader[11], m_SolveC, S.m_Solve, 7, 16)) || true)
                && (S.m_Ghosts.empty() || (m_bGhosts = Make("gi: ghosts", m_Shader[12], m_GhostsC, S.m_Ghosts, 2, 16)) || true)
                && (S.m_Probes.empty() || (m_bProbes = Make("gi: probes", m_Shader[13], m_ProbesC, S.m_Probes, 7, 32)) || true)
                && (S.m_Clip.empty() || (m_bClip = Make("gi: clip", m_Shader[14], m_ClipC, S.m_Clip, 8, 48)) || true)
                && (S.m_Ref.empty() || (m_bRef = Make("gi: ref", m_Shader[15], m_RefC, S.m_Ref, 7, 32)) || true)
                && (S.m_Vox.empty() || (m_bVox = Make("gi: vox", m_Shader[16], m_VoxC, S.m_Vox, 9, 32, 1)) || true)
                && (S.m_Vox16.empty() || (m_bVox16 = Make("gi: vox 16", m_Shader[17], m_Vox16C, S.m_Vox16, 9, 32, 1)) || true);
        }

        // Every program made (by the device's worker threads, side by side); a dispatch before that waits
        bool isReady(xgpu::device& Device) noexcept
        {
            if (!m_bReady) m_bReady = std::ranges::all_of(std::array{ &m_Pass, &m_Scatter, &m_Commit, &m_OpsC, &m_Filter, &m_Expand, &m_Means, &m_Cube, &m_Migrate, &m_ReadBackC, &m_LinksC, &m_SolveC, &m_GhostsC, &m_ProbesC, &m_ClipC, &m_RefC, &m_VoxC, &m_Vox16C }
                , [&](xgpu::compute* p) { return !p->m_Private || Device.isComputeReady(*p); });
            return m_bReady;
        }
        bool m_bReady = false;

        // Before world::Update: what the GPU wrote two frames ago or earlier (that frame is done: xGPU keeps one in flight, its EndFrame
        // waited for the one before) into the world - the means, the oldest slice's stats; never a wait for the frame in flight. A read
        // back asked for, into its arrays. true: a slice was delivered
        static constexpr std::uint64_t lag_frames_v = 2;
        bool Collect(world& W, std::uint64_t Frame) noexcept
        {
            if (m_ReadFrame != ~0ull && Frame > m_ReadFrame) FinishReadBack(W);
            for (int Pass = 0; Pass < 2; ++Pass)            // (both done: the older first, the newer last)
            {
                int k = -1;
                for (int j = 0; j < 2; ++j)
                    if (m_MeansFrame[j] != ~0ull && Frame >= m_MeansFrame[j] + lag_frames_v && (k < 0 || m_MeansFrame[j] < m_MeansFrame[k])) k = j;
                if (k < 0) break;
                m_MeansOut.resize(std::size_t(5) * m_MeansCount[k]);
                if (!m_MeansOut.empty() && !m_MeansB2[k].MemoryMapFrameRegion(0, int(m_MeansOut.size()), [&](void* p) { std::memcpy(m_MeansOut.data(), p, m_MeansOut.size() * sizeof(float)); })) W.SetGPUMeans(m_MeansOut);
                m_MeansFrame[k] = ~0ull;
            }
            if (m_nSlicesOut == 0 || Frame < m_SlicesOut[0].m_Frame + lag_frames_v) return false;
            const auto Sl = m_SlicesOut[0];
            m_SlicesOut[0] = m_SlicesOut[1]; --m_nSlicesOut;
            std::vector<std::uint64_t> Ns;
            if (m_Times.getResults(Ns) && Ns.size() >= 2 && Ns[0] != ~0ull && Ns[1] != ~0ull && Ns[1] > Ns[0])
            {
                m_LastMs = double(Ns[1] - Ns[0]) * 1e-6;
                m_RaysPerMs = double(m_LastRays) / std::max(m_LastMs, 1e-3);
                m_bMeasured = true;
            }
            if (Sl.m_Count == 0) return false;
            m_StatsOut.resize(Sl.m_Count);
            if (m_StatsB.MemoryMapFrameRegion(int(Sl.m_First), int(Sl.m_Count), [&](void* p) { std::memcpy(m_StatsOut.data(), p, m_StatsOut.size() * sizeof(world::gpu_range_stats)); })) return false;
            if (W.m_Setup.m_bAblateStats)      // measurement only (GI review, experiment A): the work counters per hit, printed about every 2 s
            {
                for (auto& S : m_StatsOut)
                {
                    m_Diag[0] += S.m_nHits; m_Diag[1] += std::bit_cast<int>(S.m_UnsupportedAt[0]); m_Diag[2] += std::bit_cast<int>(S.m_UnsupportedAt[1]);
                    m_Diag[3] += std::bit_cast<int>(S.m_UnsupportedAt[2]); m_Diag[4] += S.m_bAt; m_Diag[5] += S.m_Rays; m_Diag[6] += S.m_nUnsupported;
                    S.m_UnsupportedAt[0] = S.m_UnsupportedAt[1] = S.m_UnsupportedAt[2] = 0; S.m_bAt = 0;
                }
                if (++m_nDiag % 120 == 0 && m_Diag[0] > 0)
                    std::printf("GIABLATE rays %lld hits %lld per hit: read entries %.1f, accepted %.1f, hash probes %.2f; BVH nodes per ray %.1f; unsupported hits %.3f; entries per unsupported hit %.0f\n",
                        m_Diag[5], m_Diag[0], double(m_Diag[1]) / double(m_Diag[0]), double(m_Diag[3]) / double(m_Diag[0]), double(m_Diag[2]) / double(m_Diag[0]),
                        double(m_Diag[4]) / double(std::max<long long>(m_Diag[5], 1)), double(m_Diag[6]) / double(m_Diag[0]),
                        double(m_Diag[1]) / double(std::max<long long>(m_Diag[6], 1))), std::fflush(stdout);
            }
            W.DeliverGPURanges(std::span<const world::gpu_range>(m_Ranges).subspan(Sl.m_First, Sl.m_Count), m_StatsOut);
            m_LastRays = 0; m_LastTraced = 0;
            for (const auto& S : m_StatsOut) { m_LastRays += S.m_Rays; m_LastTraced += S.m_Traced; }
            return true;
        }

        // After world::Update: its changes up; with no slice in flight, the next slice of the batch (a new batch when it is all traced: the
        // world's pick) expanded, traced and committed in this frame, BudgetMs of the GPU's time (0: all of the batch), the cubes and the
        // means after it (dispatches between render passes). Eye: the update's (the tiers). true: a slice was dispatched
        bool Submit(xgpu::window& Window, world& W, const lights& L, std::uint64_t Frame, float BudgetMs, const v3& Eye) noexcept
        {
            m_Eye = Eye;            // (the relight's order: nearest first - PumpLinks)
            { auto Ops = W.TakeGPUOps(); m_Ops.insert(m_Ops.end(), Ops.begin(), Ops.end()); }
            const bool bStructural = W.GPUGen() != m_Gen || L.m_Points.size() != m_nPoints || m_Data.empty() || W.EmitterCount() > m_EmRoom
                                  || W.GPUXformGen() != m_XformGen || W.GPULevelGen() != m_LevelGen;
            // Slices out (their stats not read yet: lag_frames_v): another of the same batch may go, two at most; a new batch, a pack,
            // a move or a level switch, an op wait for them to come back (the ranges and the records they name must stay as they were)
            if (m_nSlicesOut > 0 && (m_nSlicesOut >= 2 || bStructural || !m_Ops.empty() || m_NextRange >= m_Ranges.size())) return false;
            if (m_nSlicesOut == 0)
            {
                m_OldDataB = {};                                        // (the last pack's old layout: its frame is done)
                if (W.GPUGen() != m_Gen || L.m_Points.size() != m_nPoints || m_Data.empty() || W.EmitterCount() > m_EmRoom) { if (!Pack(Window, W, L)) return false; }     // (the emitter table past its room too)
                else if (W.GPUXformGen() != m_XformGen && !Retlas(Window, W) && !Pack(Window, W, L)) return false;     // (moved: the TLAS; its reserve full: all)
                if (W.GPULevelGen() != m_LevelGen && !Relevel(Window, W) && !Pack(Window, W, L)) return false;       // (a level switch: in place; no room: all)
            }
            const auto TP0 = std::chrono::steady_clock::now();
            if (!ApplyOps(Window, W)) return false;
            const auto TP1 = std::chrono::steady_clock::now();
            if (!Refresh(Window, W, L)) return false;
            const auto TP2 = std::chrono::steady_clock::now();
            if (xlionrender::Env("XLION_GI_CPU_TRACE"))         // measurement: the main thread's parts of a Submit, mean ms, about every 200 frames
            {
                m_CpuTrace[0] += std::chrono::duration<double, std::milli>(TP1 - TP0).count(); m_CpuTrace[1] += std::chrono::duration<double, std::milli>(TP2 - TP1).count();
                if (++m_nCpuTrace % 200 == 0) { std::printf("GICPU ops %.2f refresh %.2f ranges %.2f ms, staged words %zu, run words %zu, run jobs %zu\n", m_CpuTrace[0] / 200, m_CpuTrace[1] / 200, m_CpuTrace[2] / 200, m_Stage.size() / 2, m_RunStage.size(), m_RunJobs.size()); std::fflush(stdout); m_CpuTrace = {}; }
            }
            bool bSlice = false;
            if (SurfelsOff()) return false;          // (the voxel GI unaffected: it runs separately in VoxStep)
            if (m_LinkState == 2 && m_LinkSolves > 0) return false;      // experiment D: the links own the light (no more slices: they would overwrite it)
            if (m_NextRange >= m_Ranges.size())
            {
                const auto TR0 = std::chrono::steady_clock::now();
                const auto R = W.GPURanges();
                m_CpuTrace[2] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - TR0).count();
                m_Ranges.assign(R.begin(), R.end());
                m_NextRange = 0;
                if (!m_Ranges.empty())
                {
                    std::vector<std::array<int, 8>> G(m_Ranges.size());
                    for (std::size_t k = 0; k < G.size(); ++k) { const auto& r = m_Ranges[k]; G[k] = { r.m_Inst, r.m_Level, r.m_First, r.m_Count, r.m_Flags, r.m_History, int(r.m_Seed), r.m_Start }; }
                    std::vector<world::gpu_range_stats> Zeros(m_Ranges.size());
                    // (no slice out reads them: a new batch waits for the last one's stats, two frames on)
                    if (!Fit(m_RangeB, int(sizeof(G[0])), G.size(), "GI: m_RangeB") || m_RangeB.MemoryMapFrameRegion(0, int(G.size()), [&](void* p) { std::memcpy(p, G.data(), G.size() * sizeof(G[0])); })) return false;
                    if (!Fit(m_StatsB, int(sizeof(world::gpu_range_stats)), Zeros.size(), "GI: m_StatsB") || m_StatsB.MemoryMapFrameRegion(0, int(Zeros.size()), [&](void* p) { std::memcpy(p, Zeros.data(), Zeros.size() * sizeof(Zeros[0])); })) return false;
                    ++m_nBatches;
                }
            }
            if (m_NextRange < m_Ranges.size())
            {
                // the slice: the ranges from m_NextRange whose estimated rays fit this frame's budget (one at least; no budget: all of them)
                const int Rays = BudgetMs > 0 ? Budget(BudgetMs) : std::numeric_limits<int>::max();
                m_SliceFirst = m_NextRange;
                m_NextRange = SliceEnd(m_Ranges, m_SliceFirst, Rays);
                int nThreads = 0;
                for (std::size_t k = m_SliceFirst; k < m_NextRange; ++k) nThreads += m_Ranges[k].m_Count;
                m_SliceCount = m_NextRange - m_SliceFirst;
                const std::uint32_t Zero[4] = {};
                auto& CountB = m_CountB2[m_nSlices % 2];                // (two: the slice before may still be running)
                if (!FitLocal(m_ItemB, int(sizeof(world::gpu_item)), std::size_t(nThreads)) || !FitLocal(m_Results, int(sizeof(world::gpu_result)), std::size_t(nThreads))
                    || !Fit(CountB, int(sizeof(std::uint32_t)), 4, "GI: CountB") || CountB.MemoryMapFrameRegion(0, 4, [&](void* p) { std::memcpy(p, Zero, sizeof(Zero)); })) return false;
                const struct { int m_RangeFirst, m_nRanges, m_nThreads, m_StartBase; float m_Eye[4]; } EPush{ int(m_SliceFirst), int(m_SliceCount), nThreads, m_Ranges[m_SliceFirst].m_Start, { Eye.m_X, Eye.m_Y, Eye.m_Z, 0 } };
                const struct { int m_nItems, m_TlasRoot, m_PrimOffset, m_First; } Push{ nThreads, m_Scene.m_TlasRoot, m_Scene.m_PrimOffset, 0 };
                const struct { int m_nItems, m_First, m_Count, m_Pad; } CPush{ nThreads, 0, nThreads, 0 };
                xgpu::buffer* EBufs[] = { &m_DataB, &m_RangeB, &m_ItemB, &CountB };
                xgpu::buffer* Bufs[]  = { &m_Nodes, &m_Tri4, &m_Inst, &m_Tlas, &m_DataB, &m_ItemB, &m_Results, &CountB };
                xgpu::buffer* CBufs[] = { &m_DataB, &m_ItemB, &m_Results, &m_StatsB, &CountB };
                Window.WriteTimestamp(m_Times, 0);
                Window.Dispatch(m_Expand, EBufs, &EPush, sizeof(EPush), (nThreads + 63) / 64);
                Window.Dispatch(m_Pass, Bufs, &Push, sizeof(Push), world::GPUGroups(std::size_t(nThreads)));
                Window.Dispatch(m_Commit, CBufs, &CPush, sizeof(CPush), (nThreads + 63) / 64);
                Window.WriteTimestamp(m_Times, 1);
                m_SlicesOut[m_nSlicesOut++] = { Frame, m_SliceFirst, m_SliceCount };
                ++m_nSlices;
                bSlice = true;
            }
            if (m_bGhosts && m_nGhosts)      // GI sections: the ghosts take their owners' committed set, every frame (before the means and Show)
            {
                xgpu::buffer* B[] = { &m_DataB, &m_GhostB };
                const int Push[4] = { int(m_nGhosts), 0, 0, 0 };
                Window.Dispatch(m_GhostsC, B, Push, sizeof(Push), int((m_nGhosts + 63) / 64));
            }
            // the cubes (their parents from the traced ones) and the means, every frame (what the next update reads)
            std::vector<std::array<int, 8>> Cubes;
            for (int i = 0; i < W.InstanceCount(); ++i)
                if (W.IsAlive(i) && W.IsCube(i))
                {
                    std::array<int, 8> C{ i, 0, 0, 0, 0, 0, 0, 0 };
                    for (const int k : W.CubeSet(i)) if (C[1] < 6) C[std::size_t(2 + C[1]++)] = k;
                    Cubes.push_back(C);
                }
            if (!Cubes.empty())
            {
                auto& CubeB = m_CubeB2[m_nSubmits % 2];          // (two: the frame in flight may still read the other; mapped without a wait)
                if (!Fit(CubeB, int(sizeof(Cubes[0])), Cubes.size(), "GI: CubeB") || CubeB.MemoryMapFrameRegion(0, int(Cubes.size()), [&](void* p) { std::memcpy(p, Cubes.data(), Cubes.size() * sizeof(Cubes[0])); })) return false;
                xgpu::buffer* B[] = { &m_DataB, &CubeB };
                const int Pad[4] = {};
                Window.Dispatch(m_Cube, B, Pad, sizeof(Pad), int(Cubes.size()));
            }
            if (m_Data[1] > 0 && m_MeansFrame[Frame % 2] == ~0ull)         // (two copies: the one written the frame before may still be running; this one read)
            {
                const int k = int(Frame % 2);
                if (!Fit(m_MeansB2[k], int(sizeof(float)), std::size_t(5) * m_Data[1])) return false;
                xgpu::buffer* B[] = { &m_DataB, &m_MeansB2[k] };
                const int Pad[4] = {};
                Window.Dispatch(m_Means, B, Pad, sizeof(Pad), int(m_Data[1]));
                m_MeansFrame[k] = Frame; m_MeansCount[k] = m_Data[1]; m_LastMeans = k;
            }
            return bSlice;
        }

        // Experiment D (compiled transport) on the GPU, world::CompileTransport's twin: the links of level-0 surfels, one workgroup each
        // (xlionrender_gi_links_comp.glsl): Items { instance, surfel }, Rays each, into a host-visible table (2 x links_v a surfel: the
        // heaviest links, the tail per instance) and D. Packs the scene first if it must. First / Count: a range of Items (a frame's share)
        static constexpr int links_v = 16;
        bool m_bLinkReadback = false;       // (tests: CopyLinksOut copied the links and hit clusters out for ReadLinks)
        static constexpr std::size_t hits_v = 8;       // the hit clusters a link row keeps: its first bounce (xlionrender_gi_links_comp.glsl gi_hits_v)
        bool BuildLinks(xgpu::window& Window, world& W, const lights& L, std::span<const std::array<int, 2>> Items, int Rays, std::size_t First, std::size_t Count, unsigned Seed = 1) noexcept
        {
            if (!m_bLinks || Items.empty()) return false;
            if (W.GPUGen() != m_Gen || L.m_Points.size() != m_nPoints || m_Data.empty() || W.EmitterCount() > m_EmRoom) { if (!Pack(Window, W, L)) return false; }
            if (First == 0)
            {
                m_bLinksLocal = false;                                  // (SolveLinks copies the new ones)
                struct item { std::int32_t m_Ids[4]; float m_Offsets[4]; };
                std::vector<item> It(Items.size());
                rng R(Seed);
                for (std::size_t k = 0; k < Items.size(); ++k) It[k] = { { Items[k][0], Items[k][1], 0, Rays }, { R.Next(), R.Next(), 0, 0 } };
                if (!Fit(m_LinkItemB, int(sizeof(item)), It.size()) || m_LinkItemB.MemoryMap(0, int(It.size()), [&](void* p) { std::memcpy(p, It.data(), It.size() * sizeof(item)); })) return false;
                if (!FitLocal(m_LinkB, int(2 * sizeof(std::uint32_t)), 2 * links_v * Items.size()) || !Fit(m_LinkDB, int(4 * sizeof(float)), Items.size())) return false;
                // per instance its first item (+1: the total): mode 4 finds a neighbor's item by it
                std::vector<std::uint32_t> InstFirst(std::size_t(W.InstanceCount()) + 1, 0);
                for (const auto& It2 : Items) if (std::size_t(It2[0]) < InstFirst.size() - 1) ++InstFirst[std::size_t(It2[0]) + 1];
                for (std::size_t i = 1; i < InstFirst.size(); ++i) InstFirst[i] += InstFirst[i - 1];
                if (!Local(m_LinkDirB, std::vector<std::array<float, 4>>(Items.size())) || !Local(m_LinkDirTmpB, std::vector<std::array<float, 4>>(Items.size()))
                 || !Local(m_LinkInstFirstB, InstFirst) || !FitLocal(m_LinkHitB, int(4 * sizeof(std::uint32_t)), hits_v * Items.size())) return false;
                m_bLinkDirValid = false;
            }
            Count = std::min(Count, Items.size() - std::min(First, Items.size()));
            if (Count == 0) return true;
            const struct { int m_nItems, m_TlasRoot, m_PrimOffset, m_First, m_Mode, m_Pad[3]; } Push{ int(Items.size()), m_Scene.m_TlasRoot, m_Scene.m_PrimOffset, int(First), 0, {} };
            if (!LinkAux()) return false;
            xgpu::buffer* B[] = { &m_Nodes, &m_Tri4, &m_Inst, &m_Tlas, &m_DataB, &m_LinkItemB, &m_LinkB, &m_LinkDB, &m_LinkDirB, &m_LinkListB, &m_LinkChangedB, &m_LinkFlagB, &m_LinkHitB, &m_LinkInstFirstB, &m_LinkDirTmpB };
            Window.Dispatch(m_LinksC, LinkBuffers(B), LinkTextures(), &Push, sizeof(Push), int(Count));
            return true;
        }
        // (tests) The links and hit clusters (device-local) copied out for ReadLinks: in a frame after the build's, read after this one
        bool CopyLinksOut(xgpu::window& Window, std::size_t nItems) noexcept
        {
            // (in words: FitLocal's entries, a copy's unit is its source's entry)
            const xgpu::buffer::copy CL{ 0, 0, int(2 * 2 * links_v * nItems) }, CH{ 0, 0, int(4 * hits_v * nItems) };
            if (!Fit(m_LinkReadB, int(sizeof(std::uint32_t)), 2 * 2 * links_v * nItems) || !Fit(m_LinkHitReadB, int(sizeof(std::uint32_t)), 4 * hits_v * nItems)) return false;
            Window.CopyBuffer(m_LinkB, m_LinkReadB, std::span{ &CL, 1 });
            Window.CopyBuffer(m_LinkHitB, m_LinkHitReadB, std::span{ &CH, 1 });
            m_bLinkReadback = true;
            return true;
        }
        // The links' first bounce of the lights (E = D + F + T E): each item's hit clusters lit (the links shader's mode 1: a shadow ray to
        // the sun and to each lamp from each cluster). After a build and whenever a light changes: the links stay
        // A slice [First, First + Count) when the lights move (PumpLinks' per-frame budget): its smoothing reads the others as they are
        // Stride: every Stride-th item of the slice from First (the relight's strata: an even sample of the slice first)
        bool RelightLinks(xgpu::window& Window, std::size_t nItems, std::size_t First = 0, std::size_t Count = ~std::size_t(0), int Stride = 1) noexcept
        {
            if (!m_bLinks || !m_bSolve || nItems == 0 || m_Data.empty() || !CopyLinksLocal(Window, nItems)) return false;
            const std::size_t End = std::min(nItems, First + std::min(Count, nItems));
            if (First >= End) return true;
            const std::size_t nThreads = (End - First + std::size_t(Stride) - 1) / std::size_t(Stride);
            const int nGroups = int((nThreads + 63) / 64);
            static const int s_NoLamps = (xlionrender::Env("XLION_GI_RELIGHT_NO_LAMPS") ? 1 : 0) | (xlionrender::Env("XLION_GI_RELIGHT_NO_SUN_SHADOW") ? 2 : 0);      // (measurement: the lamps' share of the relight; the sun's shadow ray's)
            const struct { int m_nItems, m_TlasRoot, m_PrimOffset, m_First, m_Mode, m_Pad[3]; } Push{ int(End), m_Scene.m_TlasRoot, m_Scene.m_PrimOffset, int(First), 1, { s_NoLamps, Stride, 0 } };
            if (!LinkAux()) return false;
            xgpu::buffer* B[] = { &m_Nodes, &m_Tri4, &m_Inst, &m_Tlas, &m_DataB, &m_LinkItemB, &m_LinkB, &m_LinkDB, &m_LinkDirB, &m_LinkListB, &m_LinkChangedB, &m_LinkFlagB, &m_LinkHitB, &m_LinkInstFirstB, &m_LinkDirTmpB };
            Window.Dispatch(m_LinksC, LinkBuffers(B), LinkTextures(), &Push, sizeof(Push), nGroups);
            const struct { int m_nItems, m_TlasRoot, m_PrimOffset, m_First, m_Mode, m_Pad[3]; } Smooth{ int(End), m_Scene.m_TlasRoot, m_Scene.m_PrimOffset, int(First), 4, { 0, Stride, int(m_RelightEpoch) } };
            Window.Dispatch(m_LinksC, LinkBuffers(B), LinkTextures(), &Smooth, sizeof(Smooth), nGroups);
            m_bLinkDirValid = true;
            ++m_nRelights; m_nRelitItems += nThreads;
            if (xlionrender::Env("XLION_GI_LINK_TRACE")) { std::printf("GILINKS relit %zu items, %u lamps in the GPU data\n", nItems, m_Data.size() > 3 ? m_Data[3] : 0u); std::fflush(stdout); }     // (measurement)
            return true;
        }
        // The relight's smoothing alone (the links shader's mode 4) over every item: each its first bounce with its mesh neighbours'
        bool SmoothLinks(xgpu::window& Window, std::size_t nItems) noexcept
        {
            if (!m_bLinks || !m_bSolve || nItems == 0 || !LinkAux()) return false;
            xgpu::buffer* B[] = { &m_Nodes, &m_Tri4, &m_Inst, &m_Tlas, &m_DataB, &m_LinkItemB, &m_LinkB, &m_LinkDB, &m_LinkDirB, &m_LinkListB, &m_LinkChangedB, &m_LinkFlagB, &m_LinkHitB, &m_LinkInstFirstB, &m_LinkDirTmpB };
            const struct { int m_nItems, m_TlasRoot, m_PrimOffset, m_First, m_Mode, m_Pad[3]; } Smooth{ int(nItems), m_Scene.m_TlasRoot, m_Scene.m_PrimOffset, 0, 4, { 0, 1, int(m_RelightEpoch) } };
            Window.Dispatch(m_LinksC, LinkBuffers(B), LinkTextures(), &Smooth, sizeof(Smooth), int((nItems + 63) / 64));
            return true;
        }
        // The links' D and items copied once into device-local buffers (the links and their hit clusters are built there): every frame's
        // solve read them over the bus - the Bistro's 506k surfels took 49 ms a frame
        bool CopyLinksLocal(xgpu::window& Window, std::size_t nItems) noexcept
        {
            if (m_bLinksLocal) return true;
            if (!Local(m_LinkDLocalB, std::vector<std::array<std::uint32_t, 4>>(nItems)) || !Local(m_LinkItemLocalB, std::vector<std::array<std::uint32_t, 8>>(nItems))) return false;
            const xgpu::buffer::copy CN{ 0, 0, int(nItems) };
            Window.CopyBuffer(m_LinkDB, m_LinkDLocalB, std::span{ &CN, 1 });
            Window.CopyBuffer(m_LinkItemB, m_LinkItemLocalB, std::span{ &CN, 1 });
            m_bLinksLocal = true;
            return true;
        }
        // One Jacobi iteration over the links built (xlionrender_gi_solve_comp.glsl): into a scratch, then into the surfels' light. After
        // Submit (its means: the tail's instance means) and before Show (what it shows)
        bool SolveLinks(xgpu::window& Window, std::size_t nItems) noexcept
        {
            if (!m_bSolve || nItems == 0 || m_Data.empty() || m_LastMeans < 0) return false;
            if (!FitLocal(m_LinkNextB, int(4 * sizeof(float)), nItems)) return false;
            if (!CopyLinksLocal(Window, nItems)) return false;
            const int Groups = int((nItems + 63) / 64);
            if (!LinkAux()) return false;
            xgpu::buffer* B[] = { &m_DataB, &m_LinkB, &m_LinkDLocalB, &m_LinkItemLocalB, &m_MeansB2[m_LastMeans], &m_LinkNextB, &m_LinkDirB };
            struct { int m_nItems, m_Mode, m_nInst, m_Links; } Push{ int(nItems), 0, int(m_Data[1]), links_v };
            static const int s_Iters = [] { const char* p = xlionrender::Env("XLION_GI_SOLVE_ITERS"); return p ? std::max(std::atoi(p), 1) : 1; }();     // (measurement: iterations a frame)
            for (int k = 0; k < s_Iters; ++k)
            {
                Push.m_Mode = 0;
                Window.Dispatch(m_SolveC, B, &Push, sizeof(Push), Groups);
                Push.m_Mode = 1;
                Window.Dispatch(m_SolveC, B, &Push, sizeof(Push), Groups);
            }
            return true;
        }
        // The probe grid (xlionrender_gi_probes_comp.glsl): Dim probes Spacing apart around Eye, PerFrame of them updated a frame (round
        // robin), each from the scene's GI as a ray's hit sees it. For what has no surfels of its own (skinned meshes: the material's
        // SurfelGIProbes reads ProbeBuffer, bound as their GIMesh). The header is written every frame (the grid moves with the eye; the
        // scene pass's positions are the eye's: its header carries it). After Submit
        // Focus (world boxes, lo / hi): the readers' - the meshes without surfels of their own (Lily) -: their probes (each box's cells and
        // one around: the reads' trilinear) first, nearest the eye first, up to FocusMax a frame; then Background slots of the rest, round
        // robin (what appears later finds a lit grid). The grid's 16k probes at 1024 a frame cost 1.45 ms of the GI's 2 (Bistro)
        // nCascades (experiment X1b): more grids, each twice the spacing of the last, one after the other in the buffer (header word 11: the next one's
        // first word, 0: the last); a frame updates one of them. The focus is the first's. bHitsReadProbes: a ray's hit reads the grids for its indirect light, not the surfels
        bool UpdateProbes(xgpu::window& Window, const v3& Eye, float Spacing0, std::array<int, 3> Dim, std::span<const v3> Focus, int FocusMax, int Background, std::uint64_t Frame, int nCascades = 1, bool bHitsReadProbes = false) noexcept
        {
            if (!m_bProbes || m_Data.empty() || m_Scene.m_bEmpty || Spacing0 <= 0) return false;     // (an empty scene's BVH is a placeholder: its root walked off the buffers)
            nCascades = std::clamp(nCascades, 1, int(m_ProbeCursors.size()));
            const std::size_t n = std::size_t(Dim[0]) * Dim[1] * Dim[2], CascadeWords = probe_header_v + probe_words_v * n;
            if (!FitLocal(m_ProbeB, int(sizeof(std::uint32_t)), CascadeWords * nCascades)) return false;
            const float E[3] = { Eye.m_X, Eye.m_Y, Eye.m_Z };
            if ((Eye - m_ProbeEye).Length() > 8.0f) m_nProbesEver = 0;      // (a jump: the grids are somewhere else now)
            m_ProbeEye = Eye;
            const int Cascade = int(Frame % std::uint64_t(nCascades));
            const float Spacing = Spacing0 * float(1 << Cascade);
            std::vector<std::uint32_t> Hs(probe_header_v * nCascades, 0u);
            std::array<xgpu::buffer::copy, 4> C{};
            for (int c = 0; c < nCascades; ++c)
            {
                std::uint32_t* H = Hs.data() + probe_header_v * c;
                const float S = Spacing0 * float(1 << c);
                for (int k = 0; k < 3; ++k) { H[k] = std::uint32_t(int(std::floor(E[k] / S)) - Dim[std::size_t(k)] / 2); H[4 + k] = std::uint32_t(Dim[std::size_t(k)]); H[8 + k] = std::bit_cast<std::uint32_t>(E[k]); }
                H[3] = std::bit_cast<std::uint32_t>(S); H[7] = std::uint32_t(n); H[11] = c + 1 < nCascades ? std::uint32_t(CascadeWords * (c + 1)) : 0u;
                C[std::size_t(c)] = { int(probe_header_v * c), int(CascadeWords * c), int(probe_header_v) };
            }
            auto& HB = m_ProbeHdrB2[Frame % 2];          // (two: the frame in flight may still read the other; mapped without a wait)
            if (!Fit(HB, int(sizeof(std::uint32_t)), Hs.size(), "GI: HB") || HB.MemoryMapFrameRegion(0, int(Hs.size()), [&](void* p) { std::memcpy(p, Hs.data(), Hs.size() * 4); })) return false;
            Window.CopyBuffer(HB, m_ProbeB, std::span{ C.data(), std::size_t(nCascades) });
            const std::uint32_t* H = Hs.data() + probe_header_v * Cascade;
            if (Cascade != 0) { Focus = {}; FocusMax = 0; }
            // this frame's slots: the focus' cells (a cell's slot: its world cell modulo the grid), nearest first, then the round robin's
            const auto Slot = [&](int x, int y, int z) { const int c[3] = { x, y, z }; std::uint32_t s = 0, m = 1; for (int k = 0; k < 3; ++k) { const int d = Dim[std::size_t(k)]; s += std::uint32_t(((c[k] % d) + d) % d) * m; m *= std::uint32_t(d); } return s; };
            const int G0[3] = { int(H[0]), int(H[1]), int(H[2]) };
            std::vector<std::pair<float, std::uint32_t>> Near;
            for (std::size_t b = 0; b + 1 < Focus.size(); b += 2)
            {
                const v3& Lo = Focus[b]; const v3& Hi = Focus[b + 1];
                // (the box's cells and one around, clipped to the grid: a big box - a whole level's mesh - walked every cell of it, 3 ms a frame)
                const float Lw[3] = { Lo.m_X, Lo.m_Y, Lo.m_Z }, Hw[3] = { Hi.m_X, Hi.m_Y, Hi.m_Z };
                int a[3], e[3];
                for (int k = 0; k < 3; ++k)
                {
                    a[k] = int(std::max(std::floor(Lw[k] / Spacing) - 1, float(G0[k])));
                    e[k] = int(std::min(std::floor(Hw[k] / Spacing) + 1, float(G0[k] + Dim[std::size_t(k)] - 1)));
                }
                for (int z = a[2]; z <= e[2]; ++z) for (int y = a[1]; y <= e[1]; ++y) for (int x = a[0]; x <= e[0]; ++x)
                {
                    const v3 C{ float(x) * Spacing - Eye.m_X, float(y) * Spacing - Eye.m_Y, float(z) * Spacing - Eye.m_Z };
                    Near.push_back({ C.Dot(C), Slot(x, y, z) });
                }
            }
            std::sort(Near.begin(), Near.end());
            std::vector<std::uint32_t> List;
            for (const auto& [d, s] : Near) { if (int(List.size()) >= FocusMax) break; if (List.empty() || std::find(List.begin(), List.end(), s) == List.end()) List.push_back(s); }
            auto& Cursor = m_ProbeCursors[std::size_t(Cascade)];
            for (int k = 0; k < Background; ++k) { List.push_back(std::uint32_t(Cursor)); Cursor = (Cursor + 1) % n; }
            if (List.empty()) return true;
            auto& LB = m_ProbeListB2[Frame % 2];
            if (!Fit(LB, int(sizeof(std::uint32_t)), List.size(), "GI: LB") || LB.MemoryMapFrameRegion(0, int(List.size()), [&](void* p) { std::memcpy(p, List.data(), List.size() * 4); })) return false;
            static const bool s_bFixedRays = xlionrender::Env("XLION_GI_PROBE_FIXED_RAYS") != nullptr;     // (experiment X1b: each probe's rays the same every frame - the temporal noise off)
            const struct { int m_nProbes, m_TlasRoot, m_PrimOffset, m_First, m_Frame, m_Count, m_Pad0, m_Pad1; } Push{ int(n), m_Scene.m_TlasRoot, m_Scene.m_PrimOffset, 0, s_bFixedRays || bHitsReadProbes ? 0 : int(Frame), int(List.size()), int(CascadeWords * Cascade), bHitsReadProbes ? 1 : 0 };
            xgpu::buffer* B[] = { &m_Nodes, &m_Tri4, &m_Inst, &m_Tlas, &m_DataB, &m_ProbeB, &LB };
            Window.Dispatch(m_ProbesC, B, &Push, sizeof(Push), int(List.size()));
            m_nProbesUpdated = List.size(); m_nProbesEver += List.size();
            return true;
        }
        std::size_t   ProbesEver(void) const noexcept { return m_nProbesEver; }        // (since the eye last jumped: whether the grids were filled: the fog's are, fast)
        std::size_t   ProbesUpdated(void) const noexcept { return m_nProbesUpdated; }     // (tests: the probes the last UpdateProbes dispatched)
        xgpu::buffer* ProbeBuffer(void) noexcept { return m_bProbes && m_ProbeB.m_Private ? &m_ProbeB : nullptr; }
        // (tests) The probe buffer copied out (a frame after its update), then read (a frame after this one)
        bool CopyProbesOut(xgpu::window& Window) noexcept
        {
            if (!m_ProbeB.m_Private) return false;
            const int n = m_ProbeB.getEntryCount();
            const xgpu::buffer::copy C{ 0, 0, n };
            if (!Fit(m_ProbeReadB, int(sizeof(std::uint32_t)), std::size_t(n))) return false;
            Window.CopyBuffer(m_ProbeB, m_ProbeReadB, std::span{ &C, 1 });
            return true;
        }
        std::vector<std::uint32_t> ReadProbes(void) noexcept
        {
            std::vector<std::uint32_t> V(m_ProbeB.m_Private ? std::size_t(m_ProbeB.getEntryCount()) : 0);
            if (V.empty() || m_ProbeReadB.MemoryMap(0, int(V.size()), [&](void* p) { std::memcpy(V.data(), p, V.size() * 4); })) V.clear();
            return V;
        }
        static constexpr std::size_t probe_header_v = 16, probe_words_v = 16;      // (xlionrender_gi_probes_comp.glsl)

        // The local rebuild's buffers bound by every links / solve dispatch (one word each until used)
        bool LinkAux() noexcept
        {
            if (!m_LinkListB.m_Private    && !Local(m_LinkListB, std::vector<std::uint32_t>(1, 0u))) return false;
            if (!m_LinkChangedB.m_Private && !Local(m_LinkChangedB, std::vector<std::uint32_t>(1, 0u))) return false;
            if (!m_LinkFlagB.m_Private    && !Fit(m_LinkFlagB, int(sizeof(std::uint32_t)), 1)) return false;
            return true;
        }
        void SnapshotLinked(const world& W) noexcept
        {
            m_LinkedMatGen.resize(std::size_t(W.InstanceCount())); m_LinkedL2W.resize(std::size_t(W.InstanceCount()));
            for (int i = 0; i < W.InstanceCount(); ++i) { m_LinkedMatGen[std::size_t(i)] = W.MatGen(i); m_LinkedL2W[std::size_t(i)] = W.InstanceL2W(i); }
        }
        // A static object moved or a material changed once the links solve: only the rows it touches are built again - its own, the rows
        // whose links or tail read it (the GPU flags them: mode 3, read back), and for a move the rows near it, before and after (their
        // rays may meet it now, or no more). The others keep their links and the solve goes on; the rows built again have new hit
        // clusters, lit at once (RelightLinks). The rays stay off. Moving objects are the ray solver's (not here)
        void LocalRebuild(xgpu::window& Window, world& W, const lights& L, std::uint64_t Frame, int Rays, int PerFrame) noexcept
        {
            const std::size_t nItems = m_LinkItems.size(), nInst = std::size_t(W.InstanceCount());
            if (m_LocalState == 0)
            {
                if (m_LinkedMatGen.size() != nInst) { SnapshotLinked(W); return; }
                std::vector<std::uint32_t> Changed(nInst, 0);
                bool bAny = false;
                m_LocalNear.assign(nItems, 0);
                for (std::size_t i = 0; i < nInst; ++i)
                {
                    const bool bMat = W.MatGen(int(i)) != m_LinkedMatGen[i];
                    const bool bMoved = std::memcmp(&W.InstanceL2W(int(i)), &m_LinkedL2W[i], sizeof(xmath::fmat4)) != 0;
                    if (!bMat && !bMoved) continue;
                    Changed[i] = 1; bAny = true;
                    if (bMoved)         // the rows near it, where it was and where it is (its bounds now, the old ones moved back)
                    {
                        const auto [Lo, Hi] = W.InstanceBounds(int(i));
                        const v3 Ext = Hi - Lo, Margin = v3{ 1, 1, 1 } * std::max({ Ext.m_X, Ext.m_Y, Ext.m_Z, 0.5f });
                        const xmath::fmat4 Back = m_LinkedL2W[i] * W.InstanceL2W(int(i)).Inverse();
                        const v3 C0 = Back * ((Lo + Hi) * 0.5f);
                        for (std::size_t k = 0; k < nItems; ++k)
                        {
                            const int Id = m_LinkItems[k][0];
                            if (!W.IsAlive(Id)) continue;
                            const v3 P = W.InstanceL2W(Id) * W.InstanceMesh(Id).m_Levels[0][std::size_t(m_LinkItems[k][1])].m_Center;
                            const auto In = [&](const v3& c) { const v3 d = P - c; return std::abs(d.m_X) <= Ext.m_X * 0.5f + Margin.m_X && std::abs(d.m_Y) <= Ext.m_Y * 0.5f + Margin.m_Y && std::abs(d.m_Z) <= Ext.m_Z * 0.5f + Margin.m_Z; };
                            if (In((Lo + Hi) * 0.5f) || In(C0)) m_LocalNear[k] = 1;
                        }
                    }
                }
                if (!bAny) return;
                SnapshotLinked(W);                  // (a change while this one is built: the next round)
                if (!Local(m_LinkChangedB, Changed) || !Fit(m_LinkFlagB, int(sizeof(std::uint32_t)), nItems)) return;
                const struct { int m_nItems, m_TlasRoot, m_PrimOffset, m_First, m_Mode, m_Pad[3]; } Push{ int(nItems), m_Scene.m_TlasRoot, m_Scene.m_PrimOffset, 0, 3, {} };
                xgpu::buffer* B[] = { &m_Nodes, &m_Tri4, &m_Inst, &m_Tlas, &m_DataB, &m_LinkItemB, &m_LinkB, &m_LinkDB, &m_LinkDirB, &m_LinkListB, &m_LinkChangedB, &m_LinkFlagB, &m_LinkHitB, &m_LinkInstFirstB, &m_LinkDirTmpB };
                Window.Dispatch(m_LinksC, LinkBuffers(B), LinkTextures(), &Push, sizeof(Push), int((nItems + 63) / 64));
                m_LocalFrame = Frame; m_LocalState = 1;
                return;
            }
            if (m_LocalState == 1)
            {
                if (Frame < m_LocalFrame + lag_frames_v + 1) return;
                std::vector<std::uint32_t> Flags(nItems, 0);
                if (m_LinkFlagB.MemoryMap(0, int(nItems), [&](void* p) { std::memcpy(Flags.data(), p, nItems * sizeof(std::uint32_t)); })) { m_LocalState = 0; return; }
                m_LocalList.clear();
                for (std::size_t k = 0; k < nItems; ++k) if (Flags[k] || (k < m_LocalNear.size() && m_LocalNear[k])) m_LocalList.push_back(std::uint32_t(k));
                if (m_LocalList.empty() || !Local(m_LinkListB, m_LocalList)) { m_LocalState = 0; return; }
                m_LocalCursor = 0; m_LocalState = 2;
                return;
            }
            if (m_LocalState == 2)
            {
                const std::size_t n = std::min(std::size_t(PerFrame), m_LocalList.size() - m_LocalCursor);
                const struct { int m_nItems, m_TlasRoot, m_PrimOffset, m_First, m_Mode, m_Pad[3]; } Push{ int(nItems), m_Scene.m_TlasRoot, m_Scene.m_PrimOffset, int(m_LocalCursor), 2, {} };
                xgpu::buffer* B[] = { &m_Nodes, &m_Tri4, &m_Inst, &m_Tlas, &m_DataB, &m_LinkItemB, &m_LinkB, &m_LinkDB, &m_LinkDirB, &m_LinkListB, &m_LinkChangedB, &m_LinkFlagB, &m_LinkHitB, &m_LinkInstFirstB, &m_LinkDirTmpB };
                if (n) Window.Dispatch(m_LinksC, LinkBuffers(B), LinkTextures(), &Push, sizeof(Push), int(n));
                m_LocalCursor += n;
                if (m_LocalCursor >= m_LocalList.size()) { m_LocalState = 3; m_LocalFrame = Frame; }
                return;
            }
            if (m_LocalState == 3)
            {
                // the solve's copies again (the rows built again are in the host-visible ones), their first bounce now
                m_bLinksLocal = false;
                (void)Rays; (void)L;
                (void)RelightLinks(Window, nItems);
                ++m_nLocalRebuilds; m_nLocalRows += m_LocalList.size();
                if (xlionrender::Env("XLION_GI_LINK_TRACE")) { std::printf("GILINKS rebuilt %zu of %zu rows (a move or a material)\n", m_LocalList.size(), nItems); std::fflush(stdout); }
                m_LocalState = 0;
            }
        }
    public:
        std::size_t LocalRebuilds(void) const noexcept { return m_nLocalRebuilds; }      // (tests)
        std::size_t LocalRows(void) const noexcept { return m_nLocalRows; }
        std::size_t LinkBuilds(void) const noexcept { return m_nLinkBuilds; }
        std::size_t Relights(void) const noexcept { return m_nRelights; }
        std::size_t LinkItemCount(void) const noexcept { return m_LinkItems.size(); }
        std::size_t RelitItems(void) const noexcept { return m_nRelitItems; }     // (the relight's items so far: its budget a frame)
        void        SetRelightBudgetMs(float Ms) noexcept { m_RelightBudgetMs = std::max(Ms, 0.0f); }     // the lights' relight a frame, GPU ms
        // The GI's sun shadow map (the renderer's: the whole level from the sun), what the relight's sun visibility reads; nullptr: shadow
        // rays. W2C: world -> its clip (x, y -1..1, z 0..1); Texel: a texel's world size. Its matrix in a host-visible buffer, written when it changes
        // bHold: the map is not the sun's yet (drawn later this frame): a sun change's relight waits a frame for it
        void        SetSunMap(const xgpu::texture* pMap, const xmath::fmat4& W2C, float Texel, float DepthPerMeter, bool bHold = false) noexcept
        {
            m_pSunMap = pMap; m_bSunMapHold = bHold;
            std::array<float, 20> D{};
            if (pMap) { std::memcpy(D.data(), &W2C, 64); D[16] = 1.0f; D[17] = Texel; D[18] = DepthPerMeter; }
            if (D == m_SunMapData && m_SunMapB.m_Private) return;
            m_SunMapData = D;
            if (!Fit(m_SunMapB, int(sizeof(float)), D.size(), "GI: sun map")) return;
            // (MemoryMap, not a frame region: written only when it changes and read by every frame after - the frame in flight may still
            // read the old matrix, and a region only waits for the frame that last wrote it, C30 2026-11-11)
            (void)m_SunMapB.MemoryMap(0, int(D.size()), [&](void* p) { std::memcpy(p, D.data(), sizeof(D)); });
        }
        void        SetRelightLatencyFloor(bool b) noexcept { m_bRelightLatencyFloor = b; }     // (tests: the budget alone, no latency floor)
        // (tests: the relight's cost pinned, not measured - a small scene's measured latency was about one unit's cost some runs, the latency
        // floor's check then saw no difference: flaky, 2026-11-08; MsUnit <= 0 measures again)
        void        SetRelightTimingForTests(double MsUnit, double LatencyMs) noexcept { m_bRelightTimingPinned = MsUnit > 0; if (m_bRelightTimingPinned) { m_RelightMsUnit = MsUnit; m_RelightLatencyMs = LatencyMs; } }
        bool        isRelighting() const noexcept { return m_RelightOwed > 0 || !m_bLinkDirValid; }      // a round of the relight owed (its GPU time on top of the steady GI)
        // Experiment D in a renderer (XLION_GI_LINKS): after Settle frames of the ray solver (the reads' validity and moments), the links of
        // every level-0 surfel are built, PerFrame surfels a frame; two frames after the last slice they are solved, one iteration a frame.
        // A pack, a move or a level switch drops them (built again Settle frames on). After Submit, before Show
        void PumpLinks(xgpu::window& Window, world& W, const lights& L, std::uint64_t Frame, int Rays, int Settle, int PerFrame) noexcept
        {
            if (!m_bLinks || !m_bSolve || m_Data.empty()) return;
            // (and the materials: the links' hits bring their surfaces' albedo - a capture landing after they were built left them grey)
            // (and the sky: it is in D, made again with the links. The sun and the lamps are not: their light at each surfel (Dir) is made
            // again on its own when they change - RelightLinks - and the links stay)
            const auto Hash = [](std::uint64_t h, const void* p, std::size_t n) { const auto* b = static_cast<const unsigned char*>(p); for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull; return h; };
            std::uint64_t SkyKey = Hash(1469598103934665603ull, &L.m_Sky, sizeof(L.m_Sky));
            SkyKey = Hash(SkyKey, L.m_SkyOct.data(), sizeof(L.m_SkyOct)); SkyKey = Hash(SkyKey, &L.m_bSkyOct, sizeof(L.m_bSkyOct));
            std::uint64_t DirKey = Hash(1469598103934665603ull, &L.m_SunDirection, sizeof(L.m_SunDirection));
            DirKey = Hash(DirKey, &L.m_SunColor, sizeof(L.m_SunColor));
            if (!L.m_Points.empty()) DirKey = Hash(DirKey, L.m_Points.data(), L.m_Points.size() * sizeof(L.m_Points[0]));
            // (lighting shades the emitters' direct light - setup::m_bEmitterDirectExternal -: D without it, F with it at the hits; switched: all again)
            const std::uint64_t External = W.m_Setup.m_bEmitterDirectExternal ? 0x5EEDC0DE5EEDC0DEull : 0ull;
            SkyKey ^= External; DirKey ^= External;
            // (a move or a material while the links settle or build: all of them again; once they solve, the rows the change touches -
            // LocalRebuild - the rest of the scene keeps its links)
            const std::uint64_t Local = m_LinkState == 2 ? m_LinkLocalKey : ((m_XformGen << 20) * 0x9E3779B97F4A7C15ull ^ W.MaterialGenSum());
            if (m_LinkState != 2) m_LinkLocalKey = Local;
            const std::uint64_t Key = ((m_Gen ^ (m_LevelGen << 40)) * 0x9E3779B97F4A7C15ull ^ Local) * 0xC2B2AE3D27D4EB4Full ^ SkyKey;
            if (Key != m_LinkKey && xlionrender::Env("XLION_GI_LINK_TRACE")) { std::printf("GILINKS dropped at frame %llu: gen %llu xform %llu level %llu materials %llu sky %llx (state %d)\n", (unsigned long long)Frame, (unsigned long long)m_Gen, (unsigned long long)m_XformGen, (unsigned long long)m_LevelGen, (unsigned long long)W.MaterialGenSum(), (unsigned long long)SkyKey, m_LinkState); std::fflush(stdout); }     // (measurement)
            if (Key != m_LinkKey) { m_LinkKey = Key; m_LinkState = 0; m_LinkSince = Frame; m_LinkItems.clear(); m_bLinksLocal = false; }
            if (m_LinkState == 0 && Frame >= m_LinkSince + std::uint64_t(Settle))
            {
                for (int i = 0; i < W.InstanceCount(); ++i)
                    if (W.IsAlive(i) && W.Level(i) == 0) for (std::size_t s = 0; s < W.InstanceSurfels0(i); ++s) m_LinkItems.push_back({ i, int(s) });
                if (xlionrender::Env("XLION_GI_SURFEL_STATS"))      // measurement: the surfel-count levers' upper bounds (xLION_Docs gi_convergence)
                {
                    std::size_t nFine = 0, nParent = 0, nNear[3] = {}, nCells[2] = {};
                    double SumR = 0; std::vector<float> Radii;
                    for (int i = 0; i < W.InstanceCount(); ++i)
                        if (W.IsAlive(i) && W.Level(i) == 0)
                        {
                            const auto& M = W.InstanceMesh(i);
                            nParent += M.m_Levels.size() > 1 ? M.m_Levels[1].size() : 0;
                            for (const auto& S : M.m_Levels[0]) { Radii.push_back((W.InstanceL2W(i) * (S.m_Center + v3{ S.m_Radius, 0, 0 }) - W.InstanceL2W(i) * S.m_Center).Length()); SumR += Radii.back(); }     // (world units: an instance can scale)
                        }
                    nFine = m_LinkItems.size();
                    std::sort(Radii.begin(), Radii.end());
                    const auto Pct = [&](float q) { return Radii.empty() ? 0.0f : Radii[std::min(Radii.size() - 1, std::size_t(q * float(Radii.size())))]; };
                    const float R = Pct(0.5f);       // (the median: a few huge surfels made the mean 3.1)
                    std::printf("GISTATS radii: mean %.4f, p5 %.4f, median %.4f, p95 %.4f, max %.4f\n", SumR / double(std::max<std::size_t>(Radii.size(), 1)), Pct(0.05f), Pct(0.5f), Pct(0.95f), Radii.empty() ? 0.0f : Radii.back());
                    for (int k = 0; k < 2; ++k)     // world-area placement: one surfel a cell (R, 1.4 R) and normal bucket (8 x 8 octahedral)
                    {
                        const float Cell = R * (k ? 1.4f : 1.0f);
                        std::unordered_set<std::uint64_t> Seen; Seen.reserve(nFine);
                        for (const auto& [i, s] : m_LinkItems)
                        {
                            const auto& S = W.InstanceMesh(i).m_Levels[0][std::size_t(s)];
                            const v3 P = W.InstanceL2W(i) * S.m_Center, N = (W.InstanceL2W(i) * (S.m_Center + S.m_Normal) - P).NormalizeCopy();
                            const float l1 = std::abs(N.m_X) + std::abs(N.m_Y) + std::abs(N.m_Z);
                            const int ox = std::clamp(int((N.m_X / l1 * 0.5f + 0.5f) * 8), 0, 7), oy = std::clamp(int((N.m_Y / l1 * 0.5f + 0.5f) * 8), 0, 7), oz = N.m_Z < 0;
                            const auto q = [&](float v) { return std::uint64_t(std::int64_t(std::floor(v / Cell)) & 0x3FFFF); };
                            Seen.insert(q(P.m_X) | q(P.m_Y) << 18 | q(P.m_Z) << 36 | std::uint64_t(ox | oy << 3 | oz << 6) << 54);
                        }
                        nCells[k] = Seen.size();
                    }
                    // the bake's own thinning rule minus its sight test (within R, cos > 0.8, a tenth of R off the plane): a lower bound of
                    // what re-thinning the same surfels could reach - per instance, in its mesh space (sight only ever keeps more)
                    std::size_t nThin = 0;
                    for (int i = 0; i < W.InstanceCount(); ++i)
                    {
                        if (!W.IsAlive(i) || W.Level(i) != 0) continue;
                        const auto& L0 = W.InstanceMesh(i).m_Levels[0];
                        if (L0.empty()) continue;
                        const float Rm = L0[0].m_Radius;
                        std::unordered_map<std::uint64_t, std::vector<int>> Grid;
                        const auto Key = [&](const v3& P, int dx, int dy, int dz) { const auto q = [&](float v, int d) { return std::uint64_t(std::int64_t(std::floor(v / Rm)) + d) & 0x1FFFFF; }; return q(P.m_X, dx) | q(P.m_Y, dy) << 21 | q(P.m_Z, dz) << 42; };
                        std::vector<int> Kept;
                        for (int s = 0; s < int(L0.size()); ++s)
                        {
                            bool bTaken = false;
                            for (int dz = -1; dz <= 1 && !bTaken; ++dz) for (int dy = -1; dy <= 1 && !bTaken; ++dy) for (int dx = -1; dx <= 1 && !bTaken; ++dx)
                                if (const auto It = Grid.find(Key(L0[std::size_t(s)].m_Center, dx, dy, dz)); It != Grid.end())
                                    for (int k : It->second)
                                    {
                                        const auto& A = L0[std::size_t(k)]; const auto& B = L0[std::size_t(s)];
                                        if ((A.m_Center - B.m_Center).Length() < Rm && A.m_Normal.Dot(B.m_Normal) > 0.8f && std::abs((A.m_Center - B.m_Center).Dot(B.m_Normal)) < 0.1f * Rm) { bTaken = true; break; }
                                    }
                            if (bTaken) continue;
                            Grid[Key(L0[std::size_t(s)].m_Center, 0, 0, 0)].push_back(s);
                            ++nThin;
                        }
                    }
                    std::printf("GISTATS the bake's thinning without its sight test: %zu of %zu (sight keeps %.1fx more)\n", nThin, nFine, double(nFine) / double(std::max<std::size_t>(nThin, 1)));
                    for (const auto& [i, s] : m_LinkItems)
                    {
                        const v3 D = W.InstanceL2W(i) * W.InstanceMesh(i).m_Levels[0][std::size_t(s)].m_Center - m_Eye;
                        const float d = std::sqrt(D.Dot(D));
                        nNear[0] += d < 10; nNear[1] += d < 20; nNear[2] += d < 40;
                    }
                    std::printf("GISTATS fine %zu (world radius %.4f), parents %zu; world-cell placement %zu at R, %zu at 1.4 R; fine within 10/20/40 m of the camera %zu/%zu/%zu\n",
                                nFine, R, nParent, nCells[0], nCells[1], nNear[0], nNear[1], nNear[2]); std::fflush(stdout);
                }
                m_LinkCursor = 0; m_LinkState = m_LinkItems.empty() ? 3 : 1;
                ++m_nLinkBuilds;
                SnapshotLinked(W);                  // (what the links are built against: each instance's placement and material)
                m_LocalState = 0;
                m_LinkT0 = std::chrono::steady_clock::now();
            }
            if (m_LinkState == 1)
            {
                if (!BuildLinks(Window, W, L, m_LinkItems, Rays, m_LinkCursor, std::size_t(PerFrame))) { m_LinkState = 3; return; }
                m_LinkCursor += std::size_t(PerFrame);
                if (m_LinkCursor >= m_LinkItems.size()) { m_LinkState = 2; m_LinkReady = Frame + 2; }
            }
            if (m_LinkState == 2 && Frame >= m_LinkReady)
            {
                if (m_LinkSolves == 0) std::printf("GILINKS %zu surfels' links built in %.0f ms (%d rays each, %d a frame); solving\n", m_LinkItems.size(),
                                                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m_LinkT0).count(), Rays, PerFrame), std::fflush(stdout);
                if (m_LinkSolves == 0 && xlionrender::Env("XLION_GEOM_SIZES"))      // measurement: the GI's GPU memory (MB)
                {
                    const auto MB = [](std::size_t b) { return double(b) / (1024.0 * 1024.0); };
                    const std::size_t n = m_LinkItems.size();
                    std::printf("GIMEM data %.1f, BVH nodes %.1f + tri4 %.1f, links %.1f (+ its device-local copy %.1f), hit clusters %.1f (+ %.1f), D/F/items %.1f MB\n",
                                MB(m_Data.size() * 4), MB(m_Scene.m_Nodes.size() * sizeof(m_Scene.m_Nodes[0])), MB(m_Scene.m_Tri4.size() * sizeof(m_Scene.m_Tri4[0])),
                                MB(2 * links_v * n * 8), 0.0, MB(hits_v * n * 16), 0.0, MB(n * (16 * 2 + 32 * 2 + 16 * 3))), std::fflush(stdout);
                }
                LocalRebuild(Window, W, L, Frame, Rays, PerFrame);
                // The lights' first bounce: all at once the first time; after a light changes, a GPU-time budget a frame (methodology 3,
                // the GI's 2 ms slice; HTraceWSGI's fixed per-frame budgets, Lumen's 1/32 of the surface cache a frame). Its unit:
                // relight_unit_v items in a row, round-robin from where the last frame stopped; a change owes a whole round. The coarse level
                // first, as Tomas asked, by construction: the bake throws its darts in a shuffled order, so an instance's surfel order is
                // spatially random and any run of items an even sample of it - the first units of a round light the whole scene at low
                // frequency (the display filter's freshness fills between them). (An every-8th-item stride for that was slow - scattered
                // memory, over 1 ms a 128-item unit: 80 ms a frame; and the chunks' centers, for a nearest-first order, were all the
                // instance's: a run of random surfels has no place)
                static const bool s_bNoRelight = xlionrender::Env("XLION_GI_NO_RELIGHT") != nullptr;      // (measurement: the relight's upper bound)
                const std::size_t nItems = m_LinkItems.size();
                const std::size_t nUnits = (nItems + relight_unit_v - 1) / relight_unit_v;
                if (!m_bLinkDirValid)
                {
                    // (timed: the GPU ms an item - one big dispatch, where a timestamp's error, the tail of the work queued before it, is small)
                    if (m_bRelightTS) Window.WriteTimestamp(m_RelightTS, 0);
                    if (RelightLinks(Window, nItems)) { m_LinkDirKey = DirKey; m_RelightOwed = 0; }
                    if (m_bRelightTS) { Window.WriteTimestamp(m_RelightTS, 1); m_RelightTimedItems = nItems; }
                }
                else if (!s_bNoRelight && nUnits > 0 && !(m_bSunMapHold && DirKey != m_LinkDirKey))
                {
                    // a change: a round; a change during one: the round goes on (its end is the display's next complete solution: a
                    // restart would never end under a moving sun), another round after it
                    if (DirKey != m_LinkDirKey)
                    {
                        if (m_RelightOwed == 0) { ++m_RelightEpoch; m_RelightOwed = nUnits; m_RelightCursor = 0; }
                        else m_bRelightAgain = true;
                        m_LinkDirKey = DirKey;
                    }
                    else if (m_RelightOwed == 0 && m_bRelightAgain) { m_bRelightAgain = false; ++m_RelightEpoch; m_RelightOwed = nUnits; m_RelightCursor = 0; }
                    // Its cost: max(latency, units x throughput). The throughput (ms a unit) from the full relight's one big dispatch; the
                    // latency from the budgeted frames: a few units fill a few of the GPU's units, each item a serial chain of shadow rays (the
                    // sun's, every lamp's in reach) - Bistro: 1 unit 1.85 ms, 44 units the same, all 466 units 8.3 ms. A frame takes as many
                    // units as the larger of its budget and that latency buys: a round in ~5 frames, not 466
                    if (m_RelightTS.getResults(m_RelightNs) && m_RelightNs.size() >= 2 && m_RelightNs[1] > m_RelightNs[0])
                    {
                        const double Ms = double(m_RelightNs[1] - m_RelightNs[0]) * 1e-6;
                        if (m_bRelightTimingPinned) {}
                        else if (m_RelightTimedItems > 0) m_RelightMsUnit = Ms / double(m_RelightTimedItems) * double(relight_unit_v);
                        else if (m_bRelightTimedFrame) m_RelightLatencyMs = m_RelightLatencyMs > 0 ? 0.8 * m_RelightLatencyMs + 0.2 * Ms : Ms;
                        m_RelightTimedItems = 0; m_bRelightTimedFrame = false;
                    }
                    static const char* s_pMs = xlionrender::Env("XLION_GI_RELIGHT_MS");     // (measurement: the budget)
                    const double BudgetMs = s_pMs ? std::atof(s_pMs) : double(m_RelightBudgetMs);
                    const std::size_t PerFrame = m_RelightMsUnit > 0 ? std::clamp(std::size_t(std::max(BudgetMs, m_bRelightLatencyFloor ? m_RelightLatencyMs : 0.0) / m_RelightMsUnit), std::size_t(1), nUnits) : std::size_t(16);
                    const std::size_t nTake = std::min(m_RelightOwed, PerFrame);
                    static const bool s_bTrace = xlionrender::Env("XLION_GPU_TIMES") != nullptr;     // (measurement: the relight's budget at work)
                    if (s_bTrace && (Frame % 60 == 0 || m_RelightOwed == nUnits))
                    {
                        std::printf("GIRELIGHT frame %llu: %zu of %zu units owed, %zu this frame (budget %.2f ms, latency %.2f ms, %.4f ms a unit measured), epoch %u\n", (unsigned long long)Frame, m_RelightOwed, nUnits, nTake, BudgetMs, m_RelightLatencyMs, m_RelightMsUnit, m_RelightEpoch);
                        std::fflush(stdout);
                    }
                    if (nTake > 0)
                    {
                        if (m_bRelightTS) Window.WriteTimestamp(m_RelightTS, 0);
                        m_RelightCursor %= nUnits;
                        const std::size_t a = std::min(nTake, nUnits - m_RelightCursor);
                        (void)RelightLinks(Window, nItems, m_RelightCursor * relight_unit_v, a * relight_unit_v);
                        if (nTake > a) (void)RelightLinks(Window, nItems, 0, (nTake - a) * relight_unit_v);     // (the wrap)
                        m_RelightCursor = (m_RelightCursor + nTake) % nUnits; m_RelightOwed -= nTake;
                        // the round's end: the smoothing once more over every item - a unit smoothed when its neighbours (other units)
                        // still held the old light (3.99% off at the end of a round in the test; no rays, a neighbour average)
                        if (m_RelightOwed == 0) (void)SmoothLinks(Window, nItems);
                        if (m_bRelightTS) { Window.WriteTimestamp(m_RelightTS, 1); m_bRelightTimedFrame = true; }
                    }
                }
                if (SolveLinks(Window, m_LinkItems.size())) ++m_LinkSolves;
                // GI sections: the solve wrote every surfel's light, the ghosts' too (their own links): they take their owners' again, or
                // a section's border steps (Submit's copy ran before the solve)
                if (m_bGhosts && m_nGhosts)
                {
                    xgpu::buffer* B[] = { &m_DataB, &m_GhostB };
                    const int Push[4] = { int(m_nGhosts), 0, 0, 0 };
                    Window.Dispatch(m_GhostsC, B, Push, sizeof(Push), int((m_nGhosts + 63) / 64));
                }
            }
        }

        // What BuildLinks wrote (its frame done) as the world's transport: rows in Items' order (all of the world's level-0 surfels, in
        // order: the CPU's rows), the tail grouped by instance (world::TruncateTransport's tail through the instances)
        static float HalfToFloat(std::uint16_t h) noexcept
        {
            const std::uint32_t e = (h >> 10) & 31u, m = h & 1023u;
            const float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? std::numeric_limits<float>::infinity() : std::ldexp(float(m | 1024u), int(e) - 25);
            return (h & 0x8000u) ? -v : v;
        }
        bool ReadLinks(const world& W, std::span<const std::array<int, 2>> Items, world::transport& T, double* pDropped = nullptr) noexcept
        {
            if (!m_bLinks || Items.empty() || !m_bLinkReadback) return false;
            std::vector<std::array<std::uint32_t, 2>> Lk(2 * links_v * Items.size());
            std::vector<std::array<float, 4>> Dk(Items.size());
            std::vector<std::array<std::uint32_t, 4>> Hk(hits_v * Items.size());
            if (m_LinkReadB.MemoryMap(0, int(2 * Lk.size()), [&](void* p) { std::memcpy(Lk.data(), p, Lk.size() * 8); })) return false;
            if (m_LinkDB.MemoryMap(0, int(Dk.size()), [&](void* p) { std::memcpy(Dk.data(), p, Dk.size() * 16); })) return false;
            if (m_LinkHitReadB.MemoryMap(0, int(4 * Hk.size()), [&](void* p) { std::memcpy(Hk.data(), p, Hk.size() * 16); })) return false;
            T = {};
            T.m_InstFirst.push_back(0);
            for (int i = 0; i < W.InstanceCount(); ++i) T.m_InstFirst.push_back(T.m_InstFirst.back() + std::uint32_t(W.IsAlive(i) ? W.InstanceSurfels0(i) : 0));
            T.m_First.push_back(0); T.m_AFirst.push_back(0); T.m_HitFirst.push_back(0);
            double Drop = 0;
            for (std::size_t k = 0; k < Items.size(); ++k)
            {
                T.m_D.push_back(v3{ Dk[k][0], Dk[k][1], Dk[k][2] }); Drop += Dk[k][3];
                // its hit clusters (the shader's packing: half offsets from its center, half albedo, an octahedral snorm normal)
                const v3 C = W.InstanceL2W(Items[k][0]) * W.InstanceMesh(Items[k][0]).m_Levels[0][std::size_t(Items[k][1])].m_Center;
                for (std::size_t q = 0; q < hits_v; ++q)
                {
                    const auto& h = Hk[hits_v * k + q];
                    const auto Half = [](std::uint32_t u) { return HalfToFloat(std::uint16_t(u & 0xFFFFu)); };
                    const v3 A{ Half(h[1] >> 16), Half(h[2]), Half(h[2] >> 16) };
                    if (A.m_X + A.m_Y + A.m_Z <= 0) continue;
                    const auto Sn = [](std::uint32_t u) { return std::max(float(std::int16_t(u & 0xFFFFu)) / 32767.0f, -1.0f); };
                    float ex = Sn(h[3]), ey = Sn(h[3] >> 16);
                    v3 Nn{ ex, ey, 1 - std::abs(ex) - std::abs(ey) };
                    if (Nn.m_Z < 0) { const float x = Nn.m_X, y = Nn.m_Y; Nn.m_X = (1 - std::abs(y)) * (x >= 0 ? 1.0f : -1.0f); Nn.m_Y = (1 - std::abs(x)) * (y >= 0 ? 1.0f : -1.0f); }
                    T.m_Hits.push_back({ C + v3{ Half(h[0]), Half(h[0] >> 16), Half(h[1]) }, Nn.NormalizeCopy(), A });
                }
                T.m_HitFirst.push_back(std::uint32_t(T.m_Hits.size()));
                T.m_Group.push_back(std::uint32_t(Items[k][0]));
                for (int q = 0; q < 2 * links_v; ++q)
                {
                    const auto& e = Lk[2 * links_v * k + std::size_t(q)];
                    if (e[0] == 0xFFFFFFFFu) continue;
                    const v3 w = UnpackRGB9E5(e[1]);
                    if (e[0] & 0x80000000u) { T.m_AGroup.push_back(e[0] & 0x7FFFFFFFu); T.m_AW.push_back(w); }
                    else { T.m_Col.push_back(T.m_InstFirst[e[0] >> 16] + (e[0] & 0xFFFFu)); T.m_W.push_back(w); }
                }
                T.m_First.push_back(std::uint32_t(T.m_Col.size())); T.m_AFirst.push_back(std::uint32_t(T.m_AGroup.size()));
            }
            T.m_GroupSize.assign(std::size_t(W.InstanceCount()), 0);
            for (int i = 0; i < W.InstanceCount(); ++i) T.m_GroupSize[std::size_t(i)] = T.m_InstFirst[std::size_t(i) + 1] - T.m_InstFirst[std::size_t(i)];
            if (pDropped) *pDropped = Drop;
            return true;
        }

        // A slice: the ranges from First whose estimated rays fit Rays (one at least); the end. What is left of the batch after it, when
        // under a quarter of Rays, goes in it too (up to 25% over this frame): a slice costs a fixed part whatever its size, and the next
        // batch is picked only once this one is all in - the leftover took a frame of its own (Police: ~1.1k rays every third frame)
        static std::size_t SliceEnd(std::span<const world::gpu_range> Ranges, std::size_t First, int Rays) noexcept
        {
            std::size_t End = First;
            int Est = 0;
            while (End < Ranges.size() && (End == First || Est + Ranges[End].m_Rays <= Rays)) Est += Ranges[End++].m_Rays;
            int Rest = 0;
            for (std::size_t k = End; k < Ranges.size(); ++k) Rest += Ranges[k].m_Rays;
            return Rest > 0 && Rest <= Rays / 4 ? Ranges.size() : End;
        }

        // The rays the world may pick for a batch: batch_frames_v frames of slices
        static constexpr int batch_frames_v = 4;
        int BatchRays(void) const noexcept { return m_Budget * batch_frames_v; }
        std::size_t LinkSolves(void) const noexcept { return m_LinkSolves; }     // (tests)
        int LinkState(void) const noexcept { return m_LinkState; }

        // The rays the next slice may have: what fits BudgetMs at the last slice's rate. Within it the budget grows (at most doubling), past
        // it it shrinks (at most halving). A slice within it never shrinks it: a small one is bound by the rays' latency, not the GPU's
        // width, and its rate says too little (one rate for every batch kept the budget at a small batch's: 3.4k rays a frame in Police)
        int Budget(float BudgetMs) noexcept
        {
            if (m_bMeasured && m_LastRays > 0)
            {
                const double Fit = double(m_LastRays) * double(BudgetMs) / std::max(m_LastMs, 1e-3);
                // (within it, a quarter more at least: a latency-bound slice takes about the same time with more rays, so the fit alone
                // never finds the GPU's width; past it the next slice shrinks to the fit)
                const double B   = m_LastMs <= BudgetMs ? std::max(1.25 * m_Budget, std::min(Fit, 2.0 * m_Budget)) : std::max(Fit, 0.5 * m_Budget);
                m_Budget = std::clamp(int(B), 1024, 1 << 22);
            }
            m_bMeasured = false;
            return m_Budget;
        }

        // G4: the shown light of every instance (UpdateShown's: pass 0, Passes filter passes, saturated) into the renderer's ring: Light (3
        // vec4 a surfel) and Moments (16 uints), from surfel Base of them (this frame's region). Places: per world instance its place in
        // the region (its mean there, its surfels after it; -1: not drawn). After Submit (the slice committed this frame is in it)
        bool Show(xgpu::window& Window, std::span<const int> Places, xgpu::buffer& Light, xgpu::buffer& Moments, int Base, int Passes, float Saturation, bool bBlend = false) noexcept
        {
            if (m_nShown == 0 || m_Data.empty()) return false;
            std::vector<int> P(Places.begin(), Places.end());
            P.resize(2 * std::size_t(std::max<std::uint32_t>(m_Data[1], 1)), -1);     // (per instance: its place, its mean or -1)
            auto& PlaceB = m_PlaceB2[m_nShows++ % 2];                  // (two: the frame before may still read its copy)
            if (!Fit(PlaceB, int(sizeof(int)), P.size(), "GI: PlaceB") || PlaceB.MemoryMapFrameRegion(0, int(P.size()), [&](void* p) { std::memcpy(p, P.data(), P.size() * sizeof(int)); })) return false;
            // The shown light and its target, the last complete solution (xlionrender_gi_filter_comp.glsl mode 2): new ones when the surfels'
            // count changes (no history: the solution as it is). The target is this frame's solution unless a relight round is owed (its
            // surfels part old, part new: the target stays the last complete one); the shown light moves toward it by one fraction for
            // every surfel, 1 - exp(-dt / tau)
            const auto Now = std::chrono::steady_clock::now();
            float Dt = m_ShownN == m_nShown ? float(std::chrono::duration<double>(Now - m_ShownT).count()) : 0.0f;
            m_ShownT = Now;
            if (m_ShownN != m_nShown)
            {
                if (!Local(m_ShownB, std::vector<float>(9 * m_nShown, 0.0f)) || !Local(m_TargetB, std::vector<float>(9 * m_nShown, 0.0f))) return false;
                m_ShownN = m_nShown; Dt = 0;
            }
            static const bool s_bNoBlend = xlionrender::Env("XLION_GI_NO_BLEND") != nullptr;     // (measurement: the blend off)
            if (s_bNoBlend || !bBlend) Dt = 0;
            const bool  bComplete = Dt == 0 || !(m_LinkState == 2 && (m_RelightOwed > 0 || !m_bLinkDirValid));
            const float A = Dt > 0 ? 1.0f - std::exp(-std::min(Dt, 0.25f) / show_tau_v) : 1.0f;     // (a hitch: one step, not a jump)
            std::uint32_t ABits; std::memcpy(&ABits, &A, sizeof(ABits));
            xgpu::buffer* Bufs[] = { &m_DataB, &m_OwnerB, &m_ScratchB, &PlaceB, &Light, &Moments, &m_DataB, &m_DataB, &m_ShownB, &m_TargetB };
            struct { int m_Mode, m_N, m_Src, m_Base; float m_Saturation; int m_Pad0, m_Pad1, m_Pad2; } Push{ 0, int(m_nShown), 1, Base, Saturation, 0, 0, 0 };
            const int Groups = int((m_nShown + 63) / 64);
            static const bool s_bTimes = xlionrender::Env("XLION_GPU_TIMES") != nullptr;     // measurement: the three steps' GPU time
            if (s_bTimes && !m_ShowTimesOk) { xgpu::device D; Window.getDevice(D); m_ShowTimesOk = D.Create(m_ShowTimes, { .m_Count = 4 }) == nullptr; }
            const bool bT = s_bTimes && m_ShowTimesOk;
            if (bT)
            {
                std::vector<std::uint64_t> Ns;
                if (m_ShowTimes.getResults(Ns) && Ns.size() >= 4 && Ns[3] > Ns[0])
                {
                    for (int k = 0; k < 3; ++k) m_ShowSum[k] += (Ns[k + 1] - Ns[k]) * 1e-6;
                    if (++m_nShowSum == 120)
                    {
                        std::size_t nDrawn = 0; for (std::size_t i = 0; i < P.size(); i += 2) nDrawn += P[i] >= 0;
                        std::printf("GISHOW %zu surfels: pass 0 %.2f, %d filter passes %.2f, into the rings %.2f ms; %zu of %zu instances drawn\n", m_nShown, m_ShowSum[0] / 120, Passes, m_ShowSum[1] / 120, m_ShowSum[2] / 120, nDrawn, P.size() / 2);
                        std::fflush(stdout); m_nShowSum = 0; for (auto& v : m_ShowSum) v = 0;
                    }
                }
                Window.WriteTimestamp(m_ShowTimes, 0);
            }
            Window.Dispatch(m_Filter, Bufs, &Push, sizeof(Push), Groups);             // pass 0 into the first array
            if (bT) Window.WriteTimestamp(m_ShowTimes, 1);
            const int nP = std::clamp(Passes, 0, 16);
            for (int p = 1; p <= nP; ++p) { Push.m_Mode = 1; Push.m_Src = (p - 1) % 2; Window.Dispatch(m_Filter, Bufs, &Push, sizeof(Push), Groups); }
            if (bT) Window.WriteTimestamp(m_ShowTimes, 2);
            Push.m_Mode = 2; Push.m_Src = nP % 2; Push.m_Pad1 = bComplete ? 1 : 0; Push.m_Pad2 = int(ABits);
            Window.Dispatch(m_Filter, Bufs, &Push, sizeof(Push), int((16 * m_nShown + 63) / 64));      // (16 invocations a surfel: coalesced stores)
            if (bT) Window.WriteTimestamp(m_ShowTimes, 3);
            return true;
        }

        // Experiment X1 (XLION_GI_CLIP, xLION_Docs gi_next_level_analysis.md; xlionrender_gi_clip_comp.glsl): the shown light into a camera-centred
        // clipmap. A sweep: the target cleared, every surfel splat around the eye it started with, PerFrame a frame; at its end the target
        // becomes what the gather reads, with that eye. ponytail: the whole clipmap again every sweep, 2 copies (X2 measures the real update)
        static constexpr int clip_dim_v = 64, clip_levels_v = 4;
        bool ClipStep(xgpu::window& Window, const v3& Eye, float Cell, int PerFrame, bool bSight) noexcept
        {
            if (!m_bClip || m_nShown == 0 || !m_ShownB.m_Private) return false;
            const std::size_t nEntries = std::size_t(clip_levels_v) * clip_dim_v * clip_dim_v * clip_dim_v * 6;
            for (auto& B : m_ClipB) if (!B.m_Private && !FitLocal(B, 16, nEntries)) return false;
            struct { float m_EyeCell[4]; int m_First, m_Count, m_Mode, m_Sight, m_TlasRoot, m_PrimOffset, m_Pad0, m_Pad1; } Push{ { m_ClipEye[0], m_ClipEye[1], m_ClipEye[2], Cell }, 0, 0, 0, bSight ? 1 : 0, m_Scene.m_TlasRoot, m_Scene.m_PrimOffset, 0, 0 };
            xgpu::buffer* B[] = { &m_Nodes, &m_Tri4, &m_Inst, &m_Tlas, &m_DataB, &m_OwnerB, &m_ShownB, &m_ClipB[1 - m_ClipRead] };
            if (m_ClipCleared < nEntries)                   // (the target cleared, a chunk a frame)
            {
                const std::size_t n = std::min<std::size_t>(nEntries - m_ClipCleared, std::size_t(1) << 22);
                Push.m_Mode = 1; Push.m_First = int(m_ClipCleared); Push.m_Count = int(n);
                Window.Dispatch(m_ClipC, B, &Push, sizeof(Push), int((n + 63) / 64));
                m_ClipCleared += n;
                if (m_ClipCleared >= nEntries) { m_ClipEye = { Eye.m_X, Eye.m_Y, Eye.m_Z }; m_ClipNext = 0; }
                return true;
            }
            const std::size_t n = std::min<std::size_t>(m_nShown - std::min<std::size_t>(m_ClipNext, m_nShown), std::size_t(std::max(PerFrame, 64)));
            Push.m_Mode = 0; Push.m_First = int(m_ClipNext); Push.m_Count = int(n);
            Window.Dispatch(m_ClipC, B, &Push, sizeof(Push), int((n + 63) / 64));
            m_ClipNext += n;
            if (m_ClipNext >= m_nShown)                     // (done: the gather reads it from now on, the other is the next target)
            {
                m_ClipRead = 1 - m_ClipRead; m_ClipReadEye = m_ClipEye; m_bClipValid = true; m_ClipCleared = 0; ++m_nClipSweeps;
            }
            return true;
        }
        // The GI's ground truth (XLION_GI_REF, xlionrender_gi_ref_comp.glsl): PerFrame paths a frame over the pixels the gather wrote
        // The screen's samples (the gather writes them, the reference's and the voxels' rays start from them) for nPixels and their header: they grow
        // with the view. (Made once at the first view's size, a larger one - the editor's window maximized after the level opened - wrote its header
        // past the end; every voxel ray read no header and returned at once, the store frozen with what the first frames saw of a half-loaded level:
        // sunlit squares in Bistro Game's shaded street, Tomas 2026-11-07)
        bool FitScreen(std::size_t nPixels) noexcept { return FitLocal(m_RefSampleB, 32, nPixels + 1) && FitLocal(m_RefAccumB, 32, nPixels); }
        bool RefStep(xgpu::window& Window, std::size_t nPixels, std::uint64_t Frame, int PerFrame, int Bounces, std::uint32_t LightsKey) noexcept
        {
            if (!m_bRef || m_Data.empty() || m_Scene.m_bEmpty || nPixels == 0) return false;
            if (!FitScreen(nPixels)) return false;
            if (LightsKey != m_RefLightsKey) { m_RefLightsKey = LightsKey; ++m_RefEpoch; }      // (the lights changed: every pixel starts over)
            const struct { int m_nPixels, m_First, m_Count, m_Frame, m_TlasRoot, m_PrimOffset, m_Bounces, m_Epoch; } Push{ int(nPixels), int(m_RefNext % nPixels), PerFrame, int(Frame), m_CharactersIn >= 1 ? m_Scene.m_TlasRootAll : m_Scene.m_TlasRoot, m_Scene.m_PrimOffset, Bounces, m_RefEpoch };
            xgpu::buffer* B[] = { &m_Nodes, &m_Tri4, &m_Inst, &m_Tlas, &m_DataB, &m_RefSampleB, &m_RefAccumB };
            Window.Dispatch(m_RefC, B, &Push, sizeof(Push), (PerFrame + 3) / 4);
            m_RefNext += std::size_t(PerFrame);
            return true;
        }
        // Experiment X1c (XLION_GI_VOX; xlionrender_gi_ref_comp.glsl VoxMain): rays from the screen's points into voxels of light on the surfaces.
        // A sparse store: vox_slots_v faces of 3 entries, 50 MB whatever the scene
        // KeepMax: the most samples a face keeps; a face notices a change of its own light and starts over (VoxStore), the rest stay as they are
        // Milestone A (milestone_a_impl_2026-11-13.md): this frame's movers - a skinned draw's probe lattice, 2 x 3 x 2, world-aligned, absolute world
        struct mover { float m_Origin[3]; float m_CellXZ; float m_CellY; bool m_bReset; float m_Alpha = 0.0f; };      // (m_Alpha: its probes' blend this frame, 0: the common one)
        static constexpr std::uint32_t      mover_max_v = 64, probe_rays_v = 32;      // (2026-11-13: 8 rays a probe a frame left the characters' light flickering on 17 % of their pixels - noise-limited: a 3 s history cut it to 5 %; 32 rays: 7 characters ~2.7k rays)
        static constexpr std::uint32_t      vox_probe_base_v = (1u << 21) * 3 + 4;      // (xlionrender_vox_read.glsl, _vox_levels.glsl)
        // (the per-face freeze's words, a uint a slot, after the probes and their scratch: xlionrender_gi_ref.glsl vox_freeze_base_v - 8 MB)
        static constexpr std::uint32_t      vox_freeze_base_v = vox_probe_base_v + mover_max_v * 12 * 4 * (1 + probe_rays_v);
        // (the lamps' marks, XLION_VOX_LAMP_MARKS: a ring of 16 blocks of 64 marks of 2 entries, one block written a frame: xlionrender_gi_ref.glsl vox_marks_base_v - 33 KB)
        static constexpr std::uint32_t      vox_marks_base_v = vox_freeze_base_v + (1u << 21) / 4, vox_marks_size_v = 2 * 16 * 64;
        // XLION_VOX_FREEZE=<samples> (1: the face's window, KeepMax; 0: off): the per-face freeze - static_settle_plan v4; on, the global settle stop's default is off
        static int FreezeBudget(int Keep) noexcept { static const int s = [] { const char* p = xlionrender::Env("XLION_VOX_FREEZE"); return p ? std::atoi(p) : 0; }(); return s == 1 ? Keep : s; }
        bool HasMovers(void) const noexcept { return !m_Movers.empty(); }
        static constexpr std::uint32_t      mover_ring_v = 4;      // (frames in flight + the one recorded: instance::ring_frames_v 3, one spare)
        void SetMovers(std::vector<mover>&& M, float Alpha, float ValidStep) noexcept { m_Movers = std::move(M); m_MoverAlpha = Alpha; m_MoverValidStep = ValidStep; }
        // XLION_VOX_LANES=16 (without characters in the rays): the voxel rays in work groups of 16, not 4: faster from some 8,192 rays a frame on, slower at 2,048
        // (32,768 rays with XLION_VOX_MARK_SHARE: 2.39 -> 1.71 ms, laptop RTX 3070, 2026-12-27; the flicker is the ray count's, not the groups')
        // XLION_VOX_LANES=16: the room's rays in groups of 16 when there are many of them. Launching a group has its price: groups of 16 halved the dark room's rays (33,000 a frame) together with
        // XLION_VOX_MARK_SHARE, and with Bistro's 2,048 they were slower, as its rays wait for each other
        static constexpr int vox_lanes_v = 4, vox_many_rays_v = 8192;
        static bool Vox16(void) noexcept { static const bool s = [] { const char* p = xlionrender::Env("XLION_VOX_LANES"); return p && CharactersInLight()[0] < 2 && std::atoi(p) == 16; }(); return s; }
        // The light's own clock: the wall's, or with XLION_FIXED_STEP=1 and XLION_MAX_FPS=<n> (a test's, xlioncore_test_clock.h) 1/n s a step of the voxels: with XLION_VOX_RAYS=<rays> a light test
        // then gives the same on a busy PC. VoxStep moves it, once a frame (one view with GI). It starts at an hour: 0 means never
        static std::chrono::steady_clock::time_point VoxClock(bool bStep = false) noexcept
        {
            static const double s_Step = [] { const char* pF = xlionrender::Env("XLION_FIXED_STEP"); const char* pM = xlionrender::Env("XLION_MAX_FPS"); const double n = pM ? std::atof(pM) : 0.0; return pF && *pF == '1' && n > 0.0 ? 1.0 / n : 0.0; }();
            static std::atomic<std::uint64_t> s_n{ 0 };
            if (s_Step <= 0.0) return std::chrono::steady_clock::now();
            if (bStep) ++s_n;
            return std::chrono::steady_clock::time_point{ std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(3600.0 + double(s_n.load()) * s_Step)) };
        }
        // The voxels' light gathered from nothing again (the store cleared by the next steps)
        void RestartVox(void) noexcept { m_VoxCleared = 0; m_VoxRaysSince = 0.0; m_VoxLightsMoved = VoxClock(); m_DriftCalmSince = {}; }
        bool VoxStep(xgpu::window& Window, std::size_t nPixels, std::uint64_t Frame, int PerFrame, int KeepMax, float Cell, const v3& Eye, const v3& Look, std::uint32_t LightsKey, const xgpu::texture& SceneHDR, int HalfW, bool bLit) noexcept
        {
            const std::array<const xgpu::texture*, 1> VoxTex{ &SceneHDR };
            // The lights still for a while: no face can have changed, the noise can't start one over: the light settles and the flicker dies out, with fewer rays too (ponytail: moving objects aren't in the key)
            const auto VoxNow = VoxClock(true);
            if (LightsKey != m_VoxLightsKey) { m_VoxLightsKey = LightsKey; m_VoxLightsMoved = VoxNow; m_VoxRaysSince = 0.0; m_DriftCalmSince = {}; }
            const bool bStill = std::chrono::duration<float>(VoxNow - m_VoxLightsMoved).count() > 0.5f;      // (seconds: a game can't promise its frame rate)
            // VoxQuiet: fewer rays only when nothing asks for them: the eye still too (a moving eye's new cells fill from them: a quarter of them drew a bubble around it, Tomas). A nudge asks for nothing (Tomas: it dropped the frame):
            // the eye has to leave a place by a quarter of a cell, a slow drift counts too. How far it went since the rays last slept says how long they stay: a nudge a second, past a metre or so the old ten (a long way: much is new; a second alone left 2.5 % off at 5 s against .8). A turn asks for nothing yet: rays stay one frame in 8 (ponytail: what a turn brings in fills slowly; wake on a large turn if it shows)
            const v3 dv{ Eye.m_X - m_VoxEyeAt[0], Eye.m_Y - m_VoxEyeAt[1], Eye.m_Z - m_VoxEyeAt[2] };
            if (VoxQuiet()) m_VoxTravel = 0.0f;
            // (a turn wakes them too, Tomas 2026-11-12: after a still view went quiet, the surfaces a turn brought in got a ray one frame in 8 - not resolved
            // at all. The view's forward (clip w's row) past ~3 degrees from where the rays last woke counts as a move of the eye)
            {
                const float Ll = std::sqrt(Look.Dot(Look)), La = std::sqrt(m_VoxLookAt[0] * m_VoxLookAt[0] + m_VoxLookAt[1] * m_VoxLookAt[1] + m_VoxLookAt[2] * m_VoxLookAt[2]);
                const float Cs = Ll > 0.0f && La > 0.0f ? (Look.m_X * m_VoxLookAt[0] + Look.m_Y * m_VoxLookAt[1] + Look.m_Z * m_VoxLookAt[2]) / (Ll * La) : 0.0f;
                if (Cs < 0.9986f) { m_VoxEyeMoved = VoxNow; m_VoxRaysSince = 0.0; m_DriftCalmSince = {}; m_VoxLookAt = { Look.m_X, Look.m_Y, Look.m_Z }; }
            }
            if (dv.Dot(dv) > Cell * Cell * 0.0625f) { m_VoxEyeMoved = VoxNow; m_VoxRaysSince = 0.0; m_DriftCalmSince = {}; m_VoxTravel += std::sqrt(dv.Dot(dv)); m_VoxEyeAt = { Eye.m_X, Eye.m_Y, Eye.m_Z }; }
            // XLION_VOX_KEEP_TIME=1: while the lights move a face's window is a time, not a number of samples: KeepMax up to 16,384 rays a frame, with more rays as many more. With a fixed number
            // more rays made a face forget sooner, as noisy as before: a moving lamp flickered .49 % at 16,384 rays, .93 % at 65,536; four times the window there: .45 %, and it follows the lamp
            // as fast. Only while they move: with the lights still the longer window let a room's bounces fill in later (its glow on, after 15 s 27 % missing, not 17) - 2026-12-28
            // (2 s after the last move, not .5: a lamp that moves in steps lost it between two of them)
            static const bool s_bKeepTime = xlionrender::Env("XLION_VOX_KEEP_TIME") != nullptr;
            const int Keep = s_bKeepTime && std::chrono::duration<float>(VoxNow - m_VoxLightsMoved).count() < 2.0f ? std::clamp(int(std::int64_t(KeepMax) * PerFrame / 16384), KeepMax, std::max(KeepMax, 0xFFFF)) : KeepMax;
            if (!m_bVox || m_Data.empty() || m_Scene.m_bEmpty || nPixels == 0) return false;
            const std::size_t nEntries = std::size_t(vox_marks_base_v) + vox_marks_size_v;      // (the faces, then the movers' probes: vox_probe_base_v, then their rays' scratch, then the freeze words)
            if (!FitScreen(nPixels) || (!m_ClipB[0].m_Private && !FitLocal(m_ClipB[0], 16, nEntries, "GI: voxel store"))) return false;
            // (XLION_VOX_RELIGHT=<connections a frame>, a prototype: rays keep what they found, 200000 of them; that many are relit each frame, no traversal; its buffer a token otherwise)
            static const int s_Relight = [] { const char* p = xlionrender::Env("XLION_VOX_RELIGHT"); return p ? std::atoi(p) : 0; }();
            // (measurement, XLION_VOX_BRICKS=<frames>: the connections' token is the brick bitmaps instead - host-visible, marked by every face the
            // rays write (xlionrender_gi_ref.glsl VoxBrickMark); after that many frames their counts printed, VOXBRICKS, by linear counting)
            static const int s_Bricks = [] { const char* p = xlionrender::Env("XLION_VOX_BRICKS"); return p ? std::atoi(p) : 0; }();
            constexpr std::size_t brick_words_v = 4 + 3 * 65536;
            if (s_Bricks > 0 && s_Relight == 0)
            {
                if (!m_ConnB.m_Private || std::size_t(m_ConnB.getEntryCount()) < brick_words_v)
                {
                    std::vector<std::uint32_t> W(brick_words_v, 0u); W[3] = 0x42524B53u;
                    if (m_pDevice->Create(m_ConnB, { .m_Type = xgpu::buffer::type::STORAGE, .m_Usage = xgpu::buffer::setup::usage::CPU_WRITE_GPU_READ, .m_EntryByteSize = 4
                                                   , .m_EntryCount = int(brick_words_v), .m_pData = W.data(), .m_pName = "GI: vox brick bitmaps" })) return false;
                    m_BrickFrames = 0;
                    std::printf("VOXBRICKS on: the bitmaps made, the report after %d steps\n", s_Bricks); std::fflush(stdout);
                }
                if (++m_BrickFrames == s_Bricks)
                {
                    std::uint32_t* p = nullptr;
                    if (auto* pErr = m_ConnB.getMappedVirtualMemory(p); pErr || !p) { std::printf("VOXBRICKS: the bitmaps could not be mapped\n"); std::fflush(stdout); }
                    else
                    {
                        double n[3];
                        for (int r = 0; r < 3; ++r)
                        {
                            std::size_t Set = 0;
                            for (std::size_t w = 0; w < 65536; ++w) Set += std::size_t(std::popcount(p[4 + r * 65536 + w]));
                            const double M = double(1u << 21);
                            n[r] = -M * std::log(std::max(1.0 - double(Set) / M, 1e-9));      // (linear counting: distinct keys from the bits set)
                        }
                        std::printf("VOXBRICKS after %d frames: %.0f cells, %.0f 2x2x2 bricks (%.1f %% full), %.0f 4x4x4 bricks (%.1f %% full)\n", s_Bricks, n[0], n[1], 100.0 * n[0] / std::max(n[1] * 8.0, 1.0), n[2], 100.0 * n[0] / std::max(n[2] * 64.0, 1.0));
                        std::fflush(stdout);
                    }
                }
            }
            // (measurement, XLION_VOX_DRIFT=<frames>: the connections' token is host-visible, marked; the store-wide signed drift printed every that many frames,
            // VOXDRIFT: R = (above - below) / short means, its noise band B = mean |d| / sqrt(stores) / mean short mean - gi_settled_stop_design_2026-11-12.md)
            static const int s_Drift = [] { const char* p = xlionrender::Env("XLION_VOX_DRIFT"); return p ? std::atoi(p) : 0; }();
            static const bool s_bGlide = xlionrender::Env("XLION_VOX_GLIDE") != nullptr;      // (a face whose light moved halves its history instead of restarting from its short mean: xlionrender_gi_ref.glsl VoxStore)
            if ((s_Drift > 0 || s_bGlide || DriftStop()) && s_Relight == 0 && s_Bricks == 0)
            {
                if (!m_ConnB.m_Private)
                {
                    std::array<std::uint32_t, 32> W{}; W[2] = s_Drift > 0 || DriftStop() ? 0x44524654u : 0u; W[12] = xlionrender::Env("XLION_VOX_NO_KEEPALIVE") ? 1u : 0u; W[1] = s_bGlide ? 0x474C4944u : 0u;
                    if (m_pDevice->Create(m_ConnB, { .m_Type = xgpu::buffer::type::STORAGE, .m_Usage = xgpu::buffer::setup::usage::CPU_WRITE_GPU_READ, .m_EntryByteSize = 4
                                                   , .m_EntryCount = int(W.size()), .m_pData = W.data(), .m_pName = "GI: vox drift counters" })) return false;
                }
                std::uint32_t* p = nullptr;
                if (s_Drift > 0 && (Frame % std::uint64_t(s_Drift)) == 0 &&!m_ConnB.getMappedVirtualMemory(p) && p)
                {
                    const std::array<std::uint32_t, 4> Now{ p[4], p[5], p[6], p[7] };
                    const double Pos = double(Now[0] - m_DriftLast[0]) / 4096.0, Neg = double(Now[1] - m_DriftLast[1]) / 4096.0, Lm = double(Now[2] - m_DriftLast[2]) / 4096.0, n = double(Now[3] - m_DriftLast[3]);
                    if (n > 0.0 && Lm > 0.0)
                    {
                        static const auto s_T0 = std::chrono::steady_clock::now();
                        std::printf("VOXDRIFT t %.2f still %.2f R %.5f B %.5f stores %.0f meanL %.4f\n", std::chrono::duration<double>(VoxNow - s_T0).count()
                                   , std::chrono::duration<double>(VoxNow - std::max(m_VoxLightsMoved, m_VoxEyeMoved)).count(), (Pos - Neg) / Lm, (Pos + Neg) / std::sqrt(n) / Lm, n, Lm / n);
                        std::fflush(stdout);
                    }
                    m_DriftLast = Now;
                    {   // (step B, static_settle_plan v2: the store's churn since the last print - takeovers of another face's slot, faces refused, new faces, seen marks)
                        const std::array<std::uint32_t, 4> C{ p[8], p[9], p[10], p[11] };
                        const std::array<std::uint32_t, 4> Fz{ p[16], p[17], p[18], p[19] };      // (the per-face freeze's stores: refused frozen, counted, freeze off, parent - xlionrender_gi_ref.glsl VoxStore)
                        std::printf("VOXCHURN over %d frames: takeovers %u refused %u new %u seen marks %u | stores frozen %u counted %u freeze-off %u parent %u\n", s_Drift, C[0] - m_ChurnLast[0], C[1] - m_ChurnLast[1], C[2] - m_ChurnLast[2], C[3] - m_ChurnLast[3]
                                   , Fz[0] - m_FzLast[0], Fz[1] - m_FzLast[1], Fz[2] - m_FzLast[2], Fz[3] - m_FzLast[3]); m_FzLast = Fz; std::fflush(stdout);
                        {   // (C49 measurement: the first rays from walls facing away from the sun, their samples' mean luminance by source - xlionrender_gi_ref.glsl SrcAdd)
                            std::array<std::uint32_t, 8> S; for (int k = 0; k < 8; ++k) S[std::size_t(k)] = p[20 + k];
                            const double n = double(S[0] - m_SrcLast[0]);
                            if (n > 0.0) { const auto M = [&](int k) { return double(S[std::size_t(k)] - m_SrcLast[std::size_t(k)]) / 256.0 / n; };
                                std::printf("VOXSRC %.0f samples: origin emitters %.4f, sky %.4f, hit direct %.4f, hit store %.4f, hit emitters %.4f, emission %.4f | the sample %.4f\n", n, M(1), M(2), M(3), M(4), M(5), M(6), M(7)); std::fflush(stdout); }
                            m_SrcLast = S;
                        }
                        m_ChurnLast = C;
                    }
                }
                // (Y4, the drift stop - gi_settled_stop_design_2026-11-12.md: the store-wide signed drift R over the last second; settled once
                // |R| < XLION_VOX_DRIFT_STOP's threshold (.003) for 3 s with the lights and the eye still. Its own running totals, read every .1 s)
                if (DriftStop() && std::chrono::duration<double>(VoxNow - m_DriftReadAt).count() >= 0.1 && !m_ConnB.getMappedVirtualMemory(p) && p)
                {
                    const std::array<std::uint32_t, 4> Now{ p[4], p[5], p[6], p[7] };
                    if (m_DriftReadAt != std::chrono::steady_clock::time_point{})
                        m_DriftWin.push_back({ VoxNow, double(Now[0] - m_DriftStopLast[0]) / 4096.0 - double(Now[1] - m_DriftStopLast[1]) / 4096.0, double(Now[2] - m_DriftStopLast[2]) / 4096.0 });
                    m_DriftStopLast = Now; m_DriftReadAt = VoxNow;
                    while (!m_DriftWin.empty() && std::chrono::duration<double>(VoxNow - m_DriftWin.front().m_At).count() > 1.0) m_DriftWin.pop_front();
                    double D = 0.0, Lm = 0.0; for (const auto& w : m_DriftWin) { D += w.m_D; Lm += w.m_Lm; }
                    m_DriftR = Lm > 0.0 ? D / Lm : 1.0;
                    const bool bCalm = Lm > 0.0 && std::abs(m_DriftR) < DriftStopBand() * (m_DriftCalmSince == std::chrono::steady_clock::time_point{} ? 1.0 : 2.0) && m_DriftWin.size() >= 5;      // (calm once inside the band, left only past twice it: the trickle's fewer stores are noisier - it flapped)
                    if (!bCalm) m_DriftCalmSince = {};
                    else if (m_DriftCalmSince == std::chrono::steady_clock::time_point{}) m_DriftCalmSince = VoxNow;
                    static const bool s_bLog = xlionrender::Env("XLION_GPU_TIMES") != nullptr;      // (measurement: the stop at work, once a second)
                    if (s_bLog && ++m_DriftLogN % 10 == 0) { static const auto s_T0 = VoxNow; std::printf("VOXSTOP t %.1f R %+.5f calm %.1f s quiet %d\n", std::chrono::duration<double>(VoxNow - s_T0).count(), m_DriftR, m_DriftCalmSince == std::chrono::steady_clock::time_point{} ? 0.0 : std::chrono::duration<double>(VoxNow - m_DriftCalmSince).count(), int(VoxQuiet())); std::fflush(stdout); }
                }
            }
            if (!m_ConnB.m_Private && !FitLocal(m_ConnB, 16, s_Relight > 0 ? 1 + 200000 * 7 : 8)) return false;
            if (!Fit(m_MoverB, 16, mover_ring_v * (1 + 2 * std::size_t(mover_max_v)), "GI: mover lattices")) return false;
            xgpu::buffer* B[] = { &m_Nodes, &m_Tri4, &m_Inst, &m_Tlas, &m_DataB, &m_RefSampleB, &m_ClipB[0], &m_ConnB, &m_MoverB };
            m_VoxAnchor = { Eye.m_X, Eye.m_Y, Eye.m_Z };
            struct { int m_nPixels, m_First, m_Count, m_Frame, m_TlasRoot, m_PrimOffset, m_Bounces, m_Epoch; } Push{ int(nPixels), bStill ? 0 : 1, PerFrame, int(Frame), m_CharactersIn >= 2 ? m_Scene.m_TlasRootAll : m_Scene.m_TlasRoot, m_Scene.m_PrimOffset, -1, Keep };
            // (m_Frame's bit 24, with bit 31 (XLION_VOX_FREEZE) off: the lights changed in the last XLION_VOX_RESTART seconds - default 5, as VoxQuiet's; 0.5: as before.
            // So long a face may start over when its short mean leaves its long one (xlionrender_gi_ref.glsl VoxStore): after a lamp goes off a face needs 100 to 300 samples to
            // be sure, and got about 30 in the half second it had: a tenth of the lamp's bounce stayed on the walls, for good once the rays stopped)
            static const float s_Restart = [] { const char* p = xlionrender::Env("XLION_VOX_RESTART"); return p ? float(std::atof(p)) : 5.0f; }();
            Push.m_Frame = int((std::uint32_t(Frame) & 0xFFFFFFu) | (std::chrono::duration<float>(VoxNow - m_VoxLightsMoved).count() < s_Restart ? 0x01000000u : 0u));
            if (m_VoxCleared < nEntries)
            {
                // (a piece a frame: 2^22 entries, at most the device's work groups along X - 64 entries a group: 2^22 was 65536 groups, one past llvmpipe's 65535)
                const std::size_t n = std::min<std::size_t>({ nEntries - m_VoxCleared, std::size_t(1) << 22, std::size_t(m_pDevice->getMaxComputeGroupsX()) * 64 });
                Push.m_Bounces = -2; Push.m_First = int(m_VoxCleared); Push.m_Count = int(n);
                Window.Dispatch(m_VoxC, B, VoxTex, &Push, sizeof(Push), int((n + 63) / 64));
                m_VoxCleared += n;
                if (m_VoxCleared >= nEntries && s_Relight > 0) { auto Cl = Push; Cl.m_Bounces = -6; Cl.m_First = 0; Cl.m_Count = 0; Window.Dispatch(m_VoxC, B, VoxTex, &Cl, sizeof(Cl), (1 + 200000 * 7 + 63) / 64); }
                return true;
            }
            static const bool s_bHits = xlionrender::Env("XLION_GI_VOX_HITS") != nullptr;     // (the rays' hits feed the voxels too)
            // (XLION_VOX_INCON=<scale>, Tomas 2026-11-12, WickedEngine's rays by inconsistency: a known face takes a ray with probability its inconsistency x scale -
            // xlionrender_gi_ref.glsl VoxIncon; x 100 in m_Epoch's bits 16-30; 0: the least-known pick)
            static const int s_Incon = [] { const char* p = xlionrender::Env("XLION_VOX_INCON"); return std::clamp(int((p ? std::atof(p) : 2.0) * 100.0 + 0.5), 0, 0x7FFF); }();      // (default 2 since 2026-11-12: Tomas saw less flashing, a more natural resolve; 0: the least-known pick)
            Push.m_Epoch = (Push.m_Epoch & 0xFFFF) | (s_Incon << 16);
            if (s_bHits) Push.m_Epoch = -Push.m_Epoch;
            static const bool s_bKept = xlionrender::Env("XLION_VOX_NO_KEPT") == nullptr;     // (a hit's direct light from what its surface was found to have: xlionrender_gi_ref_comp.glsl VoxDirectKept)
            // (XLION_VOX_LAMP_MARKS=1, plan A41, lamp_bounce_design_2026-12-26.md: the lamps' rays mark where they land, a face picks a mark as it picks an emitter.
            // -10 to -25: as -3, and which block of the marks this frame writes - by its own count: the device's frame steps by every window's)
            static const bool s_bMarks = [] { const char* p = xlionrender::Env("XLION_VOX_LAMP_MARKS"); return p && *p == '1'; }();
            if (s_bKept) Push.m_Bounces = !s_bMarks ? -3 : -10 - int((PerFrame > 0 ? m_VoxMarksFrame++ : m_VoxMarksFrame) & 15u);
            static const bool s_bFirstOnly = xlionrender::Env("XLION_VOX_FIRST_ONLY") != nullptr;
            if (s_bFirstOnly) Push.m_First |= 2;
            static const float s_BucketAO = [] { const char* p = xlionrender::Env("XLION_VOX_AO_BUCKET"); return p ? float(std::atof(p)) : 0.0f; }();     // (P1 #1 prototype: a contact's rays feed their own records)
            if (s_BucketAO > 0.0f) { std::uint32_t u; std::memcpy(&u, &s_BucketAO, 4); Push.m_First = int((std::uint32_t(Push.m_First) & 0xFFFFu) | (u & 0xFFFF0000u)); }
            if (const int Fb = FreezeBudget(Keep); Fb > 0)
            {   // (m_Frame's bit 31 on, bits 24-30 the budget / 16 (up to 2032); the words cleared once the lights stand still again - the shader neither counts nor freezes while they move)
                static const bool s_bAnytime = xlionrender::Env("XLION_VOX_FREEZE_ANYTIME") != nullptr;      // (measurement: faces count and freeze before the store is quiet - the first build's patchwork)      // (a calm face (half its window, means agreeing) freezes at an eighth of the budget)
                static const bool s_bParents = xlionrender::Env("XLION_VOX_FREEZE_PARENTS") != nullptr;      // (parents count their stores and keep their children's rays coming until frozen)
                Push.m_Frame = int((std::uint32_t(Frame) & 0xFFFFFFu) | 0x80000000u | (s_bAnytime || VoxQuiet() ? 0x40000000u : 0u) | (s_bParents ? 0x20000000u : 0u) | (std::uint32_t(std::clamp(Fb / 64, 1, 0x1F)) << 24));
                if (!bStill) m_bFreezeDirty = true;
                else if (m_bFreezeDirty)
                {
                    m_bFreezeDirty = false;
                    auto Cl = Push; Cl.m_Bounces = -2; Cl.m_First = int(vox_freeze_base_v); Cl.m_Count = int(vox_slots_v / 4);
                    Window.Dispatch(m_VoxC, B, VoxTex, &Cl, sizeof(Cl), int((vox_slots_v / 4 + 63) / 64));
                }
            }
            static const bool s_bBinPdf = xlionrender::Env("XLION_VOX_NO_BIN_PDF") == nullptr;      // (a bin's mean over its directions: xlionrender_gi_ref.glsl VoxStoreDir)
            if (s_bBinPdf) Push.m_First |= 4;
            static const int s_DirsBits = [] { float L = -1.0f, K = 8.0f; if( const char* p = xlionrender::Env("XLION_VOX_DIRS") ) xlionrender::Scan(p, "%f,%f", &L, &K); return L < 0.0f ? 0 : 2048 | (int(L) & 3) << 12 | (K > 8.5f ? 16384 : 0); }();      // (a prototype: xlionrender_gi_ref.glsl VoxDirsAdd)
            Push.m_First |= s_DirsBits;
            static const bool s_bCoherent = xlionrender::Env("XLION_VOX_COHERENT") != nullptr;
            if (s_bCoherent) Push.m_First |= 8;
            static const bool s_bNoSunShadow = xlionrender::Env("XLION_VOX_NO_SUN_SHADOW") != nullptr;      // (measurement: the hits' sun shadow ray left out)
            if (s_bNoSunShadow) Push.m_First |= 32768;
            static const double s_HitCachedAfter = [] { const char* p = xlionrender::Env("XLION_VOX_HIT_CACHED"); return p ? std::atof(p) : 0.0; }();      // (seconds after the first rays: a warm cache first)
            static const auto s_HitT0 = std::chrono::steady_clock::now();
            if (s_HitCachedAfter > 0.0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - s_HitT0).count() > s_HitCachedAfter) Push.m_First |= 16;
            static const bool s_bNoSweep = xlionrender::Env("XLION_VOX_NO_SWEEP") != nullptr;      // (measurement: its cost)
            if (!s_bNoSweep)
            {   // The direction bins' halving (VoxMain, -4): an eighth of the slots a frame, before the rays
                auto Sw = Push; const int Slice = int(vox_slots_v / 8);
                // The samples a bin keeps: many, with the lights still (with atomic bins, 256 to 8192: whole surfaces stopped shifting on a still moto, pixels off from the final image 30000 to 5000); few while they change: it catches up (XLION_VOX_BIN_CAP)
                static const int s_BinCap = [] { const char* p = xlionrender::Env("XLION_VOX_BIN_CAP"); return p ? std::atoi(p) : 8192; }();
                Sw.m_Bounces = -4; Sw.m_First = int(m_VoxSweep) * Slice; Sw.m_Count = Slice; Sw.m_Epoch = bStill ? s_BinCap : std::min(s_BinCap, 128); m_VoxSweep = (m_VoxSweep + 1) % 8;
                Window.Dispatch(m_VoxC, B, VoxTex, &Sw, sizeof(Sw), (Slice + 63) / 64);
            }
            if (s_Relight > 0) Push.m_First |= 32;
            static const int s_Ablate = [] { const char* p = xlionrender::Env("XLION_VOX_ABLATE"); return p ? std::atoi(p) : 0; }();      // (measurement: where a voxel ray's time goes: xlionrender_gi_ref.glsl g_Ablate)
            if (s_Ablate > 0) Push.m_First |= s_Ablate << 8;
            // (XLION_VOX_SEEN=<pixels a frame>: the lit image feeds the records hits read for the bins; only when the image is the lit one, not a debug view)
            static const int s_Seen = [] { const char* p = xlionrender::Env("XLION_VOX_SEEN"); return p ? std::atoi(p) : 0; }();
            if (s_Seen > 0)
            {
                Push.m_First |= 128;
                if (bLit) { auto Fd = Push; Fd.m_Bounces = -7; Fd.m_Count = s_Seen; Fd.m_Epoch = HalfW; Window.Dispatch(m_VoxC, B, VoxTex, &Fd, sizeof(Fd), (s_Seen + vox_lanes_v - 1) / vox_lanes_v); }
            }
            const bool b16 = m_bVox16 && PerFrame >= vox_many_rays_v;
            if (PerFrame > 0) Window.Dispatch(b16 ? m_Vox16C : m_VoxC, B, VoxTex, &Push, sizeof(Push), b16 ? (PerFrame + 15) / 16 : (PerFrame + vox_lanes_v - 1) / vox_lanes_v);      // (0: settled - the movers' probes below only)
            m_VoxRaysSince += double(PerFrame);
            if (!m_Movers.empty())
            {   // Milestone A: the movers' probes (milestone_a_impl_2026-11-13.md), inside the rays' timed slice: the ray budget pays for them
                // (a region a frame in flight, by its own count: by the device frame's parity - 3 frames in flight, and the index steps by every window's frames -
                // the CPU rewrote the region a frame still on the GPU was reading; 2026-11-14, a C52 suspect)
                const std::uint32_t Base = std::uint32_t(m_MoverRing++ % mover_ring_v) * (1 + 2 * mover_max_v);
                // (MemoryMapFrameRegion: waits only for the frame that last wrote this region - getMappedVirtualMemory waited for the frame in flight every frame,
                // ~3 ms of wall a frame on Bistro Game moving: 20.5 against 17.2 with the probes off, 2026-11-14)
                if (!m_MoverB.MemoryMapFrameRegion(int(Base), int(1 + 2 * mover_max_v), [&](void* pV)
                {
                    float* q = static_cast<float*>(pV);
                    q[0] = float(m_Movers.size()); q[1] = m_MoverAlpha; q[2] = m_MoverValidStep; q[3] = 0.0f;
                    for (std::size_t m = 0; m < m_Movers.size(); ++m)
                    {
                        const auto& M = m_Movers[m];
                        float* r = q + 4 + 8 * m;
                        r[0] = M.m_Origin[0]; r[1] = M.m_Origin[1]; r[2] = M.m_Origin[2]; r[3] = M.m_CellXZ;
                        r[4] = M.m_CellY; r[5] = M.m_bReset ? 1.0f : 0.0f; r[6] = M.m_Alpha; r[7] = 0.0f;
                    }
                }))
                {
                    auto Pr = Push; Pr.m_Bounces = -8; Pr.m_First = int(Base); Pr.m_Count = int(m_Movers.size() * 12 * probe_rays_v); { static const bool s_bUnlit = [] { const char* p = xlionrender::Env("XLION_MOVER_PROBES"); return p && p[0] == '4'; }(); static const bool s_bNoCast = [] { const char* p = xlionrender::Env("XLION_MOVER_PROBES"); return p && p[0] == '5'; }(); Pr.m_Epoch = int(probe_rays_v) | (s_bUnlit ? 0x10000 : 0) | (s_bNoCast ? 0x20000 : 0); static const bool s_bPull = [] { const char* p = xlionrender::Env("XLION_MOVER_PULL"); return p && p[0] == '1'; }(); if (s_bPull) Pr.m_Epoch |= 0x40000; }      // (XLION_MOVER_PULL=1: a probe stays on its character's side of walls and floors)
                         // (XLION_MOVER_PROBES=4, C52 narrowing: the probes' hits unlit)
                    Window.Dispatch(m_VoxC, B, VoxTex, &Pr, sizeof(Pr), (Pr.m_Count + vox_lanes_v - 1) / vox_lanes_v);      // (a lane a ray)
                    Pr.m_Bounces = -9; Pr.m_Count = int(m_Movers.size() * 12);
                    Window.Dispatch(m_VoxC, B, VoxTex, &Pr, sizeof(Pr), (Pr.m_Count + vox_lanes_v - 1) / vox_lanes_v);      // (a lane a probe: the sum, the mean)
                }
            }
            if (s_Relight > 0) { auto Rl = Push; Rl.m_First = (Push.m_First & ~32) | 64; Rl.m_Count = s_Relight; Window.Dispatch(m_VoxC, B, VoxTex, &Rl, sizeof(Rl), (s_Relight + vox_lanes_v - 1) / vox_lanes_v); }
            return true;
        }
        // (VoxQuiet - rays one frame in 8 - only once enough rays went out since the last change: it had begun 1 to 5 s after one, and a still view took
        // minutes to settle - graded lit against the path tracer at tomas, % pixels off: 37.1 at 20 s, 29.5 at 120 s; never quiet 29.9 at 20 s, 26.9 at 60 s.
        // A moving camera has every frame's rays anyway: the frame's worst case is the same. XLION_VOX_QUIET_AFTER=<rays>, default 50 M: about 30 s at 16384 a frame)
        static inline const double s_QuietAfterRays = [] { const char* p = xlionrender::Env("XLION_VOX_QUIET_AFTER"); return p ? std::atof(p) : 20.0e6; }();      // (2026-11-13: 20 M with the settle stop: error at 40 s 7.28 vs 7.18 never stopping)
        // (Y4, 2026-11-13, an experiment, OFF by default: XLION_VOX_DRIFT_STOP=<band>, e.g. .003 - quiet once the store-wide drift (probe rays only) stayed inside the band 3 s.
        // Measured: probe drift stays ~+.003 (INCON 0) to +.0045 (INCON 2) on Police at 40 s - at the band: it flaps, not a default yet; off: the old rule, 50 M rays)
        static bool          DriftStop(void) noexcept { return DriftStopBand() > 0.0; }
        static double        DriftStopBand(void) noexcept { static const double s_B = [] { const char* p = xlionrender::Env("XLION_VOX_DRIFT_STOP"); return p ? std::atof(p) : 0.0; }(); return s_B; }
        bool                 DriftCalm(void) const noexcept { return m_DriftCalmSince != std::chrono::steady_clock::time_point{} && std::chrono::duration<float>(VoxClock() - m_DriftCalmSince).count() > 3.0f; }
        double               DriftR(void) const noexcept { return m_DriftR; }
        // (after a light change the rays run on for XLION_VOX_QUIET_LIGHTS seconds, default 30; 5: as before 2026-12-26. What a lamp that went off had left on the walls when they stopped stayed
        // for good: 4 to 6 % of its bounce; with the rays running 1 to 2 % after a minute)
        static inline const float s_QuietLights = [] { const char* p = xlionrender::Env("XLION_VOX_QUIET_LIGHTS"); return p ? float(std::atof(p)) : 30.0f; }();
        bool                 VoxQuiet(void) const noexcept { static const bool s_bNoQuiet = xlionrender::Env("XLION_VOX_NO_QUIET") != nullptr; if (s_bNoQuiet || (DriftStop() ? !DriftCalm() : m_VoxRaysSince < s_QuietAfterRays)) return false; return std::chrono::duration<float>(VoxClock() - m_VoxLightsMoved).count() > s_QuietLights && std::chrono::duration<float>(VoxClock() - m_VoxEyeMoved).count() > (m_VoxTravel > 1.0f ? 5.0f : 1.0f); }      // (seconds: what a person waits; frames would change with the frame rate)
        // XLION_GI_VOX=<level 0's cell> [<ms a frame> [<samples a face keeps>]]
        // The surfel GI off (XLION_GI_NO_SURFELS, not "0"; Tomas 2026-11-08: dropped - with the voxel GI nothing visible read it, ~0.7 ms and
        // ~300 MB): no surfel slices, links or shown light, and the meshes' read structures not packed (the BVH, the meshes, the materials and
        // the emitters stay: the voxel rays' and the reflections' hits). Its GI mode stays available: XLION_GI_NO_SURFELS=0
        static bool SurfelsOff(void) noexcept { static const bool s_b = [] { const char* p = xlionrender::Env("XLION_GI_NO_SURFELS"); return p != nullptr && p[0] != '0'; }(); return s_b; }
        // The probe grid off for the surfaces (XLION_GI_NO_PROBES, not "0": the editor's default, they read the voxel GI); the fog's SkyLight still asks for it
        static bool ProbesOff(void) noexcept { static const bool s_b = [] { const char* p = xlionrender::Env("XLION_GI_NO_PROBES"); return p != nullptr && p[0] != '0'; }(); return s_b; }
        static const std::array<float, 3>& VoxConfig(void) noexcept { static const std::array<float, 3> s_A = [] { std::array<float, 3> A{ 0.0f, 1.0f, 1024.0f }; if (const char* p = xlionrender::Env("XLION_GI_VOX")) (void)xlionrender::Scan(p, "%f %f %f", &A[0], &A[1], &A[2]); return A; }(); return s_A; }
        std::array<float, 3> VoxAnchor(void) const noexcept { return m_VoxAnchor; }
        xgpu::buffer*        VoxBuffer(void) noexcept { return m_ClipB[0].m_Private ? &m_ClipB[0] : nullptr; }
        xgpu::buffer*        RefSamples(void) noexcept { return m_RefSampleB.m_Private ? &m_RefSampleB : nullptr; }
        xgpu::buffer*        RefAccum(void) noexcept { return m_RefAccumB.m_Private ? &m_RefAccumB : nullptr; }
        xgpu::buffer*        ClipBuffer(void) noexcept { return m_bClipValid ? &m_ClipB[m_ClipRead] : nullptr; }
        std::array<float, 3> ClipEye(void) const noexcept { return m_ClipReadEye; }
        int                  ClipSweeps(void) const noexcept { return m_nClipSweeps; }

        // The GPU's light into the world's arrays (InstanceLight, InstanceValid, InstanceMoments, BasisFractions, Estimator, MomentCounts):
        // copied in this frame, there at the next Collect (its frame done). Its tests, its dump, the CPU taking over (m_bGPUOwned off)
        bool ReadBack(xgpu::window& Window, std::uint64_t Frame) noexcept
        {
            if (m_Data.empty()) return false;
            if (!Fit(m_ReadB, int(sizeof(std::uint32_t)), m_Data.size())) return false;
            const struct { int m_nWords, m_Pad0, m_Pad1, m_Pad2; } Push{ int(m_Data.size()), 0, 0, 0 };
            xgpu::buffer* B[] = { &m_DataB, &m_ReadB };
            Window.Dispatch(m_ReadBackC, B, &Push, sizeof(Push), int((m_Data.size() + 63) / 64));
            m_ReadFrame = Frame; m_ReadWords = m_Data.size();
            return true;
        }
        bool ReadBackPending( void ) const noexcept { return m_ReadFrame != ~0ull; }

        bool            InFlight    ( void ) const noexcept { return m_nSlicesOut > 0; }
        bool            BatchDone   ( void ) const noexcept { return m_NextRange >= m_Ranges.size(); }    // the batch's slices are all dispatched
        double          LastMs      ( void ) const noexcept { return m_LastMs; }        // the last slice's GPU time
        double          RaysPerMs   ( void ) const noexcept { return m_RaysPerMs; }
        int             Packs       ( void ) const noexcept { return m_nPacks; }       // the scene packed in full (a structural change)
        int             Relevels    ( void ) const noexcept { return m_nRelevels; }    // level switches done in place (Relevel)
        int             Retlases    ( void ) const noexcept { return m_nRetlas; }      // the TLAS made again (a move)
        int             Batches     ( void ) const noexcept { return m_nBatches; }
        int             Slices      ( void ) const noexcept { return m_nSlices; }
        int             Ops         ( void ) const noexcept { return m_nOps; }          // the estimator changes applied (one per surfel)
        int             LastRays    ( void ) const noexcept { return m_LastRays; }
        int             LastTraced  ( void ) const noexcept { return m_LastTraced; }   // the last slice's surfels traced
        std::size_t     DataWords   ( void ) const noexcept { return m_Data.size(); }
        std::size_t     UploadWords ( void ) const noexcept { return m_UploadWords; }  // the last slice's refresh

        // Lighting's traced visibility (documentation/lighting_gi_interface_notice.md, P4), read only: the BVH as the GI's rays walk it
        // (shaders/xlionrender_gi_bvh.glsl: GINode, GITri4, GIInstance, the TLAS leaves; g_GIBvhTlasRoot, g_GIBvhPrimOffset), absolute world
        // space. Valid for the frame it is asked in, after the GI's update (a pack or a move may replace or rebuild them): ask every frame.
        // Coverage: the opaque rigid meshes that have GI. bEmpty: never walk it (an empty scene's BVH is a placeholder: its root walks off
        // the buffers and loses the device)
        // m_pData: the GI's data (xlionrender_gi_pass_common.glsl GD: the instances, meshes, surfels, their light, the lights, the sky) for
        // a pass that shades its hits with the GI's model (reflections: xlionrender_refl_trace_comp.glsl); nullptr while there is none
        struct bvh_view { const xgpu::buffer *m_pNodes, *m_pTri4, *m_pInstances, *m_pTlas; int m_TlasRoot, m_PrimOffset; bool m_bEmpty; const xgpu::buffer* m_pData = nullptr; };
        bvh_view getBvh( void ) const noexcept
        {
            return { &m_Nodes, &m_Tri4, &m_Inst, &m_Tlas, m_Scene.m_TlasRoot, m_Scene.m_PrimOffset, m_Scene.m_bEmpty || !m_Nodes.m_Private || !m_Tlas.m_Private, m_DataB.m_Private ? &m_DataB : nullptr };
        }

    protected:

        // A device-local buffer made with V (GPU_READ: xGPU copies it through a staging buffer; the GPU reads its own memory, not the host's
        // across the bus: Police's rays were 70 times slower than the Cornell box's with the scene in host memory)
        // (pName: a literal - the frame map and the render graph's audit tell buffers apart by it)
        template <class T> bool Local(xgpu::buffer& B, const std::vector<T>& V, const char* pName = "GI: device-local data") noexcept
        {
            std::vector<T> Tmp = V;
            if (Tmp.empty()) Tmp.push_back(T{});
            B = {};
            return m_pDevice->Create(B, { .m_Type = xgpu::buffer::type::STORAGE, .m_Usage = xgpu::buffer::setup::usage::GPU_READ, .m_EntryByteSize = int(sizeof(T)), .m_EntryCount = int(Tmp.size()), .m_pData = static_cast<void*>(Tmp.data()), .m_pName = pName }) == nullptr;
        }
        // B holds at least n entries of Size bytes (made, or made larger: half again, nothing in flight reads it)
        bool Fit(xgpu::buffer& B, int Size, std::size_t n, const char* pName = "GI: host-visible data") noexcept
        {
            n = std::max<std::size_t>(n, 1);
            if (B.m_Private && std::size_t(B.getEntryCount()) >= n) return true;
            const int Count = int(Grown(std::size_t(Size), n));
            if (B.m_Private) return B.Resize(Count) == nullptr;
            return m_pDevice->Create(B, { .m_Type = xgpu::buffer::type::STORAGE, .m_Usage = xgpu::buffer::setup::usage::CPU_WRITE_GPU_READ, .m_EntryByteSize = Size, .m_EntryCount = Count, .m_pName = pName }) == nullptr;
        }

        // B (device-local, the GPU's only) holds at least n entries of Size bytes (made larger: half again, nothing in flight reads it)
        bool FitLocal(xgpu::buffer& B, int Size, std::size_t n, const char* pName = "GI: device-local data") noexcept
        {
            n = std::max<std::size_t>(n, 1);
            const std::size_t Words = std::size_t(Size / 4) * n;
            if (B.m_Private && std::size_t(B.getEntryCount()) >= Words) return true;
            return Local(B, std::vector<std::uint32_t>(Grown(4, Words), 0u), pName);
        }

        // n entries of Size bytes and half again of slack - the slack only up to the device's storage buffer range (llvmpipe: 128 MB; a 96 MB need was
        // made 144 MB, which no shader could see whole). What is needed past the range is not made (xGPU refuses it, by name)
        std::size_t Grown(std::size_t Size, std::size_t n) const noexcept
        {
            const std::size_t Fits = std::size_t(m_pDevice->getMaxStorageBufferBytes()) / Size;
            return std::max(n, std::min(n + n / 2, Fits));
        }

        // Everything again (ponytail: any structural change packs the whole scene; incremental records and TLAS refits when it shows), the
        // light moved from the last layout: an instance at the same level its arrays copied, at another level re-levelled (a new one: the
        // world's, as it was made)
        bool Pack(xgpu::window& Window, world& W, const lights& L) noexcept
        {
            // measurement only (GI review): the stages of a pack, printed when the whole takes more than 10 ms
            const auto PT0 = std::chrono::steady_clock::now();
            double PMs[4] = {};
            auto PLap = [&, T = PT0](int k) mutable { const auto N = std::chrono::steady_clock::now(); PMs[k] += std::chrono::duration<double, std::milli>(N - T).count(); T = N; };
            struct pack_report { double* p; std::chrono::steady_clock::time_point t0; ~pack_report() { const double All = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (All > 10) std::printf("GIPACK %.1f ms: BVHs %.1f, surfel data %.1f, uploads %.1f, light migration %.1f\n", All, p[0], p[1], p[2], p[3]), std::fflush(stdout); } } PackReport{ PMs, PT0 };
            std::vector<std::uint32_t> Old = std::move(m_Data);
            W.PackGPU(m_Scene);
            PLap(0);
            W.PackGPUSurfels(m_Data, L, !SurfelsOff());
            PLap(1);
            if (xlionrender::Env("XLION_GEOM_SIZES")) std::printf("GIPACKED %.1f MB (the surfels' read structures %s)\n", double(m_Data.size()) * 4.0 / (1024.0 * 1024.0), SurfelsOff() ? "left out" : "in"), std::fflush(stdout);     // (measurement)
            std::vector<std::uint32_t> Owners;
            for (int i = 0; i < W.InstanceCount(); ++i)
            {
                const std::uint32_t R = m_Data[0] + std::uint32_t(i) * world::gpu_inst_v;
                if (m_Data[R + 40] == 0) continue;
                m_Data[R + 46] = std::uint32_t(Owners.size());
                Owners.insert(Owners.end(), W.InstanceLight(i).size(), std::uint32_t(i));
            }
            m_nShown = Owners.size();
            {   // GI sections: per ghost { its instance, its surfel, its owner's instance, its surfel } (Submit copies them after each commit)
                std::vector<std::array<std::uint32_t, 4>> Ghosts;
                for (int i = 0; i < W.InstanceCount(); ++i)
                {
                    if (!W.IsAlive(i)) continue;
                    const auto& Gh = W.GhostOwners(i);
                    const std::uint32_t nOwned = W.OwnedSurfels(i);
                    for (std::size_t k = 0; k < Gh.size(); ++k) Ghosts.push_back({ std::uint32_t(i), nOwned + std::uint32_t(k), std::uint32_t(Gh[k][0]), std::uint32_t(Gh[k][1]) });
                }
                m_nGhosts = Ghosts.size();
                if (m_nGhosts && !Local(m_GhostB, Ghosts)) return false;
            }
            m_ShownRoom = 0;                                            // (the shown light's scratch: room for every instance at its finer level, Relevel)
            for (int i = 0; i < W.InstanceCount(); ++i) if (m_Data[m_Data[0] + std::uint32_t(i) * world::gpu_inst_v + 40] != 0) { const std::uint32_t M = m_Data[m_Data[0] + std::uint32_t(i) * world::gpu_inst_v]; m_ShownRoom += std::max(m_Data[M + 6], m_Data[M + 8]); }
            m_Gen = W.GPUGen(); m_LevelGen = W.GPULevelGen(); m_nPoints = L.m_Points.size();
            m_EmitGen.assign(std::size_t(W.InstanceCount()), 0); m_MatGen.assign(std::size_t(W.InstanceCount()), 0);
            for (int i = 0; i < W.InstanceCount(); ++i) { m_EmitGen[std::size_t(i)] = W.EmitGen(i); m_MatGen[std::size_t(i)] = W.MatGen(i); }
            ++m_nPacks;
            m_OldDataB = std::move(m_DataB);
            m_XformGen = W.GPUXformGen();
            m_EmRoom = world::GPUEmitterRoom(m_Data[15]);
            {   // the nodes with a reserve after the TLAS's (a move rebuilds it there: Retlas)
                auto Nodes = m_Scene.m_Nodes;
                Nodes.resize(Nodes.size() + 2 * (Nodes.size() - std::size_t(m_Scene.m_nMeshNodes)) + 64);
                m_NodeCap = Nodes.size();
                if (!Local(m_Nodes, Nodes, "Rays: BVH nodes")) return false;
            }
            if (!Local(m_Tri4, m_Scene.m_Tri4, "Rays: Tri4 rows") || !Local(m_Inst, m_Scene.m_Instances, "Rays: instances") || !Local(m_Tlas, m_Scene.m_TlasLeaves, "Rays: TLAS leaves") || !Local(m_DataB, m_Data, "GI: world data")
                || !Local(m_OwnerB, Owners) || !Local(m_ScratchB, std::vector<float>(std::max<std::size_t>(18 * std::max(m_nShown, m_ShownRoom), 1), 0.0f))) return false;
            PLap(2);
            if (Old.empty() || !m_OldDataB.m_Private) return true;
            // the light from the old layout
            std::vector<std::array<int, 4>> Jobs;
            const std::uint32_t nOld = Old[1];
            for (int i = 0; i < W.InstanceCount() && std::uint32_t(i) < nOld; ++i)
            {
                const std::uint32_t Ro = Old[0] + std::uint32_t(i) * world::gpu_inst_v, Rn = m_Data[0] + std::uint32_t(i) * world::gpu_inst_v;
                if (Old[Ro + 40] == 0 || m_Data[Rn + 40] == 0) continue;
                const std::uint32_t no = Old[Old[Ro] + 6 + 2 * Old[Ro + 1]], nn = std::uint32_t(W.InstanceLight(i).size());
                if (Old[Ro + 1] != m_Data[Rn + 1]) { Jobs.push_back({ 1, int(Ro), int(Rn), 0 }); continue; }
                if (no != nn) continue;
                const std::uint32_t Words[6][2] = { { 2, 3 }, { 3, 1 }, { 4, 2 * moment_texels_v }, { 41, 9 }, { 42, world::gpu_est_v }, { 43, moment_texels_v } };
                for (const auto& [w, k] : Words) Jobs.push_back({ 0, int(Old[Ro + w]), int(m_Data[Rn + w]), int(k * nn) });
            }
            if (Jobs.empty()) return true;
            if (!Fit(m_JobB, int(sizeof(Jobs[0])), Jobs.size()) || m_JobB.MemoryMap(0, int(Jobs.size()), [&](void* p) { std::memcpy(p, Jobs.data(), Jobs.size() * sizeof(Jobs[0])); })) return false;
            xgpu::buffer* B[] = { &m_OldDataB, &m_DataB, &m_JobB };
            const int Pad[4] = {};
            Window.Dispatch(m_Migrate, B, Pad, sizeof(Pad), int(Jobs.size()));
            PLap(3);
            return true;
        }

        // An instance changed level (world::GPULevelGen) and nothing else did: no repack. The arrays have room for both levels (PackGPUSurfels),
        // so the record keeps its offsets. The switched instances' records and light (E, validity) are saved first by the migrate shader's copy
        // jobs into a scratch at the same offsets (a device-local buffer cannot be a copy's source), the new level and the shown order's words
        // are scattered, then the migrate shader's kind 1 re-levels each one in place from the scratch (a child its parent's light, a parent its
        // children's mean, the rest seeded: world::Update's switch on the CPU). false: not possible here (a full Pack)
        bool Relevel(xgpu::window& Window, world& W) noexcept
        {
            m_LevelGen = W.GPULevelGen();
            if (m_Data.empty() || !m_DataB.m_Private) return false;
            std::vector<std::array<int, 4>> Save, Move;
            std::vector<std::uint32_t> Pairs, Owners;
            for (int i = 0; i < W.InstanceCount() && std::uint32_t(i) < m_Data[1]; ++i)
            {
                const std::uint32_t R = m_Data[0] + std::uint32_t(i) * world::gpu_inst_v;
                if (m_Data[R + 40] == 0) continue;
                const std::uint32_t Lv = std::uint32_t(W.Level(i)), Old = m_Data[R + 1], M = m_Data[R];
                if (Lv != Old)
                {
                    const std::uint32_t nOld = m_Data[M + 6 + 2 * Old];
                    Save.push_back({ 0, int(R), int(R), int(world::gpu_inst_v) });
                    Save.push_back({ 0, int(m_Data[R + 2]), int(m_Data[R + 2]), int(3 * nOld) });
                    Save.push_back({ 0, int(m_Data[R + 3]), int(m_Data[R + 3]), int(nOld) });
                    Move.push_back({ 1, int(R), int(R), 0 });
                    m_Data[R + 1] = Lv; Pairs.push_back(R + 1); Pairs.push_back(Lv);
                }
                const std::uint32_t First = std::uint32_t(Owners.size());
                if (m_Data[R + 46] != First) { m_Data[R + 46] = First; Pairs.push_back(R + 46); Pairs.push_back(First); }
                Owners.insert(Owners.end(), W.InstanceLight(i).size(), std::uint32_t(i));
            }
            if (Owners.size() > std::max(m_nShown, m_ShownRoom)) return false;      // (more than the scratch has room for)
            m_nShown = Owners.size();
            if (!Local(m_OwnerB, Owners)) return false;
            if (Move.empty() && Pairs.empty()) return true;
            const int Pad[4] = {};
            if (!Move.empty())
            {
                if (!FitLocal(m_RelevelB, int(sizeof(std::uint32_t)), m_Data.size())) return false;
                if (!Fit(m_RelSaveB, int(sizeof(Save[0])), Save.size()) || m_RelSaveB.MemoryMap(0, int(Save.size()), [&](void* p) { std::memcpy(p, Save.data(), Save.size() * sizeof(Save[0])); })) return false;
                xgpu::buffer* B[] = { &m_DataB, &m_RelevelB, &m_RelSaveB };
                Window.Dispatch(m_Migrate, B, Pad, sizeof(Pad), int(Save.size()));
            }
            if (!Pairs.empty())
            {
                const int nPairs = int(Pairs.size() / 2);
                if (!Fit(m_RelStageB, int(2 * sizeof(std::uint32_t)), std::size_t(nPairs)) || m_RelStageB.MemoryMap(0, nPairs, [&](void* p) { std::memcpy(p, Pairs.data(), Pairs.size() * sizeof(std::uint32_t)); })) return false;
                const struct { int m_nPairs, m_Pad0, m_Pad1, m_Pad2; } Push{ nPairs, 0, 0, 0 };
                xgpu::buffer* Bufs[] = { &m_DataB, &m_RelStageB };
                Window.Dispatch(m_Scatter, Bufs, &Push, sizeof(Push), (nPairs + 63) / 64);
            }
            if (!Move.empty())
            {
                if (!Fit(m_RelMoveB, int(sizeof(Move[0])), Move.size()) || m_RelMoveB.MemoryMap(0, int(Move.size()), [&](void* p) { std::memcpy(p, Move.data(), Move.size() * sizeof(Move[0])); })) return false;
                xgpu::buffer* B[] = { &m_RelevelB, &m_DataB, &m_RelMoveB };
                Window.Dispatch(m_Migrate, B, Pad, sizeof(Pad), int(Move.size()));
            }
            ++m_nRelevels;
            return true;
        }

        // G4c: the instances moved (world::GPUXformGen), the meshes the same: the TLAS again into the nodes' reserve (copied as runs of
        // words: the migrate shader's copy jobs), its instances' rows and leaves, the records' placements (Refresh). false: it does not
        // fit (a full Pack)
        bool Retlas(xgpu::window& Window, world& W) noexcept
        {
            if (!W.PackGPUTlas(m_Scene) || m_Scene.m_Nodes.size() > m_NodeCap) return false;
            m_XformGen = W.GPUXformGen();
            m_bPlaced = true;
            ++m_nRetlas;
            if (!Local(m_Inst, m_Scene.m_Instances, "Rays: instances") || !Local(m_Tlas, m_Scene.m_TlasLeaves, "Rays: TLAS leaves")) return false;
            const std::size_t n0 = std::size_t(m_Scene.m_nMeshNodes), nW = (m_Scene.m_Nodes.size() - n0) * sizeof(world::gpu_scene::gpu_node) / 4;
            if (nW == 0) return true;
            constexpr std::size_t node_words_v = sizeof(world::gpu_scene::gpu_node) / 4;
            const std::array<int, 4> Job{ 0, 0, int(n0 * node_words_v), int(nW) };
            if (!Fit(m_TlasStageB, int(sizeof(std::uint32_t)), nW) || m_TlasStageB.MemoryMap(0, int(nW), [&](void* q) { std::memcpy(q, m_Scene.m_Nodes.data() + n0, nW * 4); })) return false;
            if (!Fit(m_TlasJobB, int(sizeof(Job)), 1) || m_TlasJobB.MemoryMap(0, 1, [&](void* q) { std::memcpy(q, &Job, sizeof(Job)); })) return false;
            xgpu::buffer* B[] = { &m_TlasStageB, &m_Nodes, &m_TlasJobB };
            const int Pad[4] = {};
            Window.Dispatch(m_Migrate, B, Pad, sizeof(Pad), 1);
            return true;
        }

        // The world's estimator changes on the GPU's light (an instance's: one op per surfel)
        bool ApplyOps(xgpu::window& Window, world& W) noexcept
        {
            if (m_Ops.empty()) return true;
            m_OpWords.clear();
            const auto& D = m_Data;
            for (const auto& O : m_Ops)
            {
                if (O.m_Inst < 0 || O.m_Inst >= W.InstanceCount() || D[D[0] + std::uint32_t(O.m_Inst) * world::gpu_inst_v + 40] == 0) continue;
                const int n = int(W.InstanceLight(O.m_Inst).size());
                const int s0 = O.m_Surf < 0 ? 0 : O.m_Surf, s1 = O.m_Surf < 0 ? n : std::min(O.m_Surf + 1, n);
                for (int s = s0; s < s1; ++s) { m_OpWords.push_back(O.m_Inst); m_OpWords.push_back(s); m_OpWords.push_back(std::bit_cast<int>(O.m_A)); m_OpWords.push_back(O.m_bMomCount); }
            }
            m_Ops.clear();
            const int nOps = int(m_OpWords.size() / 4);
            if (nOps == 0) return true;
            if (!Fit(m_OpB, int(4 * sizeof(int)), std::size_t(nOps))) return false;
            if (m_OpB.MemoryMap(0, nOps, [&](void* p) { std::memcpy(p, m_OpWords.data(), m_OpWords.size() * sizeof(int)); })) return false;
            const struct { int m_nOps, m_Pad0, m_Pad1, m_Pad2; } Push{ nOps, 0, 0, 0 };
            xgpu::buffer* Bufs[] = { &m_DataB, &m_OpB };
            Window.Dispatch(m_OpsC, Bufs, &Push, sizeof(Push), (nOps + 63) / 64);
            m_nOps += nOps;
            return true;
        }

        // What the world changed since the last slice into the resident data (and m_Data, its copy of the layout and the world's words):
        // as (index, value) pairs, written into the device-local array by the scatter shader in this frame (before the expand: the
        // dispatches' barriers). The means, the setup, the lights, the links' emitted light that changed; a changed material (the
        // renderer's captures: no repack) as runs of words, copied by the migrate shader's copy jobs
        bool Refresh(xgpu::window& Window, world& W, const lights& L) noexcept
        {
            const auto& D = m_Data;
            m_Stage.clear(); m_RunStage.clear(); m_RunJobs.clear();
            const auto Put = [&](std::uint32_t At, float f) { const std::uint32_t u = std::bit_cast<std::uint32_t>(f); m_Data[At] = u; m_Stage.push_back(At); m_Stage.push_back(u); };
            const auto PutU = [&](std::uint32_t At, std::uint32_t u) { m_Data[At] = u; m_Stage.push_back(At); m_Stage.push_back(u); };
            const auto Rec = [&](int i) { return D[0] + std::uint32_t(i) * world::gpu_inst_v; };
            for (int i = 0; i < W.InstanceCount(); ++i)
            {
                const std::uint32_t R = Rec(i);
                if (D[R + 40] == 0) continue;
                if (m_bPlaced)                                          // moved: its placement (world::GPUPlacement)
                {
                    std::uint32_t P[25];
                    W.GPUPlacement(i, P);
                    for (std::uint32_t k = 0; k < 25; ++k) PutU(R + 15 + k, P[k]);
                }
                const v3& M = W.MeanLight(i);
                Put(R + 5, M.m_X); Put(R + 6, M.m_Y); Put(R + 7, M.m_Z);
                if (W.EmitGen(i) != m_EmitGen[std::size_t(i)])          // the links' emitted light (zeros: none)
                {
                    m_EmitGen[std::size_t(i)] = W.EmitGen(i);
                    const auto& B = W.EmittedLight(i);
                    PutU(R + 47, (m_Data[R + 47] & ~32u) | (B.empty() ? 0u : 32u));     // (has links: world::GPUMaterial's bit 5)
                    for (std::uint32_t u = 0; u < std::uint32_t(W.InstanceLight(i).size()); ++u)
                        for (std::uint32_t k = 0; k < 3; ++k)
                        {
                            const v3 e = u < B.size() ? B[u][k] : v3{ 0, 0, 0 };
                            Put(D[R + 44] + 9 * u + 3 * k, e.m_X); Put(D[R + 44] + 9 * u + 3 * k + 1, e.m_Y); Put(D[R + 44] + 9 * u + 3 * k + 2, e.m_Z);
                        }
                }
                if (W.MatGen(i) != m_MatGen[std::size_t(i)])            // its material (world::GPUMaterial: the same sizes, in place)
                {
                    m_MatGen[std::size_t(i)] = W.MatGen(i);
                    std::vector<std::uint32_t> A[world::gpu_mat_arrays_v];
                    PutU(R + 47, W.GPUMaterial(i, A));
                    const auto& Word = world::gpu_mat_words_v;
                    for (int k = 0; k < world::gpu_mat_arrays_v; ++k)
                    {
                        m_RunJobs.push_back({ 0, int(m_RunStage.size()), int(D[R + Word[k]]), int(A[k].size()) });
                        std::copy(A[k].begin(), A[k].end(), m_Data.begin() + D[R + Word[k]]);
                        m_RunStage.insert(m_RunStage.end(), A[k].begin(), A[k].end());
                    }
                }
            }
            std::uint32_t Setup[world::gpu_header_v] = {};
            W.PackGPUSetup(Setup);
            for (const std::uint32_t w : { 5u, 7u, 8u, 10u, 11u, 12u, 13u }) PutU(w, Setup[w]);
            {   // G5: the emitter table (where they are, their radiance now: the light sampling's), one run
                std::vector<std::uint32_t> Em;
                W.GPUEmitters(Em);
                PutU(15, std::uint32_t(Em.size() / world::gpu_emitter_v));
                if (!Em.empty())
                {
                    m_RunJobs.push_back({ 0, int(m_RunStage.size()), int(D[14]), int(Em.size()) });
                    std::copy(Em.begin(), Em.end(), m_Data.begin() + D[14]);
                    m_RunStage.insert(m_RunStage.end(), Em.begin(), Em.end());
                }
            }
            // the lights (the same count: PackGPUSurfels' layout), the sky's flag
            std::uint32_t At = D[2];
            const auto V = [&](const v3& v) { Put(At, v.m_X); Put(At + 1, v.m_Y); Put(At + 2, v.m_Z); At += 3; };
            V(L.m_SunDirection); V(L.m_SunColor); V(L.m_Sky);
            for (const auto& s : L.m_SkyOct) V(s);
            for (const auto& P : L.m_Points) { V(P.m_Position); V(P.m_Color); Put(At++, P.m_Radius); V(P.m_Dir); Put(At++, P.m_CosOuter); Put(At++, P.m_CosInner); }
            PutU(4, L.m_bSkyOct ? 1u : 0u);
            m_bPlaced = false;
            const int nPairs = int(m_Stage.size() / 2);
            // Two staging buffers, one a frame: the frame in flight may still read the other, so this one is mapped without a wait (MemoryMap
            // waited for the GPU's frame: 6 ms a frame on the Bistro, its whole scene)
            auto& StageB = m_StageB2[++m_nSubmits % 2];
            if (!Fit(StageB, int(2 * sizeof(std::uint32_t)), std::size_t(nPairs), "GI: StageB")) return false;
            if (StageB.MemoryMapFrameRegion(0, nPairs, [&](void* p) { std::memcpy(p, m_Stage.data(), m_Stage.size() * sizeof(std::uint32_t)); })) return false;
            const struct { int m_nPairs, m_Pad0, m_Pad1, m_Pad2; } Push{ nPairs, 0, 0, 0 };
            xgpu::buffer* Bufs[] = { &m_DataB, &StageB };
            Window.Dispatch(m_Scatter, Bufs, &Push, sizeof(Push), (nPairs + 63) / 64);
            m_UploadWords = std::size_t(nPairs) + m_RunStage.size();
            if (m_RunJobs.empty()) return true;
            // (two of each, as the staging: the emitter table's run goes up every frame - MemoryMap waited for the GPU's frame, 7 ms on the Bistro)
            auto& RunB = m_RunB2[m_nSubmits % 2]; auto& RunJobB = m_RunJobB2[m_nSubmits % 2];
            if (!Fit(RunB, int(sizeof(std::uint32_t)), m_RunStage.size(), "GI: RunB") || RunB.MemoryMapFrameRegion(0, int(m_RunStage.size()), [&](void* p) { std::memcpy(p, m_RunStage.data(), m_RunStage.size() * sizeof(std::uint32_t)); })) return false;
            if (!Fit(RunJobB, int(sizeof(m_RunJobs[0])), m_RunJobs.size(), "GI: RunJobB") || RunJobB.MemoryMapFrameRegion(0, int(m_RunJobs.size()), [&](void* p) { std::memcpy(p, m_RunJobs.data(), m_RunJobs.size() * sizeof(m_RunJobs[0])); })) return false;
            xgpu::buffer* RBufs[] = { &RunB, &m_DataB, &RunJobB };
            const int Pad[4] = {};
            Window.Dispatch(m_Migrate, RBufs, Pad, sizeof(Pad), int(m_RunJobs.size()));
            return true;
        }

        // The read back's words into the world's arrays (the layouts of the pack it was copied with)
        void FinishReadBack(world& W) noexcept
        {
            m_ReadFrame = ~0ull;
            std::vector<std::uint32_t> G(m_ReadWords);
            if (G.empty() || m_ReadB.MemoryMap(0, int(G.size()), [&](void* p) { std::memcpy(G.data(), p, G.size() * sizeof(std::uint32_t)); })) return;
            for (int i = 0; i < W.InstanceCount() && std::uint32_t(i) < G[1]; ++i)
            {
                const std::uint32_t R = G[0] + std::uint32_t(i) * world::gpu_inst_v;
                if (G[R + 40] == 0 || G[R + 1] != std::uint32_t(W.Level(i)) || G[G[R] + 6 + 2 * G[R + 1]] != W.InstanceLight(i).size()) continue;
                W.SetGPUState(i, &G[G[R + 2]], &G[G[R + 3]], &G[G[R + 4]], &G[G[R + 41]], &G[G[R + 42]], &G[G[R + 43]]);
            }
        }

        xgpu::device*                       m_pDevice = nullptr;
        xgpu::shader                        m_Shader[18];
        xgpu::compute                       m_RefC;             // the ground truth: RefStep
        xgpu::compute                       m_Vox16C;           // (XLION_VOX_LANES=16: the room's rays in groups of 16)
        bool                                m_bVox16 = false;
        xgpu::compute                       m_VoxC;             // the voxel rays
        xgpu::buffer                        m_RefSampleB, m_RefAccumB;
        std::array<float, 3>                m_VoxAnchor{};
        std::array<float, 3>                m_VoxEyeAt{};
        std::array<float, 3>                m_VoxLookAt{};         // (the view's forward when the rays last woke: a turn wakes them)
        float                               m_VoxTravel = 0.0f;
        double                              m_VoxRaysSince = 0.0;       // the voxels' rays since the lights or the eye last changed (VoxQuiet)
        std::chrono::steady_clock::time_point m_VoxEyeMoved{};
        std::uint32_t                       m_VoxMarksFrame = 0;      // (the lamps' marks: which block is written)
        int                                   m_VoxSweep = 0;
        static constexpr std::uint32_t      vox_slots_v = 1u << 21;     // (xlionrender_gi_ref_comp.glsl, _gather_frag.glsl)
        std::size_t                         m_VoxCleared = 0;
        xgpu::buffer                        m_ConnB;
        std::uint32_t                       m_MoverRing = 0;
        xgpu::buffer                        m_MoverB;               // (Milestone A: the movers' lattices, a region a frame parity - host-visible)
        std::vector<mover>                  m_Movers;
        float                               m_MoverAlpha = 1.0f, m_MoverValidStep = 0.03f;
        int                                 m_BrickFrames = 0;      // (XLION_VOX_BRICKS)
        std::array<std::uint32_t, 4>        m_DriftLast{};          // (XLION_VOX_DRIFT: the counters' running totals at the last print)
        std::array<std::uint32_t, 4>        m_ChurnLast{};          // (XLION_VOX_DRIFT: VOXCHURN's running totals)
        struct drift_sample { std::chrono::steady_clock::time_point m_At; double m_D, m_Lm; };
        std::deque<drift_sample>            m_DriftWin;             // (the drift stop: the last second's signed drift and short means)
        std::array<std::uint32_t, 4>        m_DriftStopLast{};
        std::chrono::steady_clock::time_point m_DriftReadAt{}, m_DriftCalmSince{};
        double                              m_DriftR = 1.0;
        int                                 m_DriftLogN = 0;
        std::uint32_t                       m_VoxLightsKey = 0;
        std::chrono::steady_clock::time_point m_VoxLightsMoved{};
        std::array<std::uint32_t, 8> m_SrcLast{};      // (VOXSRC)
        std::array<std::uint32_t, 4> m_FzLast{};      // (VOXCHURN's freeze counters)
        bool                 m_bFreezeDirty = true;      // (the freeze words to clear when the lights next stand still)
        bool                                m_bRef = false;
        bool                                m_bVox = false;
        std::size_t                         m_RefNext = 0;
        std::uint32_t                       m_RefLightsKey = 0;
        int                                 m_RefEpoch = 1;
        xgpu::compute                       m_ClipC;            // experiment X1: ClipStep
        xgpu::buffer                        m_ClipB[2];
        bool                                m_bClip = false, m_bClipValid = false;
        int                                 m_ClipRead = 0, m_nClipSweeps = 0;
        std::size_t                         m_ClipCleared = 0, m_ClipNext = 0;
        std::array<float, 3>                m_ClipEye{}, m_ClipReadEye{};
        xgpu::compute                       m_LinksC;           // experiment D: the link build (optional: shaders::m_Links)
        xgpu::buffer                        m_LinkItemB, m_LinkB, m_LinkDB, m_LinkNextB;
        xgpu::buffer                        m_LinkDLocalB, m_LinkItemLocalB;     // (the device-local copies: CopyLinksLocal; m_LinkB is device-local)
        xgpu::buffer                        m_LinkHitB;         // per item its hit clusters (hits_v, device-local): its first bounce, lit again on a light change
        xgpu::buffer                        m_LinkReadB, m_LinkHitReadB;         // (tests: the links read back, m_bLinkReadback)
        xgpu::buffer                        m_LinkDirB;         // per item its first bounce of the lights, F (RelightLinks)
        xgpu::buffer                        m_LinkDirTmpB, m_LinkInstFirstB;   // F before its neighbors (mode 1 -> 4); per instance its first item
        xgpu::buffer                        m_LinkListB, m_LinkChangedB, m_LinkFlagB;          // the local rebuild: its items, the changed instances, the flags read back
        std::vector<std::uint32_t>          m_LinkedMatGen;                                    // per instance its material's version the links were built against
        std::vector<xmath::fmat4>           m_LinkedL2W;                                       // ... and its placement
        std::vector<std::uint32_t>          m_LocalList;                                       // the items a change touches
        int                                 m_LocalState = 0;                                  // 0 idle, 1 flags out, 2 building, 3 done (copied, relit)
        std::uint64_t                       m_LocalFrame = 0, m_LinkLocalKey = 0;
        std::size_t                         m_LocalCursor = 0, m_nLocalRebuilds = 0, m_nLocalRows = 0;
        std::vector<char>                   m_LocalNear;                                       // per item: near a moved object (the CPU's part of the flags)
        bool                                m_bLinkDirValid = false;
        std::uint64_t                       m_LinkDirKey = 0;
        float                               m_RelightBudgetMs = 1.0f;      // the lights' relight a frame, GPU ms (SetRelightBudgetMs; XLION_GI_RELIGHT_MS)
        static constexpr std::size_t        relight_unit_v = 128;          // the relight's unit: items in a row (a random sample of an instance: the bake's order)
        std::size_t                         m_RelightCursor = 0, m_RelightOwed = 0;     // where the round is, the units it still owes
        xgpu::timestamps                    m_RelightTS;        // around a frame's relight dispatches: its GPU time
        bool                                m_bRelightTS = false;
        std::vector<std::uint64_t>          m_RelightNs;
        double                              m_RelightMsUnit = 0;     // GPU ms a unit, measured (an average)
        bool                                m_bRelightAgain = false; // the lights changed during a round: another after it
        double                              m_RelightLatencyMs = 0;  // a budgeted frame's relight, GPU ms (a running mean): its floor whatever its size
        bool                                m_bRelightTimedFrame = false;
        bool                                m_bRelightLatencyFloor = true;
        bool                                m_bRelightTimingPinned = false;     // (tests: SetRelightTimingForTests)
        const xgpu::texture*                m_pSunMap = nullptr;     // (SetSunMap)
        bool                                m_bSunMapHold = false;
        xgpu::texture                       m_SunMapDummy;
        xgpu::buffer                        m_SunMapB;
        std::array<float, 20>               m_SunMapData{};
        std::array<xgpu::buffer*, 16> LinkBuffers(xgpu::buffer* const (&B)[15]) noexcept
        {
            if (!m_SunMapB.m_Private) { (void)Fit(m_SunMapB, int(sizeof(float)), 20, "GI: sun map");(void)m_SunMapB.MemoryMapFrameRegion(0, 20, [&](void* p) { std::memset(p, 0, 80); }); }
            std::array<xgpu::buffer*, 16> A{}; std::copy(B, B + 15, A.begin()); A[15] = &m_SunMapB; return A;
        }
        std::array<const xgpu::texture*, 1> LinkTextures() const noexcept { return { m_pSunMap ? m_pSunMap : &m_SunMapDummy }; }
        std::uint32_t                       m_RelightEpoch = 1;
        xgpu::buffer                        m_ShownB;           // per shown surfel its light last shown (9 floats): the display's blend
        xgpu::buffer                        m_TargetB;          // per shown surfel the last complete solution (9 floats): what the shown light fades toward
        static constexpr float              show_tau_v = 0.25f; // the fade's time constant, seconds (the whole scene alike)
        std::size_t                         m_ShownN = 0;
        std::chrono::steady_clock::time_point m_ShownT{};      // the lights' epoch (a change: the next): the items' GIDir.w, the display filter's freshness
        std::size_t                         m_RelightTimedItems = 0;     // the full relight being timed (its items), 0: none
        v3                                  m_Eye{ 0, 0, 0 };
        std::size_t                         m_nLinkBuilds = 0;
        std::size_t                         m_nRelights = 0, m_nRelitItems = 0;
        bool                                m_bLinksLocal = false;
        bool                                m_bLinks = false, m_bSolve = false;
        xgpu::compute                       m_SolveC;
        std::vector<std::array<int, 2>>     m_LinkItems;        // PumpLinks: the surfels with links, its state (0 settling, 1 building, 2 solving, 3 off)
        int                                 m_LinkState = 0, m_LastMeans = -1;
        std::size_t                         m_LinkCursor = 0, m_LinkSolves = 0;
        std::uint64_t                       m_LinkKey = ~0ull, m_LinkSince = 0, m_LinkReady = 0;
        std::chrono::steady_clock::time_point m_LinkT0{};
        xgpu::compute                       m_Pass, m_Scatter, m_Commit, m_OpsC, m_Filter, m_Expand, m_Means, m_Cube, m_Migrate, m_ReadBackC;
        std::array<double, 3>               m_CpuTrace{}; int m_nCpuTrace = 0;       // (XLION_GI_CPU_TRACE)
        xgpu::compute                       m_GhostsC;          // GI sections: the ghosts take their owners' set (xlionrender_gi_ghosts_comp.glsl)
        xgpu::compute                       m_ProbesC;          // the probe grid (UpdateProbes)
        xgpu::buffer                        m_ProbeB, m_ProbeHdrB2[2], m_ProbeReadB, m_ProbeListB2[2];     // (the list: this frame's slots)
        std::size_t                         m_nProbesUpdated = 0;
        std::size_t                         m_nProbesEver = 0;              // since the eye last jumped
        v3                                  m_ProbeEye{ 0, 0, 0 };
        std::array<std::size_t, 4>          m_ProbeCursors{};
        bool                                m_bProbes = false;
        xgpu::buffer                        m_GhostB;
        std::size_t                         m_nGhosts = 0;
        bool                                m_bGhosts = false;
        xgpu::timestamps                    m_Times;
        xgpu::timestamps                    m_ShowTimes;        // measurement (XLION_GPU_TIMES): Show's steps
        bool                                m_ShowTimesOk = false;
        double                              m_ShowSum[3] = {};
        int                                 m_nShowSum = 0;
        xgpu::buffer                        m_Nodes, m_Tri4, m_Inst, m_Tlas, m_DataB, m_OldDataB, m_OwnerB, m_ScratchB;     // (device-local)
        xgpu::buffer                        m_ItemB, m_Results, m_RangeB, m_StatsB, m_JobB, m_OpB, m_ReadB;
        xgpu::buffer                        m_StageB2[2], m_CubeB2[2];        // (one a frame: mapped without waiting for the GPU)
        std::uint64_t                       m_nSubmits = 0;
        xgpu::buffer                        m_CountB2[2], m_MeansB2[2], m_PlaceB2[2];     // two copies: what the CPU writes or reads every frame (one frame in flight)
        struct slice_out { std::uint64_t m_Frame = 0; std::size_t m_First = 0, m_Count = 0; };
        slice_out                           m_SlicesOut[2] = {};    // dispatched, their stats not read yet (Collect, lag_frames_v on)
        int                                 m_nSlicesOut = 0, m_nShows = 0;
        std::uint64_t                       m_MeansFrame[2] = { ~0ull, ~0ull };     // the frame each copy of the means was written in (~0: read)
        std::uint32_t                       m_MeansCount[2] = {};
        world::gpu_scene                    m_Scene;
        std::vector<std::uint32_t>          m_Data;             // PackGPUSurfels' array: the layout, the world's words (the light is the GPU's)
        std::vector<world::gpu_range>       m_Ranges;           // the batch
        std::size_t                         m_NextRange = 0, m_SliceFirst = 0, m_SliceCount = 0;    // its next range; the slice in flight
        std::vector<world::gpu_range_stats> m_StatsOut;
        std::vector<float>                  m_MeansOut;
        std::vector<world::gpu_op>          m_Ops;              // the world's estimator changes not applied yet
        std::vector<int>                    m_OpWords;
        std::vector<std::uint32_t>          m_Stage;            // Refresh's changed words: (index, value) pairs
        std::vector<std::uint32_t>          m_EmitGen;          // per instance: world::EmitGen when its emitted light last went up
        std::vector<std::uint32_t>          m_MatGen;           // per instance: world::MatGen when its material last went up
        std::vector<std::uint32_t>          m_RunStage;         // Refresh's runs of words (a material), their copy jobs
        std::vector<std::array<int, 4>>     m_RunJobs;
        xgpu::buffer                        m_RunB2[2], m_RunJobB2[2], m_TlasStageB, m_TlasJobB;
        std::uint64_t                       m_XformGen = 0;
        std::size_t                         m_NodeCap = 0;      // the nodes' buffer: the meshes', the TLAS's, its reserve
        std::size_t                         m_EmRoom = 0;       // the emitter table's room (world::GPUEmitterRoom)
        bool                                m_bPlaced = false;  // Retlas: the records' placements go up (Refresh)
        int                                 m_nRetlas = 0;
        std::uint64_t                       m_Gen = 0, m_ReadFrame = ~0ull;
        std::size_t                         m_nPoints = 0, m_nShown = 0, m_UploadWords = 0, m_ReadWords = 0;
        int                                 m_LastRays = 0, m_LastTraced = 0, m_nPacks = 0, m_nBatches = 0, m_nSlices = 0, m_nOps = 0;
        double                              m_LastMs = 0, m_RaysPerMs = 0;
        int                                 m_Budget = 32768;   // (until measured)
        bool                                m_bMeasured = false;
        long long                           m_Diag[7] = {};     // (measurement only, setup::m_bAblateStats: hits, read entries, probes, accepted, BVH nodes, rays, unsupported)
        int                                 m_nDiag = 0;
        std::uint64_t                       m_LevelGen = 0;     // world::GPULevelGen at the last Pack or Relevel
        std::size_t                         m_ShownRoom = 0;    // the shown light's room: every instance at its finer level (Relevel)
        xgpu::buffer                        m_RelevelB, m_RelSaveB, m_RelMoveB, m_RelStageB;     // Relevel: the saved light (device), its jobs, its words
        int                                 m_nRelevels = 0;
    };
}

#endif

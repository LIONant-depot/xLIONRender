#ifndef XLIONRENDER_GI_BODY_BENCH_H
#define XLIONRENDER_GI_BODY_BENCH_H
#pragma once

#include "dependencies/xGPU/source/xGPU.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

// XLION_GI_BODY_BENCH=1 (measurement, plan A43 step 2; off by default): the GPU time of the bodies' soft shadow (shaders/xlionrender_gi_body_shadow.glsl) at 0, 1, 4, 20 and mixed strips a
// point, 960 x 540 points, three rounds. Prints BODYBENCH lines, checks the shader's numbers against the same formula here, then does nothing more
namespace xlionrender::gi
{
    class body_bench
    {
    public:
        struct capsule { float m_A[3], m_R, m_B[3], m_Pad; };

        bool isDone(void) const noexcept { return m_bDone; }
        void Step(xgpu::device& Device, xgpu::window& Window, std::span<const std::uint32_t> Code) noexcept
        {
            if (m_bDone || int(Device.getFrameIndex()) == m_Last) return;      // (once a frame: the editor draws more than one view)
            m_Last = int(Device.getFrameIndex());
            if (!m_bMade && !(m_bMade = Make(Device, Code))) { m_bDone = true; std::printf("BODYBENCH failed to start\n"); std::fflush(stdout); return; }
            const int Block = m_Frame / frames_v, At = m_Frame % frames_v;
            int From = -1;
            if (m_Times.getResults(m_Ns, &From) && m_Ns.size() >= 2 && m_Ns[0] != ~0ull && m_Ns[1] != ~0ull && m_Ns[1] >= m_Ns[0] && At >= skip_v && Block < int(blocks_v)) m_Ms[std::size_t(Block) % counts_v.size()].push_back(double(m_Ns[1] - m_Ns[0]) * 1e-6);
            if (Block >= int(blocks_v)) { if (At == skip_v) Report(); ++m_Frame; return; }
            const std::uint32_t Kind = std::uint32_t(Block) % std::uint32_t(counts_v.size());
            const std::uint32_t Push[4] = { w_v, h_v, counts_v[Kind], Kind * check_v };
            auto B = std::array<xgpu::buffer*, 3>{ &m_Caps, &m_Out, &m_Check };
            Window.WriteTimestamp(m_Times, 0);
            Window.Dispatch(m_Compute, B, Push, sizeof(Push), int(w_v + 7) / 8, int(h_v + 7) / 8);
            Window.WriteTimestamp(m_Times, 1);
            ++m_Frame;
        }

        // The shader's strip, as it is
        static double Strip(const std::array<double, 3>& P, const capsule& C) noexcept
        {
            using v = std::array<double, 3>;
            const auto Add = [](const v& a, const v& b, double s) { return v{ a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s }; };
            const auto Dot = [](const v& a, const v& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
            const auto Cross = [](const v& a, const v& b) { return v{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] }; };
            const auto Unit = [&](const v& a) { const double l = 1 / std::max(std::sqrt(Dot(a, a)), 1e-12); return v{ a[0] * l, a[1] * l, a[2] * l }; };
            const v a{ C.m_A[0] - P[0], C.m_A[1] - P[1], C.m_A[2] - P[2] }, b{ C.m_B[0] - P[0], C.m_B[1] - P[1], C.m_B[2] - P[2] }, u = Unit(Add(b, a, -1)), w = Unit(Cross(u, Add(a, b, 1)));
            const double r = C.m_R, e = r * 0.78539816;
            const v V[4] = { Add(Add(a, u, -e), w, -r), Add(Add(b, u, e), w, -r), Add(Add(b, u, e), w, r), Add(Add(a, u, -e), w, r) };
            std::vector<v> Q;
            for (int i = 0; i < 4; ++i)
            {
                const v& p = V[i]; const v& q = V[(i + 1) & 3];
                if (p[1] > 0) Q.push_back(p);
                if ((p[1] > 0) != (q[1] > 0)) Q.push_back(Add(p, Add(q, p, -1), p[1] / (p[1] - q[1])));
            }
            double S = 0;
            for (std::size_t i = 0; i < Q.size(); ++i) { const v p = Unit(Q[i]), q = Unit(Q[(i + 1) % Q.size()]), c = Cross(p, q); const double n = std::sqrt(Dot(c, c)); if (n > 1e-12) S += c[1] / n * std::atan2(n, Dot(p, q)); }
            return std::min(std::abs(S) / (2 * 3.14159265358979), 1.0);
        }
        static std::vector<capsule> Capsules(void) noexcept      // a running figure's 20 pieces (skin_capsules_lab.py, 1.8 m tall), then 20 whole bodies as one capsule each, apart
        {
            std::vector<capsule> C{
            { 0.0250f, 0.9816f, 0.0243f, 0.0985f, -0.0203f, 0.9655f, -0.0815f, 0 },
            { -0.0528f, 1.1181f, -0.0306f, 0.0928f, -0.0788f, 1.3322f, -0.0300f, 0 },
            { -0.0771f, 1.2809f, 0.0259f, 0.0615f, -0.0807f, 1.2780f, -0.0925f, 0 },
            { -0.0963f, 1.4110f, 0.0499f, 0.1399f, -0.1305f, 1.3904f, -0.1088f, 0 },
            { -0.1822f, 1.5361f, -0.0311f, 0.0438f, -0.1583f, 1.6133f, -0.0316f, 0 },
            { -0.2869f, 1.6033f, -0.0323f, 0.0822f, -0.2375f, 1.7188f, -0.0328f, 0 },
            { 0.0452f, 1.5063f, 0.0763f, 0.0407f, -0.1186f, 1.5145f, 0.1293f, 0 },
            { -0.1386f, 1.5558f, 0.0877f, 0.0598f, 0.0485f, 1.3761f, 0.2964f, 0 },
            { 0.0970f, 1.3578f, 0.3068f, 0.0408f, 0.0229f, 1.1669f, 0.2208f, 0 },
            { -0.0107f, 1.1259f, 0.1949f, 0.0347f, -0.0807f, 0.9651f, 0.1988f, 0 },
            { -0.1294f, 1.5266f, -0.1816f, 0.0396f, 0.0310f, 1.4766f, -0.1342f, 0 },
            { -0.1245f, 1.6055f, -0.1708f, 0.0593f, -0.0310f, 1.3050f, -0.2850f, 0 },
            { 0.0109f, 1.2778f, -0.2966f, 0.0406f, -0.1389f, 1.1181f, -0.2718f, 0 },
            { -0.1861f, 1.0955f, -0.2570f, 0.0353f, -0.3295f, 1.0041f, -0.2359f, 0 },
            { -0.0255f, 0.9205f, 0.0851f, 0.0786f, -0.2526f, 0.6467f, 0.0944f, 0 },
            { -0.2098f, 0.5880f, 0.0995f, 0.0574f, 0.0576f, 0.4867f, 0.0632f, 0 },
            { 0.1067f, 0.2336f, 0.0711f, 0.0461f, 0.1757f, 0.4246f, 0.0465f, 0 },
            { -0.0104f, 0.5495f, -0.0868f, 0.0786f, -0.0128f, 0.9018f, -0.1372f, 0 },
            { 0.2395f, 0.2371f, -0.0504f, 0.0573f, 0.0603f, 0.4598f, -0.0845f, 0 },
            { 0.1132f, 0.0257f, -0.0561f, 0.0467f, 0.2943f, 0.1134f, -0.0368f, 0 },
            };
            for (int i = 0; i < 20; ++i) { const float x = float(i % 5) * 0.8f - 1.6f, z = float(i / 5) * 0.8f - 1.2f; C.push_back({ { x, 0.1826f, z }, 0.1826f, { x, 1.6172f, z }, 0 }); }
            return C;
        }
        // The CPU's answer for the checked points of a kind (Kind: into counts_v)
        static double Point(std::uint32_t Kind, std::uint32_t i, const std::vector<capsule>& C) noexcept
        {
            const std::uint32_t x = i % w_v, y = i / w_v;
            std::uint32_t n = counts_v[Kind];
            if (n == 100) n = ((x / 8) * 7 + (y / 8) * 5) % 12 == 0 ? 20 : 1;
            double T = 1;
            for (std::uint32_t k = 0; k < n; ++k) T *= 1 - Strip({ (x + 0.5) / w_v * 4 - 2, 0.0, (y + 0.5) / h_v * 3 - 1.5 }, C[(n == 20 ? 0 : 20) + k]);
            return T;
        }
        static constexpr std::uint32_t w_v = 960, h_v = 540, check_v = 64;
        static constexpr std::array<std::uint32_t, 5> counts_v{ 0, 1, 4, 20, 100 };
    private:
        static constexpr int frames_v = 90, skip_v = 12;      // (a block's first frames: the times of the block before still come in)
        static constexpr std::size_t blocks_v = 3 * counts_v.size();

        bool Make(xgpu::device& Device, std::span<const std::uint32_t> Code) noexcept
        {
            const auto Raw = xgpu::shader::setup::raw_data{ std::span{ reinterpret_cast<const std::int32_t*>(Code.data()), Code.size() } };
            auto C = Capsules();
            std::vector<std::uint32_t> Zero(w_v * h_v, 0u);      // (a buffer of the GPU's own is made with its data)
            const auto Buffer = [&](xgpu::buffer& B, xgpu::buffer::setup::usage U, int Size, int n, std::optional<void*> Data, const char* pName) { return !Device.Create(B, { .m_Type = xgpu::buffer::type::STORAGE, .m_Usage = U, .m_EntryByteSize = Size, .m_EntryCount = n, .m_pData = Data, .m_pName = pName }); };
            return !Device.Create(m_Shader, { .m_Type = xgpu::shader::type::bit::COMPUTE, .m_Sharer = Raw }) && !Device.Create(m_Compute, { .m_pShader = &m_Shader, .m_nBuffers = 3, .m_PushConstantsSize = 16, .m_pName = "gi: body bench" })
                && !Device.Create(m_Times, { .m_Count = 2 }) && Buffer(m_Caps, xgpu::buffer::setup::usage::GPU_READ, int(sizeof(capsule)), int(C.size()), C.data(), "GI: body bench capsules")
                && Buffer(m_Out, xgpu::buffer::setup::usage::GPU_READ, 4, int(w_v * h_v), Zero.data(), "GI: body bench light") && Buffer(m_Check, xgpu::buffer::setup::usage::CPU_WRITE_GPU_READ, 4, int(check_v * counts_v.size()), std::nullopt, "GI: body bench check");
        }
        void Report(void) noexcept
        {
            m_bDone = true;
            std::vector<float> Got(check_v * counts_v.size(), 0.0f);
            (void)m_Check.MemoryMap(0, int(Got.size()), [&](void* p) { std::memcpy(Got.data(), p, Got.size() * 4); });
            const auto C = Capsules();
            for (std::uint32_t k = 0; k < counts_v.size(); ++k)
            {
                auto& M = m_Ms[k]; std::sort(M.begin(), M.end());
                double Worst = 0, Sum = 0; int n = 0;
                for (std::uint32_t i = 17; i < w_v * h_v; i += 8192, ++n) { const double T = Point(k, i, C); Sum += T; Worst = std::max(Worst, std::abs(T - double(Got[k * check_v + i / 8192]))); }
                std::printf("BODYBENCH %3u strips: %.3f ms (middle of %zu), a tenth under %.3f, a tenth over %.3f; light left %.3f, off the CPU by %.5f at most in %d points\n", counts_v[k], M.empty() ? -1.0 : M[M.size() / 2], M.size(), M.empty() ? -1.0 : M[M.size() / 10], M.empty() ? -1.0 : M[M.size() * 9 / 10], Sum / n, Worst, n);
            }
            std::fflush(stdout);
        }
        xgpu::shader        m_Shader;
        xgpu::compute       m_Compute;
        xgpu::buffer        m_Caps, m_Out, m_Check;
        xgpu::timestamps    m_Times;
        std::vector<std::uint64_t> m_Ns;
        std::array<std::vector<double>, 5> m_Ms;
        int                 m_Frame = 0, m_Last = -1;
        bool                m_bMade = false, m_bDone = false;
    };
}
#endif

// xGPU timestamps with two windows, as in the editor with an ImGui window of its own (a platform window): the main window records its
// timestamps, then the second window draws and flips inside the main window's frame (ImGui renders the platform windows before the main
// window's PageFlip), so the device's frame moves on while the main window is still recording. The main window's frame is not done until
// its fence says so: before 2026-12-09 its EndFrame took the device frames up to the one before the current as done - its own frame among
// them - so getResults read that set and reset it while the frame was in flight, and the set's next writes were
// VUID-vkCmdWriteTimestamp-None-00830 (thousands per smoke run, only in launches whose layout had a window outside the main one).
//  - 0 validation errors over 60 frames, and timings come back
#include "xlionrender_test_common.h"
#include <thread>
#include <chrono>

using namespace xlionrender::test;

int main()
{
#ifdef NDEBUG
    const bool bValidation = xlionrender::Env("XLION_VALIDATION") != nullptr;
#else
    const bool bValidation = xlionrender::Env("XLION_NO_VALIDATION") == nullptr;
#endif
    xgpu::instance Instance;
    xgpu::device   Device;
    xgpu::window   Main, Child;
    CHECK(!xgpu::CreateInstance(Instance, { .m_bDebugMode = bValidation, .m_bEnableRenderDoc = false, .m_pLogErrorFunc = LogError, .m_pLogWarning = LogWarning }), "instance");
    CHECK(!Instance.Create(Device), "device");
    CHECK(!Device.Create(Main, { .m_Width = 256, .m_Height = 256 }), "main window");
    CHECK(!Device.Create(Child, { .m_Width = 128, .m_Height = 128 }), "second window");
    xgpu::timestamps Times;
    CHECK(!Device.Create(Times, { .m_Count = 2 }), "timestamps");

    int nResults = 0;
    std::vector<std::uint64_t> Ns;
    for (int f = 0; f < 60; ++f)
    {
        if (!Instance.ProcessInputEvents()) break;
        while (Main.BeginRendering()) if (!Instance.ProcessInputEvents()) return 1;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));      // (the last main frame done on the GPU, its fence not waited yet)
        if (Times.getResults(Ns)) ++nResults;
        Main.WriteTimestamp(Times, 0);
        { auto Cmd = Main.getCmdBuffer(); }
        Main.WriteTimestamp(Times, 1);

        while (Child.BeginRendering()) if (!Instance.ProcessInputEvents()) return 1;
        { auto Cmd = Child.getCmdBuffer(); }
        Child.PageFlip();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));      // (the second window's frame done: its fence signaled)
        Main.PageFlip();
    }
    std::printf("%d validation errors, %d timings read\n", g_nErrors, nResults);
    CHECK(g_nErrors == 0, "%d validation errors (VUID-vkCmdWriteTimestamp-None-00830: a set reset while its frame was in flight)", g_nErrors);
    CHECK(nResults > 0, "no timings came back");
    std::printf("PASS\n");
    return 0;
}

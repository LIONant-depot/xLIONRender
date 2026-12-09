// xGPU's streaming lane (Details/Vulkan/xgpu_vulkan_upload.h), through the renderer's device: textures and buffers created with data are
// copied on the transfer queue from a fixed staging ring - never by waiting the main queue idle - and every frame waits on the GPU for
// them. Run with a 1 MB ring (XGPU_UPLOAD_RING_MB), so 24 textures of 256 KB wrap it several times and one of 4 MB takes a staging
// buffer of its own:
//  - creating them (and a mesh: its buffers) waits the main queue idle 0 times
//  - after the point FlushUploads returns, every texel reads back as written (each texture its own value)
//  - a frame drawn right after creating a texture, without any flush, samples it (the frame waits on the GPU, the acquire runs first)
#include "xlionrender_test_common.h"

using namespace xlionrender::test;

int main()
{
#ifdef _WIN32
    _putenv_s("XGPU_UPLOAD_RING_MB", "1");
#else
    setenv("XGPU_UPLOAD_RING_MB", "1", 1);
#endif
    app App;
    CHECK(App.Init(), "Init");
    auto& Device   = App.m_Device;
    auto& Renderer = App.m_Renderer;

    const auto MakeTexture = [&](xgpu::texture& T, int Side, std::uint8_t Red) -> bool
    {
        std::vector<std::uint32_t> Texels(std::size_t(Side) * Side, 0xff000000u | Red);
        const auto Mips = std::array{ xgpu::texture::setup::mip_size{ std::uint32_t(Texels.size() * 4) } };
        return !Device.Create(T, { .m_Format = xgpu::texture::format::R8G8B8A8_UNORM, .m_Width = Side, .m_Height = Side, .m_MipSizes = Mips
                                 , .m_AllFacesData = { reinterpret_cast<const std::byte*>(Texels.data()), Texels.size() * 4 }, .m_isGamma = false });
    };

    // Uploads only: no main-queue wait
    const auto Waits0 = Device.getMainQueueWaits();
    std::array<xgpu::texture, 24> Small;
    for (int i = 0; i < int(Small.size()); ++i) CHECK(MakeTexture(Small[i], 256, std::uint8_t(10 + 9 * i)), "texture %d", i);
    xgpu::texture Big;
    CHECK(MakeTexture(Big, 1024, 251), "big texture (past half the ring: a staging buffer of its own)");
    xlionrender::mesh_id Mesh;
    {
        const auto Prim = MakeSphere();
        std::vector<xlionrender::vertex> Verts(Prim.m_Vertices.size());
        for (std::size_t i = 0; i < Verts.size(); ++i)
        {
            const auto& V = Prim.m_Vertices[i];
            Verts[i] = { { V.m_Position.m_X, V.m_Position.m_Y, V.m_Position.m_Z }, { V.m_Texcoord.m_X, V.m_Texcoord.m_Y }, 0xffffffffu
                       , { V.m_Normal.m_X, V.m_Normal.m_Y, V.m_Normal.m_Z }, { V.m_Tangent.m_X, V.m_Tangent.m_Y, V.m_Tangent.m_Z, V.m_Tangent.m_D } };
        }
        CHECK(!Renderer.CreateMesh(Mesh, Verts, Prim.m_Indices), "CreateMesh");
    }
    CHECK(Device.getMainQueueWaits() == Waits0, "Creating 25 textures and a mesh waited the main queue idle %llu times", (unsigned long long)(Device.getMainQueueWaits() - Waits0));

    // Their point: once passed, everything reads back as written (6 MB through a 1 MB ring: it wrapped)
    const auto Point = Device.FlushUploads();
    Device.Wait(Point);
    CHECK(Device.isDone(Point), "The uploads' point is done after Wait");
    std::vector<std::uint32_t> Read;
    int W, H;
    for (int i = 0; i < int(Small.size()); ++i)
    {
        CHECK(!Device.ReadTexture(Small[i], Read, W, H) && W == 256 && H == 256, "read back %d", i);
        const std::uint32_t Want = 0xff000000u | std::uint32_t(10 + 9 * i);
        int nOff = 0;
        for (auto t : Read) nOff += t != Want;
        CHECK(nOff == 0, "Texture %d: %d texels of %d are not %08X (the ring's wrap)", i, nOff, W * H, Want);
    }
    CHECK(!Device.ReadTexture(Big, Read, W, H) && W == 1024 && std::ranges::all_of(Read, [](std::uint32_t t) { return t == 0xff0000fbu; }), "The big texture reads back");

    // A frame drawn right after creating a texture samples it: the material reads it in slot 1 (red * 3), no flush in between
    {
        static constexpr std::uint32_t s_Frag[] = {
            #include "xlionrender_test_material_frag.h"
        };
        xgpu::shader Frag;
        CHECK(!Device.Create(Frag, { .m_Type = xgpu::shader::type::bit::FRAGMENT, .m_Sharer = xgpu::shader::setup::raw_data{ { reinterpret_cast<const std::int32_t*>(s_Frag), std::size(s_Frag) } } }), "material shader");
        constexpr int size_v = 64;
        xlionrender::render_view View;
        CHECK(!Renderer.CreateView(View, { .m_Width = size_v, .m_Height = size_v }), "CreateView");
        xgpu::tools::view Camera;
        Camera.setFov(xmath::radian{ 1.0f });
        Camera.LookAt(xmath::fvec3{ 0, 0, -1.6f }, xmath::fvec3{ 0, 0, 0 });

        cluster_buffers Buffers;                                            // (materials draw on cluster meshes)
        CHECK(MakeStaticBuffers(Device, MakeSphere(), 0.5f, Buffers), "static geom buffers");
        xlionrender::mesh_id Static;
        CHECK(!Renderer.CreateClusterGeom(Static, Buffers.Geom()), "CreateClusterGeom");
        xgpu::texture Fresh;
        CHECK(MakeTexture(Fresh, 4, 128), "fresh texture");
        xlionrender::material_id Material;
        const auto Slots = std::array<xgpu::texture*, 2>{ nullptr, &Fresh };
        CHECK(!Renderer.CreateMaterial(Material, Frag, Slots), "CreateMaterial");
        xlionrender::scene Scene;
        Scene.m_Draws = { { .m_Mesh = Static, .m_Materials = { Material } } };
        std::vector<float> M;
        CHECK(App.RenderFrame(Scene, View, Camera) && ReadHDR(Device, View, M), "Render");
        int n = 0;
        for (float v : M) if (v != 0) { CHECK(std::abs(v - 3.0f * 128 / 255) < 0.01f, "Texel %f, expected %f", v, 3.0f * 128 / 255); ++n; }
        CHECK(n > size_v * size_v / 10, "Only %d texels drawn", n);
        Renderer.DestroyMaterial(Material);
        Renderer.DestroyView(View);
    }

    // A streamed texture (setup::m_FirstMip, device::ExtendTexture): the image is made whole but only mips 2.. go up; the extension uploads
    // mips 0-1 into the same image and is a new texture of all of it (its own id). Each mip a value of its own; mip 0 reads back; the
    // first texture destroyed first, the extension still reads back (the image lives while either does); no validation error
    {
        constexpr int side_v = 64, mips_v = 7, first_v = 2;
        std::vector<std::vector<std::uint32_t>> Mip(mips_v);
        for (int m = 0; m < mips_v; ++m) Mip[m].assign(std::size_t(side_v >> m) * (side_v >> m), 0xff000000u | std::uint32_t(40 + 30 * m));
        const auto Bytes = [&](int m) { return std::span<const std::byte>{ reinterpret_cast<const std::byte*>(Mip[m].data()), Mip[m].size() * 4 }; };
        std::array<xgpu::texture::setup::mip_size, mips_v> Sizes;
        for (int m = 0; m < mips_v; ++m) Sizes[m] = { std::uint32_t(Mip[m].size() * 4) };
        std::vector<std::span<const std::byte>> Tail, Top;
        for (int m = first_v; m < mips_v; ++m) Tail.push_back(Bytes(m));
        for (int m = 0; m < first_v; ++m) Top.push_back(Bytes(m));

        xgpu::texture Src, Whole;
        CHECK(!Device.Create(Src, { .m_Format = xgpu::texture::format::R8G8B8A8_UNORM, .m_Width = side_v, .m_Height = side_v, .m_MipSizes = Sizes
                                  , .m_MipFaceData = Tail, .m_FirstMip = first_v, .m_isGamma = false }), "streamed texture (mips 2..)");
        CHECK(Src.getTextureDimensions()[0] == side_v, "a streamed texture tells its whole size (%d)", Src.getTextureDimensions()[0]);
        CHECK(!Device.ExtendTexture(Whole, Src, Top), "ExtendTexture");
        CHECK(Whole.getID().isValid() && Whole.getID() != Src.getID(), "the extension has an id of its own");
        CHECK(Device.ExtendTexture(Whole, Whole, Top) != nullptr, "a whole texture cannot be extended");
        std::vector<std::uint32_t> Read; int W = 0, H = 0;
        CHECK(!Device.ReadTexture(Whole, Read, W, H) && W == side_v && Read == Mip[0], "the extension's mip 0 reads back");

        xlionrender::scene Empty;
        xlionrender::render_view View;
        CHECK(!Renderer.CreateView(View, { .m_Width = 16, .m_Height = 16 }), "CreateView");
        xgpu::tools::view Camera;
        Device.Destroy(std::move(Src)); Src.m_Private.reset();
        for (int f = 0; f < 4; ++f) CHECK(App.RenderFrame(Empty, View, Camera), "frames: the first texture retired");
        Read.clear();
        CHECK(!Device.ReadTexture(Whole, Read, W, H) && Read == Mip[0], "the extension reads back after the first texture is gone");
        Device.Destroy(std::move(Whole));
        for (int f = 0; f < 4; ++f) CHECK(App.RenderFrame(Empty, View, Camera), "frames: the extension retired");
        Renderer.DestroyView(View);
    }

    // Device-local memory in blocks (xGPU Details/Vulkan/xgpu_vulkan_vram.cpp): 200 textures of 64 KB take ranges of the blocks (at most one
    // new block), not 200 allocations; destroyed, their ranges come back (the free bytes as before); made again, no new block
    {
        xlionrender::scene Empty;                                           // (frames to retire the destroys: a view made before counting)
        xlionrender::render_view View;
        CHECK(!Renderer.CreateView(View, { .m_Width = 16, .m_Height = 16 }), "CreateView");
        xgpu::tools::view Camera;
        // (16, not 4: the earlier sections' destroys still retire at the 5th frame - 148 ranges at frames 2-4, 143 from frame 5 on, 2026-12-09)
        for (int f = 0; f < 16; ++f) CHECK(App.RenderFrame(Empty, View, Camera), "frames before counting");
        const auto Before = Device.getMemoryStats();
        std::vector<xgpu::texture> Many(200);
        for (auto& T : Many) CHECK(MakeTexture(T, 128, 7), "block texture");
        const auto Full = Device.getMemoryStats();
        std::printf("VRAM: %d blocks, %d ranges, %d of their own -> %d blocks, %d ranges, %d of their own\n", Before.m_nBlocks, Before.m_nRanges, Before.m_nDedicated, Full.m_nBlocks, Full.m_nRanges, Full.m_nDedicated);
        CHECK(Full.m_nRanges == Before.m_nRanges + 200 && Full.m_nBlocks <= Before.m_nBlocks + 1 && Full.m_nDedicated == Before.m_nDedicated, "200 textures: %d ranges, %d blocks more", Full.m_nRanges - Before.m_nRanges, Full.m_nBlocks - Before.m_nBlocks);

        for (auto& T : Many) { Device.Destroy(std::move(T)); T.m_Private.reset(); }
        for (int f = 0; f < 4; ++f) CHECK(App.RenderFrame(Empty, View, Camera), "frames for the destroys to retire");
        const auto Freed = Device.getMemoryStats();
        CHECK(Freed.m_nRanges == Before.m_nRanges && Freed.m_FreeBytes >= Before.m_FreeBytes, "Destroyed: %d ranges (was %d), %llu free bytes (was %llu)", Freed.m_nRanges, Before.m_nRanges, (unsigned long long)Freed.m_FreeBytes, (unsigned long long)Before.m_FreeBytes);

        for (auto& T : Many) CHECK(MakeTexture(T, 128, 9), "block texture again");
        CHECK(Device.getMemoryStats().m_nBlocks == Full.m_nBlocks, "Made again: %d blocks, was %d (the freed ranges reused)", Device.getMemoryStats().m_nBlocks, Full.m_nBlocks);
        for (auto& T : Many) Device.Destroy(std::move(T));

        // Blocks that empty go back to the driver but one spare (a texture moving to fewer mips gives its memory back): 64 textures of
        // 3.8 MB (1000 x 1000: under vram_dedicated_image_v, the 4 MB from which an image takes an allocation of its own - 1024 x 1024 never
        // reached a block) fill 3+ new blocks; destroyed, at most one more block than before is left
        for (int f = 0; f < 4; ++f) CHECK(App.RenderFrame(Empty, View, Camera), "frames for the destroys above to retire");
        const auto Before2 = Device.getMemoryStats();
        std::vector<xgpu::texture> Large(64);
        for (auto& T : Large) CHECK(MakeTexture(T, 1000, 33), "3.8 MB texture");
        const auto Full2 = Device.getMemoryStats();
        CHECK(Full2.m_nBlocks >= Before2.m_nBlocks + 3 && Full2.m_nDedicated == Before2.m_nDedicated, "64 textures of 3.8 MB: %d blocks more, %d of their own more", Full2.m_nBlocks - Before2.m_nBlocks, Full2.m_nDedicated - Before2.m_nDedicated);
        for (auto& T : Large) { Device.Destroy(std::move(T)); T.m_Private.reset(); }
        for (int f = 0; f < 4; ++f) CHECK(App.RenderFrame(Empty, View, Camera), "frames for the destroys to retire");
        const auto Freed2 = Device.getMemoryStats();
        std::printf("VRAM: %d blocks -> %d with the 3.8 MB textures -> %d destroyed\n", Before2.m_nBlocks, Full2.m_nBlocks, Freed2.m_nBlocks);
        CHECK(Freed2.m_nRanges == Before2.m_nRanges && Freed2.m_nBlocks <= Before2.m_nBlocks + 1, "Destroyed: %d blocks left (were %d before, %d full)", Freed2.m_nBlocks, Before2.m_nBlocks, Full2.m_nBlocks);
        for (auto& T : Large) CHECK(MakeTexture(T, 1000, 34), "3.8 MB texture again (released slots reused)");
        CHECK(Device.getMemoryStats().m_nRanges == Before2.m_nRanges + 64, "made again: %d ranges more", Device.getMemoryStats().m_nRanges - Before2.m_nRanges);
        for (auto& T : Large) Device.Destroy(std::move(T));
        Renderer.DestroyView(View);
    }

    CHECK(g_nErrors == 0, "%d validation errors", g_nErrors);
    std::printf("PASS\n");
    return 0;
}

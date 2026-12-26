#ifndef XLIONRENDER_GI_CHARACTERS_H
#define XLIONRENDER_GI_CHARACTERS_H
#pragma once

#include "xlionrender_surfel_gi.h"
#include <atomic>

// Characters in the world the soft light's rays see (plan A43, characters_in_soft_light_design_2026-12-26.md; measurement, off by default:
// XLION_GI_CHARACTERS=<1 the path traced view alone | 2 the voxel rays too>[,<characters, the nearest: 8>]).
// A skinned mesh is cut once into pieces by bone: a triangle goes with the bone that moves it most, and a piece is rigid - its tree is
// built once, at rest, and a frame moves only its matrix (the bone's skinning matrix). A bone that moves little of the surface (a finger, a twist
// bone) goes with its parent: any creature, no names
namespace xlionrender::gi
{
    struct character_pieces
    {
        struct piece { surfel_mesh m_Mesh; int m_Bone = 0; };
        std::vector<piece>  m_Pieces;       // (never changed once built: the world's instances point at the meshes)
        double              m_BuildMs = 0;
    };

    // What the cut reads of a skinned geometry, copied (geom_gi_copy's way): a worker cuts it while the geometry itself may go
    template <class T_GEOM> struct geom_skin_copy
    {
        template <class T> static auto Copy(const T& S) { return std::vector<std::remove_cvref_t<decltype(S[0])>>(S.begin(), S.end()); }
        explicit geom_skin_copy(const T_GEOM& G) : m_Vertices(Copy(G.getVertices())), m_Extras(Copy(G.getVertexExtras())), m_Indices(Copy(G.getIndices())), m_Clusters(Copy(G.getClusters())), m_Data(Copy(G.getClusterData())), m_BoneMap(Copy(G.getBoneMap())), m_LOD0(LOD0Clusters(G)) {}
        decltype(Copy(std::declval<const T_GEOM&>().getVertices()))         m_Vertices;
        decltype(Copy(std::declval<const T_GEOM&>().getVertexExtras()))     m_Extras;
        decltype(Copy(std::declval<const T_GEOM&>().getIndices()))          m_Indices;
        decltype(Copy(std::declval<const T_GEOM&>().getClusters()))         m_Clusters;
        decltype(Copy(std::declval<const T_GEOM&>().getClusterData()))      m_Data;
        decltype(Copy(std::declval<const T_GEOM&>().getBoneMap()))          m_BoneMap;
        std::vector<bool>                                                   m_LOD0;
        std::size_t Bone(std::size_t c, const auto& V, int i) const noexcept      // (xgeom_skin::geom::getVertexBone; a bone that is not there: the caller's test)
        {
            const auto& A = m_Data[c].m_PosTrasnlationAndWPADDING;
            if (A.getMode() == 0) return std::size_t(m_Data[c].m_PosScaleAndBaseBoneIndex.m_W) + V.getBoneOffset(i);
            const std::size_t k = std::size_t(A.getPayload()) + V.getBoneOffset(i);
            return k < m_BoneMap.size() ? std::size_t(m_BoneMap[k]) : ~std::size_t(0);
        }
    };
    // (a cut on its way: m_pPieces is there once m_bDone is set)
    struct character_load { std::shared_ptr<const character_pieces> m_pPieces; std::atomic<bool> m_bDone{ false }; };

    // Geom: geom_skin_copy; Parents: per skeleton bone its parent (-1: none), a parent before its children
    template <class T_GEOM> std::shared_ptr<const character_pieces> MakeCharacterPieces(const T_GEOM& Geom, std::span<const int> Parents, float LeastShare = 0.02f) noexcept
    {
        const auto T0 = std::chrono::steady_clock::now();
        const auto& Verts = Geom.m_Vertices; const auto& Extra = Geom.m_Extras; const auto& Index = Geom.m_Indices; const auto& Data = Geom.m_Data; const auto& Clusters = Geom.m_Clusters;
        const auto& LOD0  = Geom.m_LOD0;
        const std::size_t nBones = Parents.size();
        std::vector<v3> Pos(Verts.size(), v3{ 0, 0, 0 }), Nrm(Verts.size(), v3{ 0, 1, 0 });
        std::vector<std::array<int, 3>> Tris; std::vector<int> Bone;
        std::vector<double> Area(nBones, 0.0); double All = 0;
        const auto Q   = [](std::int16_t q) { return (float(q) + 32768.0f) / 32767.5f - 1.0f; };
        const auto Oct = [](float x, float y) noexcept
        {
            x = x * 2 - 1; y = y * 2 - 1;
            v3 N{ x, y, 1 - std::abs(x) - std::abs(y) };
            if (N.m_Z < 0) N = v3{ (1 - std::abs(y)) * (x >= 0 ? 1.0f : -1.0f), (1 - std::abs(x)) * (y >= 0 ? 1.0f : -1.0f), N.m_Z };
            return N.NormalizeCopy();
        };
        for (std::size_t c = 0; c < Clusters.size(); ++c)
        {
            if (!LOD0[c]) continue;      // ponytail: the finest LOD; a coarse one would do for soft light (fewer triangles, the same pieces)
            const auto& C = Clusters[c]; const auto& D = Data[c];
            for (std::size_t v = C.m_iVertex; v < std::size_t(C.m_iVertex) + C.m_nVertices && v < Verts.size(); ++v)
            {
                Pos[v] = { Q(Verts[v].m_XPos) * D.m_PosScaleAndBaseBoneIndex.m_X + D.m_PosTrasnlationAndWPADDING.m_X
                         , Q(Verts[v].m_YPos) * D.m_PosScaleAndBaseBoneIndex.m_Y + D.m_PosTrasnlationAndWPADDING.m_Y
                         , Q(Verts[v].m_ZPos) * D.m_PosScaleAndBaseBoneIndex.m_Z + D.m_PosTrasnlationAndWPADDING.m_Z };
                Nrm[v] = Oct(float(Extra[v].m_OctNormal[0]) / 65535.0f, float(Extra[v].m_OctNormal[1]) / 65535.0f);
            }
            for (std::size_t i = C.m_iIndex; i + 2 < std::size_t(C.m_iIndex) + C.m_nIndices && i + 2 < Index.size(); i += 3)
            {
                const std::array<int, 3> T{ int(C.m_iVertex + Index[i]), int(C.m_iVertex + Index[i + 1]), int(C.m_iVertex + Index[i + 2]) };
                if (std::size_t(std::max({ T[0], T[1], T[2] })) >= Verts.size()) continue;
                std::array<std::pair<std::size_t, float>, 12> W{}; int n = 0;
                for (const int v : T)
                {
                    const auto Wt = Verts[std::size_t(v)].getWeights();
                    for (int k = 0; k < 4; ++k)
                    {
                        if (Wt[std::size_t(k)] <= 0) continue;
                        const std::size_t b = Geom.Bone(c, Verts[std::size_t(v)], k);
                        int j = 0; while (j < n && W[std::size_t(j)].first != b) ++j;
                        if (j == n) W[std::size_t(n++)] = { b, 0.0f };
                        W[std::size_t(j)].second += Wt[std::size_t(k)];
                    }
                }
                int Best = 0; for (int j = 1; j < n; ++j) if (W[std::size_t(j)].second > W[std::size_t(Best)].second) Best = j;
                const std::size_t b = W[std::size_t(Best)].first;
                if (n == 0 || b >= nBones) continue;
                const double A = 0.5 * double((Pos[std::size_t(T[1])] - Pos[std::size_t(T[0])]).Cross(Pos[std::size_t(T[2])] - Pos[std::size_t(T[0])]).Length());
                Tris.push_back(T); Bone.push_back(int(b)); Area[b] += A; All += A;
            }
        }
        // the small ones with their parents, the children first
        std::vector<int> To(nBones);
        for (std::size_t b = 0; b < nBones; ++b) To[b] = int(b);
        for (std::size_t b = nBones; b-- > 0;)
            if (const int p = Parents[b]; p >= 0 && std::size_t(p) < b && Area[b] > 0 && Area[b] < LeastShare * All) { Area[std::size_t(p)] += Area[b]; To[b] = p; }
        for (std::size_t b = 0; b < nBones; ++b) if (To[b] != int(b)) To[b] = To[std::size_t(To[b])];      // (a parent comes before its children: already final)
        std::vector<std::vector<int>> Of(nBones);
        for (std::size_t t = 0; t < Tris.size(); ++t) Of[std::size_t(To[std::size_t(Bone[t])])].push_back(int(t));
        auto Out = std::make_shared<character_pieces>();
        std::vector<int> New(Verts.size(), -1);
        for (std::size_t b = 0; b < nBones; ++b)
        {
            if (Of[b].empty()) continue;
            auto& P = Out->m_Pieces.emplace_back(); auto& M = P.m_Mesh; P.m_Bone = int(b);
            std::vector<int> Used;
            for (const int t : Of[b])
            {
                std::array<int, 3> T;
                for (int k = 0; k < 3; ++k)
                {
                    const int v = Tris[std::size_t(t)][std::size_t(k)];
                    if (New[std::size_t(v)] < 0) { New[std::size_t(v)] = int(M.m_Pos.size()); M.m_Pos.push_back(Pos[std::size_t(v)]); M.m_Nrm.push_back(Nrm[std::size_t(v)]); Used.push_back(v); }
                    T[std::size_t(k)] = New[std::size_t(v)];
                }
                // (its front by its corners' normals: the rays leave a piece's back faces out, xlionrender_gi_bvh.glsl)
                if ((M.m_Pos[std::size_t(T[1])] - M.m_Pos[std::size_t(T[0])]).Cross(M.m_Pos[std::size_t(T[2])] - M.m_Pos[std::size_t(T[0])]).Dot(M.m_Nrm[std::size_t(T[0])] + M.m_Nrm[std::size_t(T[1])] + M.m_Nrm[std::size_t(T[2])]) < 0) std::swap(T[1], T[2]);
                M.m_Tris.push_back(T);
            }
            for (const int v : Used) New[std::size_t(v)] = -1;
            M.BuildRays();
            // one surfel, never traced (the surfel GI is off where this runs): an instance without any is a case the world does not have
            surfel S{}; S.m_Center = M.m_Pos[0]; S.m_Normal = M.m_Nrm[0]; S.m_Radius = std::max((M.m_Hi - M.m_Lo).Length() * 0.5f, 1e-3f);
            M.m_Levels[0] = { S }; M.m_Levels[1] = { S }; M.m_ParentOf = { 0 };
        }
        Out->m_BuildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - T0).count();
        std::printf("GICHARACTER %zu triangles, %zu bones: %zu pieces, %.1f ms\n", Tris.size(), nBones, Out->m_Pieces.size(), Out->m_BuildMs); std::fflush(stdout);
        return Out;
    }

    inline std::array<int, 2> CharactersInLight() noexcept      // { 0 off, 1 the path traced view, 2 the voxel rays too; the most characters }
    {
        static const std::array<int, 2> s_A = [] { std::array<int, 2> A{ 0, 8 }; if (const char* p = xlionrender::Env("XLION_GI_CHARACTERS")) (void)xlionrender::Scan(p, "%d,%d", &A[0], &A[1]); A[0] = std::clamp(A[0], 0, 2); A[1] = std::clamp(A[1], 1, 1024); return A; }();
        return s_A;
    }
}
#endif

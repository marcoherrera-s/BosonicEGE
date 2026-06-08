#!/usr/bin/env julia
#
# Imagen dim×dim: negro = cero estructural, rojo = posible no cero (mydist ≤ 2k).
# Genera varias figuras variando N (bosones); L y k fijos.
#
# Salidas en output/<OUT_SUBDIR>/ (ver constantes abajo).
# Uso: julia --project=. scripts/matrix_sparsity_bitmap.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

include(joinpath(@__DIR__, "..", "src", "BosonicEGE.jl"))
using .BosonicEGE
using Images
using FileIO
using Printf

const L_SITES = 3
const K_INT = 2

const N_VALUES = [2, 3, 4, 5, 10, 20, 30, 40, 50, 60]

"""Subcarpeta dentro de `output/` donde se guardan todas las figuras."""
const OUT_SUBDIR = "ege_pattern_bitmaps"

const BLACK = RGB(0.0, 0.0, 0.0)
const RED = RGB(1.0, 0.0, 0.0)

function pattern_bitmap(L::Int, Nbosons::Int, k::Int)
    basis = get_bosonic_basis(L, Nbosons)
    n = length(basis)
    @assert n == binomial(Nbosons + L - 1, L - 1)
    dcut = 2 * k
    img = fill(BLACK, n, n)
    for i in 1:n
        vi = basis[i]
        for j in 1:n
            BosonicEGE.mydist(vi, basis[j], L) ≤ dcut || continue
            img[i, j] = RED
        end
    end
    return img, n
end

function main()
    outdir = joinpath(@__DIR__, "..", "output", OUT_SUBDIR)
    mkpath(outdir)

    for Nbosons in N_VALUES
        t0 = time()
        img, n = pattern_bitmap(L_SITES, Nbosons, K_INT)
        dt = time() - t0
        path = joinpath(
            outdir,
            @sprintf("ege_pattern_L%d_N%d_k%d_%dx%d.png", L_SITES, Nbosons, K_INT, n, n),
        )
        save(path, img)
        println(@sprintf("N=%2d  →  %4d×%-4d  %.3f s  →  %s", Nbosons, n, n, dt, basename(path)))
    end
end

main()

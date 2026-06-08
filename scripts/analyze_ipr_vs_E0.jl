using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

include(joinpath(@__DIR__, "..", "src", "BosonicEGE.jl"))
using .BosonicEGE
using LinearAlgebra
using Statistics
using Plots
using Printf

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

const L = 3
const N = 108
const k = 2
const λ = 1.5
const J_SCALE = 1.0
const SITE_ENERGIES = [-1.0, 0.0, sqrt(2)]
const N_REALIZATIONS = 40
const OUTPUT_SUBDIR = "ipr_analysis"
const PLOT_SIZE = (800, 600)

# =============================================================================

outdir = joinpath(@__DIR__, "..", "output", OUTPUT_SUBDIR)
mkpath(outdir)

basis = get_bosonic_basis(L, N)
dim_H = length(basis)
dim_k = binomial(k + L - 1, k)

E0_values = [dot(basis[i], SITE_ENERGIES) for i in 1:dim_H]

function compute_ipr(eigenvectors, dim_H)
    vecs_sq = eigenvectors .^ 2
    return [sum(vecs_sq[i, :] .^ 2) for i in 1:dim_H]
end

function save_plot(E0, ipr, title_str, filename)
    p = scatter(E0, ipr,
        xlabel = "E⁽⁰⁾",
        ylabel = "IPR",
        yscale = :log10,
        title = title_str,
        markersize = 3,
        markeralpha = 0.5,
        markercolor = :red,
        markerstrokewidth = 0,
        legend = false,
        size = PLOT_SIZE,
        dpi = 150
    )
    savefig(p, joinpath(outdir, filename))
end

function run_single_realization(λ)
    J = goe(dim_k) * J_SCALE
    H, _ = build_full_hamiltonian(L, N, k, J, SITE_ENERGIES, λ)
    F = eigen(Hermitian(H))
    return compute_ipr(F.vectors, dim_H)
end

ipr_ensemble = zeros(dim_H, N_REALIZATIONS)

for r in 1:N_REALIZATIONS
    ipr_ensemble[:, r] = run_single_realization(λ)
    filename = @sprintf("ipr_vs_E0_L%d_N%d_k%d_lambda%.2f_r%03d.png", L, N, k, λ, r)
    title_str = @sprintf("IPR vs E⁽⁰⁾ - Real. %d (L=%d, N=%d, k=%d, λ=%.2f)", r, L, N, k, λ)
    save_plot(E0_values, ipr_ensemble[:, r], title_str, filename)
end

ipr_mean = vec(mean(ipr_ensemble, dims=2))
title_str = @sprintf("⟨IPR⟩ vs E⁽⁰⁾ - Promedio %d real. (L=%d, N=%d, k=%d, λ=%.2f)", N_REALIZATIONS, L, N, k, λ)
filename  = @sprintf("ipr_vs_E0_L%d_N%d_k%d_lambda%.2f_AVERAGE_%dreal.png", L, N, k, λ, N_REALIZATIONS)
save_plot(E0_values, ipr_mean, title_str, filename)

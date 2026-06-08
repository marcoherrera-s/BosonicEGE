using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

include(joinpath(@__DIR__, "..", "src", "BosonicEGE.jl"))
using .BosonicEGE
using LinearAlgebra
using Plots
using Printf
using Random

# ------------------- Config -------------------
const L = 3
const N_BOSONS = 108
const K = 2
const LAMBDA = 1.5
const J_SCALE = 1.0
const SITE_ENERGIES = [-1.0, 0.0, sqrt(2)]

const N_REALIZATIONS = 200
const RNG_SEED = 42

const T_MIN = 1e-4
const T_MAX = 1e4
const N_TIMES = 2000

const OUTPUT_SUBDIR = "survival_probability"
const PLOT_SIZE = (900, 600)

function ipr_each_fock(vectors::AbstractMatrix{T}) where {T<:Real}
    dim_H = size(vectors, 1)
    ipr = zeros(Float64, dim_H)
    @inbounds for i in 1:dim_H
        s = 0.0
        for j in axes(vectors, 2)
            u2 = vectors[i, j]^2
            s += u2 * u2
        end
        ipr[i] = s
    end
    return ipr
end

function survival_probability(vectors::AbstractMatrix{T}, evals::AbstractVector{S}, idx::Int, t_vals::AbstractVector{Float64}) where {T<:Real,S<:Real}
    c_sq = vectors[idx, :].^2
    n_t = length(t_vals)
    n_e = length(evals)
    Rt = zeros(Float64, n_t)

    @inbounds for it in 1:n_t
        t = t_vals[it]
        re_amp = 0.0
        im_amp = 0.0
        for j in 1:n_e
            s, c = sincos(-evals[j] * t)
            w = c_sq[j]
            re_amp += w * c
            im_amp += w * s
        end
        Rt[it] = re_amp^2 + im_amp^2
    end
    return Rt
end

function main()
    outdir = joinpath(@__DIR__, "..", "output", OUTPUT_SUBDIR)
    mkpath(outdir)

    Random.seed!(RNG_SEED)

    basis = get_bosonic_basis(L, N_BOSONS)
    dim_k = binomial(K + L - 1, K)
    t_vals = collect(10 .^ range(log10(T_MIN), log10(T_MAX), length = N_TIMES))

    idx_A = findfirst(b -> b == [N_BOSONS, 0, 0], basis)::Int
    idx_B = findfirst(b -> b == [0, N_BOSONS, 0], basis)::Int

    idx_C = 0
    Rt_A = zeros(Float64, length(t_vals))
    Rt_B = zeros(Float64, length(t_vals))
    Rt_C = zeros(Float64, length(t_vals))
    ipr_A = 0.0
    ipr_B = 0.0
    ipr_C = 0.0

    for r in 1:N_REALIZATIONS
        J = goe(dim_k) * J_SCALE
        H, _ = build_full_hamiltonian(L, N_BOSONS, K, J, SITE_ENERGIES, LAMBDA)
        F = eigen(Hermitian(H))

        ipr = ipr_each_fock(F.vectors)
        if r == 1
            idx_C = argmin(ipr)
            @printf("Estado C (argmin IPR): indice=%d, Fock=%s, IPR=%.6f\n", idx_C, string(basis[idx_C]), ipr[idx_C])
        end

        ipr_A += ipr[idx_A]
        ipr_B += ipr[idx_B]
        ipr_C += ipr[idx_C]

        Rt_A .+= survival_probability(F.vectors, F.values, idx_A, t_vals)
        Rt_B .+= survival_probability(F.vectors, F.values, idx_B, t_vals)
        Rt_C .+= survival_probability(F.vectors, F.values, idx_C, t_vals)

        println("realizacion $r / $N_REALIZATIONS")
    end

    Rt_A ./= N_REALIZATIONS
    Rt_B ./= N_REALIZATIONS
    Rt_C ./= N_REALIZATIONS
    ipr_A /= N_REALIZATIONS
    ipr_B /= N_REALIZATIONS
    ipr_C /= N_REALIZATIONS

    p = plot(
        t_vals, Rt_A;
        xscale = :log10,
        yscale = :log10,
        xlabel = "t",
        ylabel = N_REALIZATIONS == 1 ? "R(t)" : "<R(t)>",
        label = "A: |N,0,0>",
        linewidth = 1.8,
        color = :royalblue,
        size = PLOT_SIZE,
        dpi = 150,
        legend = :topright,
        title = @sprintf("R(t) (L=%d, N=%d, k=%d, lambda=%.2f, real=%d)", L, N_BOSONS, K, LAMBDA, N_REALIZATIONS),
    )
    plot!(p, t_vals, Rt_B; label = "B: |0,N,0>", linewidth = 1.8, color = :darkorange)
    plot!(p, t_vals, Rt_C; label = "C: argmin IPR", linewidth = 1.8, color = :crimson)
    hline!(p, [ipr_A]; label = "A: IPR", linestyle = :dash, linewidth = 1.4, color = :royalblue)
    hline!(p, [ipr_B]; label = "B: IPR", linestyle = :dash, linewidth = 1.4, color = :darkorange)
    hline!(p, [ipr_C]; label = "C: IPR", linestyle = :dash, linewidth = 1.4, color = :crimson)

    filename = @sprintf("Rt_L%d_N%d_k%d_lambda%.2f_%dreal.png", L, N_BOSONS, K, LAMBDA, N_REALIZATIONS)
    savefig(p, joinpath(outdir, filename))
    println("Figura guardada en: output/$OUTPUT_SUBDIR/$filename")
end

main()

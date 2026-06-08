using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

include(joinpath(@__DIR__, "..", "src", "BosonicEGE.jl"))
using .BosonicEGE
using LinearAlgebra
using Plots
using Random

Random.seed!(42)
const L = 3
const N_BOSONS = 108
const K = 2
const LAMBDA = 1.5
const J_SCALE = 1.0
const N_REALIZATIONS = 1

const EPSILON_CASES = [
    (label = "[-1, 0, 1]",  energies = [-1.0, 0.0, 1.0]),
    (label = "[-1, 0, √2]", energies = [-1.0, 0.0, sqrt(2)]),
]

const OUTPUT_SUBDIR = "ipr_histograms"
const N_BINS = 60

outdir = joinpath(@__DIR__, "..", "output", OUTPUT_SUBDIR)
mkpath(outdir)

basis = get_bosonic_basis(L, N_BOSONS)
dim_H = length(basis)
dim_k = binomial(K + L - 1, K)

all_log_iprs = []

for case in EPSILON_CASES
    ipr = zeros(dim_H)
    for r in 1:N_REALIZATIONS
        J = goe(dim_k) * J_SCALE
        H, _ = build_full_hamiltonian(L, N_BOSONS, K, J, case.energies, LAMBDA)
        eigenvectors = eigen(Hermitian(H)).vectors

        for i in 1:dim_H
            ipr[i] += sum(abs2.(eigenvectors[i, :]) .^ 2)
        end
    end

    ipr ./= N_REALIZATIONS
    push!(all_log_iprs, log10.(ipr))
end

edges = range(
    minimum(minimum.(all_log_iprs)) - 0.05,
    maximum(maximum.(all_log_iprs)) + 0.05;
    length = N_BINS + 1,
)

p = plot(
    xlabel = "log₁₀(⟨IPR⟩)",
    ylabel = "Número de estados",
)

colors = [:royalblue, :crimson]
for i in eachindex(EPSILON_CASES)
    histogram!(
        p,
        all_log_iprs[i];
        bins = collect(edges),
        alpha = 0.5,
        color = colors[i],
        label = EPSILON_CASES[i].label,
    )
end

filename = "ipr_histogram_comparison_L$(L)_N$(N_BOSONS)_k$(K)_lambda$(LAMBDA)_$(N_REALIZATIONS)real.png"
savefig(p, joinpath(outdir, filename))

using Pkg; Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)
using DelimitedFiles, Plots
using Plots.PlotMeasures
default(left_margin = 7mm, bottom_margin = 7mm, top_margin = 4mm, right_margin = 4mm)

const SALIDA   = joinpath(@__DIR__, "..", "output", "lambda_sweep")
const CSV_PATH = joinpath(SALIDA, "vertices_vs_lambda.csv")

data, header = readdlm(CSV_PATH, ',', Any, header = true)
header = vec(header)

lambdas  = Float64.(data[:, 1])
med_int  = Float64.(data[:, end])

# Columnas intermedias = un vértice cada una
v_cols   = 2:(size(data, 2) - 1)
labels_v = [replace(replace(header[c], "log10ipr_" => ""), "E0" => "E⁰") for c in v_cols]
logipr_v = Float64.(data[:, collect(v_cols)])

# Δ_v(λ) = log₁₀ IPR_v(λ) − mediana_{i∈interior} log₁₀ IPR_i(λ)
delta = logipr_v .- med_int

# Omitir λ=0 (indefinido en escala log)
mask        = lambdas .> 0
lambdas_pos = lambdas[mask]
delta_pos   = delta[mask, :]

p = plot(xscale  = :log10,
         xlabel  = "λ",
         ylabel  = "Δᵥ(λ) = log₁₀ IPRᵥ − median log₁₀ IPR_interior",
         title   = "Separación vértice–interior vs λ",
         legend  = :topright,
         size    = (950, 600),
         dpi     = 150)

for i in eachindex(v_cols)
    plot!(p, lambdas_pos, delta_pos[:, i],
          marker = :circle, linewidth = 2, label = labels_v[i])
end

# Referencias
hline!(p, [0.0], linestyle = :dash, color = :gray,   linewidth = 1,   label = "Δ = 0")
hline!(p, [0.5], linestyle = :dot,  color = :orange, linewidth = 1.5, label = "Δ = 0.5  (factor ×3.2)")
hline!(p, [1.0], linestyle = :dot,  color = :red,    linewidth = 1.5, label = "Δ = 1    (factor ×10)")

# Banda de transición aproximada
vline!(p, [1e-4, 1e-2], linestyle = :dash, color = :gray, linewidth = 1, alpha = 0.5, label = "transición aprox.")

savefig(p, joinpath(SALIDA, "delta_vertices.png"))
println("Guardado: ", joinpath(SALIDA, "delta_vertices.png"))

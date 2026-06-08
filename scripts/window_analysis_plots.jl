using Pkg; Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)
using DelimitedFiles, Plots

dir = joinpath(@__DIR__, "..", "output", "window_analysis")
datos, _ = readdlm(joinpath(dir, "resumen_ventanas.csv"), ',', header = true)

filas = datos[datos[:, 2] .== 10, :]

plot(filas[:, 1], filas[:, 4], marker = :circle, label = "media",
     xlabel = "Ec", ylabel = "IPR", title = "IPR vs Ec (ΔE = 10)")
plot!(filas[:, 1], filas[:, 5], marker = :square, label = "mediana")
savefig(joinpath(dir, "01_ipr_vs_Ec.png"))

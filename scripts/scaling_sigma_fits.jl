using Pkg; Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)
include(joinpath(@__DIR__, "..", "src", "BosonicEGE.jl"))
using .BosonicEGE, DelimitedFiles, Printf, Plots
using Plots.PlotMeasures
default(left_margin = 8mm, bottom_margin = 8mm, top_margin = 4mm, right_margin = 4mm)

const SALIDA      = joinpath(@__DIR__, "..", "output", "scaling_analysis")
const RATIOS_CSV  = joinpath(SALIDA, "sigma_ratios.csv")
# grado de referencia (formula validada): vertice deg=5, interior pleno deg=18
const DEG_VTX = 5
const DEG_INT = 18

# regresion lineal simple y = a + b*x; devuelve (b, a, stderr_b)
function regresion(x::Vector{Float64}, y::Vector{Float64})
    n  = length(x)
    x̄ = sum(x) / n; ȳ = sum(y) / n
    Sxx = sum((x .- x̄) .^ 2)
    Sxy = sum((x .- x̄) .* (y .- ȳ))
    b   = Sxy / Sxx
    a   = ȳ - b * x̄
    # error estandar de la pendiente: s = sqrt( SSE/(n-2) ) / sqrt(Sxx)
    resid = y .- (a .+ b .* x)
    sse   = sum(resid .^ 2)
    s2    = n > 2 ? sse / (n - 2) : 0.0
    se_b  = sqrt(s2 / Sxx)
    return b, a, se_b
end

# ajuste log-log: x=log10(N), y=log10(obs); intercept se reporta en
# escala log10 (y = intercept + slope*log10(N)).
function fit_loglog(N::Vector{<:Real}, obs::Vector{<:Real})
    x = log10.(Float64.(N))
    y = log10.(Float64.(obs))
    b, a, se = regresion(x, y)
    return b, a, se
end

function main()
    @assert isfile(RATIOS_CSV) "No existe $RATIOS_CSV. Corre primero scaling_sigma_offdiag.jl"

    # --- leer sigma_ratios.csv ---
    # columnas: N,D,sigma_vtx_mediana,sigma_int_mediana,
    #           sigma2_vtx_mediana,sigma2_int_mediana,ratio_sigma,ratio_sigma2
    datos, encab = readdlm(RATIOS_CSV, ',', header = true)
    col(name) = findfirst(==(name), vec(encab))

    N        = Float64.(datos[:, col("N")])
    sv       = Float64.(datos[:, col("sigma_vtx_mediana")])
    si       = Float64.(datos[:, col("sigma_int_mediana")])
    sv2      = Float64.(datos[:, col("sigma2_vtx_mediana")])
    si2      = Float64.(datos[:, col("sigma2_int_mediana")])
    ratio    = Float64.(datos[:, col("ratio_sigma")])
    ratio2   = Float64.(datos[:, col("ratio_sigma2")])

    n_pts = length(N)
    Nmin  = minimum(N); Nmax = maximum(N)

    println("======================================================================")
    println(" scaling_sigma_fits.jl  (regresion log-log)")
    println(" Fuente: $RATIOS_CSV  ($n_pts puntos, N in [$(Int(Nmin)), $(Int(Nmax))])")
    println("======================================================================")

    observables = [
        ("sigma_vtx",            sv,     1.5),
        ("sigma_int",            si,     2.0),
        ("sigma_vtx_sq",         sv2,    3.0),
        ("sigma_int_sq",         si2,    4.0),
        ("ratio_sigma",          ratio, -0.5),
        ("ratio_sigma_sq",       ratio2,-1.0),
    ]

    filas = String[]
    @printf("\n %-18s %10s %12s %12s   %s\n", "observable", "slope", "stderr", "intercept", "prediccion")
    println(" ", "-"^72)
    for (nombre, obs, pred) in observables
        b, a, se = fit_loglog(N, obs)
        @printf(" %-18s %10.4f %12.4f %12.4f   N^%.1f\n", nombre, b, se, a, pred)
        push!(filas, join([nombre, b, a, se, Int(Nmin), Int(Nmax), n_pts], ","))
    end

    # --- CSV de fits ---
    open(joinpath(SALIDA, "sigma_powerlaw_fits.csv"), "w") do io
        println(io, "observable,slope,intercept,slope_stderr,N_min,N_max,n_points")
        for f in filas; println(io, f); end
    end

    # =================== FIGURAS ===================
    # 1) sigma_vtx y sigma_int vs N (log-log) con refs teoricas
    b_sv, a_sv, _ = fit_loglog(N, sv)
    b_si, a_si, _ = fit_loglog(N, si)
    p1 = plot(xscale = :log10, yscale = :log10, xlabel = "N", ylabel = "sigma_offdiag (mediana)",
              legend = :topleft, title = "Escalamiento de sigma off-diagonal vs N",
              size = (950, 650), dpi = 150)
    scatter!(p1, N, sv, marker = :circle, label = @sprintf("sigma_vtx (datos), slope=%.3f", b_sv))
    scatter!(p1, N, si, marker = :square, label = @sprintf("sigma_int (datos), slope=%.3f", b_si))
    plot!(p1, N, 10 .^ (a_sv .+ b_sv .* log10.(N)), linewidth = 2, color = :blue, label = "ajuste vtx")
    plot!(p1, N, 10 .^ (a_si .+ b_si .* log10.(N)), linewidth = 2, color = :orange, label = "ajuste int")
    plot!(p1, N, sv[end] .* (N ./ N[end]) .^ 1.5, linestyle = :dash, color = :gray,  label = "ref. N^1.5")
    plot!(p1, N, si[end] .* (N ./ N[end]) .^ 2.0, linestyle = :dot,  color = :black, label = "ref. N^2.0")
    savefig(p1, joinpath(SALIDA, "sigma_scaling_loglog.png"))

    # 2) ratio sigma_vtx/sigma_int vs N + ref N^-1/2
    b_r, a_r, _ = fit_loglog(N, ratio)
    p2 = plot(xscale = :log10, yscale = :log10, xlabel = "N", ylabel = "sigma_vtx / sigma_int",
              legend = :topright, title = "Razon de mezcla vertice/interior vs N",
              size = (900, 600), dpi = 150)
    scatter!(p2, N, ratio, marker = :circle, label = @sprintf("datos, slope=%.3f", b_r))
    plot!(p2, N, 10 .^ (a_r .+ b_r .* log10.(N)), linewidth = 2, color = :blue, label = "ajuste")
    plot!(p2, N, ratio[end] .* (N ./ N[end]) .^ (-0.5), linestyle = :dash, color = :gray, label = "ref. N^(-1/2)")
    savefig(p2, joinpath(SALIDA, "sigma_ratio_scaling.png"))

    # 3) grado vs N (constante) en contraste con sigma (crece)
    #    Eje izq: grado (lineal, constante). Eje der: sigma (log, crece).
    p4 = plot(xlabel = "N", ylabel = "grado off-diagonal (numero de vecinos)",
              legend = :right, title = "El grado NO cambia con N; la fuerza de mezcla SI",
              ylims = (0, 22), size = (950, 650), dpi = 150)
    plot!(p4, N, fill(DEG_VTX, n_pts), marker = :circle, linewidth = 2, color = :blue,
          label = "grado vertice = $DEG_VTX (constante)")
    plot!(p4, N, fill(DEG_INT, n_pts), marker = :square, linewidth = 2, color = :orange,
          label = "grado interior pleno = $DEG_INT (constante)")
    # sigma en eje derecho (escala log) para evidenciar el contraste
    p4b = twinx(p4)
    plot!(p4b, N, sv, marker = :utriangle, linestyle = :dash, color = :navy, yscale = :log10,
          ylabel = "sigma_offdiag (log)", label = "sigma_vtx (crece ~N^1.5)", legend = :bottomright)
    plot!(p4b, N, si, marker = :dtriangle, linestyle = :dash, color = :darkorange, yscale = :log10,
          label = "sigma_int (crece ~N^2)")
    savefig(p4, joinpath(SALIDA, "grado_vs_N.png"))

    println("\nSalidas escritas en: $SALIDA")
    println("  sigma_powerlaw_fits.csv")
    println("  sigma_scaling_loglog.png, sigma_ratio_scaling.png, grado_vs_N.png")
    println("\nLectura: el grado es plano (5 y 18) mientras sigma crece con N.")
    println("El argumento asintotico viene de la fuerza de mezcla, no del grado.")
end

main()

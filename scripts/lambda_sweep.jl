using Pkg; Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)
include(joinpath(@__DIR__, "..", "src", "BosonicEGE.jl"))
using .BosonicEGE, LinearAlgebra, Statistics, Plots, Random
using Plots.PlotMeasures
default(left_margin = 8mm, bottom_margin = 8mm, top_margin = 4mm, right_margin = 4mm)

const L = 3
const N = 108
const K = 2
const SITE_ENERGIES = [-1.0, 0.0, sqrt(2)]
const SEMILLA = 42

const LAMBDAS_ULTRA  = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
const LAMBDAS_TRANS  = [2e-4, 5e-4, 2e-3, 3e-3, 5e-3, 7e-3]   # zoom transición
const LAMBDAS_ACTUAL = [0.01, 0.03, 0.1, 0.3, 1.0, 1.5, 3.0, 10.0, 30.0, 100.0, 200.0, 500.0, 1000.0]
const LAMBDAS_SEC64  = [8e-4, 0.05]                           # λ extra que piden los paneles de la Sec. 6.4
const LAMBDAS = sort(vcat([0.0], LAMBDAS_ULTRA, LAMBDAS_TRANS, LAMBDAS_ACTUAL, LAMBDAS_SEC64))

# PNG 1: visión general;  PNG 2: zoom transición 10⁻⁴ → 10⁻²
const PANELES_LAMBDA_1 = [0.0, 1e-8, 1e-6, 1e-4, 1e-3, 0.01, 1.0, 1000.0]
const PANELES_LAMBDA_2 = [2e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 7e-3, 0.01]
# Figura limpia de transición (6 paneles, eje y común)
const PANELES_TRANS    = [2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]

# Sec. 6.4: dos grillas de scatter (misma lógica/semilla que el resto del script)
const PANELES_64_A = [0.0, 1e-8, 1e-5, 2e-4, 5e-4, 8e-4, 1e-3, 2e-3]   # grilla 2×4
const PANELES_64_B = [5e-3, 1e-2, 0.05, 1.0, 10.0, 100.0]              # grilla 2×3

const LAMBDA_REF = 1.5
const N_BINS     = 60
const SALIDA     = joinpath(@__DIR__, "..", "output", "lambda_sweep")

fmt_lambda(λ) = λ == 0 ? "0" :
                λ < 0.01 || λ >= 100 ? string(λ) :
                rstrip(rstrip(string(λ), '0'), '.')

function ipr_por_estado(vectores)
    ipr = zeros(size(vectores, 1))
    @inbounds for estado in axes(vectores, 1), alpha in axes(vectores, 2)
        ipr[estado] += vectores[estado, alpha]^4
    end
    return ipr
end

function main()
    mkpath(SALIDA)
    Random.seed!(SEMILLA)

    basis  = get_bosonic_basis(L, N)
    D      = length(basis)
    dim_k  = binomial(K + L - 1, K)

    # Referencia GOE: para un vector real aleatorio Haar, IPR ≈ 3/D
    goe_ipr    = 3.0 / D
    GOE_LOGIPR = log10(goe_ipr)   # ≈ -3.30 para D ≈ 5995

    E0         = [dot(estado, SITE_ENERGIES) for estado in basis]
    N1         = [count(>(0), estado) for estado in basis]
    vertices   = findall(==(1), N1)
    vertices   = vertices[sortperm(E0[vertices])]   # ordenados por E⁰
    interiores = findall(==(3), N1)

    J  = goe(dim_k)
    V, _ = build_EGE_matrix(L, N, K, J)
    H0 = build_H0_matrix(L, basis, SITE_ENERGIES)

    nl     = length(LAMBDAS)
    logipr = zeros(D, nl)
    for (l, lambda) in enumerate(LAMBDAS)
        F = eigen(Hermitian(H0 + lambda * V))
        logipr[:, l] .= log10.(ipr_por_estado(F.vectors))
    end

    edges   = range(minimum(logipr) - 1e-9, maximum(logipr) + 1e-9, length = N_BINS + 1)
    centros = (edges[1:end-1] .+ edges[2:end]) ./ 2
    Δy      = step(edges)

    # Fracción de estados por bin (para heatmap)
    Z = zeros(N_BINS, nl)
    for l in 1:nl, m in 1:N_BINS
        Z[m, l] = count(y -> edges[m] <= y < edges[m+1], view(logipr, :, l)) / D
    end
    med_int = [median(logipr[interiores, l]) for l in 1:nl]

    etiqueta_v(v) = "vértice E⁰=$(round(E0[v], digits=1))"

    # ── Figura 1: mapas de densidad (misma escala de color) ──────────────────
    fmt_logtick(λ) = λ < 0.01 ? "10^$(round(Int, log10(λ)))" :
                     isinteger(λ) ? string(round(Int, λ)) :
                     rstrip(rstrip(string(λ), '0'), '.')

    mask_pert  = findall(l -> 1e-8 <= LAMBDAS[l] <= 1e-2, 1:nl)
    mask_fuer  = findall(l -> 1e-2 <= LAMBDAS[l] <= 1e3,  1:nl)
    log_pert   = log10.(LAMBDAS[mask_pert])
    log_fuer   = log10.(LAMBDAS[mask_fuer])
    clim_max   = maximum(Z[:, vcat(mask_pert, mask_fuer)])   # escala de color compartida

    p1a = heatmap(log_pert, centros, Z[:, mask_pert],
                  clims = (0, clim_max),
                  xticks = (log_pert, fmt_logtick.(LAMBDAS[mask_pert])),
                  xlabel = "λ", ylabel = "log₁₀(IPR)", colorbar_title = "fracción de estados",
                  title = "Régimen perturbativo  (λ ∈ [10⁻⁸, 10⁻²])",
                  size = (900, 500), dpi = 150)
    hline!(p1a, [GOE_LOGIPR], linestyle = :dash, color = :white, linewidth = 2, label = "GOE ≈ 3/D")
    for v in vertices
        plot!(p1a, log_pert, logipr[v, mask_pert], label = etiqueta_v(v), linewidth = 2, marker = :circle)
    end

    p1b = heatmap(log_fuer, centros, Z[:, mask_fuer],
                  clims = (0, clim_max),
                  xticks = (log_fuer, fmt_logtick.(LAMBDAS[mask_fuer])),
                  xlabel = "λ", ylabel = "log₁₀(IPR)", colorbar_title = "fracción de estados",
                  title = "Régimen fuerte  (λ ∈ [10⁻², 10³])",
                  size = (900, 500), dpi = 150)
    hline!(p1b, [GOE_LOGIPR], linestyle = :dash, color = :white, linewidth = 2, label = "GOE ≈ 3/D")
    for v in vertices
        plot!(p1b, log_fuer, logipr[v, mask_fuer], label = etiqueta_v(v), linewidth = 2, marker = :circle)
    end

    p1 = plot(p1a, p1b, layout = (1, 2),
              plot_title = "Densidad log₁₀(IPR) vs λ  (J fija, escala de color compartida)",
              size = (1800, 600), dpi = 150)
    savefig(p1, joinpath(SALIDA, "densidad_lambda.png"))

    # ── Figura 2: vértices vs λ + referencia GOE + banda de transición ────────
    mask_pos    = findall(>(0), LAMBDAS)
    lambdas_log = LAMBDAS[mask_pos]
    p2 = plot(xscale = :log10, xlabel = "λ", ylabel = "log₁₀(IPR)", legend = :bottomleft,
              title = "IPR de vértices vs λ  (J fija; λ=0 omitido)", size = (950, 600), dpi = 150)
    for v in vertices
        plot!(p2, lambdas_log, logipr[v, mask_pos], marker = :circle, linewidth = 2, label = etiqueta_v(v))
    end
    plot!(p2, lambdas_log, med_int[mask_pos], linestyle = :dash, color = :black,
          linewidth = 2, label = "mediana interior")
    hline!(p2, [GOE_LOGIPR], linestyle = :dot, color = :red, linewidth = 2,
           label = "log₁₀(3/D) ≈ $(round(GOE_LOGIPR, digits=2))  (ref. GOE)")
    vline!(p2, [1e-4, 1e-2], linestyle = :dash, color = :gray, linewidth = 1, alpha = 0.6,
           label = "límites transición aprox.")
    savefig(p2, joinpath(SALIDA, "vertices_vs_lambda.png"))

    # ── Figura 3: scatter 8 paneles ───────────────────────────────────────────
    function make_scatter_grid(lambdas_sel; ylims_common = nothing, layout = (2, 4), sz = (2000, 900))
        paneles = []
        for lambda in lambdas_sel
            l = findfirst(≈(lambda), LAMBDAS)
            l === nothing && error("scatter: λ=$lambda no está en LAMBDAS")
            pp = scatter(E0, logipr[:, l], markersize = 2, markeralpha = 0.35,
                         markerstrokewidth = 0, legend = false,
                         title = "λ=$(fmt_lambda(lambda))", xlabel = "E⁰", ylabel = "log₁₀(IPR)",
                         left_margin = 10mm, bottom_margin = 10mm, top_margin = 5mm, right_margin = 5mm)
            scatter!(pp, E0[vertices], logipr[vertices, l], color = :red, markersize = 5)
            hline!(pp, [GOE_LOGIPR], linestyle = :dash, color = :red, linewidth = 1.2, alpha = 0.7)
            ylims_common !== nothing && ylims!(pp, ylims_common)
            push!(paneles, pp)
        end
        return plot(paneles..., layout = layout, size = sz, dpi = 150)
    end

    savefig(make_scatter_grid(PANELES_LAMBDA_1), joinpath(SALIDA, "scatter_paneles_1.png"))
    savefig(make_scatter_grid(PANELES_LAMBDA_2), joinpath(SALIDA, "scatter_paneles_2.png"))

    # ── Figura 3c: transición limpia (6 paneles, eje y común) ─────────────────
    yt_vals = vcat([logipr[:, findfirst(≈(λ), LAMBDAS)] for λ in PANELES_TRANS]...)
    yt_lims = (minimum(yt_vals) - 0.15, maximum(yt_vals) + 0.15)
    p3c = make_scatter_grid(PANELES_TRANS; ylims_common = yt_lims, layout = (2, 3), sz = (1600, 900))
    savefig(p3c, joinpath(SALIDA, "scatter_transicion.png"))

    # ── Figura 3d/3e: paneles Sec. 6.4 (dos grillas, misma lógica/semilla) ────
    # Grilla A (2×4): de λ=0 al inicio de la transición.
    yA = vcat([logipr[:, findfirst(≈(λ), LAMBDAS)] for λ in PANELES_64_A]...)
    yA_lims = (minimum(yA) - 0.15, maximum(yA) + 0.15)
    p64a = make_scatter_grid(PANELES_64_A; ylims_common = yA_lims, layout = (2, 4), sz = (2200, 1050))
    savefig(p64a, joinpath(SALIDA, "scatter_paneles_64A.png"))

    # Grilla B (2×3): del final de la transición al régimen fuerte.
    yB = vcat([logipr[:, findfirst(≈(λ), LAMBDAS)] for λ in PANELES_64_B]...)
    yB_lims = (minimum(yB) - 0.15, maximum(yB) + 0.15)
    p64b = make_scatter_grid(PANELES_64_B; ylims_common = yB_lims, layout = (2, 3), sz = (1700, 1050))
    savefig(p64b, joinpath(SALIDA, "scatter_paneles_64B.png"))

    # ── Figura 4: distribución de IPR en λ_ref (eje y log para ver la cola) ────
    # Problema anterior: con densidad en eje lineal, el pico estrecho cerca de
    # log10(IPR)≈-3 aplastaba toda la cola alta (donde viven los vértices), que
    # quedaba amontonada e ilegible. Solución: histograma de CONTEO con eje y en
    # escala log → el grueso de la distribución y la cola (pocos estados, IPR
    # alto) se ven a la vez. Etiqueta del eje y explícita ("número de estados").
    lref = findfirst(==(LAMBDA_REF), LAMBDAS)
    y    = logipr[:, lref]
    Nm   = [count(x -> edges[m] <= x < edges[m+1], y) for m in 1:N_BINS]

    nz   = findall(>(0), Nm)        # sólo bins no vacíos (eje y log no admite 0)
    xpad = 0.05 * (maximum(centros) - minimum(centros))

    p4 = bar(centros[nz], Nm[nz],
             bar_width = Δy, fillalpha = 0.45, color = :royalblue,
             linecolor = :royalblue, linewidth = 0.8, label = "todos los estados (D=$D)",
             yscale = :log10, ylims = (0.7, 1.3 * maximum(Nm)),
             xlims = (minimum(centros) - xpad, maximum(centros) + xpad),
             xlabel = "log₁₀(IPR)",
             ylabel = "número de estados por bin",
             legend = :topright,
             title = "Distribución de log₁₀(IPR)  (λ=$LAMBDA_REF, J fija)",
             size = (1000, 650), dpi = 150)
    vline!(p4, [GOE_LOGIPR], linestyle = :dash, color = :red, linewidth = 2,
           label = "GOE ≈ 3/D  ($(round(GOE_LOGIPR, digits=2)))")
    for v in vertices
        vline!(p4, [logipr[v, lref]], linewidth = 2, label = etiqueta_v(v))
    end
    savefig(p4, joinpath(SALIDA, "densidad_ipr.png"))

    # ── CSV con curvas de vértices ────────────────────────────────────────────
    open(joinpath(SALIDA, "vertices_vs_lambda.csv"), "w") do io
        println(io, "lambda," * join(["log10ipr_E0=$(round(E0[v], digits=2))" for v in vertices], ",") *
                    ",log10ipr_mediana_interior")
        for l in 1:nl
            fila = [LAMBDAS[l]; [logipr[v, l] for v in vertices]; med_int[l]]
            println(io, join(fila, ","))
        end
    end

    # ── Tabla de resultados numéricos ─────────────────────────────────────────
    l_strong    = nl   # λ = 1000
    med_strong  = round(med_int[l_strong], digits=2)
    open(joinpath(SALIDA, "resultados_tabla.txt"), "w") do io
        println(io, "──────────────────────────────────────────────────────────")
        println(io, "  Tabla de resultados numéricos")
        println(io, "──────────────────────────────────────────────────────────")
        println(io, "  D                  = $D")
        println(io, "  3/D                ≈ $(round(goe_ipr, sigdigits=2))")
        println(io, "  log₁₀(3/D)         ≈ $(round(GOE_LOGIPR, digits=2))  (referencia GOE)")
        println(io, "  Rango de transición ≈ 10⁻⁴ – 10⁻²")
        println(io, "")
        println(io, "  En λ = $(LAMBDAS[l_strong]) (régimen fuerte):")
        println(io, "    mediana interior   log₁₀(IPR) ≈ $med_strong")
        for v in vertices
            δ = round(logipr[v, l_strong] - med_int[l_strong], digits=2)
            f = round(10^(logipr[v, l_strong] - med_int[l_strong]), digits=1)
            println(io, "    vértice E⁰=$(round(E0[v], digits=1))   log₁₀(IPR) ≈ $(round(logipr[v,l_strong],digits=2))   Δ ≈ $δ   factor ≈ $f")
        end
        println(io, "")
        println(io, "  Δ = 0.5  →  factor 3.2       Δ = 1  →  factor 10")
        println(io, "──────────────────────────────────────────────────────────")
    end
    print(read(joinpath(SALIDA, "resultados_tabla.txt"), String))
end

main()

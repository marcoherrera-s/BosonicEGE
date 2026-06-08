using Pkg; Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)
include(joinpath(@__DIR__, "..", "src", "BosonicEGE.jl"))
using .BosonicEGE, LinearAlgebra, Statistics, Random, Printf, Plots
using Plots.PlotMeasures
default(left_margin = 8mm, bottom_margin = 8mm, top_margin = 4mm, right_margin = 4mm)

const L              = 3
const K              = 2
const SITE_ENERGIES  = [-1.0, 0.0, sqrt(2)]
const SEMILLA        = 42
# N=108 es el caso del reporte; se incluyen varios N para ver tendencia.
const N_VALUES       = [40, 60, 80, 108, 140, 180]
const N_REPORTE      = 108
const DELTA_E_VALUES = [1, 2, 5, 10, 20]
const SALIDA         = joinpath(@__DIR__, "..", "output", "scaling_analysis")

estado_str(e) = join(e, "|")

# densidad local: cuenta estados (y subconjunto interiores) en |E0-Ec|<=dE
function cuenta_ventana(E0, Ec, dE, mask_int)
    lo = Ec - dE; hi = Ec + dE
    cnt = 0; cnt_int = 0
    @inbounds for i in eachindex(E0)
        if lo <= E0[i] <= hi
            cnt += 1
            mask_int[i] && (cnt_int += 1)
        end
    end
    return cnt, cnt_int
end

function main()
    mkpath(SALIDA)
    Random.seed!(SEMILLA)

    println("======================================================================")
    println(" local_density_vertices.jl")
    println(" L=$L  K=$K  SITE_ENERGIES=$SITE_ENERGIES  SEMILLA=$SEMILLA")
    println(" rho_0(Ec,DeltaE) = #{i: |E0_i - Ec| <= DeltaE}")
    println(" Centros Ec = -N, 0, +N*sqrt2 ;  DeltaE = $DELTA_E_VALUES")
    println(" N_VALUES = $N_VALUES   (N del reporte = $N_REPORTE)")
    println(" No construye V ni diagonaliza (solo E0).")
    println("======================================================================")

    filas = String[]
    # para la figura (caso N del reporte): count_states por (vertice, DeltaE)
    fig_counts = Dict{Tuple{String,Int}, Vector{Int}}()

    for N in N_VALUES
        basis_n = get_bosonic_basis(L, N)
        D       = length(basis_n)

        # --- controles minimos ---
        @assert D == binomial(N + L - 1, L - 1) "D mal (N=$N)"
        N1       = [count(>(0), e) for e in basis_n]
        E0       = [dot(e, SITE_ENERGIES) for e in basis_n]
        mask_int = (N1 .== 3)
        n_int    = count(mask_int)
        vertices = findall(==(1), N1)
        @assert length(vertices) == 3 "vertices != 3 (N=$N)"
        vertices = vertices[sortperm(E0[vertices])]   # -N, 0, +N*sqrt2

        # centros teoricos y su correspondencia con los vertices reales
        centros = [-Float64(N), 0.0, N * sqrt(2)]
        rango   = maximum(E0) - minimum(E0)

        @printf("\n--- N=%d  D=%d  interiores=%d  rango E0=[%.2f, %.2f] (ancho %.2f) ---\n",
                N, D, n_int, minimum(E0), maximum(E0), rango)

        for (k, v) in enumerate(vertices)
            Ec   = E0[v]            # = centros[k] exactamente
            vest = estado_str(basis_n[v])
            @printf("    vertice %-10s  E0=%.3f  (centro teorico Ec=%.3f)\n",
                    vest, Ec, centros[k])
            for dE in DELTA_E_VALUES
                cnt, cnt_int = cuenta_ventana(E0, Ec, dE, mask_int)
                frac      = cnt / D
                frac_int  = n_int > 0 ? cnt_int / n_int : 0.0
                push!(filas, join([N, D, vest, round(Ec, digits = 4), dE,
                                   cnt, frac, cnt_int, frac_int], ","))
                @printf("       DeltaE=%2d:  count=%5d  frac=%.4e  count_int=%5d  frac_int=%.4e\n",
                        dE, cnt, frac, cnt_int, frac_int)
                if N == N_REPORTE
                    push!(get!(fig_counts, (vest, dE), Int[]), cnt)
                end
            end
        end
    end

    # --- CSV ---
    open(joinpath(SALIDA, "local_density_vertices.csv"), "w") do io
        println(io, "N,D,vertex_state,Ec,DeltaE,count_states,fraction_states," *
                    "count_interiors,fraction_interiors")
        for f in filas; println(io, f); end
    end

    # --- FIGURA: caso N del reporte, count_states vs DeltaE por vertice ---
    basis_r = get_bosonic_basis(L, N_REPORTE)
    N1r     = [count(>(0), e) for e in basis_r]
    E0r     = [dot(e, SITE_ENERGIES) for e in basis_r]
    vr      = findall(==(1), N1r); vr = vr[sortperm(E0r[vr])]
    etqs    = ["E0=-N  ($(estado_str(basis_r[vr[1]])))",
               "E0=0   ($(estado_str(basis_r[vr[2]])))",
               "E0=+N√2 ($(estado_str(basis_r[vr[3]])))"]

    p = plot(xlabel = "DeltaE (semiancho de ventana en E0)",
             ylabel = "count_states = #{i: |E0_i - Ec| <= DeltaE}",
             legend = :topleft, yscale = :log10,
             title = "Densidad local de estados no perturbados por vertice (N=$N_REPORTE)",
             size = (950, 650), dpi = 150)
    for (k, v) in enumerate(vr)
        vest = estado_str(basis_r[v])
        ys = [cuenta_ventana(E0r, E0r[v], dE, N1r .== 3)[1] for dE in DELTA_E_VALUES]
        plot!(p, DELTA_E_VALUES, ys, marker = :circle, linewidth = 2, label = etqs[k])
    end
    savefig(p, joinpath(SALIDA, "local_density_vertices.png"))

    # resumen comparativo en N del reporte
    println("\n======================================================================")
    @printf(" Resumen N=%d (DeltaE=10): densidad local por vertice\n", N_REPORTE)
    for (k, v) in enumerate(vr)
        cnt = cuenta_ventana(E0r, E0r[v], 10, N1r .== 3)[1]
        @printf("   %-22s  count=%5d\n", etqs[k], cnt)
    end
    println(" El vertice central E0=0 vive donde rho_0 es mucho mayor;")
    println(" los vertices extremos E0=-N y E0=+N√2 estan en los bordes (rho_0 baja).")
    println("======================================================================")

    println("\nSalidas escritas en: $SALIDA")
    println("  local_density_vertices.csv, local_density_vertices.png")
end

main()
